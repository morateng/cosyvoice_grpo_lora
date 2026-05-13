"""
CosyVoice2 Speaking Rate Evaluation (LoRA 비교)
================================================
LoRA 어댑터별로 음성을 생성하여 발화 속도(chars/sec)를 측정.
baseline / fast LoRA / slow LoRA 비교용.

사용법 (프로젝트 루트에서):
  # baseline (LoRA 없음)
  uv run eval/eval_speaking_rate.py \
      --output eval_results/ko/speaking_rate_baseline.json

  # fast LoRA
  uv run eval/eval_speaking_rate.py \
      --adapter-path checkpoints/ko/grpo_fast_lora_output/step_200/lora_adapter \
      --output eval_results/ko/speaking_rate_fast.json

  # slow LoRA
  uv run eval/eval_speaking_rate.py \
      --adapter-path checkpoints/ko/grpo_slow_lora_output/step_100/lora_adapter \
      --output eval_results/ko/speaking_rate_slow.json
"""

import os
import sys

# 프로젝트 루트 (eval/ 의 상위 디렉토리)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_EXTRA_LIB_PATHS = [
    os.path.join(PROJECT_ROOT, ".venv/lib/python3.11/site-packages/av.libs"),
    os.path.join(PROJECT_ROOT, ".venv/lib/ffmpeg_links"),
    "/usr/local/cuda/lib64",
]
_current_ldpath = os.environ.get("LD_LIBRARY_PATH", "")
_needed = [p for p in _EXTRA_LIB_PATHS if os.path.isdir(p) and p not in _current_ldpath]
if _needed and "_GRPO_LD_SET" not in os.environ:
    os.environ["LD_LIBRARY_PATH"] = ":".join(_needed + ([_current_ldpath] if _current_ldpath else []))
    os.environ["_GRPO_LD_SET"] = "1"
    os.execv(sys.executable, [sys.executable] + sys.argv)
sys.path.insert(0, PROJECT_ROOT)
sys.path.append(os.path.join(PROJECT_ROOT, 'third_party/Matcha-TTS'))

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torchaudio
import whisper
from jiwer import cer as jiwer_cer
from peft import PeftModel

from cosyvoice.cli.cosyvoice import AutoModel

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


@torch.inference_mode()
def generate_one_completion(
    llm,
    model_input: dict,
    device: torch.device,
    embed_tokens: torch.nn.Module,
    sampling: int = 25,
    max_token_text_ratio: float = 20,
    min_token_text_ratio: float = 2,
) -> Optional[torch.Tensor]:
    text          = model_input['text'].to(device)
    prompt_text   = model_input['prompt_text'].to(device)
    prompt_sp     = model_input['llm_prompt_speech_token'].to(device)
    prompt_sp_len = model_input['llm_prompt_speech_token_len'].item()

    full_text = torch.cat([prompt_text, text], dim=1)
    text_emb  = embed_tokens(full_text)

    sos_emb     = llm.llm_embedding.weight[llm.sos].reshape(1, 1, -1)
    task_id_emb = llm.llm_embedding.weight[llm.task_id].reshape(1, 1, -1)

    if prompt_sp_len > 0:
        prompt_sp_emb = llm.speech_embedding(prompt_sp)
    else:
        prompt_sp_emb = torch.zeros(1, 0, llm.llm_input_size,
                                    dtype=text_emb.dtype, device=device)

    lm_input = torch.cat([sos_emb, text_emb, task_id_emb, prompt_sp_emb], dim=1)

    net_text_len = model_input['text_len'].item()
    min_len = int(net_text_len * min_token_text_ratio)
    max_len = int(net_text_len * max_token_text_ratio)

    tokens = []
    cache  = None

    for i in range(max_len):
        y_pred, cache = llm.llm.forward_one_step(
            lm_input,
            masks=torch.tril(
                torch.ones((1, lm_input.shape[1], lm_input.shape[1]), device=device)
            ).to(torch.bool),
            cache=cache,
        )
        logp   = llm.llm_decoder(y_pred[:, -1]).log_softmax(dim=-1)
        top_id = llm.sampling_ids(
            logp.squeeze(0), tokens, sampling,
            ignore_eos=(i < min_len)
        )
        if top_id in llm.stop_token_ids:
            break
        tokens.append(top_id)
        lm_input = llm.speech_embedding.weight[top_id].reshape(1, 1, -1)

    if not tokens:
        return None

    return torch.tensor(tokens, dtype=torch.int32, device=device)


@torch.inference_mode()
def tokens_to_audio(
    cosyvoice_model,
    speech_tokens: torch.Tensor,
    model_input: dict,
    device: torch.device,
) -> torch.Tensor:
    token     = speech_tokens.unsqueeze(0).to(device, dtype=torch.int32)
    token_len = torch.tensor([speech_tokens.shape[0]], dtype=torch.int32, device=device)

    with torch.cuda.amp.autocast(cosyvoice_model.fp16):
        tts_mel, _ = cosyvoice_model.flow.inference(
            token=token,
            token_len=token_len,
            prompt_token=model_input['flow_prompt_speech_token'].to(device, dtype=torch.int32),
            prompt_token_len=model_input['flow_prompt_speech_token_len'].to(device),
            prompt_feat=model_input['prompt_speech_feat'].to(device),
            prompt_feat_len=model_input['prompt_speech_feat_len'].to(device),
            embedding=model_input['flow_embedding'].to(device),
            streaming=False,
            finalize=True,
        )
    audio, _ = cosyvoice_model.hift.inference(
        speech_feat=tts_mel,
        cache_source=torch.zeros(1, 1, 0, device=device),
    )
    return audio.cpu()


def count_chars(text: str) -> int:
    """공백을 제외한 글자 수. 한국어는 1글자 ≈ 1음절."""
    return len(text.replace(" ", ""))


def evaluate(args):
    # 재현성
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # ── 1. 모델 로드 ──
    logger.info("CosyVoice2 모델 로딩...")
    cosyvoice = AutoModel(model_dir=args.model_dir)
    cosyvoice_model = cosyvoice.model
    device = cosyvoice_model.device
    llm = cosyvoice_model.llm

    # LoRA 적용 전 embed_tokens 참조 저장
    _embed_tokens = llm.llm.model.model.embed_tokens

    # ── 2. LoRA 어댑터 로드 (있으면) ──
    condition = "baseline"
    if args.adapter_path:
        logger.info(f"LoRA 어댑터 로딩: {args.adapter_path}")
        if not hasattr(torch, 'float8_e8m0fnu'):
            torch.float8_e8m0fnu = None
        llm.llm.model = PeftModel.from_pretrained(llm.llm.model, args.adapter_path)
        llm.llm.model.eval()
        condition = Path(args.adapter_path).parent.name  # e.g., "step_200"
        logger.info("LoRA 어댑터 적용 완료")
    else:
        logger.info("LoRA 어댑터 없음 (baseline)")
    llm.eval()

    # ── 3. Whisper ASR 로드 ──
    logger.info(f"Whisper 로딩: {args.asr_model}")
    asr_model = whisper.load_model(args.asr_model, device=f"cuda:{args.asr_gpu}")

    # ── 4. 테스트 데이터 ──
    with open(args.data, 'r', encoding='utf-8') as f:
        sentences = [line.strip() for line in f if line.strip()]
    if args.max_samples and len(sentences) > args.max_samples:
        sentences = sentences[:args.max_samples]
    logger.info(f"테스트 데이터: {len(sentences)}개 문장")

    normalized_prompt_text = cosyvoice.frontend.text_normalize(args.prompt_text, split=False)

    # ── 5. Evaluation 루프 ──
    results = []
    all_refs = []
    all_hyps = []
    all_durations = []
    all_token_counts = []
    all_char_counts = []
    n_success = 0
    n_fail = 0

    for i, raw_text in enumerate(sentences):
        try:
            normalized_chunks = list(cosyvoice.frontend.text_normalize(raw_text, split=True))
            if not normalized_chunks:
                n_fail += 1
                continue
            text_chunk = normalized_chunks[0]

            model_input = cosyvoice.frontend.frontend_zero_shot(
                text_chunk, normalized_prompt_text, args.prompt_wav,
                cosyvoice.sample_rate, ''
            )
        except Exception as e:
            logger.warning(f"[{i}] 텍스트 처리 실패: {e}")
            n_fail += 1
            continue

        # 음성 생성
        speech_tokens = generate_one_completion(
            llm, model_input, device,
            embed_tokens=_embed_tokens,
            sampling=args.sampling,
        )
        if speech_tokens is None:
            logger.warning(f"[{i}] 음성 생성 실패 (빈 토큰)")
            n_fail += 1
            results.append({"idx": i, "text": text_chunk, "status": "empty"})
            continue
        n_tokens = speech_tokens.shape[0]

        try:
            audio = tokens_to_audio(cosyvoice_model, speech_tokens, model_input, device)
        except Exception as e:
            logger.warning(f"[{i}] token2wav 실패: {e}")
            n_fail += 1
            results.append({"idx": i, "text": text_chunk, "n_tokens": n_tokens, "status": "decode_fail"})
            continue

        duration_sec = audio.shape[-1] / cosyvoice.sample_rate
        n_chars = count_chars(text_chunk)
        chars_per_sec = n_chars / duration_sec if duration_sec > 0 else 0.0

        # ASR 전사 (sanity check)
        try:
            wav_np = audio.squeeze().numpy()
            if cosyvoice.sample_rate != 16000:
                wav_np = torchaudio.functional.resample(
                    torch.from_numpy(wav_np).unsqueeze(0),
                    cosyvoice.sample_rate, 16000,
                ).squeeze(0).numpy()
            mel = whisper.log_mel_spectrogram(
                whisper.pad_or_trim(wav_np),
                n_mels=asr_model.dims.n_mels,
            ).unsqueeze(0).to(asr_model.device)
            decode_options = whisper.DecodingOptions(language="ko")
            decode_result = whisper.decode(asr_model, mel, decode_options)
            hyp = decode_result[0].text.strip()
        except Exception as e:
            logger.warning(f"[{i}] ASR 실패: {e}")
            hyp = ""

        # 옵션: wav 저장
        if args.save_wav_dir:
            wav_dir = Path(args.save_wav_dir)
            wav_dir.mkdir(parents=True, exist_ok=True)
            torchaudio.save(str(wav_dir / f"{i:04d}.wav"), audio, cosyvoice.sample_rate)

        n_success += 1
        all_refs.append(text_chunk)
        all_hyps.append(hyp)
        all_durations.append(duration_sec)
        all_token_counts.append(n_tokens)
        all_char_counts.append(n_chars)

        results.append({
            "idx": i,
            "text": text_chunk,
            "hyp": hyp,
            "n_chars": n_chars,
            "n_tokens": n_tokens,
            "duration_sec": round(duration_sec, 3),
            "chars_per_sec": round(chars_per_sec, 3),
            "tokens_per_char": round(n_tokens / n_chars, 3) if n_chars > 0 else None,
            "status": "ok",
        })

        if (i + 1) % 10 == 0:
            running_cer = jiwer_cer("".join(all_refs), "".join(all_hyps))
            running_cps = sum(all_char_counts) / sum(all_durations)
            running_tpc = sum(all_token_counts) / sum(all_char_counts)
            logger.info(
                f"[{i+1}/{len(sentences)}] "
                f"chars/sec={running_cps:.2f} | "
                f"tokens/char={running_tpc:.2f} | "
                f"CER={running_cer:.4f} | "
                f"(success={n_success}, fail={n_fail})"
            )

    # ── 6. 결과 요약 ──
    if all_refs:
        corpus_cer = jiwer_cer("".join(all_refs), "".join(all_hyps))
        corpus_chars_per_sec = sum(all_char_counts) / sum(all_durations)
        corpus_tokens_per_char = sum(all_token_counts) / sum(all_char_counts)
        mean_duration = sum(all_durations) / len(all_durations)
        mean_tokens = sum(all_token_counts) / len(all_token_counts)
        # per-utterance 평균 (코퍼스 평균과 미세하게 다를 수 있음)
        mean_chars_per_sec = float(np.mean([c / d for c, d in zip(all_char_counts, all_durations)]))
        std_chars_per_sec = float(np.std([c / d for c, d in zip(all_char_counts, all_durations)]))
    else:
        corpus_cer = corpus_chars_per_sec = corpus_tokens_per_char = float('nan')
        mean_duration = mean_tokens = mean_chars_per_sec = std_chars_per_sec = float('nan')

    summary = {
        "condition": condition,
        "model_dir": args.model_dir,
        "adapter_path": args.adapter_path,
        "data": args.data,
        "n_total": len(sentences),
        "n_success": n_success,
        "n_fail": n_fail,
        "corpus_cer": round(corpus_cer, 4),
        "corpus_chars_per_sec": round(corpus_chars_per_sec, 3),
        "mean_chars_per_sec": round(mean_chars_per_sec, 3),
        "std_chars_per_sec": round(std_chars_per_sec, 3),
        "corpus_tokens_per_char": round(corpus_tokens_per_char, 3),
        "mean_duration_sec": round(mean_duration, 3),
        "mean_tokens": round(mean_tokens, 1),
    }

    logger.info("=" * 60)
    logger.info(f"평가 완료 (condition: {condition})")
    logger.info(f"  성공/실패: {n_success}/{n_fail}")
    logger.info(f"  Corpus chars/sec     : {corpus_chars_per_sec:.3f}  ← 발화 속도 (높을수록 빠름)")
    logger.info(f"  Mean   chars/sec     : {mean_chars_per_sec:.3f} ± {std_chars_per_sec:.3f}")
    logger.info(f"  Corpus tokens/char   : {corpus_tokens_per_char:.3f}  (낮을수록 빠름)")
    logger.info(f"  Mean   duration (s)  : {mean_duration:.3f}")
    logger.info(f"  Corpus CER           : {corpus_cer:.4f}")
    logger.info("=" * 60)

    # ── 7. 결과 저장 ──
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({"summary": summary, "results": results}, f, ensure_ascii=False, indent=2)
    logger.info(f"결과 저장: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="CosyVoice2 Speaking Rate Evaluation (LoRA)")

    # 모델
    parser.add_argument("--model-dir", default="pretrained_models/CosyVoice2-0.5B")
    parser.add_argument("--adapter-path", default=None,
                        help="LoRA 어댑터 경로 (없으면 baseline)")
    parser.add_argument("--asr-model", default="large-v3")
    parser.add_argument("--asr-gpu", type=int, default=1)

    # 프롬프트 (학습과 동일하게)
    parser.add_argument("--prompt-wav", default="./asset/zero_shot_prompt.wav")
    parser.add_argument("--prompt-text", default="希望你以后能够做的比我还好呦。")

    # 데이터 / 생성
    parser.add_argument("--data", default="sample_data/ko/emilia_korean_test_200.txt")
    parser.add_argument("--max-samples", type=int, default=200,
                        help="최대 평가 문장 수 (default 200)")
    parser.add_argument("--sampling", type=int, default=25,
                        help="top-k sampling (학습과 동일)")
    parser.add_argument("--seed", type=int, default=42,
                        help="재현성 seed (3 조건에서 동일하게 설정 권장)")

    # 출력
    parser.add_argument("--output", default="eval_results/ko/speaking_rate.json")
    parser.add_argument("--save-wav-dir", default=None,
                        help="설정 시 생성된 wav을 모두 저장 (디버깅용)")

    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
