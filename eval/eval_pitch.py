"""
CosyVoice2 Pitch (F0) Evaluation (LoRA 비교)
==============================================
LoRA 어댑터별로 음성을 생성하여 평균 F0(Hz)를 측정.
baseline / high pitch LoRA / low pitch LoRA 비교용.

F0는 pyworld.harvest로 추출, voiced 구간 평균을 사용.
(학습에 쓴 reward와 동일한 측정 방식)

사용법 (프로젝트 루트에서):
  # baseline (LoRA 없음)
  uv run eval/eval_pitch.py \
      --output eval_results/ko/pitch_baseline.json

  # high pitch LoRA
  uv run eval/eval_pitch.py \
      --adapter-path checkpoints/ko/grpo_high_pitch_lora_output/step_200/lora_adapter \
      --output eval_results/ko/pitch_high.json

  # low pitch LoRA
  uv run eval/eval_pitch.py \
      --adapter-path checkpoints/ko/grpo_low_pitch_lora_output/step_200/lora_adapter \
      --output eval_results/ko/pitch_low.json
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
from typing import Optional, Tuple

import numpy as np
import pyworld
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


def compute_mean_f0(
    audio: np.ndarray,
    sample_rate: int,
    f0_min: float = 80.0,
    f0_max: float = 600.0,
    frame_period_ms: float = 10.0,
) -> Tuple[float, float]:
    """
    pyworld.harvest로 F0 추출 → voiced 평균 F0(Hz). 학습 reward와 동일.

    Returns:
        (mean_f0_hz, voiced_ratio)
        voiced 프레임이 0이면 (0.0, 0.0)
    """
    audio64 = np.ascontiguousarray(audio, dtype=np.float64)
    f0, _ = pyworld.harvest(
        audio64, sample_rate,
        f0_floor=f0_min, f0_ceil=f0_max,
        frame_period=frame_period_ms,
    )
    voiced = f0[f0 > 0]
    if len(voiced) == 0:
        return 0.0, 0.0
    return float(voiced.mean()), float(len(voiced) / len(f0))


def count_chars(text: str) -> int:
    return len(text.replace(" ", ""))


def evaluate(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # ── 1. 모델 로드 ──
    logger.info("CosyVoice2 모델 로딩...")
    cosyvoice = AutoModel(model_dir=args.model_dir)
    cosyvoice_model = cosyvoice.model
    device = cosyvoice_model.device
    llm = cosyvoice_model.llm

    _embed_tokens = llm.llm.model.model.embed_tokens

    # ── 2. LoRA 어댑터 로드 (있으면) ──
    condition = "baseline"
    if args.adapter_path:
        logger.info(f"LoRA 어댑터 로딩: {args.adapter_path}")
        if not hasattr(torch, 'float8_e8m0fnu'):
            torch.float8_e8m0fnu = None
        llm.llm.model = PeftModel.from_pretrained(llm.llm.model, args.adapter_path)
        llm.llm.model.eval()
        condition = Path(args.adapter_path).parent.name
        logger.info("LoRA 어댑터 적용 완료")
    else:
        logger.info("LoRA 어댑터 없음 (baseline)")
    llm.eval()

    # ── 3. Whisper ASR ──
    logger.info(f"Whisper 로딩: {args.asr_model}")
    asr_model = whisper.load_model(args.asr_model, device=f"cuda:{args.asr_gpu}")

    # ── 4. 데이터 ──
    with open(args.data, 'r', encoding='utf-8') as f:
        sentences = [line.strip() for line in f if line.strip()]
    if args.max_samples and len(sentences) > args.max_samples:
        sentences = sentences[:args.max_samples]
    logger.info(f"테스트 데이터: {len(sentences)}개 문장")

    normalized_prompt_text = cosyvoice.frontend.text_normalize(args.prompt_text, split=False)

    # F0 추출 시 고정 SR (pyworld는 wav SR에 맞춰 동작)
    target_sr = cosyvoice.sample_rate

    # ── 5. Eval 루프 ──
    results = []
    all_refs = []
    all_hyps = []
    all_f0 = []          # voiced 평균 F0 (Hz)
    all_voiced_ratio = []
    all_token_counts = []
    n_success = 0
    n_fail = 0
    n_unvoiced = 0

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

        speech_tokens = generate_one_completion(
            llm, model_input, device,
            embed_tokens=_embed_tokens,
            sampling=args.sampling,
        )
        if speech_tokens is None:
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

        wav_np = audio.squeeze().numpy().astype(np.float32)

        # F0 추출
        try:
            mean_f0, voiced_ratio = compute_mean_f0(wav_np, target_sr)
        except Exception as e:
            logger.warning(f"[{i}] F0 추출 실패: {e}")
            n_fail += 1
            results.append({"idx": i, "text": text_chunk, "n_tokens": n_tokens, "status": "f0_fail"})
            continue

        if mean_f0 <= 0:
            n_unvoiced += 1
            # F0=0인 경우는 통계에서 제외하지만 결과 row는 남김

        # ASR (sanity check)
        try:
            asr_wav = wav_np
            if target_sr != 16000:
                asr_wav = torchaudio.functional.resample(
                    torch.from_numpy(asr_wav).unsqueeze(0),
                    target_sr, 16000,
                ).squeeze(0).numpy()
            mel = whisper.log_mel_spectrogram(
                whisper.pad_or_trim(asr_wav),
                n_mels=asr_model.dims.n_mels,
            ).unsqueeze(0).to(asr_model.device)
            decode_options = whisper.DecodingOptions(language="ko")
            decode_result = whisper.decode(asr_model, mel, decode_options)
            hyp = decode_result[0].text.strip()
        except Exception as e:
            logger.warning(f"[{i}] ASR 실패: {e}")
            hyp = ""

        if args.save_wav_dir:
            wav_dir = Path(args.save_wav_dir)
            wav_dir.mkdir(parents=True, exist_ok=True)
            torchaudio.save(str(wav_dir / f"{i:04d}.wav"), audio, target_sr)

        n_success += 1
        all_refs.append(text_chunk)
        all_hyps.append(hyp)
        all_token_counts.append(n_tokens)
        if mean_f0 > 0:
            all_f0.append(mean_f0)
            all_voiced_ratio.append(voiced_ratio)

        results.append({
            "idx": i,
            "text": text_chunk,
            "hyp": hyp,
            "n_chars": count_chars(text_chunk),
            "n_tokens": n_tokens,
            "mean_f0_hz": round(mean_f0, 2),
            "voiced_ratio": round(voiced_ratio, 3),
            "status": "ok",
        })

        if (i + 1) % 10 == 0:
            running_cer = jiwer_cer("".join(all_refs), "".join(all_hyps))
            running_f0 = float(np.mean(all_f0)) if all_f0 else 0.0
            running_vr = float(np.mean(all_voiced_ratio)) if all_voiced_ratio else 0.0
            logger.info(
                f"[{i+1}/{len(sentences)}] "
                f"mean_F0={running_f0:.1f}Hz | "
                f"voiced={running_vr:.2f} | "
                f"CER={running_cer:.4f} | "
                f"(success={n_success}, fail={n_fail}, unvoiced={n_unvoiced})"
            )

    # ── 6. 요약 ──
    if all_f0:
        f0_arr = np.array(all_f0)
        mean_f0 = float(f0_arr.mean())
        std_f0 = float(f0_arr.std())
        median_f0 = float(np.median(f0_arr))
        p10_f0 = float(np.percentile(f0_arr, 10))
        p90_f0 = float(np.percentile(f0_arr, 90))
        mean_voiced = float(np.mean(all_voiced_ratio))
    else:
        mean_f0 = std_f0 = median_f0 = p10_f0 = p90_f0 = mean_voiced = float('nan')

    corpus_cer = jiwer_cer("".join(all_refs), "".join(all_hyps)) if all_refs else float('nan')
    mean_tokens = sum(all_token_counts) / len(all_token_counts) if all_token_counts else float('nan')

    summary = {
        "condition": condition,
        "model_dir": args.model_dir,
        "adapter_path": args.adapter_path,
        "data": args.data,
        "n_total": len(sentences),
        "n_success": n_success,
        "n_fail": n_fail,
        "n_unvoiced": n_unvoiced,
        "n_f0_valid": len(all_f0),
        "mean_f0_hz": round(mean_f0, 2),
        "std_f0_hz": round(std_f0, 2),
        "median_f0_hz": round(median_f0, 2),
        "p10_f0_hz": round(p10_f0, 2),
        "p90_f0_hz": round(p90_f0, 2),
        "mean_voiced_ratio": round(mean_voiced, 3),
        "corpus_cer": round(corpus_cer, 4),
        "mean_tokens": round(mean_tokens, 1),
    }

    logger.info("=" * 60)
    logger.info(f"평가 완료 (condition: {condition})")
    logger.info(f"  성공/실패/무성: {n_success}/{n_fail}/{n_unvoiced}  (F0 valid={len(all_f0)})")
    logger.info(f"  Mean F0       : {mean_f0:.2f} Hz  ± {std_f0:.2f}")
    logger.info(f"  Median F0     : {median_f0:.2f} Hz  (p10={p10_f0:.1f}, p90={p90_f0:.1f})")
    logger.info(f"  Voiced ratio  : {mean_voiced:.3f}")
    logger.info(f"  Corpus CER    : {corpus_cer:.4f}")
    logger.info("=" * 60)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({"summary": summary, "results": results}, f, ensure_ascii=False, indent=2)
    logger.info(f"결과 저장: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="CosyVoice2 Pitch (F0) Evaluation (LoRA)")

    parser.add_argument("--model-dir", default="pretrained_models/CosyVoice2-0.5B")
    parser.add_argument("--adapter-path", default=None,
                        help="LoRA 어댑터 경로 (없으면 baseline)")
    parser.add_argument("--asr-model", default="large-v3")
    parser.add_argument("--asr-gpu", type=int, default=1)

    parser.add_argument("--prompt-wav", default="./asset/zero_shot_prompt.wav")
    parser.add_argument("--prompt-text", default="希望你以后能够做的比我还好呦。")

    parser.add_argument("--data", default="sample_data/ko/emilia_korean_test_200.txt")
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--sampling", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--output", default="eval_results/ko/pitch.json")
    parser.add_argument("--save-wav-dir", default=None)

    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
