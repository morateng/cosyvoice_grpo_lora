"""
CosyVoice2 CER + Length Evaluation
====================================
테스트 텍스트를 TTS로 합성 → Whisper ASR 전사 → CER 측정 + 토큰 수 측정.
GRPO (CER+Length reward) 학습 전/후 모델을 비교하는 용도.

사용법:
  # baseline (pretrained)
  uv run eval/eval_cer_length.py --output eval_results/ko/baseline_length.json

  # GRPO-length 학습 후
  uv run eval/eval_cer_length.py --llm-ckpt checkpoints/ko/grpo_length_output/final/llm.pt \
                                  --output eval_results/ko/grpo_length.json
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
sys.path.append(os.path.join(PROJECT_ROOT, 'train_code'))

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
import torchaudio
import whisper
from jiwer import cer as jiwer_cer

from cosyvoice.cli.cosyvoice import AutoModel

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


def evaluate(args):
    # ── 1. 모델 로드 ──
    logger.info("CosyVoice2 모델 로딩...")
    cosyvoice = AutoModel(model_dir=args.model_dir)
    cosyvoice_model = cosyvoice.model
    device = cosyvoice_model.device
    llm = cosyvoice_model.llm

    # ── 2. GRPO 체크포인트 로드 (있으면) ──
    if args.llm_ckpt:
        logger.info(f"LLM 체크포인트 로딩: {args.llm_ckpt}")
        state_dict = torch.load(args.llm_ckpt, map_location=device)
        llm.load_state_dict(state_dict)
    llm.eval()

    # ── 3. Whisper ASR 로드 ──
    logger.info(f"Whisper 로딩: {args.asr_model}")
    asr_model = whisper.load_model(args.asr_model, device=f"cuda:{args.asr_gpu}")

    # ── 4. 테스트 데이터 ──
    with open(args.data, 'r', encoding='utf-8') as f:
        sentences = [line.strip() for line in f if line.strip()]
    logger.info(f"테스트 데이터: {len(sentences)}개 문장")

    normalized_prompt_text = cosyvoice.frontend.text_normalize(args.prompt_text, split=False)

    # ── 5. Evaluation 루프 ──
    results = []
    all_refs = []
    all_hyps = []
    all_token_counts = []
    all_text_lengths = []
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
        from grpo_train import generate_one_completion, tokens_to_audio
        result = generate_one_completion(
            llm, model_input, device, sampling=args.sampling,
        )
        if result is None:
            logger.warning(f"[{i}] 음성 생성 실패 (빈 토큰)")
            n_fail += 1
            results.append({"idx": i, "text": text_chunk, "hyp": "", "n_tokens": 0, "status": "empty"})
            continue

        tokens, _ = result
        n_tokens = tokens.shape[0]

        try:
            audio = tokens_to_audio(cosyvoice_model, tokens, model_input, device)
        except Exception as e:
            logger.warning(f"[{i}] token2wav 실패: {e}")
            n_fail += 1
            results.append({"idx": i, "text": text_chunk, "hyp": "", "n_tokens": n_tokens, "status": "decode_fail"})
            continue

        # ASR 전사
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
            n_fail += 1
            results.append({"idx": i, "text": text_chunk, "hyp": "", "n_tokens": n_tokens, "status": "asr_fail"})
            continue

        n_success += 1
        all_refs.append(text_chunk)
        all_hyps.append(hyp)
        all_token_counts.append(n_tokens)
        all_text_lengths.append(len(text_chunk))

        results.append({
            "idx": i,
            "text": text_chunk,
            "hyp": hyp,
            "n_tokens": n_tokens,
            "tokens_per_char": round(n_tokens / len(text_chunk), 2),
            "status": "ok",
        })

        if (i + 1) % 10 == 0:
            running_cer = jiwer_cer("".join(all_refs), "".join(all_hyps))
            running_mean_tokens = sum(all_token_counts) / len(all_token_counts)
            running_tpc = sum(all_token_counts) / sum(all_text_lengths)
            logger.info(
                f"[{i+1}/{len(sentences)}] "
                f"CER={running_cer:.4f} | "
                f"mean_tokens={running_mean_tokens:.1f} | "
                f"tokens/char={running_tpc:.2f} | "
                f"(success={n_success}, fail={n_fail})"
            )

    # ── 6. 결과 요약 ──
    corpus_cer = jiwer_cer("".join(all_refs), "".join(all_hyps)) if all_refs else float('nan')
    mean_tokens = sum(all_token_counts) / len(all_token_counts) if all_token_counts else float('nan')
    total_tokens_per_char = sum(all_token_counts) / sum(all_text_lengths) if all_text_lengths else float('nan')

    summary = {
        "model_dir": args.model_dir,
        "llm_ckpt": args.llm_ckpt,
        "data": args.data,
        "n_total": len(sentences),
        "n_success": n_success,
        "n_fail": n_fail,
        "corpus_cer": round(corpus_cer, 4),
        "mean_tokens": round(mean_tokens, 1),
        "total_tokens_per_char": round(total_tokens_per_char, 2),
        "total_tokens": sum(all_token_counts),
    }

    logger.info("=" * 60)
    logger.info(f"평가 완료")
    logger.info(f"  총 문장: {len(sentences)}")
    logger.info(f"  성공: {n_success}, 실패: {n_fail}")
    logger.info(f"  Corpus CER: {corpus_cer:.4f}")
    logger.info(f"  평균 토큰 수: {mean_tokens:.1f}")
    logger.info(f"  토큰/글자 비율: {total_tokens_per_char:.2f}")
    logger.info(f"  총 토큰 수: {sum(all_token_counts)}")
    logger.info("=" * 60)

    # ── 7. 결과 저장 ──
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({"summary": summary, "results": results}, f, ensure_ascii=False, indent=2)
    logger.info(f"결과 저장: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="CosyVoice2 CER + Length Evaluation")

    # 모델
    parser.add_argument("--model-dir", default="pretrained_models/CosyVoice2-0.5B")
    parser.add_argument("--llm-ckpt", default=None,
                        help="GRPO 학습된 LLM 체크포인트 (없으면 pretrained 그대로 평가)")
    parser.add_argument("--asr-model", default="large-v3")
    parser.add_argument("--asr-gpu", type=int, default=1)

    # 프롬프트
    parser.add_argument("--prompt-wav", default="./asset/zero_shot_prompt.wav")
    parser.add_argument("--prompt-text", default="希望你以后能够做的比我还好呦。")

    # 데이터 / 생성
    parser.add_argument("--data", default="sample_data/ko/emilia_korean_test_200.txt")
    parser.add_argument("--sampling", type=int, default=25,
                        help="sampling temperature (grpo_train과 동일)")

    # 출력
    parser.add_argument("--output", default="eval_results/ko/eval_cer_length.json")

    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
