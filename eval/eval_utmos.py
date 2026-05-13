"""
UTMOSv2 (자동 MOS 예측) post-hoc analyzer
==========================================
`eval_seed_tts.py`가 생성한 `<output_dir>/wavs/{utt_id}.wav`에 UTMOSv2
(sarulab-speech/UTMOSv2) 를 돌려 자연성(naturalness) MOS 예측.

VoiceMOS Challenge 2024 zero-shot track 우승 모델. 최근 TTS 논문이 채택 중.
값 범위 ~1.0~5.0.

주의:
  - UTMOS는 modal voice MOS 데이터로 학습 → **whisper LoRA 평가 시 점수가
    자연 낮게 나옴** (OOD). 표 caption에 명시 필요.
  - 첫 호출 시 ~800MB 모델 다운(`~/.cache/utmosv2/`).

사용법:
  uv run eval/eval_utmos.py --output-dir eval_results/en/seedtts/fast
  uv run eval/eval_utmos.py --output-dir eval_results/en/seedtts/fast --device cpu
"""

import os
import sys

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

import argparse
import json
import logging
from pathlib import Path
from statistics import mean, stdev

from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


def main():
    p = argparse.ArgumentParser(description="UTMOSv2 post-hoc analyzer")
    p.add_argument("--output-dir", required=True,
                   help="eval_seed_tts.py 결과 디렉토리 (wavs/ 하위 폴더 사용)")
    p.add_argument("--wavs-dir", default=None,
                   help="wav 디렉토리 직접 지정 (default: <output-dir>/wavs)")
    p.add_argument("--device", default="cuda:0",
                   help="cpu 또는 cuda:N. GPU 권장 (CPU 1088개 시 30분+ 소요)")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    wavs_dir = Path(args.wavs_dir) if args.wavs_dir else out_dir / "wavs"
    if not wavs_dir.is_dir():
        logger.error(f"wav 디렉토리 없음: {wavs_dir}"); sys.exit(1)
    wav_files = sorted(wavs_dir.glob("*.wav"))
    if not wav_files:
        logger.error(f"wav 0개 in {wavs_dir}"); sys.exit(1)
    logger.info(f"평가 wav: {len(wav_files)}개 in {wavs_dir}")

    # GPU 디바이스 설정 (utmosv2는 내부에서 cuda 사용; CUDA_VISIBLE_DEVICES로 제어)
    if args.device.startswith("cuda"):
        idx = args.device.split(":")[-1] if ":" in args.device else "0"
        os.environ["CUDA_VISIBLE_DEVICES"] = idx

    import utmosv2
    logger.info("UTMOSv2 모델 로딩 (첫 실행 시 ~800MB 다운로드)...")
    model = utmosv2.create_model(pretrained=True)

    # input_dir 모드로 일괄 예측 (내부 배치 처리 → 빠름)
    logger.info(f"UTMOSv2 예측 시작: {len(wav_files)} wav")
    result = model.predict(input_dir=str(wavs_dir))
    # result 포맷: list of dict {file_path, predicted_mos} 또는 dict 매핑.
    # 두 형태 모두 처리.
    per_utt = []
    if isinstance(result, dict):
        items = list(result.items())
        for path_str, score in items:
            utt = Path(path_str).stem
            per_utt.append({"utt_id": utt, "utmos": float(score)})
    elif isinstance(result, list):
        for r in result:
            if isinstance(r, dict):
                path_str = r.get("file_path") or r.get("path") or r.get("input_path") or ""
                score = r.get("predicted_mos") or r.get("mos") or r.get("score")
                if path_str and score is not None:
                    per_utt.append({"utt_id": Path(path_str).stem, "utmos": float(score)})
            elif isinstance(r, (list, tuple)) and len(r) >= 2:
                per_utt.append({"utt_id": Path(str(r[0])).stem, "utmos": float(r[1])})
    else:
        logger.error(f"UTMOSv2 결과 포맷 인식 실패: {type(result)}"); sys.exit(1)

    scores = [r["utmos"] for r in per_utt]
    summary = {
        "n":    len(scores),
        "mean": float(mean(scores)) if scores else float('nan'),
        "std":  float(stdev(scores)) if len(scores) > 1 else 0.0,
        "min":  float(min(scores))  if scores else float('nan'),
        "max":  float(max(scores))  if scores else float('nan'),
    }

    out_path = out_dir / "utmos.json"
    payload = {
        "wavs_dir":    str(wavs_dir),
        "n_evaluated": len(per_utt),
        "model":       "UTMOSv2 (sarulab-speech/UTMOSv2, fusion_stage3)",
        "summary":     summary,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
    (out_dir / "utmos_per_utt.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in per_utt), encoding='utf-8')

    print("\n" + "=" * 60)
    print(f"UTMOSv2 — {wavs_dir} (n={len(per_utt)})")
    print(f"  mean ± std : {summary['mean']:.3f} ± {summary['std']:.3f}")
    print(f"  range      : {summary['min']:.3f} ~ {summary['max']:.3f}")
    print("=" * 60)
    print(f"저장: {out_path}")


if __name__ == "__main__":
    main()
