"""
Style metrics (SPS + F0) post-hoc analyzer
============================================
`eval_seed_tts.py`가 생성한 `<output_dir>/wavs/{utt_id}.wav`를 읽어,
각 발화의 음절수(target text 기반)와 F0(pyworld) 통계를 계산.

측정:
  · **SPS** (syllables/sec) = target_text 음절수 / 오디오 길이
      - 음절수: `syllapy.count` (영어, CMU dict + heuristic 폴백). target text는
        모든 조건(baseline/fast/slow...)에서 동일하므로 SPS 차이 = 길이 차이.
  · **F0 mean / std** (Hz) = pyworld DIO+Stonemask, voiced frame만
  · **Voicing ratio** = (F0>0 frame 수) / 전체 frame 수
  · 옵션 **성별 분리** (--speakers-json: utt_id→gender 매핑, 또는 --auto-gender-by-prompt-f0)

`eval_seed_tts.py`의 출력 디렉토리에 `style_metrics.json` 저장 — Table 1의
"SPS / F0 mean / F0 std / voicing" 열을 채움.

사용법:
  uv run eval/eval_style_metrics.py --output-dir eval_results/en/seedtts/fast
  uv run eval/eval_style_metrics.py --output-dir eval_results/en/seedtts/high \\
      --auto-gender-by-prompt-f0          # seed-tts엔 gender 라벨 없으므로 F0로 추정

전제: target text가 seed-tts-eval meta.lst에 있음.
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
import re
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import soundfile as sf
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


# ─── 음절수 카운트 (syllapy + 단어 분리) ─────────────────────────────────────

def count_syllables_en(text: str) -> int:
    import syllapy
    words = re.findall(r"[A-Za-z']+", text)
    if not words:
        return 0
    total = 0
    for w in words:
        c = syllapy.count(w.lower())
        total += c if c > 0 else 1   # min 1 (OOV/단음절 처리)
    return total


# ─── F0 / voicing ────────────────────────────────────────────────────────────

def compute_f0_stats(audio: np.ndarray, sr: int, f0_min: float = 60.0, f0_max: float = 600.0):
    """반환: (voicing_ratio, f0_mean_voiced, f0_std_voiced)."""
    import pyworld as pw
    if audio.size == 0:
        return 0.0, 0.0, 0.0
    x = audio.astype(np.float64)
    f0, t = pw.dio(x, sr, f0_floor=f0_min, f0_ceil=f0_max, frame_period=10.0)
    f0 = pw.stonemask(x, f0, t, sr)
    voiced = f0[f0 > 0]
    voicing_ratio = float((f0 > 0).mean()) if f0.size else 0.0
    f0_mean = float(voiced.mean()) if voiced.size else 0.0
    f0_std  = float(voiced.std())  if voiced.size > 1 else 0.0
    return voicing_ratio, f0_mean, f0_std


# ─── meta.lst 파싱 (utt_id → target_text, prompt_wav) ────────────────────────

def parse_meta(meta_path: Path):
    out = {}
    meta_dir = meta_path.parent
    for ln in meta_path.read_text(encoding='utf-8').splitlines():
        parts = ln.strip().split('|')
        if len(parts) < 4:
            continue
        utt_id = parts[0]
        prompt_wav_rel = parts[2]
        target_text = parts[3]
        prompt_wav_abs = prompt_wav_rel if os.path.isabs(prompt_wav_rel) else str(meta_dir / prompt_wav_rel)
        out[utt_id] = {"target_text": target_text, "prompt_wav": prompt_wav_abs}
    return out


# ─── 성별 매핑 ───────────────────────────────────────────────────────────────

def load_speakers_gender(json_path: Path):
    """LibriTTS speakers.json 형식: list of {speaker_id, gender, ...}. 반환 dict[str_id]=gender."""
    data = json.loads(json_path.read_text(encoding='utf-8'))
    return {str(it["speaker_id"]): it.get("gender", "?") for it in data}


def auto_gender_from_prompt_f0(prompt_wav: str, f0_thresh_hz: float = 165.0):
    """prompt wav의 voiced F0 mean으로 성별 추정. < thresh → M, ≥ thresh → F. 실패 시 '?'."""
    try:
        wav, sr = sf.read(prompt_wav)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        _, f0_mean, _ = compute_f0_stats(wav.astype(np.float32), sr)
        if f0_mean <= 0:
            return "?"
        return "F" if f0_mean >= f0_thresh_hz else "M"
    except Exception:
        return "?"


# ─── 집계 ────────────────────────────────────────────────────────────────────

def _agg(vals):
    if not vals:
        return {"n": 0, "mean": float('nan'), "std": 0.0}
    return {"n": len(vals),
            "mean": float(mean(vals)),
            "std": float(stdev(vals)) if len(vals) > 1 else 0.0}


def aggregate(per_utt, group_by=None):
    """per_utt: list of dict. group_by: callable utt_dict→str, or None."""
    groups = {"all": per_utt}
    if group_by:
        groups = {}
        for r in per_utt:
            g = group_by(r) or "?"
            groups.setdefault(g, []).append(r)
    out = {}
    for g, items in groups.items():
        out[g] = {
            "SPS":           _agg([r["sps"] for r in items]),
            "F0_mean_Hz":    _agg([r["f0_mean"] for r in items if r["f0_mean"] > 0]),
            "F0_std_Hz":     _agg([r["f0_std"]  for r in items if r["f0_std"]  > 0]),
            "voicing_ratio": _agg([r["voicing_ratio"] for r in items]),
            "duration_s":    _agg([r["duration_s"] for r in items]),
            "syllables":     _agg([r["syllables"] for r in items]),
        }
    return out


# ─── 메인 ────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Style metrics (SPS + F0) post-hoc analyzer")
    p.add_argument("--output-dir", required=True,
                   help="eval_seed_tts.py 결과 디렉토리 (wavs/ 하위 폴더 사용)")
    p.add_argument("--wavs-dir", default=None,
                   help="wav 디렉토리 직접 지정 (default: <output-dir>/wavs)")
    p.add_argument("--meta", default=os.path.join(
        PROJECT_ROOT, "third_party", "seed-tts-eval", "data", "seedtts_testset", "en", "meta.lst"))
    p.add_argument("--speakers-json", default=None,
                   help="utt_id→speaker_id 알 수 있는 경우 LibriTTS speakers.json (gender 분리용)")
    p.add_argument("--auto-gender-by-prompt-f0", action="store_true",
                   help="speakers-json 없을 때, prompt wav의 F0 mean으로 성별 자동 추정 (M/F threshold 165Hz)")
    p.add_argument("--f0-thresh-hz", type=float, default=165.0)
    p.add_argument("--f0-min", type=float, default=60.0)
    p.add_argument("--f0-max", type=float, default=600.0)
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    wavs_dir = Path(args.wavs_dir) if args.wavs_dir else out_dir / "wavs"
    if not wavs_dir.is_dir():
        logger.error(f"wav 디렉토리 없음: {wavs_dir}"); sys.exit(1)

    meta_path = Path(args.meta)
    meta = parse_meta(meta_path)
    logger.info(f"meta 로드: {len(meta)} entries")

    gender_map = None
    if args.speakers_json:
        gender_map = load_speakers_gender(Path(args.speakers_json))
        logger.info(f"speakers gender 매핑 로드: {len(gender_map)} speakers")

    wav_files = sorted(wavs_dir.glob("*.wav"))
    logger.info(f"생성 wav: {len(wav_files)}개 in {wavs_dir}")

    per_utt = []
    n_missing_text = 0
    for wf in tqdm(wav_files, desc="measure", unit="wav"):
        utt_id = wf.stem
        info = meta.get(utt_id)
        if info is None:
            n_missing_text += 1; continue
        try:
            wav, sr = sf.read(str(wf))
        except Exception as e:
            logger.warning(f"read 실패 {wf.name}: {e}"); continue
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        wav = wav.astype(np.float32)
        dur = len(wav) / sr
        syl = count_syllables_en(info["target_text"])
        sps = syl / dur if dur > 0 else 0.0
        voicing, f0_mean, f0_std = compute_f0_stats(wav, sr, args.f0_min, args.f0_max)

        gender = None
        if gender_map:
            # speaker id가 utt_id에 안 들어있어도 prompt_wav 이름에서 추출 시도
            cand = utt_id.split('-')[0]
            gender = gender_map.get(cand) or gender_map.get(utt_id)
        if not gender and args.auto_gender_by_prompt_f0:
            gender = auto_gender_from_prompt_f0(info["prompt_wav"], args.f0_thresh_hz)

        per_utt.append({
            "utt_id":        utt_id,
            "duration_s":    dur,
            "syllables":     syl,
            "sps":           sps,
            "voicing_ratio": voicing,
            "f0_mean":       f0_mean,
            "f0_std":        f0_std,
            "gender":        gender,
        })
    if n_missing_text:
        logger.warning(f"meta에 없는 utt_id: {n_missing_text}")

    summary = {"all": aggregate(per_utt)["all"]}
    if gender_map or args.auto_gender_by_prompt_f0:
        summary["by_gender"] = aggregate(per_utt, group_by=lambda r: r.get("gender") or "?")

    out_path = out_dir / "style_metrics.json"
    payload = {
        "wavs_dir":     str(wavs_dir),
        "meta":         str(meta_path),
        "n_evaluated":  len(per_utt),
        "gender_source": ("speakers_json" if gender_map
                          else ("auto_f0" if args.auto_gender_by_prompt_f0 else None)),
        "summary":      summary,
        # per-utterance는 큼: 별도 jsonl로 저장
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
    (out_dir / "style_metrics_per_utt.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in per_utt), encoding='utf-8')

    # 콘솔 요약
    print("\n" + "=" * 70)
    print(f"Style metrics — {wavs_dir} (n={len(per_utt)})")
    for g, s in summary.items():
        if g == "all":
            print(f"  [{g}]")
        else:
            print(f"  [{g}]  (가능 그룹: {sorted(summary['by_gender'].keys())})" if g == 'by_gender' else f"  [{g}]")
    # all + by_gender 각각
    def _pr(name, s):
        print(f"    SPS:       {s['SPS']['mean']:.3f} ± {s['SPS']['std']:.3f}  (n={s['SPS']['n']})")
        print(f"    F0 mean:   {s['F0_mean_Hz']['mean']:7.2f} ± {s['F0_mean_Hz']['std']:5.2f} Hz  (n={s['F0_mean_Hz']['n']})")
        print(f"    F0 std :   {s['F0_std_Hz']['mean']:7.2f} ± {s['F0_std_Hz']['std']:5.2f} Hz")
        print(f"    voicing:   {s['voicing_ratio']['mean']:.3f}")
        print(f"    duration:  {s['duration_s']['mean']:.2f} s")
    _pr("all", summary["all"])
    if "by_gender" in summary:
        for g, s in summary["by_gender"].items():
            print(f"  [gender={g}]"); _pr(g, s)
    print("=" * 70)
    print(f"저장: {out_path}")
    print(f"      {out_dir / 'style_metrics_per_utt.jsonl'} (per-utt)")


if __name__ == "__main__":
    main()
