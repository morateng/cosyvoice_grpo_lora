"""
Expresso 데이터셋에서 스타일별 발화 추출 (whisper prompt + 같은 화자 normal 등)
==============================================================================
HuggingFace `ylacombe/expresso` 를 streaming으로 훑어 지정한 스타일들의 발화 중
길이 범위(기본 4~8초)에 드는 깨끗한 것을 스타일·화자별로 N개 골라 저장.
→ 36GB 전체 다운로드 없이 필요한 클립만 받음.

Expresso: 4 speakers(ex01~ex04, 2M+2F), 스튜디오 48kHz, 26개 expressive style. CC BY-NC 4.0.
주요 style: default(=평소 대화체/normal), whisper, happy, sad, confused, enunciated, laughing, ...

사용법:
  # whisper 클립 3개 (기본 — 기존 동작)
  uv run scripts/fetch_expresso_whisper_prompt.py

  # whisper + 같은 화자의 normal(default) 클립도 받기  ← wavlm reward / direction 참조용
  uv run scripts/fetch_expresso_whisper_prompt.py --styles whisper,default --num 3

  # 특정 화자만
  uv run scripts/fetch_expresso_whisper_prompt.py --styles whisper,default --speakers ex01 --num 3

출력:
  asset/whisper_prompt.wav            (첫 whisper 클립 — Phase-1 테스트 기본 경로; styles에 whisper 있을 때만)
  asset/expresso_whisper/<id>.wav     (받은 클립 전부)
  asset/expresso_whisper/manifest.json (각 클립의 text, speaker, style, duration — 기존 항목에 병합)
"""

import os
import sys
import argparse
import json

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

import io
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

import numpy as np
import soundfile as sf
import torch
import torchaudio


STYLE_FIELDS = ("style", "emotion", "label", "speaking_style")
# whisper 별칭 (substring 매칭) — 다른 스타일은 요청 문자열 그대로 매칭
WHISPER_ALIASES = ("whisper", "whispered", "whispering")
# "normal/평소" 스타일 별칭 (Expresso는 'default')
NORMAL_ALIASES = ("default", "conversational", "normal", "neutral")


def get_style(example: dict) -> str:
    for f in STYLE_FIELDS:
        if f in example and isinstance(example[f], str):
            return example[f].lower()
    for f in ("id", "audio_id", "file", "path", "filename"):
        v = example.get(f)
        if isinstance(v, str) and v:
            # ex01_whisper_00003 / ex02_default_00010 같은 패턴에서 스타일 토큰 추출 시도
            parts = os.path.splitext(os.path.basename(v))[0].split("_")
            if len(parts) >= 2:
                return parts[1].lower()
    a = example.get("audio")
    if isinstance(a, dict) and isinstance(a.get("path"), str):
        parts = os.path.splitext(os.path.basename(a["path"]))[0].split("_")
        if len(parts) >= 2:
            return parts[1].lower()
    return ""


def style_matches(actual_style: str, requested: str) -> bool:
    """actual_style 문자열이 requested 스타일에 해당하나."""
    if not actual_style:
        return False
    r = requested.lower()
    if r in WHISPER_ALIASES or r == "whisper":
        return any(a in actual_style for a in WHISPER_ALIASES)
    if r in NORMAL_ALIASES or r == "normal":
        return any(a in actual_style for a in NORMAL_ALIASES)
    return r in actual_style or actual_style in r


def get_text(example: dict) -> str:
    for f in ("text", "transcript", "transcription", "sentence", "normalized_text"):
        if f in example and isinstance(example[f], str) and example[f].strip():
            return example[f].strip()
    return ""


def get_speaker(example: dict) -> str:
    for f in ("speaker_id", "speaker", "spk", "speaker_name"):
        if f in example:
            return str(example[f])
    # id 패턴 ex01_... 폴백
    for f in ("id", "audio_id", "file", "filename"):
        v = example.get(f)
        if isinstance(v, str) and v:
            base = os.path.basename(v).split("_")[0]
            if base:
                return base
    return "?"


def get_id(example: dict, fallback: int) -> str:
    for f in ("id", "audio_id", "file", "filename"):
        v = example.get(f)
        if isinstance(v, str) and v:
            return os.path.splitext(os.path.basename(v))[0]
    a = example.get("audio")
    if isinstance(a, dict) and isinstance(a.get("path"), str):
        return os.path.splitext(os.path.basename(a["path"]))[0]
    return f"clip_{fallback:05d}"


def extract_audio(example: dict):
    a = example.get("audio")
    if isinstance(a, dict):
        if a.get("bytes"):
            arr, sr = sf.read(io.BytesIO(a["bytes"]))
        elif a.get("path") and os.path.isfile(a["path"]):
            arr, sr = sf.read(a["path"])
        elif "array" in a and "sampling_rate" in a:
            arr, sr = np.asarray(a["array"]), a["sampling_rate"]
        else:
            raise ValueError("audio 컬럼에서 bytes/path/array를 찾지 못함")
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        return arr, int(sr)
    raise ValueError("audio 컬럼이 dict가 아님 (스키마 확인 필요)")


def main():
    parser = argparse.ArgumentParser(description="Expresso 스타일별 발화 추출")
    parser.add_argument("--hf-dataset", default="ylacombe/expresso")
    parser.add_argument("--split", default="train")
    parser.add_argument("--styles", default="whisper",
                        help="콤마구분 스타일 목록. 예: whisper,default  (default=평소 대화체)")
    parser.add_argument("--num", type=int, default=3,
                        help="스타일×화자 조합마다 저장할 클립 수 (--speakers 미지정 시: 스타일마다 num개)")
    parser.add_argument("--speakers", default=None,
                        help="콤마구분 화자 필터 (예: ex01,ex02). 미지정 시 아무 화자")
    parser.add_argument("--min-sec", type=float, default=4.0)
    parser.add_argument("--max-sec", type=float, default=8.0)
    parser.add_argument("--target-sr", type=int, default=16000)
    parser.add_argument("--max-scan", type=int, default=50000)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--out-dir", default=os.path.join(PROJECT_ROOT, "asset", "expresso_whisper"))
    parser.add_argument("--prompt-wav", default=os.path.join(PROJECT_ROOT, "asset", "whisper_prompt.wav"),
                        help="첫 whisper 클립을 복사 저장할 경로 (styles에 whisper 있을 때만)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    styles = [s.strip() for s in args.styles.split(",") if s.strip()]
    spk_filter = set(s.strip() for s in args.speakers.split(",")) if args.speakers else None

    from datasets import load_dataset, Audio
    logger.info(f"HF 데이터셋 streaming 로드: {args.hf_dataset} (split={args.split}) | styles={styles} "
                f"| speakers={spk_filter or 'any'} | num={args.num}/조합")
    ds = load_dataset(args.hf_dataset, split=args.split, streaming=True, cache_dir=args.cache_dir)
    try:
        ds = ds.cast_column("audio", Audio(decode=False))
    except Exception as e:
        logger.warning(f"Audio(decode=False) 캐스팅 스킵: {e}")

    # 수집 카운터: (style, speaker) -> count.  speaker 필터 없으면 (style, "*") 로 집계.
    def key(style_req, spk):
        return (style_req, spk if spk_filter else "*")

    def done():
        if spk_filter:
            need = [(st, sp) for st in styles for sp in spk_filter]
        else:
            need = [(st, "*") for st in styles]
        return all(counts.get(k, 0) >= args.num for k in need)

    counts = {}
    found = []
    scanned = 0
    for example in ds:
        scanned += 1
        if scanned > args.max_scan:
            logger.warning(f"max-scan({args.max_scan}) 도달 — 중단"); break
        actual_style = get_style(example)
        matched_req = next((st for st in styles if style_matches(actual_style, st)), None)
        if matched_req is None:
            continue
        spk = get_speaker(example)
        if spk_filter and spk not in spk_filter:
            continue
        k = key(matched_req, spk)
        if counts.get(k, 0) >= args.num:
            continue
        try:
            arr, sr = extract_audio(example)
        except Exception as e:
            logger.warning(f"오디오 추출 실패 (스킵): {e}"); continue
        dur = len(arr) / sr
        if not (args.min_sec <= dur <= args.max_sec):
            continue

        clip_id = get_id(example, len(found))
        text = get_text(example)
        if args.target_sr and sr != args.target_sr:
            arr_rs = torchaudio.functional.resample(
                torch.from_numpy(arr).unsqueeze(0), sr, args.target_sr).squeeze(0).numpy()
            out_sr = args.target_sr
        else:
            arr_rs, out_sr = arr, sr
        out_path = os.path.join(args.out_dir, f"{clip_id}.wav")
        sf.write(out_path, arr_rs, out_sr)

        counts[k] = counts.get(k, 0) + 1
        found.append({
            "id": clip_id, "speaker": spk, "style": actual_style, "style_req": matched_req,
            "duration_sec": round(dur, 2), "sample_rate": out_sr, "text": text,
            "wav": os.path.relpath(out_path, PROJECT_ROOT),
        })
        logger.info(f"  #{len(found)}: id={clip_id} spk={spk} style={actual_style} {dur:.2f}s "
                    f"| \"{text[:55]}{'...' if len(text) > 55 else ''}\"")
        if done():
            logger.info("모든 (style, speaker) 조합 충족 — 종료"); break

    if not found:
        logger.error(f"클립을 못 찾음 (scanned={scanned}). 스키마/스타일명 확인 필요. "
                     f"수동 대안: https://speechbot.github.io/expresso/")
        sys.exit(1)

    # manifest 병합 (기존 + 신규, id 기준 dedup, 신규 우선)
    manifest_path = os.path.join(args.out_dir, "manifest.json")
    merged = {}
    if os.path.isfile(manifest_path):
        try:
            for it in json.load(open(manifest_path, encoding="utf-8")):
                merged[it.get("id")] = it
        except Exception as e:
            logger.warning(f"기존 manifest 로드 실패 (덮어씀): {e}")
    for it in found:
        merged[it["id"]] = it
    manifest = sorted(merged.values(), key=lambda x: (str(x.get("speaker")), str(x.get("style")), str(x.get("id"))))
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # 첫 whisper 클립을 prompt 기본 경로로 복사
    whisper_clips = [it for it in found if style_matches(it["style"], "whisper")]
    if whisper_clips:
        import shutil
        shutil.copy(os.path.join(PROJECT_ROOT, whisper_clips[0]["wav"]), args.prompt_wav)

    # 화자별로 어떤 스타일이 모였는지 요약
    by_spk = {}
    for it in manifest:
        by_spk.setdefault(it.get("speaker"), set()).add(it.get("style"))

    print("\n" + "=" * 70)
    print(f"완료: 신규 {len(found)}개 / manifest 총 {len(manifest)}개 ({scanned}개 훑음)")
    print(f"  저장 디렉토리: {args.out_dir}/")
    print(f"  manifest:      {manifest_path}")
    if whisper_clips:
        print(f"  whisper_prompt: {args.prompt_wav}  (= {whisper_clips[0]['id']})")
    print("  화자별 보유 스타일:")
    for spk, sts in sorted(by_spk.items()):
        print(f"    {spk}: {sorted(sts)}")
    # whisper+normal 둘 다 가진 화자 (wavlm reference 후보)
    pair_spks = [spk for spk, sts in by_spk.items()
                 if any(style_matches(s, "whisper") for s in sts) and any(style_matches(s, "normal") for s in sts)]
    if pair_spks:
        print(f"  → whisper+normal 쌍 보유 화자 (wavlm reference 사용 가능): {sorted(pair_spks)}")
    else:
        print(f"  → whisper+normal 쌍 보유 화자 없음. `--styles whisper,default --speakers ex01` 등으로 normal 클립 추가 필요.")
    print("=" * 70)


if __name__ == "__main__":
    main()
