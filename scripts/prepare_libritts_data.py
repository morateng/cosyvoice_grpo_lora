"""
LibriTTS-R에서 영어 학습 데이터 준비 (다화자 버전)
====================================================
- 학습용 prompt 화자 풀: 무작위 M N명 + F N명 (default 25 + 25 = 50)
- Held-out 평가용: 무작위 M m명 + F m명 (default 5 + 5 = 10, 학습 풀과 중복 X)
- 화자당 prompt 1개 (4~7초 발화, 가능한 가장 긴 것)
- 학습 텍스트: 전체 데이터셋에서 무작위 추출 (prompt 화자와 독립)

사용법:
  uv run scripts/prepare_libritts_data.py
  uv run scripts/prepare_libritts_data.py --num-train-per-gender 25 --num-heldout-per-gender 5 --num-texts 3000
"""

import os
import sys
import argparse
import json
import io
import random

import soundfile as sf

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

SPEAKERS_TXT = "/home/khshim/hsahn/qwen3-asr/data/LibriSpeech/SPEAKERS.TXT"


def load_speaker_genders(path: str) -> dict:
    """SPEAKERS.TXT에서 speaker_id → gender 매핑 로드"""
    gender_map = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(";"):
                continue
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 2:
                try:
                    spk_id = int(parts[0])
                    gender = parts[1].upper()
                    gender_map[spk_id] = gender
                except ValueError:
                    continue
    return gender_map


def pick_prompt_index(ds, indices, min_dur: float, max_dur: float):
    """화자 발화 중 min~max초 범위에서 가장 긴 발화의 인덱스 반환. 없으면 None."""
    best_idx, best_dur = None, 0.0
    for idx in indices:
        audio_raw = ds[idx]["audio"]
        try:
            info = sf.info(io.BytesIO(audio_raw["bytes"]))
            duration = info.frames / info.samplerate
        except Exception:
            continue
        if min_dur <= duration <= max_dur and duration > best_dur:
            best_dur = duration
            best_idx = idx
    return best_idx, best_dur


def extract_prompt(ds, idx: int, out_path: str):
    """발화 idx의 오디오를 out_path에 저장하고 (text, duration) 반환."""
    example = ds[idx]
    audio_raw = example["audio"]
    audio_array, sr = sf.read(io.BytesIO(audio_raw["bytes"]))
    sf.write(out_path, audio_array, sr)
    text = (example.get("text_normalized") or example.get("text_original", "")).strip()
    duration = len(audio_array) / sr
    return text, duration


def main():
    parser = argparse.ArgumentParser(description="LibriTTS-R 다화자 영어 데이터 준비")
    parser.add_argument("--config", default="clean", help="LibriTTS-R config")
    parser.add_argument("--split", default="train.clean.100", help="LibriTTS-R split")

    parser.add_argument("--num-train-per-gender", type=int, default=25,
                        help="학습 prompt 풀 (성별당, 총 2배)")
    parser.add_argument("--num-heldout-per-gender", type=int, default=5,
                        help="Held-out 평가 prompt (성별당, 총 2배)")
    parser.add_argument("--min-utterances", type=int, default=20,
                        help="화자 최소 발화 수 (안정성)")
    parser.add_argument("--prompt-min-sec", type=float, default=4.0)
    parser.add_argument("--prompt-max-sec", type=float, default=7.0)

    parser.add_argument("--num-texts", type=int, default=3000,
                        help="학습 텍스트 총 개수")
    parser.add_argument("--min-text-chars", type=int, default=50)

    parser.add_argument("--seed", type=int, default=42,
                        help="화자 + 텍스트 샘플링 시드 (재현성)")

    parser.add_argument("--output-dir", default=os.path.join(PROJECT_ROOT, "sample_data", "en"))
    parser.add_argument("--prompts-dir", default=os.path.join(PROJECT_ROOT, "asset", "en_prompts"))
    parser.add_argument("--cache-dir", default=None)
    args = parser.parse_args()

    rng = random.Random(args.seed)

    # ── 1. 성별 매핑 ──
    print(f"SPEAKERS.TXT 로드: {SPEAKERS_TXT}")
    gender_map = load_speaker_genders(SPEAKERS_TXT)
    print(f"  {len(gender_map)}명 화자 성별 정보 로드")

    # ── 2. LibriTTS-R 로드 ──
    from datasets import load_dataset, Audio
    print(f"\nLibriTTS-R (config={args.config}, split={args.split}) 로드...")
    ds = load_dataset("blabble-io/libritts_r", args.config, split=args.split, cache_dir=args.cache_dir)
    ds = ds.cast_column("audio", Audio(decode=False))
    print(f"  총 {len(ds)}개 발화")

    # ── 3. 화자별 발화 인덱스 집계 ──
    print("화자별 발화 수 집계 중...")
    speaker_indices = {}
    for idx in range(len(ds)):
        spk = int(ds[idx]["speaker_id"])
        speaker_indices.setdefault(spk, []).append(idx)

    # ── 4. 성별별 자격 후보 필터링 (≥min_utterances + 성별 정보 있음) ──
    male_pool, female_pool = [], []
    for spk, indices in speaker_indices.items():
        if len(indices) < args.min_utterances:
            continue
        g = gender_map.get(spk)
        if g == "M":
            male_pool.append(spk)
        elif g == "F":
            female_pool.append(spk)

    print(f"\n자격 화자 (≥{args.min_utterances} utterances): 남 {len(male_pool)}명, 여 {len(female_pool)}명")

    n_train_pg = args.num_train_per_gender
    n_held_pg = args.num_heldout_per_gender
    total_needed_pg = n_train_pg + n_held_pg
    if len(male_pool) < total_needed_pg or len(female_pool) < total_needed_pg:
        raise RuntimeError(
            f"성별별로 최소 {total_needed_pg}명 필요. "
            f"현재 남 {len(male_pool)}, 여 {len(female_pool)}. "
            f"--min-utterances를 낮추거나 split을 더 큰 것으로."
        )

    # ── 5. 무작위 sampling: 학습 풀 + held-out (중복 없이) ──
    male_pool_sorted = sorted(male_pool)      # 정렬 후 seed 기반 shuffle → 재현성
    female_pool_sorted = sorted(female_pool)
    rng.shuffle(male_pool_sorted)
    rng.shuffle(female_pool_sorted)

    male_train   = male_pool_sorted[:n_train_pg]
    male_held    = male_pool_sorted[n_train_pg: n_train_pg + n_held_pg]
    female_train = female_pool_sorted[:n_train_pg]
    female_held  = female_pool_sorted[n_train_pg: n_train_pg + n_held_pg]

    print(f"\n선택: 학습 {len(male_train) + len(female_train)}명 (M {len(male_train)} + F {len(female_train)}), "
          f"held-out {len(male_held) + len(female_held)}명 (M {len(male_held)} + F {len(female_held)})")

    # ── 6. 각 화자에서 prompt 추출 ──
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.prompts_dir, exist_ok=True)

    def extract_for(speaker_ids, gender_label, log_prefix):
        """speaker_ids 각각에서 prompt 추출 후 메타 리스트 반환."""
        result = []
        for spk in speaker_ids:
            indices = speaker_indices[spk]
            best_idx, best_dur = pick_prompt_index(ds, indices, args.prompt_min_sec, args.prompt_max_sec)
            if best_idx is None:
                # 길이 범위에 맞는 게 없으면 그냥 첫 발화
                best_idx = indices[0]
                best_dur = 0.0
            wav_path = os.path.join(args.prompts_dir, f"{spk}.wav")
            text, dur = extract_prompt(ds, best_idx, wav_path)
            result.append({
                "speaker_id": int(spk),
                "gender": gender_label,
                "num_utterances": len(indices),
                "prompt_wav": os.path.relpath(wav_path, PROJECT_ROOT),
                "prompt_text": text,
                "prompt_duration_sec": round(dur, 2),
            })
        print(f"  {log_prefix}: {len(result)}명 prompt 추출 완료")
        return result

    print("\n학습 풀 prompt 추출 중...")
    train_speakers = extract_for(male_train,   "M", "남 학습")
    train_speakers += extract_for(female_train, "F", "여 학습")

    print("Held-out prompt 추출 중...")
    heldout_speakers = extract_for(male_held,   "M", "남 held-out")
    heldout_speakers += extract_for(female_held, "F", "여 held-out")

    # 학습 풀 셔플 (성별이 한쪽에 쏠리지 않게 random sampler에 도움)
    rng.shuffle(train_speakers)

    # ── 7. 학습 텍스트 수집 (전체 데이터셋에서 무작위 N개, 화자 무관) ──
    print(f"\n학습 텍스트 수집 중 (≥{args.min_text_chars}자, 중복 제거, {args.num_texts}개)...")
    shuffled = list(range(len(ds)))
    rng.shuffle(shuffled)
    all_texts = []
    seen = set()
    for idx in shuffled:
        text = (ds[idx].get("text_normalized") or ds[idx].get("text_original", "")).strip()
        if not text or len(text) < args.min_text_chars or text in seen:
            continue
        seen.add(text)
        all_texts.append(text)
        if len(all_texts) >= args.num_texts:
            break
    print(f"  수집 완료: {len(all_texts)}개 문장")

    # ── 8. 저장 ──
    text_path = os.path.join(args.output_dir, f"libritts_english_{args.num_texts // 1000}k.txt"
                              if args.num_texts % 1000 == 0
                              else f"libritts_english_{args.num_texts}.txt")
    with open(text_path, "w", encoding="utf-8") as f:
        for t in all_texts:
            f.write(t + "\n")
    print(f"\n텍스트 저장: {text_path}")

    train_json = os.path.join(args.output_dir, "libritts_train_speakers.json")
    held_json  = os.path.join(args.output_dir, "libritts_heldout_speakers.json")
    with open(train_json, "w", encoding="utf-8") as f:
        json.dump(train_speakers, f, indent=2, ensure_ascii=False)
    with open(held_json, "w", encoding="utf-8") as f:
        json.dump(heldout_speakers, f, indent=2, ensure_ascii=False)
    print(f"학습 화자 JSON: {train_json}  ({len(train_speakers)}명)")
    print(f"Held-out JSON : {held_json}   ({len(heldout_speakers)}명)")

    # ── 9. 요약 ──
    print("\n" + "=" * 60)
    print("준비 완료!")
    print(f"  학습 텍스트  : {text_path} ({len(all_texts)}문장)")
    print(f"  학습 prompt  : {train_json} ({len(train_speakers)}명, M+F)")
    print(f"  Held-out     : {held_json} ({len(heldout_speakers)}명)")
    print(f"  Prompt wavs  : {args.prompts_dir}/  (총 {len(train_speakers) + len(heldout_speakers)}개)")
    print("=" * 60)
    print("\n학습 명령어 예시 (다화자 prompt 풀 사용):")
    print(f"  uv run train_code/en/grpo_train_fast_lora.py \\")
    print(f"    --data {os.path.relpath(text_path, PROJECT_ROOT)} \\")
    print(f"    --speakers-json {os.path.relpath(train_json, PROJECT_ROOT)} \\")
    print(f"    --alpha 0.5")


if __name__ == "__main__":
    main()
