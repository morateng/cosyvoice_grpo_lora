"""Emilia 데이터셋에서 한국어 텍스트만 추출하여 저장"""

import argparse
import json
import re
import tarfile
import io
from huggingface_hub import HfFileSystem

# 한글 비율 체크: 텍스트에서 한글 문자가 일정 비율 이상이어야 함
_HANGUL_RE = re.compile(r'[\uac00-\ud7a3]')

def is_korean(text: str, min_ratio: float = 0.4) -> bool:
    if not text:
        return False
    hangul_count = len(_HANGUL_RE.findall(text))
    return hangul_count / len(text) >= min_ratio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="sample_data/emilia_korean.txt")
    parser.add_argument("--max-sentences", type=int, default=5000,
                        help="최대 추출 문장 수")
    parser.add_argument("--min-duration", type=float, default=3.0,
                        help="최소 오디오 길이(초) — 너무 짧은 문장 제외")
    parser.add_argument("--max-duration", type=float, default=15.0,
                        help="최대 오디오 길이(초) — 너무 긴 문장 제외")
    parser.add_argument("--min-dnsmos", type=float, default=3.0,
                        help="최소 음질 점수 (DNSMOS)")
    args = parser.parse_args()

    fs = HfFileSystem()
    tar_files = fs.glob("datasets/amphion/Emilia-Dataset/Emilia/KO/*.tar")
    print(f"KO tar 파일 {len(tar_files)}개 발견")

    sentences = []
    seen = set()

    for tar_path in tar_files:
        if len(sentences) >= args.max_sentences:
            break

        print(f"  처리 중: {tar_path.split('/')[-1]} ({len(sentences)}문장)")
        try:
            with fs.open(tar_path, "rb") as f:
                tar_bytes = f.read()
            tar_obj = tarfile.open(fileobj=io.BytesIO(tar_bytes))
        except Exception as e:
            print(f"    건너뜀: {e}")
            continue

        for member in tar_obj.getmembers():
            if not member.name.endswith(".json"):
                continue
            if len(sentences) >= args.max_sentences:
                break

            try:
                json_file = tar_obj.extractfile(member)
                meta = json.load(json_file)
            except Exception:
                continue

            text = meta.get("text", "").strip()
            duration = meta.get("duration", 0)
            dnsmos = meta.get("dnsmos", 0)

            if not text:
                continue
            if not is_korean(text):
                continue
            if duration < args.min_duration or duration > args.max_duration:
                continue
            if dnsmos < args.min_dnsmos:
                continue
            if text in seen:
                continue

            seen.add(text)
            sentences.append(text)

        tar_obj.close()

    with open(args.output, "w", encoding="utf-8") as f:
        for s in sentences:
            f.write(s + "\n")

    print(f"완료: {len(sentences)}문장 → {args.output}")


if __name__ == "__main__":
    main()
