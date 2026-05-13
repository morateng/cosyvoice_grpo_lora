"""
다화자 prompt 풀 관리 헬퍼
============================
`scripts/prepare_libritts_data.py`가 생성한 `libritts_train_speakers.json`
(또는 `libritts_heldout_speakers.json`)을 로드.

JSON 스키마 (리스트):
  [{"speaker_id": int, "gender": "M"|"F",
    "prompt_wav": "asset/en_prompts/xxx.wav",
    "prompt_text": str, "num_utterances": int, "prompt_duration_sec": float},
   ...]

학습 시 batch_item마다 무작위 화자 1명을 뽑되,
GRPO 그룹(G=8) 내에선 동일 화자를 고정(advantage 정규화 일관성).
→ 호출자가 batch_item당 1회만 sample_speaker() 부르면 됨.
"""

import json
import os
import random
from pathlib import Path
from typing import List, Dict


def load_speakers(speakers_json_path: str, project_root: str) -> List[Dict]:
    """speakers.json 로드, prompt_wav를 절대경로로 정규화."""
    with open(speakers_json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if not isinstance(raw, list):
        raise ValueError(
            f"{speakers_json_path}는 리스트여야 함. 구버전 dict 스키마 감지 — "
            f"prepare_libritts_data.py를 다시 돌려 새 포맷 생성하세요."
        )

    speakers = []
    for info in raw:
        prompt_wav = info["prompt_wav"]
        if not os.path.isabs(prompt_wav):
            prompt_wav = str(Path(project_root) / prompt_wav)
        speakers.append({
            "speaker_id":  info["speaker_id"],
            "gender":      info.get("gender", "?"),
            "prompt_wav":  prompt_wav,
            "prompt_text": info["prompt_text"],
        })
    return speakers


def sample_speaker(speakers: List[Dict], rng: random.Random) -> Dict:
    """batch_item마다 무작위 화자 1명. GRPO 그룹 안에선 호출자가 이 결과를 재사용해 고정."""
    return rng.choice(speakers)
