#!/usr/bin/env bash
# Style-LoRA 새 서버 셋업
# ======================================
# 사용:
#   git clone <your-repo> CosyVoice && cd CosyVoice
#   git submodule update --init --recursive   # (Matcha-TTS)
#   bash scripts/setup_new_server.sh
#
# 이 스크립트가 해 주는 것:
#   1) uv venv + 의존성 설치
#   2) CosyVoice2-0.5B base 모델 다운로드
#   3) seed-tts-eval 레포 clone + test 데이터 + WavLM-SV ckpt 다운로드 (gdown)
#   4) LibriTTS 학습/held-out 화자 풀 + 텍스트 준비
#   5) Expresso whisper + ex01 default 클립 fetch
#   6) (옵션) UTMOSv2 첫 호출 시 자동 다운로드되니까 skip
#
# 학습된 LoRA 체크포인트(`checkpoints/en/fast_lora/` 등)는 git X — 필요하면
# 원본 서버에서 scp/rsync로 옮기거나 새 서버에서 재학습.

set -e
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

echo "=== Style-LoRA 새 서버 셋업 (project root: $PROJECT_ROOT) ==="

# ── 1. Python venv ──────────────────────────────────────────────────────────
echo
echo "[1/5] uv venv + 의존성"
if ! command -v uv &> /dev/null; then
    echo "ERROR: uv 미설치. https://docs.astral.sh/uv/getting-started/installation/"
    exit 1
fi
uv sync
# 본 작업에서 추가한 deps (pyproject 안 들어가 있을 수 있어 명시)
uv pip install syllapy peft
uv pip install "git+https://github.com/sarulab-speech/UTMOSv2.git" || \
    echo "UTMOSv2 설치 실패 — eval 시 다시 시도"

# ── 2. CosyVoice2-0.5B base 모델 ────────────────────────────────────────────
echo
echo "[2/5] CosyVoice2-0.5B 다운로드"
if [ ! -d "pretrained_models/CosyVoice2-0.5B" ]; then
    uv run model_download.py || (
        echo "model_download.py 실패 — 수동:"
        echo "  uv run python -c 'from modelscope import snapshot_download; snapshot_download(\"iic/CosyVoice2-0.5B\", local_dir=\"pretrained_models/CosyVoice2-0.5B\")'"
        exit 1
    )
else
    echo "  이미 있음 — skip"
fi

# ── 3. Seed-TTS-eval ────────────────────────────────────────────────────────
echo
echo "[3/5] seed-tts-eval (코드 + test 데이터 + WavLM-SV ckpt)"
if [ ! -d "third_party/seed-tts-eval/.git" ]; then
    git clone --depth 1 https://github.com/BytedanceSpeech/seed-tts-eval.git \
        third_party/seed-tts-eval
fi
mkdir -p third_party/seed-tts-eval/data third_party/seed-tts-eval/ckpt
# test 데이터 (1.2GB)
if [ ! -d "third_party/seed-tts-eval/data/seedtts_testset" ]; then
    cd third_party/seed-tts-eval/data
    uv run python -c "import gdown; gdown.download(id='1GlSjVfSHkW3-leKKBlfrjuuTGqQ_xaLP', output='seedtts_testset.tar', quiet=False)"
    tar xf seedtts_testset.tar
    cd "$PROJECT_ROOT"
fi
# WavLM-SV ckpt (1.3GB)
if [ ! -f "third_party/seed-tts-eval/ckpt/wavlm_large_finetune.pth" ]; then
    cd third_party/seed-tts-eval/ckpt
    uv run python -c "import gdown; gdown.download(id='1-aE1NfzpRCLxA4GUxX9ITI3F9LlbtEGP', output='wavlm_large_finetune.pth', quiet=False)"
    cd "$PROJECT_ROOT"
fi

# ── 4. LibriTTS 데이터 준비 (50명 + held-out 10명 + 3k 텍스트) ──────────────
echo
echo "[4/5] LibriTTS-R prompt 풀 + 학습 텍스트"
if [ ! -f "sample_data/en/libritts_train_speakers.json" ]; then
    uv run scripts/prepare_libritts_data.py
else
    echo "  이미 있음 — skip (재실행하려면 sample_data/en/libritts_*_speakers.json 삭제)"
fi

# ── 5. Expresso whisper + ex01 default ──────────────────────────────────────
echo
echo "[5/5] Expresso whisper(3) + ex01 default(3) 클립"
if [ ! -f "asset/expresso_whisper/manifest.json" ] || \
   ! grep -q "ex01_default" asset/expresso_whisper/manifest.json 2>/dev/null; then
    uv run scripts/fetch_expresso_whisper_prompt.py \
        --styles whisper,default --speakers ex01 --num 3
else
    echo "  이미 있음 — skip"
fi

echo
echo "=== 셋업 완료 ==="
echo "다음:"
echo "  - 학습: CUDA_VISIBLE_DEVICES=0,1 uv run train_code/en/grpo_train_slow_lora.py --val-text \"...\""
echo "  - 평가: uv run eval/eval_seed_tts.py --adapter-path <ckpt> --output-dir eval_results/en/seedtts/<name>"
echo "  - LoRA 체크포인트 가져오기 (원본 서버):  rsync -av <user>@<old-host>:CosyVoice/checkpoints/en/ checkpoints/en/"
