"""
LoRA Hard-Swap Inference 스크립트
==================================
AR 생성 루프 도중 LoRA 어댑터만 교체하는 실험.
- KV cache, prompt 오디오, 이미 생성된 speech token, lm_input 모두 유지
- swap 시점부터의 새로운 token만 교체된 LoRA로 샘플링

사용법:
  uv run inference/inference_lora_hard_swap.py \\
    --text "충분히 긴 한국어 문장 ..." \\
    --low-adapter  checkpoints/ko/grpo_low_pitch_lora_output/step_150/lora_adapter \\
    --high-adapter checkpoints/ko/grpo_high_pitch_lora_output/step_200/lora_adapter \\
    --swap-step 100

  # 또는 max_len 대비 비율로:
  uv run inference/inference_lora_hard_swap.py --text "..." --swap-frac 0.5
"""

import os
import sys

# 프로젝트 루트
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
import logging
from typing import Optional

import torch
import torchaudio

from peft import PeftModel

from cosyvoice.cli.cosyvoice import AutoModel

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


@torch.inference_mode()
def generate_with_swap(
    llm,
    model_input: dict,
    device: torch.device,
    embed_tokens: torch.nn.Module,
    swap_step: int,
    first_adapter: str,
    second_adapter: str,
    sampling: int = 25,
    max_token_text_ratio: float = 20,
    min_token_text_ratio: float = 2,
) -> Optional[torch.Tensor]:
    """AR 루프 중 swap_step에서 어댑터만 교체. cache, lm_input, tokens 유지."""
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

    # 시작은 first_adapter
    llm.llm.model.set_adapter(first_adapter)
    current_adapter = first_adapter
    swapped_at = None

    tokens = []
    cache  = None

    for i in range(max_len):
        # swap 시점: 어댑터만 교체. cache/tokens/lm_input 모두 그대로.
        if i == swap_step and current_adapter != second_adapter:
            llm.llm.model.set_adapter(second_adapter)
            current_adapter = second_adapter
            swapped_at = i
            logger.info(f"  [swap] step {i}: '{first_adapter}' -> '{second_adapter}' "
                        f"(생성된 token 수: {len(tokens)})")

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

    if swapped_at is None:
        logger.warning(f"  swap_step={swap_step}이 생성 길이({len(tokens)})를 초과 — swap 발생 안 함")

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


def main():
    parser = argparse.ArgumentParser(description="AR 생성 도중 LoRA 어댑터 hard-swap")
    parser.add_argument("--text", type=str, required=True,
                        help="생성할 텍스트 (충분히 길게)")
    parser.add_argument("--output-dir", type=str, default="inference_outputs/ko/hard_swap")
    parser.add_argument("--model-dir", default="pretrained_models/CosyVoice2-0.5B")
    parser.add_argument("--low-adapter",
                        default="checkpoints/ko/grpo_low_pitch_lora_output/step_150/lora_adapter",
                        help="첫 구간에 적용할 LoRA (ex: low pitch)")
    parser.add_argument("--high-adapter",
                        default="checkpoints/ko/grpo_high_pitch_lora_output/step_200/lora_adapter",
                        help="swap 후 적용할 LoRA (ex: high pitch)")
    parser.add_argument("--direction", choices=["low_to_high", "high_to_low"],
                        default="low_to_high",
                        help="어느 방향으로 swap할지")
    parser.add_argument("--swap-step", type=int, default=None,
                        help="이 step부터 어댑터 교체 (절대 token index)")
    parser.add_argument("--swap-frac", type=float, default=0.5,
                        help="--swap-step 미지정 시, max_len 기준 비율 (default 0.5)")
    parser.add_argument("--prompt-wav", default="./asset/zero_shot_prompt.wav")
    parser.add_argument("--prompt-text", default="希望你以后能够做的比我还好呦。")
    parser.add_argument("--sampling", type=int, default=25)
    parser.add_argument("--max-token-text-ratio", type=float, default=20.0)
    parser.add_argument("--min-token-text-ratio", type=float, default=2.0)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 1. 모델 로드
    logger.info("CosyVoice2 모델 로딩...")
    cosyvoice       = AutoModel(model_dir=args.model_dir)
    cosyvoice_model = cosyvoice.model
    device          = cosyvoice_model.device
    llm             = cosyvoice_model.llm

    _embed_tokens = llm.llm.model.model.embed_tokens

    # 2. 두 어댑터 로드 ("low", "high" 라벨)
    if not hasattr(torch, 'float8_e8m0fnu'):
        torch.float8_e8m0fnu = None
    logger.info(f"Low LoRA 로딩: {args.low_adapter}")
    llm.llm.model = PeftModel.from_pretrained(llm.llm.model, args.low_adapter, adapter_name="low")
    logger.info(f"High LoRA 로딩: {args.high_adapter}")
    llm.llm.model.load_adapter(args.high_adapter, adapter_name="high")

    if args.direction == "low_to_high":
        first_adapter, second_adapter = "low", "high"
    else:
        first_adapter, second_adapter = "high", "low"

    # 3. 텍스트 정규화 (단일 청크 강제: KV cache 유지를 위해)
    normalized_prompt_text = cosyvoice.frontend.text_normalize(args.prompt_text, split=False)
    normalized_text = cosyvoice.frontend.text_normalize(args.text, split=False)
    if isinstance(normalized_text, list):
        # split=False여도 list가 올 수 있어 방어적으로 결합
        normalized_text = "".join(normalized_text) if normalized_text else ""
    if not normalized_text:
        logger.error("텍스트 정규화 결과가 비어있습니다.")
        return
    logger.info(f"단일 청크 텍스트 길이: {len(normalized_text)}자")

    # 4. frontend로 model_input 생성 (1회 — 같은 prompt/모든 입력 공유)
    model_input = cosyvoice.frontend.frontend_zero_shot(
        normalized_text, normalized_prompt_text, args.prompt_wav,
        cosyvoice.sample_rate, ''
    )

    # 5. swap_step 결정
    net_text_len = model_input['text_len'].item()
    max_len = int(net_text_len * args.max_token_text_ratio)
    if args.swap_step is None:
        swap_step = int(max_len * args.swap_frac)
        logger.info(f"swap_step 자동 결정: max_len={max_len} × frac={args.swap_frac} = {swap_step}")
    else:
        swap_step = args.swap_step
        logger.info(f"swap_step 지정: {swap_step}")

    # 6. 비교용으로 baseline도 같이 생성 (옵션) — 우선은 swap만
    llm.eval()
    logger.info(f"생성 시작: {first_adapter} → (step {swap_step}) → {second_adapter}")

    speech_tokens = generate_with_swap(
        llm, model_input, device,
        embed_tokens=_embed_tokens,
        swap_step=swap_step,
        first_adapter=first_adapter,
        second_adapter=second_adapter,
        sampling=args.sampling,
        max_token_text_ratio=args.max_token_text_ratio,
        min_token_text_ratio=args.min_token_text_ratio,
    )
    if speech_tokens is None:
        logger.error("음성 생성 실패")
        return
    logger.info(f"총 token 수: {speech_tokens.shape[0]}")

    audio = tokens_to_audio(cosyvoice_model, speech_tokens, model_input, device)

    # 7. 저장
    filename = f"swap_{args.direction}_step{swap_step}.wav"
    output_path = os.path.join(args.output_dir, filename)
    torchaudio.save(output_path, audio, cosyvoice.sample_rate)
    duration = audio.shape[-1] / cosyvoice.sample_rate
    logger.info(f"저장 완료: {output_path} ({duration:.2f}초, {speech_tokens.shape[0]} tokens)")


if __name__ == "__main__":
    main()
