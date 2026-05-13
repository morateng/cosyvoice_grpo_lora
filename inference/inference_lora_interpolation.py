"""
LoRA 선형 보간 Inference 스크립트
==================================
빠른 발화 LoRA와 느린 발화 LoRA를 선형 보간하여
다양한 속도의 음성을 생성.

  merged = α × fast_LoRA + (1-α) × slow_LoRA
  α=1.0 → 빠른 발화, α=0.0 → 느린 발화

사용법:
  uv run inference/inference_lora_interpolation.py --text "안녕하세요 저는 강재훈입니다"
  uv run inference/inference_lora_interpolation.py --text "안녕하세요" --alphas 0.0 0.25 0.5 0.75 1.0
"""

import os
import sys

# 프로젝트 루트 (inference/ 의 상위 디렉토리)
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
from typing import Optional, Tuple

import torch
import torchaudio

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


def main():
    parser = argparse.ArgumentParser(description="LoRA 선형 보간 음성 생성")
    parser.add_argument("--text", type=str, required=True,
                        help="생성할 텍스트")
    parser.add_argument("--output-dir", type=str, default="inference_outputs/ko/interpolation_pitch",
                        help="출력 디렉토리")
    parser.add_argument("--model-dir", default="pretrained_models/CosyVoice2-0.5B")
    parser.add_argument("--fast-adapter", default="checkpoints/ko/grpo_high_pitch_lora_output/step_200/lora_adapter",
                        help="빠른 발화 LoRA 어댑터 경로")
    parser.add_argument("--slow-adapter", default="checkpoints/ko/grpo_low_pitch_lora_output/step_150/lora_adapter",
                        help="느린 발화 LoRA 어댑터 경로")
    parser.add_argument("--alphas", type=float, nargs="+",
                        default=[0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0],
                        help="보간 비율 리스트 (0=느림, 1=빠름)")
    parser.add_argument("--prompt-wav", default="./asset/zero_shot_prompt.wav")
    parser.add_argument("--prompt-text", default="希望你以后能够做的比我还好呦。")
    parser.add_argument("--sampling", type=int, default=25)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 1. 기본 모델 로드
    logger.info("CosyVoice2 모델 로딩...")
    cosyvoice      = AutoModel(model_dir=args.model_dir)
    cosyvoice_model = cosyvoice.model
    device          = cosyvoice_model.device
    llm             = cosyvoice_model.llm

    # 2. embed_tokens 참조 저장 (LoRA 적용 전)
    _embed_tokens = llm.llm.model.model.embed_tokens

    # 3. 두 LoRA 어댑터 로드
    logger.info(f"Fast LoRA 로딩: {args.fast_adapter}")
    if not hasattr(torch, 'float8_e8m0fnu'):
        torch.float8_e8m0fnu = None
    llm.llm.model = PeftModel.from_pretrained(llm.llm.model, args.fast_adapter, adapter_name="fast")

    logger.info(f"Slow LoRA 로딩: {args.slow_adapter}")
    llm.llm.model.load_adapter(args.slow_adapter, adapter_name="slow")

    logger.info("두 LoRA 어댑터 로드 완료")

    # 4. 텍스트 준비
    normalized_prompt_text = cosyvoice.frontend.text_normalize(args.prompt_text, split=False)
    text_chunks = list(cosyvoice.frontend.text_normalize(args.text, split=True))
    if not text_chunks:
        logger.error("텍스트 정규화 결과가 비어있습니다.")
        return
    logger.info(f"텍스트: {text_chunks}")

    # 5. 각 alpha에 대해 보간 → 생성
    results = []

    for alpha in args.alphas:
        # 선형 보간: merged = alpha * fast + (1-alpha) * slow
        merged_name = f"merged_a{int(alpha * 100):03d}"
        llm.llm.model.add_weighted_adapter(
            adapters=["fast", "slow"],
            weights=[alpha, 1.0 - alpha],
            adapter_name=merged_name,
            combination_type="linear",
        )
        llm.llm.model.set_adapter(merged_name)
        llm.eval()

        all_audio = []
        total_tokens = 0

        for chunk in text_chunks:
            model_input = cosyvoice.frontend.frontend_zero_shot(
                chunk, normalized_prompt_text, args.prompt_wav,
                cosyvoice.sample_rate, ''
            )

            speech_tokens = generate_one_completion(
                llm, model_input, device,
                embed_tokens=_embed_tokens,
                sampling=args.sampling,
            )

            if speech_tokens is None:
                logger.warning(f"  alpha={alpha:.2f} 청크 '{chunk}' 생성 실패")
                continue

            total_tokens += speech_tokens.shape[0]
            audio = tokens_to_audio(cosyvoice_model, speech_tokens, model_input, device)
            all_audio.append(audio)

        if not all_audio:
            logger.warning(f"  alpha={alpha:.2f} 전체 생성 실패")
            continue

        final_audio = torch.cat(all_audio, dim=-1)
        duration = final_audio.shape[-1] / cosyvoice.sample_rate

        # 저장
        filename = f"alpha_{alpha:.2f}.wav"
        output_path = os.path.join(args.output_dir, filename)
        torchaudio.save(output_path, final_audio, cosyvoice.sample_rate)

        results.append((alpha, total_tokens, duration))
        logger.info(f"  alpha={alpha:.2f} | 토큰={total_tokens:4d} | {duration:.2f}초 | {output_path}")

        # 사용한 merged adapter 삭제 (메모리 절약)
        llm.llm.model.delete_adapter(merged_name)

    # 6. 결과 요약
    logger.info("")
    logger.info("=" * 55)
    logger.info("  alpha  |  tokens  |  duration  |  설명")
    logger.info("-" * 55)
    for alpha, tokens, duration in results:
        if alpha == 0.0:
            desc = "느린 발화 (slow LoRA)"
        elif alpha == 1.0:
            desc = "빠른 발화 (fast LoRA)"
        else:
            desc = f"보간 (fast {alpha:.0%} + slow {1-alpha:.0%})"
        logger.info(f"  {alpha:.2f}   |  {tokens:5d}  |  {duration:6.2f}초  |  {desc}")
    logger.info("=" * 55)


if __name__ == "__main__":
    main()
