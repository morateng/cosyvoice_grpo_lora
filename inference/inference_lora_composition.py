"""
LoRA 다축 합성 (Composition) Inference 스크립트
================================================
서로 다른 스타일 축의 LoRA를 독립적 가중치로 합성하여 음성 생성.
보간(interpolation)과 달리, 두 LoRA의 가중치를 독립적으로 조절 가능.

  merged = w_a × LoRA_A + w_b × LoRA_B
  (w_a + w_b ≠ 1 가능 — 두 효과 동시 적용)

사용법:
  # 빠른 속도(1.0) + 낮은 피치(1.0) 동시 적용
  uv run inference/inference_lora_composition.py --text "안녕하세요 저는 강재훈입니다"

  # 다양한 가중치 조합 sweep
  uv run inference/inference_lora_composition.py --text "안녕하세요" --weight-pairs "1.0,0.0 0.0,1.0 1.0,1.0 0.5,0.5 0.7,0.3"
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
from typing import Optional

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


def parse_weight_pairs(s: str):
    """'1.0,0.0 0.0,1.0 1.0,1.0' → [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]"""
    pairs = []
    for pair in s.strip().split():
        a, b = pair.split(",")
        pairs.append((float(a), float(b)))
    return pairs


def main():
    parser = argparse.ArgumentParser(description="LoRA 다축 합성 (composition) 음성 생성")
    parser.add_argument("--text", type=str, required=True,
                        help="생성할 텍스트")
    parser.add_argument("--output-dir", type=str, default="inference_outputs/ko/composition_slow+high",
                        help="출력 디렉토리")
    parser.add_argument("--model-dir", default="pretrained_models/CosyVoice2-0.5B")
    parser.add_argument("--adapter-a", default="checkpoints/ko/grpo_long_lora_output/step_200/lora_adapter",
                        help="LoRA A 어댑터 경로 (기본: fast speed)")
    parser.add_argument("--adapter-b", default="checkpoints/ko/grpo_high_pitch_lora_output/step_200/lora_adapter",
                        help="LoRA B 어댑터 경로 (기본: low pitch)")
    parser.add_argument("--name-a", default="speed", help="LoRA A 이름 (출력 파일명용)")
    parser.add_argument("--name-b", default="pitch", help="LoRA B 이름 (출력 파일명용)")
    parser.add_argument("--weight-pairs", type=str,
                        default="1.0,0.0 0.0,1.0 0.5,0.5 0.7,0.3 0.3,0.7 1.0,1.0 1.0,0.5 0.5,1.0",
                        help="가중치 조합 (w_a,w_b 쌍을 공백으로 구분)")
    parser.add_argument("--prompt-wav", default="./asset/zero_shot_prompt.wav")
    parser.add_argument("--prompt-text", default="希望你以后能够做的比我还好呦。")
    parser.add_argument("--sampling", type=int, default=25)
    args = parser.parse_args()

    weight_pairs = parse_weight_pairs(args.weight_pairs)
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
    logger.info(f"LoRA A ({args.name_a}) 로딩: {args.adapter_a}")
    if not hasattr(torch, 'float8_e8m0fnu'):
        torch.float8_e8m0fnu = None
    llm.llm.model = PeftModel.from_pretrained(llm.llm.model, args.adapter_a, adapter_name="lora_a")

    logger.info(f"LoRA B ({args.name_b}) 로딩: {args.adapter_b}")
    llm.llm.model.load_adapter(args.adapter_b, adapter_name="lora_b")

    logger.info("두 LoRA 어댑터 로드 완료")

    # 4. 텍스트 준비
    normalized_prompt_text = cosyvoice.frontend.text_normalize(args.prompt_text, split=False)
    text_chunks = list(cosyvoice.frontend.text_normalize(args.text, split=True))
    if not text_chunks:
        logger.error("텍스트 정규화 결과가 비어있습니다.")
        return
    logger.info(f"텍스트: {text_chunks}")

    # 5. 각 가중치 조합에 대해 합성 → 생성
    results = []

    for w_a, w_b in weight_pairs:
        label = f"{args.name_a}={w_a:.1f}_{args.name_b}={w_b:.1f}"
        merged_name = f"merged_{int(w_a*100):03d}_{int(w_b*100):03d}"

        logger.info(f"합성: {label}")

        llm.llm.model.add_weighted_adapter(
            adapters=["lora_a", "lora_b"],
            weights=[w_a, w_b],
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
                logger.warning(f"  {label} 청크 '{chunk}' 생성 실패")
                continue

            total_tokens += speech_tokens.shape[0]
            audio = tokens_to_audio(cosyvoice_model, speech_tokens, model_input, device)
            all_audio.append(audio)

        if not all_audio:
            logger.warning(f"  {label} 전체 생성 실패")
            continue

        final_audio = torch.cat(all_audio, dim=-1)
        duration = final_audio.shape[-1] / cosyvoice.sample_rate

        filename = f"{label}.wav"
        output_path = os.path.join(args.output_dir, filename)
        torchaudio.save(output_path, final_audio, cosyvoice.sample_rate)

        results.append((w_a, w_b, total_tokens, duration))
        logger.info(f"  {label} | 토큰={total_tokens:4d} | {duration:.2f}초 | {output_path}")

        llm.llm.model.delete_adapter(merged_name)

    # 6. 결과 요약
    logger.info("")
    logger.info("=" * 70)
    logger.info(f"  {args.name_a:>8s}  |  {args.name_b:>8s}  |  tokens  |  duration  |  설명")
    logger.info("-" * 70)
    for w_a, w_b, tokens, duration in results:
        if w_a > 0 and w_b == 0:
            desc = f"{args.name_a} only"
        elif w_a == 0 and w_b > 0:
            desc = f"{args.name_b} only"
        elif w_a == w_b:
            desc = "equal composition"
        else:
            desc = f"{args.name_a} {w_a:.0%} + {args.name_b} {w_b:.0%}"
        logger.info(f"  {w_a:8.1f}  |  {w_b:8.1f}  |  {tokens:5d}  |  {duration:6.2f}초  |  {desc}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
