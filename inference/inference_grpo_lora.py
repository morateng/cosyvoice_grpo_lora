"""
GRPO LoRA 모델 Inference 스크립트
=================================
grpo_train_length_lora.py로 학습된 LoRA 어댑터를 로드하여 음성 생성.

사용법:
  uv run inference/inference_grpo_lora.py --text "안녕하세요. 오늘도 좋은 하루 보내세요."
  uv run inference/inference_grpo_lora.py --text "안녕하세요." --adapter-path checkpoints/ko/grpo_length_lora_output/step_100/lora_adapter
  uv run inference/inference_grpo_lora.py --text "안녕하세요." --output my_output.wav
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
from typing import Optional, Tuple, List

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
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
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

    speech_tokens = torch.tensor(tokens, dtype=torch.int32, device=device)
    return speech_tokens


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
    parser = argparse.ArgumentParser(description="GRPO LoRA 모델 음성 생성")
    parser.add_argument("--text", type=str, required=True,
                        help="생성할 텍스트")
    parser.add_argument("--output", type=str, default="slow_lora.wav",
                        help="출력 wav 파일 경로")
    parser.add_argument("--model-dir", default="pretrained_models/CosyVoice2-0.5B",
                        help="CosyVoice2 기본 모델 디렉토리")
    parser.add_argument("--adapter-path", default="checkpoints/ko/grpo_slow_lora_output/step_100/lora_adapter",
                        help="LoRA 어댑터 경로")
    parser.add_argument("--prompt-wav", default="./asset/zero_shot_prompt.wav",
                        help="Zero-shot 프롬프트 음성 파일")
    parser.add_argument("--prompt-text", default="希望你以后能够做的比我还好呦。",
                        help="프롬프트 음성의 텍스트")
    parser.add_argument("--sampling", type=int, default=25,
                        help="sampling temperature (top-k)")
    args = parser.parse_args()

    # 1. 기본 모델 로드
    logger.info("CosyVoice2 모델 로딩...")
    cosyvoice      = AutoModel(model_dir=args.model_dir)
    cosyvoice_model = cosyvoice.model
    device          = cosyvoice_model.device
    llm             = cosyvoice_model.llm

    # 2. embed_tokens 참조 저장 (LoRA 적용 전)
    _embed_tokens = llm.llm.model.model.embed_tokens

    # 3. LoRA 어댑터 로드
    logger.info(f"LoRA 어댑터 로딩: {args.adapter_path}")
    if not hasattr(torch, 'float8_e8m0fnu'):
        torch.float8_e8m0fnu = None
    llm.llm.model = PeftModel.from_pretrained(llm.llm.model, args.adapter_path)
    llm.llm.model.eval()
    logger.info("LoRA 어댑터 적용 완료")

    # 4. 텍스트 정규화
    normalized_prompt_text = cosyvoice.frontend.text_normalize(args.prompt_text, split=False)
    text_chunks = list(cosyvoice.frontend.text_normalize(args.text, split=True))

    if not text_chunks:
        logger.error("텍스트 정규화 결과가 비어있습니다.")
        return

    logger.info(f"텍스트 청크 {len(text_chunks)}개: {text_chunks}")

    # 5. 청크별 음성 생성 후 결합
    all_audio = []
    llm.eval()

    for idx, chunk in enumerate(text_chunks):
        logger.info(f"청크 {idx+1}/{len(text_chunks)} 생성 중: '{chunk}'")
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
            logger.warning(f"청크 '{chunk}' 음성 생성 실패, 건너뜀")
            continue

        logger.info(f"  토큰 수: {speech_tokens.shape[0]}")
        audio = tokens_to_audio(cosyvoice_model, speech_tokens, model_input, device)
        all_audio.append(audio)

    if not all_audio:
        logger.error("음성 생성에 실패했습니다.")
        return

    # 6. 오디오 결합 및 저장
    final_audio = torch.cat(all_audio, dim=-1)
    torchaudio.save(args.output, final_audio, cosyvoice.sample_rate)
    duration = final_audio.shape[-1] / cosyvoice.sample_rate
    logger.info(f"저장 완료: {args.output} ({duration:.2f}초)")


if __name__ == "__main__":
    main()
