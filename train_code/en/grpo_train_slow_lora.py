"""
GRPO Training for CosyVoice2 — WER + Long Length Reward + LoRA
================================================================
grpo_train_length_lora.py의 변형:
  - 토큰 시퀀스가 길수록 높은 reward (긴 발화 유도)
  - reward = α * wer_reward + (1-α) * length_reward
  - 가설: 더 많은 토큰으로 음성 생성 → 발화 품질/자연스러움 향상

사용법:
  uv run train_code/en/grpo_train_slow_lora.py --data sample_data/en/libritts_english_3k.txt \\
                                             --alpha 0.8 --lora-rank 16

필수 패키지: pip install peft
"""

import os
import sys

# 프로젝트 루트 (train_code/en/ 의 2단계 상위)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# torchcodec에 필요한 FFmpeg/CUDA shared libs 경로를 LD_LIBRARY_PATH에 추가 후 재실행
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

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
import torchaudio
from torch.optim import AdamW
import wandb

from peft import get_peft_model, LoraConfig, TaskType

from cosyvoice.cli.cosyvoice import AutoModel
from cosyvoice.utils.common import IGNORE_ID
import random

from train_code.en.speaker_utils import load_speakers, sample_speaker

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
)
logger = logging.getLogger(__name__)


# ─── Reward ──────────────────────────────────────────────────────────────────

def compute_wer_reward(reference: str, hypothesis: str, wer_scale: float = 1.0) -> float:
    """
    WER 기반 reward.  reward = 1 - tanh(wer_scale * WER)
    완벽 전사 → 1.0,  WER 증가할수록 0에 수렴
    wer_scale: WER에 곱하는 하이퍼파라미터. 클수록 나쁜 출력에 더 가파르게 페널티
    """
    import math
    from jiwer import wer as jiwer_wer
    if not hypothesis.strip():
        return float(1.0 - math.tanh(wer_scale * 1e6))  # 사실상 0
    return float(1.0 - math.tanh(wer_scale * jiwer_wer(reference, hypothesis)))   # WER Reward  = 1 - tanh(α*WER) 0~1사이의 값으로 나오게 함


# ─── Log Prob 계산 ────────────────────────────────────────────────────────────

def compute_log_probs_batched(
    llm,
    model_input: dict,
    completions: List[torch.Tensor],   # List of (Lg_i,) — 같은 프롬프트의 completion들
    device: torch.device,
    embed_tokens: torch.nn.Module = None,
) -> List[torch.Tensor]:               # List of (Lg_i,) per-token log probs
    """
    같은 프롬프트에서 나온 여러 completion의 per-token log prob을
    한 번의 forward pass로 일괄 계산.

    핵심 아이디어:
      - 같은 프롬프트의 completion들은 prefix(SOS+text+task_id+prompt_sp)를 공유함
      - prefix 임베딩을 한 번만 계산하고, 각 completion만 뒤에 붙여 배치로 처리
      - 개별 호출 대비 len(completions)배 빠름
    """

    # ── 1. prefix 임베딩 계산 (모든 completion이 공유하는 부분) ──
    text          = model_input['text'].to(device)                       # (1, Lt)
    prompt_text   = model_input['prompt_text'].to(device)               # (1, Lpt)
    prompt_sp     = model_input['llm_prompt_speech_token'].to(device)   # (1, Lp)
    prompt_sp_len = model_input['llm_prompt_speech_token_len'].item()

    full_text = torch.cat([prompt_text, text], dim=1)                   # (1, Lpt+Lt)
    text_emb  = embed_tokens(full_text)                                 # (1, Lpt+Lt, D)

    sos_emb     = llm.llm_embedding.weight[llm.sos].reshape(1, 1, -1)      # (1, 1, D)
    task_id_emb = llm.llm_embedding.weight[llm.task_id].reshape(1, 1, -1)  # (1, 1, D)

    if prompt_sp_len > 0:
        prompt_sp_emb = llm.speech_embedding(prompt_sp)                 # (1, Lp, D)
    else:
        prompt_sp_emb = torch.zeros(1, 0, llm.llm_input_size,
                                    dtype=text_emb.dtype, device=device)  # (1, 0, D)

    # prefix = [SOS | prompt_text+text | task_id | prompt_speech]  (llm.py:494와 동일한 순서)
    prefix     = torch.cat([sos_emb, text_emb, task_id_emb, prompt_sp_emb], dim=1)  # (1, Lpfx, D)
    prefix_len = prefix.shape[1]   # Lpfx = 1 + Lpt+Lt + 1 + Lp

    # ── 2. 각 completion에 prefix를 붙여 시퀀스 구성 ──
    # completion마다 길이가 다르므로 나중에 패딩 필요
    inputs  = []   # List of (Lpfx+Lg_i, D)
    lengths = []   # 각 시퀀스의 실제 길이
    for comp in completions:
        gen_emb  = llm.speech_embedding(comp.unsqueeze(0).to(device))   # (1, Lg, D)
        full_inp = torch.cat([prefix, gen_emb], dim=1).squeeze(0)       # (Lpfx+Lg, D)
        inputs.append(full_inp)
        lengths.append(full_inp.shape[0])

    # ── 3. 배치 텐서 구성: 짧은 시퀀스는 0으로 패딩 → (B, Lmax, D) ──
    B, Lmax, D = len(inputs), max(lengths), prefix.shape[2]
    batched = torch.zeros(B, Lmax, D, dtype=prefix.dtype, device=device)
    for i, (inp, length) in enumerate(zip(inputs, lengths)):
        batched[i, :length] = inp                                        # 유효 구간만 채움
    lengths_tensor = torch.tensor(lengths, dtype=torch.int32, device=device)  # (B,)

    # ── 4. 한 번의 forward pass로 B개 시퀀스 처리 ──
    # 모델이 lengths_tensor를 보고 패딩 위치를 자동으로 마스킹함
    hidden, _ = llm.llm(batched, lengths_tensor)   # (B, Lmax, D)
    logits    = llm.llm_decoder(hidden)            # (B, Lmax, vocab)

    # ── 5. 각 completion의 토큰별 log prob 추출 ──
    # logits[i, j]는 입력 위치 j의 다음 토큰을 예측
    # completion 토큰을 예측하는 구간: logits[i, prefix_len-1 : prefix_len+Lg-1]
    result = []
    for i, comp in enumerate(completions):
        Lg          = comp.shape[0]
        gen_logits  = logits[i, prefix_len - 1: prefix_len + Lg - 1]            # (Lg, vocab)
        log_probs   = gen_logits.log_softmax(dim=-1)
        token_logps = log_probs.gather(
            1, comp.long().to(device).unsqueeze(-1)
        ).squeeze(-1)                                                            # (Lg,)
        result.append(token_logps)

    return result


# ─── 음성 생성 ────────────────────────────────────────────────────────────────

@torch.inference_mode()
def generate_one_completion(
    llm,
    model_input: dict,
    device: torch.device,
    embed_tokens: torch.nn.Module = None,
    sampling: int = 25,
    max_token_text_ratio: float = 20,
    min_token_text_ratio: float = 2,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """
    inference_wrapper와 동일한 로직으로 음성 토큰 1개 시퀀스 생성.
    Returns (speech_tokens (Lg,), gen_token_logps (Lg,)) or None if empty.
    """
    text          = model_input['text'].to(device)                       # (1, Lt)   생성할 텍스트 토큰 ID
    prompt_text   = model_input['prompt_text'].to(device)               # (1, Lpt)  레퍼런스 음성의 텍스트 토큰 ID
    prompt_sp     = model_input['llm_prompt_speech_token'].to(device)   # (1, Lp)   레퍼런스 음성 토큰 ID
    prompt_sp_len = model_input['llm_prompt_speech_token_len'].item()   # scalar

    full_text = torch.cat([prompt_text, text], dim=1)                   # (1, Lpt+Lt)
    text_len  = full_text.shape[1]                                      # Lpt+Lt
    text_emb  = embed_tokens(full_text)                                 # (1, Lpt+Lt, D)

    sos_emb     = llm.llm_embedding.weight[llm.sos].reshape(1, 1, -1)      # (1, 1, D)
    task_id_emb = llm.llm_embedding.weight[llm.task_id].reshape(1, 1, -1)  # (1, 1, D)

    if prompt_sp_len > 0:
        prompt_sp_emb = llm.speech_embedding(prompt_sp)                 # (1, Lp, D)
    else:
        prompt_sp_emb = torch.zeros(1, 0, llm.llm_input_size,
                                    dtype=text_emb.dtype, device=device)  # (1, 0, D)

    # llm.py inference와 동일한 순서 (llm.py:494)
    lm_input = torch.cat([sos_emb, text_emb, task_id_emb, prompt_sp_emb], dim=1)  # (1, 1+Lpt+Lt+1+Lp, D)

    # 텍스트 길이 기반 최대/최소 생성 길이
    net_text_len = model_input['text_len'].item()
    min_len = int(net_text_len * min_token_text_ratio)
    max_len = int(net_text_len * max_token_text_ratio)

    tokens           = []
    token_logps_list = []
    cache            = None

    for i in range(max_len):
        y_pred, cache = llm.llm.forward_one_step(
            lm_input,
            masks=torch.tril(
                torch.ones((1, lm_input.shape[1], lm_input.shape[1]),
                           device=device)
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
        token_logps_list.append(logp[0, top_id].item())
        lm_input = llm.speech_embedding.weight[top_id].reshape(1, 1, -1)

    if not tokens:
        return None

    speech_tokens   = torch.tensor(tokens, dtype=torch.int32, device=device)
    gen_token_logps = torch.tensor(token_logps_list, dtype=torch.float32)  # (Lg,) on CPU
    return speech_tokens, gen_token_logps


@torch.inference_mode()
def tokens_to_audio(
    cosyvoice_model,
    speech_tokens: torch.Tensor,  # (L_gen,)
    model_input: dict,
    device: torch.device,
) -> torch.Tensor:
    """음성 토큰 → waveform 변환 (flow + vocoder). CosyVoice2Model.tts non-stream 경로와 동일."""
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
    return audio.cpu()  # (1, T_audio)


# ─── GRPO 손실 ────────────────────────────────────────────────────────────────

def grpo_loss_fn(
    token_logps:     List[torch.Tensor],  # List[(Lg,)] 현재 policy, gradient 있음
    ref_token_logps: List[torch.Tensor],  # List[(Lg,)] reference policy, detached
    old_token_logps: List[torch.Tensor],  # List[(Lg,)] 생성 시점 log prob, detached
    rewards:         torch.Tensor,        # (N,)
    group_size:      int,
    eps_clip:        float = 0.2,
    kl_coeff:        float = 0.01,
) -> Dict[str, torch.Tensor]:
    """
    GRPO loss = PPO-clip policy gradient (token-level) + unbiased KL penalty
    """
    device = token_logps[0].device
    n_prompts = len(rewards) // group_size

    # ── padding: (N, L_max) ──
    cur_padded = pad_sequence(token_logps, batch_first=True, padding_value=0.0)          # grad 유지
    ref_padded = pad_sequence(ref_token_logps, batch_first=True, padding_value=0.0).to(device)
    old_padded = pad_sequence(old_token_logps, batch_first=True, padding_value=0.0).to(device)

    lengths = torch.tensor([t.shape[0] for t in token_logps], device=device)
    mask = (torch.arange(cur_padded.shape[1], device=device).unsqueeze(0)
            < lengths.unsqueeze(1)).float()  # (N, L_max)

    # ── GRPO advantage (그룹 내 정규화) ──
    r = rewards.view(n_prompts, group_size)
    adv = (r - r.mean(dim=1, keepdim=True)) / (r.std(dim=1, keepdim=True) + 1e-8)
    adv = adv.view(-1).to(device)  # (N,)

    # ── PPO-clip (token-level) ──
    ratio      = torch.exp(cur_padded - old_padded)                          # (N, L_max)
    clip_ratio = ratio.clamp(1 - eps_clip, 1 + eps_clip)
    per_token_pg = -torch.min(ratio * adv.unsqueeze(1),
                               clip_ratio * adv.unsqueeze(1))                # (N, L_max)
    token_counts = mask.sum(dim=1).clamp(min=1)
    pg_loss = ((per_token_pg * mask).sum(dim=1) / token_counts).mean()

    # ── unbiased KL: E[exp(ref-cur) - (ref-cur) - 1] ──
    per_token_kl = torch.exp(ref_padded - cur_padded) - (ref_padded - cur_padded) - 1
    kl      = ((per_token_kl * mask).sum(dim=1) / token_counts).mean()
    kl_loss = kl_coeff * kl

    loss = pg_loss + kl_loss

    return {
        'loss':        loss,
        'pg_loss':     pg_loss,
        'kl_loss':     kl_loss,
        'kl':          kl,
        'mean_reward': rewards.mean(),
        'reward_std':  rewards.std(),
        'mean_adv':    adv.abs().mean(),
    }


# ─── 학습 루프 ────────────────────────────────────────────────────────────────

def train(args):
    # ── 1. CosyVoice2 로드 ──
    logger.info("CosyVoice2 모델 로딩...")
    cosyvoice      = AutoModel(model_dir=args.model_dir)
    cosyvoice_model = cosyvoice.model
    device          = cosyvoice_model.device
    llm             = cosyvoice_model.llm

    # ── 2. Gradient Checkpointing (activation 재계산으로 메모리 ~30% 절약) ──
    llm.llm.model.gradient_checkpointing_enable()
    logger.info("Gradient checkpointing 활성화")

    # ── 3. embed_tokens 참조 저장 (LoRA 적용 전) ──
    #   LoRA wrapping 후 PeftModel이 __getattr__ 경로를 한 단계 밀어서
    #   llm.llm.model.model.embed_tokens 경로가 깨짐.
    #   wrapping 전에 직접 참조를 저장해두면 LoRA 여부와 무관하게 사용 가능.
    _embed_tokens = llm.llm.model.model.embed_tokens

    # ── 4. Whisper ASR 로드 ──
    logger.info(f"Whisper 로딩: {args.asr_model}")
    import whisper
    asr_model = whisper.load_model(args.asr_model, device=f"cuda:{args.asr_gpu}")

    # ── 5. 데이터셋 ──
    with open(args.data, 'r', encoding='utf-8') as f:
        sentences = [line.strip() for line in f if line.strip()]
    logger.info(f"학습 데이터: {len(sentences)}개 문장")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 6. wandb 초기화 ──
    wandb.init(
        project=args.wandb_project,
        name=args.wandb_run_name,
        config=vars(args),
    )

    G = args.n_generations

    # 다화자 prompt 풀 로드 + prompt 텍스트 정규화 (학습 내내 재사용)
    speakers = load_speakers(args.speakers_json, PROJECT_ROOT)
    for spk in speakers:
        spk["prompt_text_normalized"] = cosyvoice.frontend.text_normalize(
            spk["prompt_text"], split=False
        )
    n_M = sum(1 for s in speakers if s.get("gender") == "M")
    n_F = sum(1 for s in speakers if s.get("gender") == "F")
    logger.info(f"prompt 화자 풀 로드: 총 {len(speakers)}명 (M {n_M} + F {n_F})")
    speaker_rng = random.Random(args.seed)
    val_speaker_rng = random.Random(args.seed + 7)

    # ── 검증: 텍스트는 항상 고정. 화자는 기본 speakers[0] / --val-speaker-id 지정 / --val-random-speaker면 매 step 랜덤 ──
    if args.val_speaker_id is not None:
        val_speaker = next((s for s in speakers if s["speaker_id"] == args.val_speaker_id), speakers[0])
    else:
        val_speaker = speakers[0]
    _val_text_raw = args.val_text if args.val_text else sentences[0]
    _val_chunks = list(cosyvoice.frontend.text_normalize(_val_text_raw, split=True))
    val_text_chunk = _val_chunks[0] if _val_chunks else None
    val_model_input = None
    if val_text_chunk is not None:
        val_model_input = cosyvoice.frontend.frontend_zero_shot(
            val_text_chunk, val_speaker["prompt_text_normalized"], val_speaker["prompt_wav"],
            cosyvoice.sample_rate, '')
        logger.info(f"검증 고정 입력: spk={val_speaker['speaker_id']} | text=\"{val_text_chunk}\"")

    # ── 7. 초기 음성 샘플 생성 (LoRA 적용 전 — 풀에서 N명만 sampling) ──
    init_n = min(args.init_n_speakers, len(speakers))
    init_speakers = speakers[:init_n]   # 풀은 prep 단계에서 셔플됨 — 앞에서 N명 사용
    logger.info(f"초기 음성 샘플 생성 중 ({init_n}명)...")
    try:
        init_text = sentences[0]
        init_chunks = list(cosyvoice.frontend.text_normalize(init_text, split=True))
        if init_chunks:
            all_init_logs = []
            for speaker in init_speakers:
                gender = speaker["gender"]
                # A) 원본 파이프라인 (reference)
                ref_chunks = []
                for j in cosyvoice.inference_zero_shot(
                    init_chunks[0], speaker["prompt_text"], speaker["prompt_wav"], stream=False
                ):
                    ref_chunks.append(j['tts_speech'])
                if ref_chunks:
                    ref_audio = torch.cat(ref_chunks, dim=-1)
                    ref_wav = ref_audio.squeeze().cpu().float().numpy()
                    all_init_logs.append(
                        wandb.Audio(ref_wav, sample_rate=cosyvoice.sample_rate,
                                    caption=f"ref ({gender}) | {init_chunks[0]}")
                    )

                # B) GRPO 파이프라인
                init_model_input = cosyvoice.frontend.frontend_zero_shot(
                    init_chunks[0], speaker["prompt_text_normalized"], speaker["prompt_wav"],
                    cosyvoice.sample_rate, ''
                )
                llm.eval()
                for i in range(G):
                    result = generate_one_completion(llm, init_model_input, device, embed_tokens=_embed_tokens)
                    if result is not None:
                        tokens, _ = result
                        audio = tokens_to_audio(cosyvoice_model, tokens, init_model_input, device)
                        wav_np = audio.squeeze().cpu().float().numpy()
                        all_init_logs.append(
                            wandb.Audio(wav_np, sample_rate=cosyvoice.sample_rate,
                                        caption=f"grpo_{gender}_g{i} | {init_chunks[0]}")
                        )

            if all_init_logs:
                wandb.log({"audio/init_comparison": all_init_logs}, step=0)
                logger.info(f"초기 음성 샘플 {len(all_init_logs)}개 wandb에 기록 ({init_n}명)")
    except Exception as e:
        logger.warning(f"초기 음성 샘플 생성 실패: {e}")
        import traceback; traceback.print_exc()

    # ── 8. LoRA 어댑터 적용 ──
    # peft 0.19가 torch 2.7+의 float8_e8m0fnu dtype을 참조하는데 torch 2.6에는 없음
    if not hasattr(torch, 'float8_e8m0fnu'):
        torch.float8_e8m0fnu = None

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.lora_target_modules,
    )
    llm.llm.model = get_peft_model(llm.llm.model, lora_config)

    # LoRA 외부 모듈(speech_embedding, llm_decoder, llm_embedding) freeze
    for name, param in llm.named_parameters():
        if not name.startswith("llm.model."):  # LoRA 파라미터는 llm.model. 하위에 있음
            param.requires_grad_(False)

    llm.llm.model.print_trainable_parameters()
    logger.info(
        f"LoRA 적용 완료: rank={args.lora_rank}, alpha={args.lora_alpha}, "
        f"target={args.lora_target_modules}"
    )
    logger.info("Reference model: LoRA disable_adapter 방식 사용 (deepcopy 불필요)")

    # ── 9. Optimizer (LoRA 파라미터만) ──
    trainable = [p for p in llm.parameters() if p.requires_grad]
    logger.info(f"학습 파라미터: {sum(p.numel() for p in trainable) / 1e6:.2f}M (LoRA only)")
    optimizer = AdamW(trainable, lr=args.lr, weight_decay=0.0)

    global_step = 0

    # ── 10. 학습 루프 ──
    for epoch in range(args.epochs):
        np.random.shuffle(sentences)
        logger.info(f"=== Epoch {epoch + 1}/{args.epochs} ===")

        for batch_start in range(0, len(sentences), args.batch_size):
            batch_texts = sentences[batch_start: batch_start + args.batch_size]
            if not batch_texts:
                continue

            all_completions      = []   # List[Tensor(Lg,)]
            all_gen_token_logps  = []   # List[Tensor(Lg,)]  생성 시점 per-token log prob
            all_rewards          = []   # float (combined)
            all_wer_rewards      = []   # float (WER reward만)
            all_length_rewards   = []   # float (length reward만)
            all_wers             = []   # float (raw WER values)
            all_lengths          = []   # int (토큰 시퀀스 길이)
            all_text_lengths     = []   # int (입력 텍스트 글자 수)
            all_model_inputs     = []   # 각 completion에 대응하는 model_input
            all_texts            = []   # 각 completion에 대응하는 원본 텍스트

            # ── Step A: N개 completion 생성 ──
            llm.eval()
            for raw_text in batch_texts:
                # 무작위 화자 선택 (같은 텍스트의 G개 completion은 동일 화자 공유 → GRPO 그룹 일관성)
                speaker = sample_speaker(speakers, speaker_rng)

                # 텍스트 정규화 및 model_input 생성
                try:
                    normalized_chunks = list(
                        cosyvoice.frontend.text_normalize(raw_text, split=True)
                    )
                    if not normalized_chunks:
                        continue
                    # GRPO는 청크 단위로 처리 (짧은 문장이면 1개)
                    text_chunk = normalized_chunks[0]
                    model_input = cosyvoice.frontend.frontend_zero_shot(
                        text_chunk, speaker["prompt_text_normalized"], speaker["prompt_wav"],
                        cosyvoice.sample_rate, ''
                    )
                except Exception as e:
                    logger.warning(f"텍스트 처리 실패 '{raw_text[:20]}...': {e}")
                    continue

                group_completions  = []
                group_gen_logps    = []

                for _ in range(G):
                    result = generate_one_completion(llm, model_input, device, embed_tokens=_embed_tokens)
                    if result is None:
                        continue
                    tokens, gen_token_logps = result
                    group_completions.append(tokens)
                    group_gen_logps.append(gen_token_logps)

                if len(group_completions) < G:
                    # 그룹이 완전하지 않으면 advantage 정규화가 왜곡됨
                    continue

                # ── Step B: 음성 디코딩 ──
                audios = []
                for comp in group_completions:
                    try:
                        audio = tokens_to_audio(cosyvoice_model, comp, model_input, device)
                        audios.append(audio)
                    except Exception as e:
                        logger.warning(f"token2wav 실패: {e}")
                        audios.append(None)

                # ── Step C: ASR 전사 (배치) ──
                valid_idx  = [i for i, a in enumerate(audios) if a is not None]
                if not valid_idx:
                    continue

                try:
                    # 1) 리샘플링 + mel 변환을 배치로 준비
                    mels = []
                    for i in valid_idx:
                        wav_np = audios[i].squeeze().numpy()
                        if cosyvoice.sample_rate != 16000:
                            wav_np = torchaudio.functional.resample(
                                torch.from_numpy(wav_np).unsqueeze(0),
                                cosyvoice.sample_rate, 16000,
                            ).squeeze(0).numpy()
                        mel = whisper.log_mel_spectrogram(
                            whisper.pad_or_trim(wav_np),
                            n_mels=asr_model.dims.n_mels,
                        )
                        mels.append(mel)

                    # 2) 배치 디코딩
                    mel_batch = torch.stack(mels).to(asr_model.device)
                    decode_options = whisper.DecodingOptions(language=args.language)
                    decode_results = whisper.decode(asr_model, mel_batch, decode_options)
                    asr_results = [{"text": r.text} for r in decode_results]
                except Exception as e:
                    logger.warning(f"ASR 실패: {e}")
                    continue

                # ── Step D: WER reward + Length reward 계산 ──
                from jiwer import wer as jiwer_wer
                wer_rewards_for_group = [0.0] * len(group_completions)
                wers_for_group = [1.0] * len(group_completions)
                for j, idx in enumerate(valid_idx):
                    hyp = asr_results[j]["text"].strip() if j < len(asr_results) else ""
                    wer_rewards_for_group[idx] = compute_wer_reward(text_chunk, hyp, args.wer_scale)
                    wers_for_group[idx] = jiwer_wer(text_chunk, hyp) if hyp.strip() else 1.0

                # Length reward: 그룹 내 정규화 (길수록 1, 짧을수록 0)
                lengths = [comp.shape[0] for comp in group_completions]
                min_len, max_len = min(lengths), max(lengths)
                if max_len > min_len:
                    length_rewards_for_group = [
                        (l - min_len) / (max_len - min_len) for l in lengths
                    ]
                else:
                    length_rewards_for_group = [0.5] * len(lengths)  # 모두 같은 길이면 중립

                # 결합: reward = α * wer_reward + (1-α) * length_reward
                alpha = args.alpha
                rewards_for_group = [
                    alpha * cr + (1 - alpha) * lr
                    for cr, lr in zip(wer_rewards_for_group, length_rewards_for_group)
                ]

                logger.debug(
                    f"텍스트: {text_chunk[:20]}... | "
                    f"wer_r: {[f'{r:.3f}' for r in wer_rewards_for_group]} | "
                    f"len_r: {[f'{r:.3f}' for r in length_rewards_for_group]} | "
                    f"combined: {[f'{r:.3f}' for r in rewards_for_group]} | "
                    f"lengths: {lengths}"
                )

                for comp, glp, rew, cr, lr, c in zip(
                    group_completions, group_gen_logps, rewards_for_group,
                    wer_rewards_for_group, length_rewards_for_group, wers_for_group
                ):
                    all_completions.append(comp)
                    all_gen_token_logps.append(glp)
                    all_rewards.append(rew)
                    all_wer_rewards.append(cr)
                    all_length_rewards.append(lr)
                    all_wers.append(c)
                    all_lengths.append(comp.shape[0])
                    all_text_lengths.append(len(text_chunk))
                    all_model_inputs.append(model_input)
                    all_texts.append(text_chunk)

            if not all_completions:
                continue

            rewards = torch.tensor(all_rewards, device=device, dtype=torch.float32)

            # ── Reference log probs (LoRA adapter를 끄면 원본 모델과 동일) ──
            ref_token_logps_list = []
            with torch.no_grad():
                llm.llm.model.disable_adapter_layers()
                for start in range(0, len(all_completions), G):
                    group_comps = [c.clone() for c in all_completions[start: start + G]]
                    mi = all_model_inputs[start]
                    ref_lps = compute_log_probs_batched(llm, mi, group_comps, device, embed_tokens=_embed_tokens)
                    ref_token_logps_list.extend(ref_lps)
                llm.llm.model.enable_adapter_layers()

            # ── Step E-F: Inner loop (μ번 반복, μ≥2부터 clipping 작동) ──
            for mu_step in range(args.ppo_epochs):
                llm.train()
                optimizer.zero_grad()

                token_logps_list = []
                for start in range(0, len(all_completions), G):
                    group_comps = [c.clone() for c in all_completions[start: start + G]]
                    mi = all_model_inputs[start]
                    lps = compute_log_probs_batched(llm, mi, group_comps, device, embed_tokens=_embed_tokens)
                    token_logps_list.extend(lps)

                metrics = grpo_loss_fn(
                    token_logps     = token_logps_list,
                    ref_token_logps = ref_token_logps_list,
                    old_token_logps = all_gen_token_logps,
                    rewards         = rewards,
                    group_size      = G,
                    eps_clip        = args.eps_clip,
                    kl_coeff        = args.kl_coeff,
                )

                loss = metrics['loss']
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
                optimizer.step()

            global_step += 1

            if global_step % args.log_every == 0:
                # 현재 learning rate (scheduler 없으면 고정값)
                current_lr = optimizer.param_groups[0]['lr']

                log_dict = {
                    # ── loss ──
                    'loss/total':       metrics['loss'].item(),
                    'loss/policy gradient loss':  metrics['pg_loss'].item(),
                    'loss/kl':          metrics['kl_loss'].item(),
                    # ── reward (분리) ──
                    'reward/combined_mean':   metrics['mean_reward'].item(),
                    'reward/combined_std':    metrics['reward_std'].item(),
                    'reward/wer_mean':        sum(all_wer_rewards) / len(all_wer_rewards),
                    'reward/length_mean':     sum(all_length_rewards) / len(all_length_rewards),
                    'reward/mean_abs_adv':    metrics['mean_adv'].item(),
                    # ── WER ──
                    'wer/mean':         sum(all_wers) / len(all_wers),
                    # ── length ──
                    'length/tokens_per_char': sum(all_lengths) / sum(all_text_lengths),
                    'length/mean_tokens':     sum(all_lengths) / len(all_lengths),
                    # ── KL divergence (policy vs reference) ──
                    'kl/mean':          metrics['kl'].item(),
                    # ── 학습 상태 ──
                    'train/grad_norm':  grad_norm.item(),
                    'train/lr':         current_lr,
                    'train/epoch':      epoch + 1,
                    'train/n_completions': len(all_completions),
                }
                wandb.log(log_dict, step=global_step)

                logger.info(
                    f"step={global_step:4d} | "
                    f"loss={metrics['loss'].item():.4f} | "
                    f"pg={metrics['pg_loss'].item():.4f} | "
                    f"kl={metrics['kl'].item():.4f} | "
                    f"wer_r={sum(all_wer_rewards) / len(all_wer_rewards):.4f} | "
                    f"len_r={sum(all_length_rewards) / len(all_length_rewards):.4f} | "
                    f"wer={sum(all_wers) / len(all_wers):.4f} | "
                    f"tok/char={sum(all_lengths) / sum(all_text_lengths):.2f} | "
                    f"grad={grad_norm.item():.4f}"
                )

            if global_step % args.save_every == 0:
                ckpt_path = output_dir / f"step_{global_step}"
                ckpt_path.mkdir(parents=True, exist_ok=True)
                llm.llm.model.save_pretrained(ckpt_path / "lora_adapter")
                logger.info(f"체크포인트 저장: {ckpt_path}")

            # ── N스텝마다 "고정 텍스트"로 음성 생성 → wandb 기록 (추세 관찰용; 화자는 옵션) ──
            if global_step % args.audio_log_every == 0 and val_text_chunk is not None:
                llm.eval()
                if args.val_random_speaker:
                    vs = val_speaker_rng.choice(speakers)
                    vmi = cosyvoice.frontend.frontend_zero_shot(
                        val_text_chunk, vs["prompt_text_normalized"], vs["prompt_wav"],
                        cosyvoice.sample_rate, '')
                else:
                    vs, vmi = val_speaker, val_model_input
                val_logs, val_tok_counts, val_durs = [], [], []
                for i in range(G):
                    result = generate_one_completion(llm, vmi, device, embed_tokens=_embed_tokens)
                    if result is None:
                        continue
                    tokens = result[0] if isinstance(result, tuple) else result
                    try:
                        audio = tokens_to_audio(cosyvoice_model, tokens, vmi, device)
                    except Exception as e:
                        logger.warning(f"validation token2wav 실패: {e}")
                        continue
                    wav_np = audio.squeeze().cpu().float().numpy()
                    dur = wav_np.shape[-1] / cosyvoice.sample_rate
                    val_tok_counts.append(int(tokens.shape[0]))
                    val_durs.append(dur)
                    val_logs.append(wandb.Audio(
                        wav_np, sample_rate=cosyvoice.sample_rate,
                        caption=f"step{global_step}_g{i} spk{vs['speaker_id']} | {tokens.shape[0]}tok / {dur:.2f}s | {val_text_chunk}"))
                if val_logs:
                    log_extra = {"audio/validation": val_logs}
                    if val_tok_counts:
                        log_extra["val/mean_tokens"]      = sum(val_tok_counts) / len(val_tok_counts)
                        log_extra["val/mean_duration_s"]  = sum(val_durs) / len(val_durs)
                    wandb.log(log_extra, step=global_step)
                    logger.info(
                        f"step {global_step} validation: "
                        f"mean {log_extra.get('val/mean_tokens', 0):.0f}tok / "
                        f"{log_extra.get('val/mean_duration_s', 0):.2f}s ({len(val_logs)} samples) "
                        f"| spk={vs['speaker_id']}")

    # 최종 저장
    final_path = output_dir / "final"
    final_path.mkdir(parents=True, exist_ok=True)
    llm.llm.model.save_pretrained(final_path / "lora_adapter")
    logger.info(f"학습 완료. 최종 모델: {final_path}")
    wandb.finish()


# ─── 진입점 ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="CosyVoice2 GRPO Training (LoRA)")

    # 모델
    parser.add_argument("--model-dir",  default="pretrained_models/CosyVoice2-0.5B",
                        help="CosyVoice2 모델 디렉토리")
    parser.add_argument("--asr-model",  default="large-v3",
                        help="Whisper 모델 (tiny, base, small, medium, large-v3 등)")
    parser.add_argument("--asr-gpu",    type=int, default=1,
                        help="ASR 모델을 올릴 GPU 번호")

    # 다화자 prompt 풀 (prepare_libritts_data.py 출력)
    parser.add_argument("--speakers-json",
                        default="sample_data/en/libritts_train_speakers.json",
                        help="다화자 prompt 풀 JSON (prepare_libritts_data.py 출력)")
    parser.add_argument("--language", default="en",
                        help="Whisper ASR 언어 코드 (en, ko, zh, ...)")
    parser.add_argument("--seed", type=int, default=42,
                        help="화자 sampling rng seed (재현성)")
    parser.add_argument("--init-n-speakers", type=int, default=2,
                        help="초기 음성 샘플 기록에 쓸 화자 수 (풀 앞부터 N명)")

    # 데이터
    parser.add_argument("--data", default="sample_data/en/libritts_english_3k.txt",
                        help="영어 학습 문장 파일 (한 줄 = 한 문장)")

    # LoRA 하이퍼파라미터
    parser.add_argument("--lora-rank",    type=int, default=16,
                        help="LoRA rank r (클수록 표현력↑, 파라미터↑)")
    parser.add_argument("--lora-alpha",   type=int, default=32,
                        help="LoRA alpha (스케일링 계수, 보통 rank의 2배)")
    parser.add_argument("--lora-dropout", type=float, default=0.05,
                        help="LoRA dropout")
    parser.add_argument("--lora-target-modules", nargs="+",
                        default=["q_proj", "v_proj"],
                        help="LoRA 적용 대상 모듈 (예: q_proj v_proj k_proj o_proj)")

    # GRPO 하이퍼파라미터
    parser.add_argument("--n-generations", type=int,   default=8,
                        help="프롬프트당 생성 수 G (GRPO 그룹 크기)")
    parser.add_argument("--eps-clip",      type=float, default=0.2,
                        help="PPO clip epsilon")
    parser.add_argument("--kl-coeff",      type=float, default=0.01,
                        help="KL divergence 패널티 계수 β")
    parser.add_argument("--wer-scale",     type=float, default=1.0,
                        help="WER reward 스케일: reward = 1 - tanh(wer_scale * WER)")
    parser.add_argument("--alpha",         type=float, default=0.5,
                        help="WER reward 가중치 α: reward = α*wer + (1-α)*length (0~1)")
    parser.add_argument("--ppo-epochs",    type=int,   default=2,
                        help="rollout당 inner loop 반복 횟수 μ (1=REINFORCE, ≥2=PPO-clip 작동)")

    # 학습
    parser.add_argument("--batch-size",     type=int,   default=4,
                        help="배치당 텍스트 프롬프트 수")
    parser.add_argument("--epochs",         type=int,   default=1)
    parser.add_argument("--lr",             type=float, default=1e-5,
                        help="학습률 (LoRA는 full fine-tuning보다 높은 lr 사용 가능)")
    parser.add_argument("--max-grad-norm",  type=float, default=1.0)

    # 출력 / 로깅
    parser.add_argument("--output-dir",      default="checkpoints/en/slow_lora")
    parser.add_argument("--log-every",        type=int, default=1)
    parser.add_argument("--save-every",       type=int, default=50)
    parser.add_argument("--audio-log-every",  type=int, default=50,
                        help="N스텝마다 음성 샘플을 wandb에 기록")
    parser.add_argument("--val-text", default=None,
                        help="검증용 고정 텍스트 (None이면 데이터셋 첫 문장). audio-log-every마다 동일 텍스트·화자로 생성")
    parser.add_argument("--val-speaker-id", type=int, default=None,
                        help="검증용 고정 화자 id (None이면 풀 첫 화자)")
    parser.add_argument("--val-random-speaker", action="store_true",
                        help="검증 때 화자를 매 step 새로 무작위 선택 (텍스트는 항상 고정). --val-speaker-id보다 우선")

    # wandb
    parser.add_argument("--wandb-project",   default="cosyvoice2-grpo-slow-lora-en",
                        help="wandb 프로젝트 이름")
    parser.add_argument("--wandb-run-name",  default=None,
                        help="wandb run 이름 (None이면 자동 생성)")

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
