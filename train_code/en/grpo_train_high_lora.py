"""
GRPO Training for CosyVoice2 — WER + High-Pitch(F0) Reward + LoRA
==================================================================
grpo_train_length_lora.py의 변형:
  - Length reward 대신 F0(pitch) reward 사용 (높을수록 reward↑)
  - pyworld.harvest로 voiced 구간 평균 F0(Hz) 추출 → 그룹 내 min-max 정규화
  - reward = α * wer_reward + (1-α) * f0_reward
  - 가설: High-pitch 방향으로 LLM token 시퀀스 선호도를 학습

주의:
  - flow_embedding이 화자 음색/기본 음역대를 고정하므로 프롬프트 화자의 natural F0
    범위 안에서만 변조 가능. 전혀 다른 음역(남→여)으로는 못 건너감.
  - 무성 프레임이 대부분이면 F0=0 → reward=0 (silence/발화 실패 페널티)

사용법:
  uv run train_code/en/grpo_train_high_lora.py --data sample_data/en/libritts_english_3k.txt \\
                                                   --alpha 0.8 --lora-rank 16

필수 패키지: pip install peft pyworld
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

import pyworld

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
    """
    import math
    from jiwer import wer as jiwer_wer
    if not hypothesis.strip():
        return float(1.0 - math.tanh(wer_scale * 1e6))  # 사실상 0
    return float(1.0 - math.tanh(wer_scale * jiwer_wer(reference, hypothesis)))


def compute_mean_f0(
    audio: np.ndarray,
    sample_rate: int,
    f0_min: float = 80.0,
    f0_max: float = 600.0,
    frame_period_ms: float = 10.0,
) -> Tuple[float, float]:
    """
    pyworld.harvest로 F0 추출 후 voiced 구간 평균 F0(Hz) 반환.

    Returns:
        (mean_f0_hz, voiced_ratio)
        - voiced 프레임이 하나도 없으면 (0.0, 0.0)
    """
    audio64 = np.ascontiguousarray(audio, dtype=np.float64)
    f0, _ = pyworld.harvest(
        audio64, sample_rate,
        f0_floor=f0_min, f0_ceil=f0_max,
        frame_period=frame_period_ms,
    )
    voiced = f0[f0 > 0]
    if len(voiced) == 0:
        return 0.0, 0.0
    return float(voiced.mean()), float(len(voiced) / len(f0))


def compute_f0_rewards_groupwise(f0_values: List[float]) -> List[float]:
    """
    그룹 내 min-max 정규화: 가장 높은 F0 → 1.0, 가장 낮은 → 0.0
    - F0=0(무성/실패)은 reward=0으로 고정 (normalization에 오염되지 않도록)
    - 모든 valid F0가 같거나 valid 샘플이 1개 이하면 0.5로 중립 처리
    """
    valid = [f for f in f0_values if f > 0]
    if len(valid) < 2 or max(valid) <= min(valid):
        return [0.5 if f > 0 else 0.0 for f in f0_values]
    lo, hi = min(valid), max(valid)
    return [(f - lo) / (hi - lo) if f > 0 else 0.0 for f in f0_values]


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

    # prefix = [SOS | prompt_text+text | task_id | prompt_speech]
    prefix     = torch.cat([sos_emb, text_emb, task_id_emb, prompt_sp_emb], dim=1)
    prefix_len = prefix.shape[1]

    # ── 2. 각 completion에 prefix를 붙여 시퀀스 구성 ──
    inputs  = []
    lengths = []
    for comp in completions:
        gen_emb  = llm.speech_embedding(comp.unsqueeze(0).to(device))
        full_inp = torch.cat([prefix, gen_emb], dim=1).squeeze(0)
        inputs.append(full_inp)
        lengths.append(full_inp.shape[0])

    # ── 3. 배치 텐서 구성 ──
    B, Lmax, D = len(inputs), max(lengths), prefix.shape[2]
    batched = torch.zeros(B, Lmax, D, dtype=prefix.dtype, device=device)
    for i, (inp, length) in enumerate(zip(inputs, lengths)):
        batched[i, :length] = inp
    lengths_tensor = torch.tensor(lengths, dtype=torch.int32, device=device)

    # ── 4. 한 번의 forward pass로 B개 시퀀스 처리 ──
    hidden, _ = llm.llm(batched, lengths_tensor)
    logits    = llm.llm_decoder(hidden)

    # ── 5. 각 completion의 토큰별 log prob 추출 ──
    result = []
    for i, comp in enumerate(completions):
        Lg          = comp.shape[0]
        gen_logits  = logits[i, prefix_len - 1: prefix_len + Lg - 1]
        log_probs   = gen_logits.log_softmax(dim=-1)
        token_logps = log_probs.gather(
            1, comp.long().to(device).unsqueeze(-1)
        ).squeeze(-1)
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
    gen_token_logps = torch.tensor(token_logps_list, dtype=torch.float32)
    return speech_tokens, gen_token_logps


@torch.inference_mode()
def tokens_to_audio(
    cosyvoice_model,
    speech_tokens: torch.Tensor,
    model_input: dict,
    device: torch.device,
) -> torch.Tensor:
    """음성 토큰 → waveform 변환 (flow + vocoder)."""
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


# ─── GRPO 손실 ────────────────────────────────────────────────────────────────

def grpo_loss_fn(
    token_logps:     List[torch.Tensor],
    ref_token_logps: List[torch.Tensor],
    old_token_logps: List[torch.Tensor],
    rewards:         torch.Tensor,
    group_size:      int,
    eps_clip:        float = 0.2,
    kl_coeff:        float = 0.01,
) -> Dict[str, torch.Tensor]:
    """
    GRPO loss = PPO-clip policy gradient (token-level) + unbiased KL penalty
    """
    device = token_logps[0].device
    n_prompts = len(rewards) // group_size

    cur_padded = pad_sequence(token_logps, batch_first=True, padding_value=0.0)
    ref_padded = pad_sequence(ref_token_logps, batch_first=True, padding_value=0.0).to(device)
    old_padded = pad_sequence(old_token_logps, batch_first=True, padding_value=0.0).to(device)

    lengths = torch.tensor([t.shape[0] for t in token_logps], device=device)
    mask = (torch.arange(cur_padded.shape[1], device=device).unsqueeze(0)
            < lengths.unsqueeze(1)).float()

    r = rewards.view(n_prompts, group_size)
    adv = (r - r.mean(dim=1, keepdim=True)) / (r.std(dim=1, keepdim=True) + 1e-8)
    adv = adv.view(-1).to(device)

    ratio      = torch.exp(cur_padded - old_padded)
    clip_ratio = ratio.clamp(1 - eps_clip, 1 + eps_clip)
    per_token_pg = -torch.min(ratio * adv.unsqueeze(1),
                               clip_ratio * adv.unsqueeze(1))
    token_counts = mask.sum(dim=1).clamp(min=1)
    pg_loss = ((per_token_pg * mask).sum(dim=1) / token_counts).mean()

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

    # ── 2. Gradient Checkpointing ──
    llm.llm.model.gradient_checkpointing_enable()
    logger.info("Gradient checkpointing 활성화")

    # ── 3. embed_tokens 참조 저장 (LoRA 적용 전) ──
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

    # ── 7. 초기 음성 샘플 생성 (풀에서 N명만 sampling) ──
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
                ref_chunks = []
                for j in cosyvoice.inference_zero_shot(
                    init_chunks[0], speaker["prompt_text"], speaker["prompt_wav"], stream=False
                ):
                    ref_chunks.append(j['tts_speech'])
                if ref_chunks:
                    ref_audio = torch.cat(ref_chunks, dim=-1)
                    ref_wav = ref_audio.squeeze().cpu().float().numpy()
                    ref_f0, _ = compute_mean_f0(ref_wav, cosyvoice.sample_rate)
                    all_init_logs.append(
                        wandb.Audio(ref_wav, sample_rate=cosyvoice.sample_rate,
                                    caption=f"ref ({gender}) | f0={ref_f0:.1f}Hz | {init_chunks[0]}")
                    )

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
                        f0_hz, _ = compute_mean_f0(wav_np, cosyvoice.sample_rate)
                        all_init_logs.append(
                            wandb.Audio(wav_np, sample_rate=cosyvoice.sample_rate,
                                        caption=f"grpo_{gender}_g{i} | f0={f0_hz:.1f}Hz | {init_chunks[0]}")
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

    for name, param in llm.named_parameters():
        if not name.startswith("llm.model."):
            param.requires_grad_(False)

    llm.llm.model.print_trainable_parameters()
    logger.info(
        f"LoRA 적용 완료: rank={args.lora_rank}, alpha={args.lora_alpha}, "
        f"target={args.lora_target_modules}"
    )
    logger.info("Reference model: LoRA disable_adapter 방식 사용")

    # ── 9. Optimizer (LoRA 파라미터만) ──
    trainable = [p for p in llm.parameters() if p.requires_grad]
    logger.info(f"학습 파라미터: {sum(p.numel() for p in trainable) / 1e6:.2f}M (LoRA only)")
    optimizer = AdamW(trainable, lr=args.lr, weight_decay=0.0)

    # ── 10. Validation 음성 준비 (학습 중 동일 텍스트로 step 간 비교) ──
    # 풀의 첫 화자 (speakers[0])로 고정 — 일관된 step 비교용 (deterministic)
    val_text_raw = args.val_text if args.val_text else sentences[0]
    val_text_chunk = None
    val_model_input = None
    val_speaker = speakers[0]
    try:
        val_chunks = list(cosyvoice.frontend.text_normalize(val_text_raw, split=True))
        if val_chunks:
            val_text_chunk = val_chunks[0]
            val_model_input = cosyvoice.frontend.frontend_zero_shot(
                val_text_chunk, val_speaker["prompt_text_normalized"], val_speaker["prompt_wav"],
                cosyvoice.sample_rate, ''
            )
            logger.info(f"Validation 텍스트 ({val_speaker['gender']}): {val_text_chunk}")
    except Exception as e:
        logger.warning(f"Validation 텍스트 준비 실패: {e}")

    global_step = 0

    # ── 10. 학습 루프 ──
    for epoch in range(args.epochs):
        np.random.shuffle(sentences)
        logger.info(f"=== Epoch {epoch + 1}/{args.epochs} ===")

        for batch_start in range(0, len(sentences), args.batch_size):
            batch_texts = sentences[batch_start: batch_start + args.batch_size]
            if not batch_texts:
                continue

            all_completions      = []
            all_gen_token_logps  = []
            all_rewards          = []   # combined
            all_wer_rewards      = []
            all_f0_rewards       = []
            all_wers             = []
            all_f0_hz            = []   # raw mean F0(Hz), 0 if unvoiced
            all_voiced_ratios    = []
            all_lengths          = []
            all_model_inputs     = []
            all_texts            = []

            # ── Step A: N개 completion 생성 ──
            llm.eval()
            for raw_text in batch_texts:
                # 무작위 화자 선택 (같은 텍스트의 G개 completion은 동일 화자 공유 → GRPO 그룹 일관성)
                speaker = sample_speaker(speakers, speaker_rng)

                try:
                    normalized_chunks = list(
                        cosyvoice.frontend.text_normalize(raw_text, split=True)
                    )
                    if not normalized_chunks:
                        continue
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
                    mels = []
                    wavs_16k = []
                    for i in valid_idx:
                        wav_np = audios[i].squeeze().numpy()
                        if cosyvoice.sample_rate != 16000:
                            wav_16k = torchaudio.functional.resample(
                                torch.from_numpy(wav_np).unsqueeze(0),
                                cosyvoice.sample_rate, 16000,
                            ).squeeze(0).numpy()
                        else:
                            wav_16k = wav_np
                        wavs_16k.append(wav_16k)
                        mel = whisper.log_mel_spectrogram(
                            whisper.pad_or_trim(wav_16k),
                            n_mels=asr_model.dims.n_mels,
                        )
                        mels.append(mel)

                    mel_batch = torch.stack(mels).to(asr_model.device)
                    decode_options = whisper.DecodingOptions(language=args.language)
                    decode_results = whisper.decode(asr_model, mel_batch, decode_options)
                    asr_results = [{"text": r.text} for r in decode_results]
                except Exception as e:
                    logger.warning(f"ASR 실패: {e}")
                    continue

                # ── Step D: WER reward + F0 reward 계산 ──
                from jiwer import wer as jiwer_wer
                wer_rewards_for_group = [0.0] * len(group_completions)
                wers_for_group = [1.0] * len(group_completions)
                for j, idx in enumerate(valid_idx):
                    hyp = asr_results[j]["text"].strip() if j < len(asr_results) else ""
                    wer_rewards_for_group[idx] = compute_wer_reward(text_chunk, hyp, args.wer_scale)
                    wers_for_group[idx] = jiwer_wer(text_chunk, hyp) if hyp.strip() else 1.0

                # F0 추출 (native sample_rate 그대로 사용)
                f0_hz_for_group = [0.0] * len(group_completions)
                voiced_ratio_for_group = [0.0] * len(group_completions)
                for idx in valid_idx:
                    try:
                        wav_np = audios[idx].squeeze().numpy()
                        f0_hz, voiced_ratio = compute_mean_f0(
                            wav_np, cosyvoice.sample_rate,
                            f0_min=args.f0_min, f0_max=args.f0_max,
                        )
                        f0_hz_for_group[idx] = f0_hz
                        voiced_ratio_for_group[idx] = voiced_ratio
                    except Exception as e:
                        logger.warning(f"F0 추출 실패: {e}")

                # F0 reward: 그룹 내 min-max 정규화 (높을수록 1)
                f0_rewards_for_group = compute_f0_rewards_groupwise(f0_hz_for_group)

                # 결합: reward = α * wer_reward + (1-α) * f0_reward
                alpha = args.alpha
                rewards_for_group = [
                    alpha * cr + (1 - alpha) * fr
                    for cr, fr in zip(wer_rewards_for_group, f0_rewards_for_group)
                ]

                logger.debug(
                    f"텍스트: {text_chunk[:20]}... | "
                    f"wer_r: {[f'{r:.3f}' for r in wer_rewards_for_group]} | "
                    f"f0_r: {[f'{r:.3f}' for r in f0_rewards_for_group]} | "
                    f"f0_hz: {[f'{f:.1f}' for f in f0_hz_for_group]} | "
                    f"combined: {[f'{r:.3f}' for r in rewards_for_group]}"
                )

                for comp, glp, rew, cr, fr, c, f0h, vr in zip(
                    group_completions, group_gen_logps, rewards_for_group,
                    wer_rewards_for_group, f0_rewards_for_group, wers_for_group,
                    f0_hz_for_group, voiced_ratio_for_group,
                ):
                    all_completions.append(comp)
                    all_gen_token_logps.append(glp)
                    all_rewards.append(rew)
                    all_wer_rewards.append(cr)
                    all_f0_rewards.append(fr)
                    all_wers.append(c)
                    all_f0_hz.append(f0h)
                    all_voiced_ratios.append(vr)
                    all_lengths.append(comp.shape[0])
                    all_model_inputs.append(model_input)
                    all_texts.append(text_chunk)

            if not all_completions:
                continue

            rewards = torch.tensor(all_rewards, device=device, dtype=torch.float32)

            # ── Reference log probs (LoRA adapter OFF) ──
            ref_token_logps_list = []
            with torch.no_grad():
                llm.llm.model.disable_adapter_layers()
                for start in range(0, len(all_completions), G):
                    group_comps = [c.clone() for c in all_completions[start: start + G]]
                    mi = all_model_inputs[start]
                    ref_lps = compute_log_probs_batched(llm, mi, group_comps, device, embed_tokens=_embed_tokens)
                    ref_token_logps_list.extend(ref_lps)
                llm.llm.model.enable_adapter_layers()

            # ── Step E-F: Inner loop ──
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
                current_lr = optimizer.param_groups[0]['lr']

                # voiced 프레임이 있는 샘플만 평균 F0 집계 (0 Hz에 희석되지 않게)
                voiced_f0 = [f for f in all_f0_hz if f > 0]
                mean_f0_hz = sum(voiced_f0) / len(voiced_f0) if voiced_f0 else 0.0

                log_dict = {
                    'loss/total':       metrics['loss'].item(),
                    'loss/policy gradient loss':  metrics['pg_loss'].item(),
                    'loss/kl':          metrics['kl_loss'].item(),
                    'reward/combined_mean':   metrics['mean_reward'].item(),
                    'reward/combined_std':    metrics['reward_std'].item(),
                    'reward/wer_mean':        sum(all_wer_rewards) / len(all_wer_rewards),
                    'reward/f0_mean':         sum(all_f0_rewards) / len(all_f0_rewards),
                    'reward/mean_abs_adv':    metrics['mean_adv'].item(),
                    'wer/mean':         sum(all_wers) / len(all_wers),
                    'f0/mean_hz':       mean_f0_hz,
                    'f0/voiced_ratio':  sum(all_voiced_ratios) / len(all_voiced_ratios),
                    'length/mean_tokens':     sum(all_lengths) / len(all_lengths),
                    'kl/mean':          metrics['kl'].item(),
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
                    f"f0_r={sum(all_f0_rewards) / len(all_f0_rewards):.4f} | "
                    f"wer={sum(all_wers) / len(all_wers):.4f} | "
                    f"f0={mean_f0_hz:.1f}Hz | "
                    f"grad={grad_norm.item():.4f}"
                )

            if global_step % args.save_every == 0:
                ckpt_path = output_dir / f"step_{global_step}"
                ckpt_path.mkdir(parents=True, exist_ok=True)
                llm.llm.model.save_pretrained(ckpt_path / "lora_adapter")
                logger.info(f"체크포인트 저장: {ckpt_path}")

            # ── N스텝마다 고정 validation 텍스트로 음성 생성 & wandb 로깅 ──
            # 동일 텍스트를 사용해 step 간 pitch 변화를 직접 비교할 수 있음
            if global_step % args.audio_log_every == 0 and val_model_input is not None:
                llm.eval()
                if args.val_random_speaker:
                    vs = val_speaker_rng.choice(speakers)
                    vmi = cosyvoice.frontend.frontend_zero_shot(
                        val_text_chunk, vs["prompt_text_normalized"], vs["prompt_wav"],
                        cosyvoice.sample_rate, '')
                elif args.val_speaker_id is not None:
                    vs = next((s for s in speakers if s["speaker_id"] == args.val_speaker_id), val_speaker)
                    vmi = cosyvoice.frontend.frontend_zero_shot(
                        val_text_chunk, vs["prompt_text_normalized"], vs["prompt_wav"],
                        cosyvoice.sample_rate, '')
                else:
                    vs, vmi = val_speaker, val_model_input
                audio_logs = []
                val_f0_list = []
                for i in range(G):
                    result = generate_one_completion(
                        llm, vmi, device, embed_tokens=_embed_tokens
                    )
                    if result is None:
                        continue
                    tokens, _ = result
                    try:
                        audio = tokens_to_audio(
                            cosyvoice_model, tokens, vmi, device
                        )
                    except Exception as e:
                        logger.warning(f"validation token2wav 실패: {e}")
                        continue
                    wav_np = audio.squeeze().cpu().float().numpy()
                    f0_hz, _ = compute_mean_f0(
                        wav_np, cosyvoice.sample_rate,
                        f0_min=args.f0_min, f0_max=args.f0_max,
                    )
                    val_f0_list.append(f0_hz)
                    audio_logs.append(
                        wandb.Audio(
                            wav_np, sample_rate=cosyvoice.sample_rate,
                            caption=f"step{global_step}_g{i} spk{vs['speaker_id']}({vs['gender']}) | f0={f0_hz:.1f}Hz | {val_text_chunk}"
                        )
                    )
                if audio_logs:
                    # 고정 key로 로깅 → wandb에서 step 슬라이더로 비교 가능
                    wandb.log({"audio/validation": audio_logs}, step=global_step)
                    voiced_f0 = [f for f in val_f0_list if f > 0]
                    mean_val_f0 = sum(voiced_f0) / len(voiced_f0) if voiced_f0 else 0.0
                    wandb.log({"f0/validation_mean_hz": mean_val_f0}, step=global_step)
                    logger.info(
                        f"step {global_step} validation 음성 {len(audio_logs)}개 기록 "
                        f"(spk={vs['speaker_id']}, mean f0 = {mean_val_f0:.1f}Hz)"
                    )

    # 최종 저장
    final_path = output_dir / "final"
    final_path.mkdir(parents=True, exist_ok=True)
    llm.llm.model.save_pretrained(final_path / "lora_adapter")
    logger.info(f"학습 완료. 최종 모델: {final_path}")
    wandb.finish()


# ─── 진입점 ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="CosyVoice2 GRPO Training (High-Pitch + LoRA)")

    # 모델
    parser.add_argument("--model-dir",  default="pretrained_models/CosyVoice2-0.5B")
    parser.add_argument("--asr-model",  default="large-v3")
    parser.add_argument("--asr-gpu",    type=int, default=1)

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
    parser.add_argument("--data", default="sample_data/en/libritts_english_3k.txt")
    parser.add_argument("--val-text", default=None,
                        help="Validation용 고정 텍스트 (None이면 데이터셋 첫 문장)")

    # LoRA 하이퍼파라미터
    parser.add_argument("--lora-rank",    type=int, default=16)
    parser.add_argument("--lora-alpha",   type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-target-modules", nargs="+",
                        default=["q_proj", "v_proj"])

    # GRPO 하이퍼파라미터
    parser.add_argument("--n-generations", type=int,   default=8,
                        help="프롬프트당 생성 수 G")
    parser.add_argument("--eps-clip",      type=float, default=0.2)
    parser.add_argument("--kl-coeff",      type=float, default=0.01)
    parser.add_argument("--wer-scale",     type=float, default=1.0,
                        help="WER reward 스케일: reward = 1 - tanh(wer_scale * WER)")
    parser.add_argument("--alpha",         type=float, default=0.5,
                        help="WER reward 가중치 α: reward = α*wer + (1-α)*f0")
    parser.add_argument("--ppo-epochs",    type=int,   default=2)

    # F0 하이퍼파라미터
    parser.add_argument("--f0-min", type=float, default=80.0,
                        help="pyworld harvest F0 floor (Hz)")
    parser.add_argument("--f0-max", type=float, default=600.0,
                        help="pyworld harvest F0 ceil (Hz)")

    # 학습
    parser.add_argument("--batch-size",     type=int,   default=4)
    parser.add_argument("--epochs",         type=int,   default=1)
    parser.add_argument("--lr",             type=float, default=1e-5)
    parser.add_argument("--max-grad-norm",  type=float, default=1.0)

    # 출력 / 로깅
    parser.add_argument("--output-dir",      default="checkpoints/en/high_lora")
    parser.add_argument("--log-every",        type=int, default=1)
    parser.add_argument("--save-every",       type=int, default=50)
    parser.add_argument("--audio-log-every",  type=int, default=50)
    parser.add_argument("--val-speaker-id", type=int, default=None,
                        help="검증용 고정 화자 id (None이면 풀 첫 화자)")
    parser.add_argument("--val-random-speaker", action="store_true",
                        help="검증 때 화자를 매 step 새로 무작위 선택 (텍스트는 항상 고정). --val-speaker-id보다 우선")

    # wandb
    parser.add_argument("--wandb-project",   default="cosyvoice2-grpo-high-lora-en")
    parser.add_argument("--wandb-run-name",  default=None)

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
