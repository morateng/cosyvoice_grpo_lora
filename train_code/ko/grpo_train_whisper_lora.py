"""
GRPO Training for CosyVoice2 — Whisper(속삭임) Acoustic Reward + LoRA  (PoC)
============================================================================
grpo_train_low_energy_lora.py 구조를 그대로 따르되, reward를 "속삭임스러움"
음향 특징의 복합으로 교체.  목표: **modal(평범한) prompt audio로 생성한 음성**을
GRPO로 whisper 방향으로 끌고 갈 수 있는지 검증 (whisper 참조 음성 불필요).

style reward = 음향 상관물 3개의 그룹 내 정규화 가중합:
  · voicing_ratio  (성대 진동 프레임 비율)  ↓   pyworld     (압도적 1순위, w=0.5)
  · spectral_flatness (스펙트럼 평탄도)      ↑   librosa     (w=0.3)
  · rms_db (음량)                             ↓   (약한 보조)             (w=0.2)
가드:
  · voicing < voicing_sat (기본 0.15) → "충분히 속삭임"으로 보고 clamp (숨소리 noise 폭주 방지)
  · rms_db <= rms_floor_db → reward=0 (무음 해킹 방지)
한 클립에 묶지 않아 reward-hacking 위험 낮음.  ("닮음" 기반 = grpo_train_whisper_wavlm_lora.py)

reward = α * asr_reward + (1-α) * style_reward
  · asr_reward: Whisper large-v3 전사 → CER 또는 WER (`--asr-metric`)
  · ASR가 속삭임을 잘 못 알아들으므로 hinge(`--asr-hinge`, 예 0.2~0.3): 그 CER/WER까지는 봐줌
      asr_reward = 1 - tanh(scale * max(0, err - hinge))

주의 (CLAUDE.md "발성모드 축" 참고):
  - flow + vocoder는 frozen이고 prompt audio의 음향 특성에 강하게 의존.
    modal prompt로는 LLM이 무성 token을 내도 flow가 다시 modal로 렌더할 위험.
  - **핵심 관찰 대상**: voicing_ratio / spectral_flatness가 학습 중 실제로 움직이나?
    안 움직이면 → modal-prompt whisper 불가 신호.
  - 안전빵으로 whisper prompt 고정해서도 돌릴 수 있음:
    --prompt-wav asset/whisper_prompt.wav --prompt-text "<manifest의 전사>"

사용법:
  uv run train_code/ko/grpo_train_whisper_lora.py --alpha 0.3 --asr-hinge 0.2

필수 패키지: pip install peft pyworld librosa
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
import argparse
import math
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
import torchaudio
from torch.optim import AdamW
import wandb

from peft import get_peft_model, LoraConfig, TaskType

from cosyvoice.cli.cosyvoice import AutoModel

logger = logging.getLogger(__name__)


# ─── 음향 특징 (whisper 상관물) ───────────────────────────────────────────────

def compute_voicing_ratio(audio: np.ndarray, sr: int) -> float:
    """pyworld F0 → voiced 프레임 비율.  속삭임(무성 발성)은 0에 가까움."""
    if audio.size == 0:
        return 0.0
    import pyworld as pw
    x = audio.astype(np.float64)
    f0, t = pw.dio(x, sr, frame_period=10.0)
    f0 = pw.stonemask(x, f0, t, sr)
    if f0.size == 0:
        return 0.0
    return float((f0 > 0).mean())


def compute_spectral_flatness(audio: np.ndarray, sr: int) -> float:
    """스펙트럼 평탄도(geo mean / arith mean) 평균, [0,1].  속삭임은 noise가 많아 ↑."""
    if audio.size == 0:
        return 0.0
    import librosa
    sf = librosa.feature.spectral_flatness(y=audio.astype(np.float32))
    return float(np.mean(sf))


def compute_rms_db(audio: np.ndarray, eps: float = 1e-10) -> float:
    """Waveform RMS를 dB로.  무음은 -100 dB로 클램프."""
    if audio.size == 0:
        return -100.0
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    if rms < eps:
        return -100.0
    return 20.0 * np.log10(rms)


def _minmax_norm(values: List[float], invert: bool = False) -> List[float]:
    """그룹 내 min-max → [0,1].  invert=True면 작은 값이 1.0.  분산 0이면 0.5."""
    finite = [v for v in values if math.isfinite(v)]
    if len(finite) < 2 or max(finite) <= min(finite):
        return [0.5] * len(values)
    lo, hi = min(finite), max(finite)
    out = []
    for v in values:
        if not math.isfinite(v):
            out.append(0.0); continue
        n = (v - lo) / (hi - lo)
        out.append(1.0 - n if invert else n)
    return out


def compute_acoustic_whisper_rewards_groupwise(
    voicing: List[float], flatness: List[float], rms_db: List[float],
    rms_floor_db: float, w_voicing: float, w_flatness: float, w_rms: float,
    voicing_sat: float,
) -> List[float]:
    """
    - voicing: 낮을수록 ↑ (voicing_sat 이하는 clamp → 그 아래 차이로 점수 안 줌)
    - flatness: 높을수록 ↑
    - rms_db: 낮을수록 ↑ (보조)
    - rms_db <= rms_floor_db (무음) → reward 0
    """
    v_clamped = [max(v, voicing_sat) for v in voicing]
    v_r = _minmax_norm(v_clamped, invert=True)
    f_r = _minmax_norm(flatness, invert=False)
    r_r = _minmax_norm(rms_db, invert=True)
    wsum = w_voicing + w_flatness + w_rms
    out = []
    for i in range(len(voicing)):
        if rms_db[i] <= rms_floor_db:
            out.append(0.0); continue
        out.append(float((w_voicing * v_r[i] + w_flatness * f_r[i] + w_rms * r_r[i]) / wsum))
    return out


# ─── ASR reward ──────────────────────────────────────────────────────────────

def compute_asr_reward(reference: str, hypothesis: str, metric: str,
                       scale: float, hinge: float) -> Tuple[float, float]:
    """반환 (reward, err).  reward = 1 - tanh(scale * max(0, err - hinge))"""
    if not hypothesis.strip():
        return (float(1.0 - math.tanh(scale * 1e6)), 1.0)
    if metric == "wer":
        from jiwer import wer as _err
    else:
        from jiwer import cer as _err
    err = float(_err(reference, hypothesis))
    return (float(1.0 - math.tanh(scale * max(0.0, err - hinge))), err)


# ─── Log Prob / 생성 / token2wav / GRPO loss  (low_energy 동일) ───────────────

def compute_log_probs_batched(llm, model_input, completions, device, embed_tokens=None):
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
        prompt_sp_emb = torch.zeros(1, 0, llm.llm_input_size, dtype=text_emb.dtype, device=device)
    prefix     = torch.cat([sos_emb, text_emb, task_id_emb, prompt_sp_emb], dim=1)
    prefix_len = prefix.shape[1]
    inputs, lengths = [], []
    for comp in completions:
        gen_emb  = llm.speech_embedding(comp.unsqueeze(0).to(device))
        full_inp = torch.cat([prefix, gen_emb], dim=1).squeeze(0)
        inputs.append(full_inp); lengths.append(full_inp.shape[0])
    B, Lmax, D = len(inputs), max(lengths), prefix.shape[2]
    batched = torch.zeros(B, Lmax, D, dtype=prefix.dtype, device=device)
    for i, (inp, length) in enumerate(zip(inputs, lengths)):
        batched[i, :length] = inp
    lengths_tensor = torch.tensor(lengths, dtype=torch.int32, device=device)
    hidden, _ = llm.llm(batched, lengths_tensor)
    logits    = llm.llm_decoder(hidden)
    result = []
    for i, comp in enumerate(completions):
        Lg          = comp.shape[0]
        gen_logits  = logits[i, prefix_len - 1: prefix_len + Lg - 1]
        log_probs   = gen_logits.log_softmax(dim=-1)
        token_logps = log_probs.gather(1, comp.long().to(device).unsqueeze(-1)).squeeze(-1)
        result.append(token_logps)
    return result


@torch.inference_mode()
def generate_one_completion(llm, model_input, device, embed_tokens=None,
                            sampling: int = 25, max_token_text_ratio: float = 20,
                            min_token_text_ratio: float = 2):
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
        prompt_sp_emb = torch.zeros(1, 0, llm.llm_input_size, dtype=text_emb.dtype, device=device)
    lm_input = torch.cat([sos_emb, text_emb, task_id_emb, prompt_sp_emb], dim=1)
    net_text_len = model_input['text_len'].item()
    min_len = int(net_text_len * min_token_text_ratio)
    max_len = int(net_text_len * max_token_text_ratio)
    tokens, token_logps_list, cache = [], [], None
    for i in range(max_len):
        y_pred, cache = llm.llm.forward_one_step(
            lm_input,
            masks=torch.tril(torch.ones((1, lm_input.shape[1], lm_input.shape[1]),
                                        device=device)).to(torch.bool),
            cache=cache)
        logp   = llm.llm_decoder(y_pred[:, -1]).log_softmax(dim=-1)
        top_id = llm.sampling_ids(logp.squeeze(0), tokens, sampling, ignore_eos=(i < min_len))
        if top_id in llm.stop_token_ids:
            break
        tokens.append(top_id)
        token_logps_list.append(logp[0, top_id].item())
        lm_input = llm.speech_embedding.weight[top_id].reshape(1, 1, -1)
    if not tokens:
        return None
    return (torch.tensor(tokens, dtype=torch.int32, device=device),
            torch.tensor(token_logps_list, dtype=torch.float32))


@torch.inference_mode()
def tokens_to_audio(cosyvoice_model, speech_tokens, model_input, device):
    token     = speech_tokens.unsqueeze(0).to(device, dtype=torch.int32)
    token_len = torch.tensor([speech_tokens.shape[0]], dtype=torch.int32, device=device)
    with torch.cuda.amp.autocast(cosyvoice_model.fp16):
        tts_mel, _ = cosyvoice_model.flow.inference(
            token=token, token_len=token_len,
            prompt_token=model_input['flow_prompt_speech_token'].to(device, dtype=torch.int32),
            prompt_token_len=model_input['flow_prompt_speech_token_len'].to(device),
            prompt_feat=model_input['prompt_speech_feat'].to(device),
            prompt_feat_len=model_input['prompt_speech_feat_len'].to(device),
            embedding=model_input['flow_embedding'].to(device),
            streaming=False, finalize=True)
    audio, _ = cosyvoice_model.hift.inference(
        speech_feat=tts_mel, cache_source=torch.zeros(1, 1, 0, device=device))
    return audio.cpu()


def grpo_loss_fn(token_logps, ref_token_logps, old_token_logps, rewards,
                 group_size, eps_clip=0.2, kl_coeff=0.01):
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
    per_token_pg = -torch.min(ratio * adv.unsqueeze(1), clip_ratio * adv.unsqueeze(1))
    token_counts = mask.sum(dim=1).clamp(min=1)
    pg_loss = ((per_token_pg * mask).sum(dim=1) / token_counts).mean()
    per_token_kl = torch.exp(ref_padded - cur_padded) - (ref_padded - cur_padded) - 1
    kl      = ((per_token_kl * mask).sum(dim=1) / token_counts).mean()
    kl_loss = kl_coeff * kl
    return {'loss': pg_loss + kl_loss, 'pg_loss': pg_loss, 'kl_loss': kl_loss, 'kl': kl,
            'mean_reward': rewards.mean(), 'reward_std': rewards.std(), 'mean_adv': adv.abs().mean()}


def measure_audio(wav_np: np.ndarray, sr: int):
    """한 generation의 (voicing, flatness, rms_db) 측정."""
    return (compute_voicing_ratio(wav_np, sr), compute_spectral_flatness(wav_np, sr),
            compute_rms_db(wav_np))


# ─── 학습 루프 ───────────────────────────────────────────────────────────────

def train(args):
    logger.info("CosyVoice2 모델 로딩...")
    cosyvoice       = AutoModel(model_dir=args.model_dir)
    cosyvoice_model = cosyvoice.model
    device          = cosyvoice_model.device
    llm             = cosyvoice_model.llm
    llm.llm.model.gradient_checkpointing_enable()
    _embed_tokens = llm.llm.model.model.embed_tokens

    logger.info(f"Whisper ASR 로딩: {args.asr_model}")
    import whisper
    asr_model = whisper.load_model(args.asr_model, device=f"cuda:{args.asr_gpu}")

    with open(args.data, 'r', encoding='utf-8') as f:
        sentences = [line.strip() for line in f if line.strip()]
    logger.info(f"학습 데이터: {len(sentences)}개 문장")
    output_dir = Path(args.output_dir); output_dir.mkdir(parents=True, exist_ok=True)

    wandb.init(project=args.wandb_project, name=args.wandb_run_name, config=vars(args))
    G = args.n_generations
    normalized_prompt_text = cosyvoice.frontend.text_normalize(args.prompt_text, split=False)

    if not hasattr(torch, 'float8_e8m0fnu'):
        torch.float8_e8m0fnu = None
    lora_config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=args.lora_rank,
                             lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                             target_modules=args.lora_target_modules)
    llm.llm.model = get_peft_model(llm.llm.model, lora_config)
    for name, param in llm.named_parameters():
        if not name.startswith("llm.model."):
            param.requires_grad_(False)
    llm.llm.model.print_trainable_parameters()
    logger.info(f"LoRA: rank={args.lora_rank}, alpha={args.lora_alpha}, target={args.lora_target_modules}")
    logger.info(f"Reward: acoustic (w_voic={args.w_voicing}, w_flat={args.w_flatness}, w_rms={args.w_rms}, "
                f"voicing_sat={args.voicing_sat}) | α(asr)={args.alpha} | asr={args.asr_metric} hinge={args.asr_hinge}")

    trainable = [p for p in llm.parameters() if p.requires_grad]
    logger.info(f"학습 파라미터: {sum(p.numel() for p in trainable) / 1e6:.2f}M (LoRA only)")
    optimizer = AdamW(trainable, lr=args.lr, weight_decay=0.0)

    val_text_raw = args.val_text if args.val_text else sentences[0]
    val_text_chunk, val_model_input = None, None
    try:
        val_chunks = list(cosyvoice.frontend.text_normalize(val_text_raw, split=True))
        if val_chunks:
            val_text_chunk = val_chunks[0]
            val_model_input = cosyvoice.frontend.frontend_zero_shot(
                val_text_chunk, normalized_prompt_text, args.prompt_wav, cosyvoice.sample_rate, '')
            logger.info(f"Validation 텍스트: {val_text_chunk}")
    except Exception as e:
        logger.warning(f"Validation 텍스트 준비 실패: {e}")

    global_step = 0
    sr = cosyvoice.sample_rate

    for epoch in range(args.epochs):
        np.random.shuffle(sentences)
        logger.info(f"=== Epoch {epoch + 1}/{args.epochs} ===")
        for batch_start in range(0, len(sentences), args.batch_size):
            batch_texts = sentences[batch_start: batch_start + args.batch_size]
            if not batch_texts:
                continue
            (all_completions, all_gen_token_logps, all_rewards, all_asr_rewards,
             all_style_rewards, all_errs, all_voicing, all_flatness, all_rms_db,
             all_lengths, all_model_inputs, all_texts) = ([] for _ in range(12))

            llm.eval()
            for raw_text in batch_texts:
                try:
                    normalized_chunks = list(cosyvoice.frontend.text_normalize(raw_text, split=True))
                    if not normalized_chunks:
                        continue
                    text_chunk = normalized_chunks[0]
                    model_input = cosyvoice.frontend.frontend_zero_shot(
                        text_chunk, normalized_prompt_text, args.prompt_wav, sr, '')
                except Exception as e:
                    logger.warning(f"텍스트 처리 실패 '{raw_text[:20]}...': {e}"); continue

                group_completions, group_gen_logps = [], []
                for _ in range(G):
                    result = generate_one_completion(llm, model_input, device, embed_tokens=_embed_tokens)
                    if result is None:
                        continue
                    tokens, glp = result
                    group_completions.append(tokens); group_gen_logps.append(glp)
                if len(group_completions) < G:
                    continue

                audios = []
                for comp in group_completions:
                    try:
                        audios.append(tokens_to_audio(cosyvoice_model, comp, model_input, device))
                    except Exception as e:
                        logger.warning(f"token2wav 실패: {e}"); audios.append(None)
                valid_idx = [i for i, a in enumerate(audios) if a is not None]
                if not valid_idx:
                    continue

                # ASR 전사
                try:
                    mels = []
                    for i in valid_idx:
                        wav_np = audios[i].squeeze().numpy()
                        if sr != 16000:
                            wav_16k = torchaudio.functional.resample(
                                torch.from_numpy(wav_np).unsqueeze(0), sr, 16000).squeeze(0).numpy()
                        else:
                            wav_16k = wav_np
                        mels.append(whisper.log_mel_spectrogram(
                            whisper.pad_or_trim(wav_16k), n_mels=asr_model.dims.n_mels))
                    mel_batch = torch.stack(mels).to(asr_model.device)
                    decode_results = whisper.decode(
                        asr_model, mel_batch, whisper.DecodingOptions(language=args.asr_language))
                    asr_results = [r.text for r in decode_results]
                except Exception as e:
                    logger.warning(f"ASR 실패: {e}"); continue

                # reward 계산
                asr_r_g = [1.0 - math.tanh(args.asr_scale * 1e6)] * len(group_completions)
                err_g   = [1.0] * len(group_completions)
                for j, idx in enumerate(valid_idx):
                    hyp = asr_results[j].strip() if j < len(asr_results) else ""
                    asr_r_g[idx], err_g[idx] = compute_asr_reward(
                        text_chunk, hyp, args.asr_metric, args.asr_scale, args.asr_hinge)

                voic_g = [0.0] * len(group_completions)
                flat_g = [0.0] * len(group_completions)
                rms_g  = [-100.0] * len(group_completions)
                for idx in valid_idx:
                    try:
                        voic_g[idx], flat_g[idx], rms_g[idx] = measure_audio(audios[idx].squeeze().numpy(), sr)
                    except Exception as e:
                        logger.warning(f"음향 특징 추출 실패: {e}")

                style_r_g = compute_acoustic_whisper_rewards_groupwise(
                    voic_g, flat_g, rms_g, args.rms_floor_db,
                    args.w_voicing, args.w_flatness, args.w_rms, args.voicing_sat)
                alpha = args.alpha
                rewards_g = [alpha * a + (1 - alpha) * s for a, s in zip(asr_r_g, style_r_g)]

                for comp, glp, rew, ar, sr_, er, vo, fl, rm in zip(
                        group_completions, group_gen_logps, rewards_g, asr_r_g, style_r_g,
                        err_g, voic_g, flat_g, rms_g):
                    all_completions.append(comp); all_gen_token_logps.append(glp)
                    all_rewards.append(rew); all_asr_rewards.append(ar); all_style_rewards.append(sr_)
                    all_errs.append(er); all_voicing.append(vo); all_flatness.append(fl); all_rms_db.append(rm)
                    all_lengths.append(comp.shape[0]); all_model_inputs.append(model_input)
                    all_texts.append(text_chunk)

            if not all_completions:
                continue
            rewards = torch.tensor(all_rewards, device=device, dtype=torch.float32)

            ref_token_logps_list = []
            with torch.no_grad():
                llm.llm.model.disable_adapter_layers()
                for start in range(0, len(all_completions), G):
                    group_comps = [c.clone() for c in all_completions[start: start + G]]
                    ref_token_logps_list.extend(compute_log_probs_batched(
                        llm, all_model_inputs[start], group_comps, device, embed_tokens=_embed_tokens))
                llm.llm.model.enable_adapter_layers()

            for _mu in range(args.ppo_epochs):
                llm.train(); optimizer.zero_grad()
                token_logps_list = []
                for start in range(0, len(all_completions), G):
                    group_comps = [c.clone() for c in all_completions[start: start + G]]
                    token_logps_list.extend(compute_log_probs_batched(
                        llm, all_model_inputs[start], group_comps, device, embed_tokens=_embed_tokens))
                metrics = grpo_loss_fn(token_logps_list, ref_token_logps_list, all_gen_token_logps,
                                       rewards, G, eps_clip=args.eps_clip, kl_coeff=args.kl_coeff)
                metrics['loss'].backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
                optimizer.step()

            global_step += 1

            if global_step % args.log_every == 0:
                valid_db  = [d for d in all_rms_db if d > args.rms_floor_db]
                mean_rms  = sum(valid_db) / len(valid_db) if valid_db else args.rms_floor_db
                silence_r = 1.0 - len(valid_db) / max(len(all_rms_db), 1)
                mean_voic = sum(all_voicing) / len(all_voicing)
                mean_flat = sum(all_flatness) / len(all_flatness)
                wandb.log({
                    'loss/total': metrics['loss'].item(), 'loss/pg': metrics['pg_loss'].item(),
                    'loss/kl': metrics['kl_loss'].item(),
                    'reward/combined_mean': metrics['mean_reward'].item(),
                    'reward/combined_std': metrics['reward_std'].item(),
                    'reward/asr_mean': sum(all_asr_rewards) / len(all_asr_rewards),
                    'reward/style_mean': sum(all_style_rewards) / len(all_style_rewards),
                    'reward/mean_abs_adv': metrics['mean_adv'].item(),
                    'whisper/voicing_ratio': mean_voic, 'whisper/spectral_flatness': mean_flat,
                    'whisper/rms_db': mean_rms, 'whisper/silence_ratio': silence_r,
                    f'asr/{args.asr_metric}_mean': sum(all_errs) / len(all_errs),
                    'length/mean_tokens': sum(all_lengths) / len(all_lengths),
                    'kl/mean': metrics['kl'].item(), 'train/grad_norm': grad_norm.item(),
                    'train/lr': optimizer.param_groups[0]['lr'], 'train/epoch': epoch + 1,
                    'train/n_completions': len(all_completions),
                }, step=global_step)
                logger.info(
                    f"step={global_step:4d} | loss={metrics['loss'].item():.4f} | "
                    f"pg={metrics['pg_loss'].item():.4f} | kl={metrics['kl'].item():.4f} | "
                    f"asr_r={sum(all_asr_rewards)/len(all_asr_rewards):.3f} | "
                    f"style_r={sum(all_style_rewards)/len(all_style_rewards):.3f} | "
                    f"voic={mean_voic:.3f} | flat={mean_flat:.3f} | rms={mean_rms:.1f}dB | "
                    f"{args.asr_metric}={sum(all_errs)/len(all_errs):.3f} | sil={silence_r:.2f} | "
                    f"grad={grad_norm.item():.4f}")

            if global_step % args.save_every == 0:
                ckpt_path = output_dir / f"step_{global_step}"; ckpt_path.mkdir(parents=True, exist_ok=True)
                llm.llm.model.save_pretrained(ckpt_path / "lora_adapter")
                logger.info(f"체크포인트 저장: {ckpt_path}")

            if global_step % args.audio_log_every == 0 and val_model_input is not None:
                llm.eval()
                audio_logs, v_voic, v_flat = [], [], []
                for i in range(G):
                    result = generate_one_completion(llm, val_model_input, device, embed_tokens=_embed_tokens)
                    if result is None:
                        continue
                    tokens, _ = result
                    try:
                        audio = tokens_to_audio(cosyvoice_model, tokens, val_model_input, device)
                    except Exception as e:
                        logger.warning(f"validation token2wav 실패: {e}"); continue
                    wav_np = audio.squeeze().cpu().float().numpy()
                    vo, fl, rm = measure_audio(wav_np, sr)
                    v_voic.append(vo); v_flat.append(fl)
                    audio_logs.append(wandb.Audio(wav_np, sample_rate=sr,
                        caption=f"step{global_step}_g{i} | voic={vo:.3f} flat={fl:.3f} rms={rm:.1f}dB | {val_text_chunk}"))
                if audio_logs:
                    vlog = {"audio/validation": audio_logs}
                    if v_voic: vlog['whisper/val_voicing_ratio'] = sum(v_voic) / len(v_voic)
                    if v_flat: vlog['whisper/val_spectral_flatness'] = sum(v_flat) / len(v_flat)
                    wandb.log(vlog, step=global_step)
                    logger.info(f"step {global_step} validation 음성 {len(audio_logs)}개 기록"
                                + (f" (voic={sum(v_voic)/len(v_voic):.3f})" if v_voic else ""))

    final_path = output_dir / "final"; final_path.mkdir(parents=True, exist_ok=True)
    llm.llm.model.save_pretrained(final_path / "lora_adapter")
    logger.info(f"학습 완료. 최종 모델: {final_path}")
    wandb.finish()


def main():
    p = argparse.ArgumentParser(description="CosyVoice2 GRPO Training (Whisper acoustic reward + LoRA, PoC)")
    p.add_argument("--model-dir", default="pretrained_models/CosyVoice2-0.5B")
    p.add_argument("--asr-model", default="large-v3")
    p.add_argument("--asr-gpu",   type=int, default=1)
    p.add_argument("--asr-language", default="ko")
    p.add_argument("--asr-metric",   default="cer", choices=["cer", "wer"])
    p.add_argument("--asr-scale",    type=float, default=1.0)
    p.add_argument("--asr-hinge",    type=float, default=0.0,
                   help="이 값까지의 CER/WER는 벌점 없음(속삭임 인식률 낮으면 0.2~0.3 권장)")
    p.add_argument("--prompt-wav",  default="./asset/zero_shot_prompt.wav",
                   help="modal(평범한) prompt. whisper prompt 고정 실험 시 asset/whisper_prompt.wav")
    p.add_argument("--prompt-text", default="希望你以后能够做的比我还好呦。")
    p.add_argument("--data", default="sample_data/ko/emilia_korean_1k.txt")
    p.add_argument("--val-text", default=None)
    p.add_argument("--alpha", type=float, default=0.3, help="asr reward 가중치 α: reward=α*asr+(1-α)*style")
    p.add_argument("--w-voicing",  type=float, default=0.5)
    p.add_argument("--w-flatness", type=float, default=0.3)
    p.add_argument("--w-rms",      type=float, default=0.2)
    p.add_argument("--voicing-sat", type=float, default=0.15,
                   help="voicing이 이 이하면 '충분히 속삭임'으로 보고 더 안 내려가게 clamp")
    p.add_argument("--rms-floor-db", type=float, default=-50.0, help="이 이하 dB는 무음 → reward=0")
    p.add_argument("--n-generations", type=int, default=8)
    p.add_argument("--eps-clip", type=float, default=0.2)
    p.add_argument("--kl-coeff", type=float, default=0.01)
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-target-modules", nargs="+", default=["q_proj", "v_proj"])
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--output-dir", default="checkpoints/ko/grpo_whisper_lora_output")
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--audio-log-every", type=int, default=50)
    p.add_argument("--wandb-project", default="cosyvoice2-grpo-whisper-lora")
    p.add_argument("--wandb-run-name", default=None)
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
