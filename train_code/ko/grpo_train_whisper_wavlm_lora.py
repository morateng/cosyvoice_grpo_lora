"""
GRPO Training for CosyVoice2 — Whisper "닮음"(WavLM) Reward + LoRA  (PoC)
=========================================================================
아이디어: **같은 화자**의 whisper prompt로 만든 음성을, 같은 화자의 normal(평범한)
prompt로 만든 G개 음성이 "따라가게" 한다.  whisper-prompt 음성은 학습 대상이 아니라
**그 텍스트의 reference**일 뿐.

매 텍스트 T마다:
  1. (LoRA OFF = base 모델로) whisper prompt + T → 음성 생성 → WavLM 임베딩 평균 = ref_emb
     · LoRA OFF인 이유: 목표(ref)가 학습 중 흔들리면 안 됨.
     · 같은 화자 + 같은 텍스트라 ref_emb 와 G개 음성 임베딩의 차이는 거의 **phonation(발성모드)** 뿐
       → 한 클립에 raw cosine을 재도 화자·내용 confound가 작음 (PoC에서 방향벡터 없이 가는 근거).
  2. (LoRA ON) normal prompt + T → G개 음성 생성  ← 학습 대상
  3. ASR 전사 → asr_reward (hinge)
  4. 각 G개: style_score_i = cos( WavLM(y_i),  ref_emb )   (옵션 --subtract-prompt-baseline 시
        cos( WavLM(y_i) - WavLM(prompt_wav),  ref_emb - WavLM(prompt_wav) ) — 화자 baseline 제거)
     → 그룹 내 min-max 정규화 → GRPO advantage
  5. reward = α * asr_reward + (1-α) * style_reward,   GRPO는 normal-prompt G개에만 적용

전제 (중요): `--prompt-wav`(normal)와 `--whisper-prompt-wav`(whisper)는 **같은 화자**여야 함.
  지금 `asset/expresso_whisper/`엔 ex01 whisper 클립만 있음 → ex01 normal 클립을 먼저 받아야 함:
    uv run scripts/fetch_expresso_whisper_prompt.py --styles whisper,default --speakers ex01 --num 3
  그 다음 `--prompt-wav asset/expresso_whisper/ex01_default_XXXXX.wav --prompt-text "<manifest 전사>"`.

핵심 관찰 대상: whisper/cos_to_ref, whisper/voicing_ratio 가 학습 중 실제로 움직이나?
  안 움직이면 → frozen flow가 normal prompt_feat에 묶여 modal-whisper 불가 신호.

사용법 (전제: ex01 normal 클립 받아둔 상태):
  uv run train_code/ko/grpo_train_whisper_wavlm_lora.py \\
      --data sample_data/en/libritts_english_3k.txt --asr-language en --asr-metric wer \\
      --prompt-wav asset/expresso_whisper/ex01_default_XXXXX.wav --prompt-text "<...>" \\
      --whisper-prompt-wav asset/whisper_prompt.wav \\
      --whisper-prompt-text "Monday, there's gonna be haze, but Tuesday, look for thunderstorms." \\
      --alpha 0.3 --asr-hinge 0.3

필수 패키지: pip install peft transformers librosa pyworld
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


# ─── 진단용 음향 특징 (reward 아님, 로깅만) ──────────────────────────────────

def compute_voicing_ratio(audio: np.ndarray, sr: int) -> float:
    if audio.size == 0:
        return 0.0
    import pyworld as pw
    x = audio.astype(np.float64)
    f0, t = pw.dio(x, sr, frame_period=10.0)
    f0 = pw.stonemask(x, f0, t, sr)
    return float((f0 > 0).mean()) if f0.size else 0.0


def compute_spectral_flatness(audio: np.ndarray, sr: int) -> float:
    if audio.size == 0:
        return 0.0
    import librosa
    return float(np.mean(librosa.feature.spectral_flatness(y=audio.astype(np.float32))))


def compute_rms_db(audio: np.ndarray, eps: float = 1e-10) -> float:
    if audio.size == 0:
        return -100.0
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    return 20.0 * np.log10(rms) if rms >= eps else -100.0


def _minmax_norm(values: List[float], invert: bool = False) -> List[float]:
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


# ─── WavLM 임베더 ────────────────────────────────────────────────────────────

class WavLMEmbedder:
    def __init__(self, model_name: str, device: str):
        from transformers import AutoFeatureExtractor, WavLMModel
        logger.info(f"WavLM 로딩: {model_name} (device={device})")
        self.device = device
        self.fe = AutoFeatureExtractor.from_pretrained(model_name)
        self.model = WavLMModel.from_pretrained(model_name).to(device).eval()

    @torch.inference_mode()
    def embed_wav16k(self, wav16k: np.ndarray) -> torch.Tensor:
        inputs = self.fe(wav16k, sampling_rate=16000, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        out = self.model(**inputs).last_hidden_state  # (1, T, D)
        return out.mean(dim=1).squeeze(0).float()

    def embed_native(self, audio_native: np.ndarray, sr: int) -> torch.Tensor:
        if audio_native.size == 0:
            return torch.zeros(self.model.config.hidden_size, device=self.device)
        wav = torch.from_numpy(audio_native.astype(np.float32))
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)
        return self.embed_wav16k(wav.numpy())

    def embed_file(self, path: str) -> torch.Tensor:
        wav, sr = torchaudio.load(path)
        wav = wav.mean(dim=0)
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)
        return self.embed_wav16k(wav.numpy())


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.dot(a / (a.norm() + 1e-8), b / (b.norm() + 1e-8)))


# ─── ASR reward ──────────────────────────────────────────────────────────────

def compute_asr_reward(reference: str, hypothesis: str, metric: str,
                       scale: float, hinge: float) -> Tuple[float, float]:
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


# ─── reference 임베딩 생성 (LoRA OFF, 같은 텍스트, whisper prompt) ────────────

@torch.inference_mode()
def make_ref_emb(llm, cosyvoice_model, whisper_model_input, device, embed_tokens,
                 wavlm: WavLMEmbedder, sr: int, n_ref: int):
    """LoRA 비활성 상태에서 whisper prompt + 텍스트로 n_ref개 생성 → WavLM 임베딩 평균."""
    embs = []
    for _ in range(n_ref):
        result = generate_one_completion(llm, whisper_model_input, device, embed_tokens=embed_tokens)
        if result is None:
            continue
        tokens, _ = result
        try:
            audio = tokens_to_audio(cosyvoice_model, tokens, whisper_model_input, device)
        except Exception as e:
            logger.warning(f"ref token2wav 실패: {e}"); continue
        embs.append(wavlm.embed_native(audio.squeeze().numpy(), sr))
    if not embs:
        return None
    return torch.stack(embs, dim=0).mean(dim=0)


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

    wavlm = WavLMEmbedder(args.wavlm_model, device=f"cuda:{args.asr_gpu}")

    with open(args.data, 'r', encoding='utf-8') as f:
        sentences = [line.strip() for line in f if line.strip()]
    logger.info(f"학습 데이터: {len(sentences)}개 문장")
    output_dir = Path(args.output_dir); output_dir.mkdir(parents=True, exist_ok=True)

    wandb.init(project=args.wandb_project, name=args.wandb_run_name, config=vars(args))
    G = args.n_generations
    sr = cosyvoice.sample_rate

    norm_prompt_text = cosyvoice.frontend.text_normalize(args.prompt_text, split=False)
    norm_whisper_prompt_text = cosyvoice.frontend.text_normalize(args.whisper_prompt_text, split=False)

    # prompt baseline 임베딩 (옵션)
    prompt_baseline_emb = None
    if args.subtract_prompt_baseline:
        try:
            prompt_baseline_emb = wavlm.embed_file(args.prompt_wav)
        except Exception as e:
            logger.warning(f"prompt baseline 임베딩 실패 → baseline 빼기 비활성: {e}")
            args.subtract_prompt_baseline = False

    if args.prompt_wav == args.whisper_prompt_wav:
        logger.warning("--prompt-wav 와 --whisper-prompt-wav 가 같음. normal/whisper 짝을 다르게 줘야 함.")
    logger.warning("전제: --prompt-wav(normal) 와 --whisper-prompt-wav(whisper) 는 같은 화자여야 함 "
                   "(다르면 raw cosine이 화자 차이로 오염됨).")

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
    logger.info(f"Reward: wavlm cos_to_ref (subtract_baseline={args.subtract_prompt_baseline}, n_ref={args.n_ref}) "
                f"| α(asr)={args.alpha} | asr={args.asr_metric} hinge={args.asr_hinge}")

    trainable = [p for p in llm.parameters() if p.requires_grad]
    logger.info(f"학습 파라미터: {sum(p.numel() for p in trainable) / 1e6:.2f}M (LoRA only)")
    optimizer = AdamW(trainable, lr=args.lr, weight_decay=0.0)

    # validation
    val_text_raw = args.val_text if args.val_text else sentences[0]
    val_text_chunk, val_model_input, val_ref_emb = None, None, None
    try:
        val_chunks = list(cosyvoice.frontend.text_normalize(val_text_raw, split=True))
        if val_chunks:
            val_text_chunk = val_chunks[0]
            val_model_input = cosyvoice.frontend.frontend_zero_shot(
                val_text_chunk, norm_prompt_text, args.prompt_wav, sr, '')
            val_whisper_input = cosyvoice.frontend.frontend_zero_shot(
                val_text_chunk, norm_whisper_prompt_text, args.whisper_prompt_wav, sr, '')
            llm.eval()
            llm.llm.model.disable_adapter_layers()
            val_ref_emb = make_ref_emb(llm, cosyvoice_model, val_whisper_input, device,
                                       _embed_tokens, wavlm, sr, args.n_ref)
            llm.llm.model.enable_adapter_layers()
            logger.info(f"Validation 텍스트: {val_text_chunk} (ref_emb {'준비' if val_ref_emb is not None else '실패'})")
    except Exception as e:
        logger.warning(f"Validation 준비 실패: {e}")

    def style_score(emb, ref_emb):
        if args.subtract_prompt_baseline and prompt_baseline_emb is not None:
            return _cos(emb - prompt_baseline_emb, ref_emb - prompt_baseline_emb)
        return _cos(emb, ref_emb)

    global_step = 0
    for epoch in range(args.epochs):
        np.random.shuffle(sentences)
        logger.info(f"=== Epoch {epoch + 1}/{args.epochs} ===")
        for batch_start in range(0, len(sentences), args.batch_size):
            batch_texts = sentences[batch_start: batch_start + args.batch_size]
            if not batch_texts:
                continue
            (all_completions, all_gen_token_logps, all_rewards, all_asr_rewards,
             all_style_rewards, all_cos, all_errs, all_voicing, all_flatness, all_rms_db,
             all_lengths, all_model_inputs, all_texts) = ([] for _ in range(13))

            for raw_text in batch_texts:
                try:
                    normalized_chunks = list(cosyvoice.frontend.text_normalize(raw_text, split=True))
                    if not normalized_chunks:
                        continue
                    text_chunk = normalized_chunks[0]
                    model_input = cosyvoice.frontend.frontend_zero_shot(
                        text_chunk, norm_prompt_text, args.prompt_wav, sr, '')
                    whisper_input = cosyvoice.frontend.frontend_zero_shot(
                        text_chunk, norm_whisper_prompt_text, args.whisper_prompt_wav, sr, '')
                except Exception as e:
                    logger.warning(f"텍스트 처리 실패 '{raw_text[:20]}...': {e}"); continue

                # 1) reference 임베딩 (LoRA OFF, whisper prompt, 같은 텍스트)
                llm.eval()
                llm.llm.model.disable_adapter_layers()
                ref_emb = make_ref_emb(llm, cosyvoice_model, whisper_input, device,
                                       _embed_tokens, wavlm, sr, args.n_ref)
                llm.llm.model.enable_adapter_layers()
                if ref_emb is None:
                    logger.warning("ref_emb 생성 실패 — 이 텍스트 스킵"); continue

                # 2) normal prompt 로 G개 생성 (LoRA ON)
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

                # 3) ASR
                try:
                    mels = []
                    for i in valid_idx:
                        wav_np = audios[i].squeeze().numpy()
                        wav_16k = (torchaudio.functional.resample(
                            torch.from_numpy(wav_np).unsqueeze(0), sr, 16000).squeeze(0).numpy()
                            if sr != 16000 else wav_np)
                        mels.append(whisper.log_mel_spectrogram(
                            whisper.pad_or_trim(wav_16k), n_mels=asr_model.dims.n_mels))
                    mel_batch = torch.stack(mels).to(asr_model.device)
                    decode_results = whisper.decode(
                        asr_model, mel_batch, whisper.DecodingOptions(language=args.asr_language))
                    asr_results = [r.text for r in decode_results]
                except Exception as e:
                    logger.warning(f"ASR 실패: {e}"); continue

                asr_r_g = [1.0 - math.tanh(args.asr_scale * 1e6)] * len(group_completions)
                err_g   = [1.0] * len(group_completions)
                for j, idx in enumerate(valid_idx):
                    hyp = asr_results[j].strip() if j < len(asr_results) else ""
                    asr_r_g[idx], err_g[idx] = compute_asr_reward(
                        text_chunk, hyp, args.asr_metric, args.asr_scale, args.asr_hinge)

                # 4) WavLM cos to ref + 진단 음향 특징
                cos_g  = [float('nan')] * len(group_completions)
                voic_g = [0.0] * len(group_completions)
                flat_g = [0.0] * len(group_completions)
                rms_g  = [-100.0] * len(group_completions)
                for idx in valid_idx:
                    try:
                        wav_np = audios[idx].squeeze().numpy()
                        emb = wavlm.embed_native(wav_np, sr)
                        cos_g[idx] = style_score(emb, ref_emb)
                        voic_g[idx] = compute_voicing_ratio(wav_np, sr)
                        flat_g[idx] = compute_spectral_flatness(wav_np, sr)
                        rms_g[idx]  = compute_rms_db(wav_np)
                    except Exception as e:
                        logger.warning(f"WavLM/음향 측정 실패: {e}")

                style_r_g = _minmax_norm(cos_g, invert=False)
                # 무음 가드
                style_r_g = [0.0 if rms_g[i] <= args.rms_floor_db else style_r_g[i]
                             for i in range(len(style_r_g))]
                alpha = args.alpha
                rewards_g = [alpha * a + (1 - alpha) * s for a, s in zip(asr_r_g, style_r_g)]

                for comp, glp, rew, ar, sr_, co, er, vo, fl, rm in zip(
                        group_completions, group_gen_logps, rewards_g, asr_r_g, style_r_g,
                        cos_g, err_g, voic_g, flat_g, rms_g):
                    all_completions.append(comp); all_gen_token_logps.append(glp)
                    all_rewards.append(rew); all_asr_rewards.append(ar); all_style_rewards.append(sr_)
                    all_cos.append(co); all_errs.append(er); all_voicing.append(vo)
                    all_flatness.append(fl); all_rms_db.append(rm)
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
                cos_vals  = [c for c in all_cos if math.isfinite(c)]
                mean_cos  = sum(cos_vals) / len(cos_vals) if cos_vals else float('nan')
                valid_db  = [d for d in all_rms_db if d > args.rms_floor_db]
                mean_rms  = sum(valid_db) / len(valid_db) if valid_db else args.rms_floor_db
                mean_voic = sum(all_voicing) / len(all_voicing)
                mean_flat = sum(all_flatness) / len(all_flatness)
                log_dict = {
                    'loss/total': metrics['loss'].item(), 'loss/pg': metrics['pg_loss'].item(),
                    'loss/kl': metrics['kl_loss'].item(),
                    'reward/combined_mean': metrics['mean_reward'].item(),
                    'reward/combined_std': metrics['reward_std'].item(),
                    'reward/asr_mean': sum(all_asr_rewards) / len(all_asr_rewards),
                    'reward/style_mean': sum(all_style_rewards) / len(all_style_rewards),
                    'reward/mean_abs_adv': metrics['mean_adv'].item(),
                    'whisper/cos_to_ref': mean_cos if math.isfinite(mean_cos) else 0.0,
                    'whisper/voicing_ratio': mean_voic, 'whisper/spectral_flatness': mean_flat,
                    'whisper/rms_db': mean_rms,
                    f'asr/{args.asr_metric}_mean': sum(all_errs) / len(all_errs),
                    'length/mean_tokens': sum(all_lengths) / len(all_lengths),
                    'kl/mean': metrics['kl'].item(), 'train/grad_norm': grad_norm.item(),
                    'train/lr': optimizer.param_groups[0]['lr'], 'train/epoch': epoch + 1,
                    'train/n_completions': len(all_completions),
                }
                wandb.log(log_dict, step=global_step)
                logger.info(
                    f"step={global_step:4d} | loss={metrics['loss'].item():.4f} | "
                    f"pg={metrics['pg_loss'].item():.4f} | kl={metrics['kl'].item():.4f} | "
                    f"asr_r={sum(all_asr_rewards)/len(all_asr_rewards):.3f} | "
                    f"style_r={sum(all_style_rewards)/len(all_style_rewards):.3f} | "
                    f"cos={mean_cos:.3f} | voic={mean_voic:.3f} | flat={mean_flat:.3f} | rms={mean_rms:.1f}dB | "
                    f"{args.asr_metric}={sum(all_errs)/len(all_errs):.3f} | grad={grad_norm.item():.4f}")

            if global_step % args.save_every == 0:
                ckpt_path = output_dir / f"step_{global_step}"; ckpt_path.mkdir(parents=True, exist_ok=True)
                llm.llm.model.save_pretrained(ckpt_path / "lora_adapter")
                logger.info(f"체크포인트 저장: {ckpt_path}")

            if global_step % args.audio_log_every == 0 and val_model_input is not None:
                llm.eval()
                audio_logs, v_voic, v_cos = [], [], []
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
                    vo = compute_voicing_ratio(wav_np, sr); rm = compute_rms_db(wav_np)
                    co = style_score(wavlm.embed_native(wav_np, sr), val_ref_emb) if val_ref_emb is not None else float('nan')
                    v_voic.append(vo)
                    if math.isfinite(co): v_cos.append(co)
                    cap = f"step{global_step}_g{i} | voic={vo:.3f} rms={rm:.1f}dB"
                    if math.isfinite(co): cap += f" cos={co:.3f}"
                    cap += f" | {val_text_chunk}"
                    audio_logs.append(wandb.Audio(wav_np, sample_rate=sr, caption=cap))
                if audio_logs:
                    vlog = {"audio/validation": audio_logs}
                    if v_voic: vlog['whisper/val_voicing_ratio'] = sum(v_voic) / len(v_voic)
                    if v_cos:  vlog['whisper/val_cos_to_ref'] = sum(v_cos) / len(v_cos)
                    wandb.log(vlog, step=global_step)
                    logger.info(f"step {global_step} validation 음성 {len(audio_logs)}개 기록"
                                + (f" (voic={sum(v_voic)/len(v_voic):.3f})" if v_voic else ""))

    final_path = output_dir / "final"; final_path.mkdir(parents=True, exist_ok=True)
    llm.llm.model.save_pretrained(final_path / "lora_adapter")
    logger.info(f"학습 완료. 최종 모델: {final_path}")
    wandb.finish()


def main():
    p = argparse.ArgumentParser(description="CosyVoice2 GRPO Training (Whisper WavLM-cos reward + LoRA, PoC)")
    p.add_argument("--model-dir", default="pretrained_models/CosyVoice2-0.5B")
    p.add_argument("--asr-model", default="large-v3")
    p.add_argument("--asr-gpu",   type=int, default=1)
    p.add_argument("--asr-language", default="en")
    p.add_argument("--asr-metric",   default="wer", choices=["cer", "wer"])
    p.add_argument("--asr-scale",    type=float, default=1.0)
    p.add_argument("--asr-hinge",    type=float, default=0.3,
                   help="이 값까지의 CER/WER는 벌점 없음 (속삭임 인식률 낮으므로 0.3 권장)")
    # 같은 화자: normal(생성) / whisper(reference)
    p.add_argument("--prompt-wav",  default="./asset/zero_shot_prompt.wav",
                   help="생성용 normal prompt. ★ whisper-prompt-wav 와 같은 화자여야 함 "
                        "(ex01 normal 클립 받은 뒤 asset/expresso_whisper/ex01_default_*.wav 로)")
    p.add_argument("--prompt-text", default="希望你以后能够做的比我还好呦。")
    p.add_argument("--whisper-prompt-wav", default="./asset/whisper_prompt.wav",
                   help="reference용 whisper prompt (= asset/expresso_whisper/ex01_whisper_00003.wav)")
    p.add_argument("--whisper-prompt-text",
                   default="Monday, there's gonna be haze, but Tuesday, look for thunderstorms.",
                   help="whisper-prompt-wav 의 전사 (manifest.json 참고)")
    p.add_argument("--data", default="sample_data/en/libritts_english_3k.txt")
    p.add_argument("--val-text", default=None)
    # reward
    p.add_argument("--alpha", type=float, default=0.3, help="asr reward 가중치 α: reward=α*asr+(1-α)*style")
    p.add_argument("--n-ref", type=int, default=1, help="텍스트마다 whisper prompt로 생성할 reference 음성 수 (평균)")
    p.add_argument("--subtract-prompt-baseline", action="store_true",
                   help="cos 계산 시 prompt_wav 임베딩을 빼서 화자 baseline 제거 (cos(emb-pb, ref-pb))")
    p.add_argument("--wavlm-model", default="microsoft/wavlm-base-plus")
    p.add_argument("--rms-floor-db", type=float, default=-50.0, help="이 이하 dB는 무음 → reward=0")
    # GRPO
    p.add_argument("--n-generations", type=int, default=8)
    p.add_argument("--eps-clip", type=float, default=0.2)
    p.add_argument("--kl-coeff", type=float, default=0.01)
    p.add_argument("--ppo-epochs", type=int, default=2)
    # LoRA
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-target-modules", nargs="+", default=["q_proj", "v_proj"])
    # 학습
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    # 출력 / 로깅
    p.add_argument("--output-dir", default="checkpoints/ko/grpo_whisper_wavlm_lora_output")
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--audio-log-every", type=int, default=50)
    p.add_argument("--wandb-project", default="cosyvoice2-grpo-whisper-wavlm-lora")
    p.add_argument("--wandb-run-name", default=None)
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
