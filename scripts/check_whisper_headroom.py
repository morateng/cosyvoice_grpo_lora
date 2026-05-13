"""
Whisper headroom 체크
======================
질문: 같은 prompt+텍스트로 G개 음성을 생성하면, token sampling 차이만으로
      whisper-ness(voicing_ratio 등)가 얼마나 흩어지는가?
  - 흩어지면 → token 선택이 phonation을 바꿈 → GRPO가 밀 수 있음 → whisper LoRA 학습 가능
  - 다 뭉쳐있으면 → token 차원에서 phonation 못 바꿈 → whisper는 순전히 prompt/flow 효과
                   → reward 모델 만들어도 LoRA 학습 신호 없음 (eval metric 용으로만)

baseline 모델(LoRA 없음)로:
  {whisper prompt, modal prompt} × {텍스트 N개} × G generations
  → 각 generation의 voicing_ratio / hf-lf / rms_db 측정 → spread(std, range) 보고

GPU 1대, ASR 불필요.

사용법:
  uv run scripts/check_whisper_headroom.py \\
    --whisper-prompt-wav asset/whisper_prompt.wav \\
    --whisper-prompt-text "Monday, there's gonna be haze, but Tuesday, look for thunderstorms."
"""

import os
import sys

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

import numpy as np
import torch
import torchaudio
import soundfile as sf
import pyworld
import librosa

from cosyvoice.cli.cosyvoice import AutoModel

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


DEFAULT_TEXTS = [
    "The morning light fell softly across the quiet room as she opened the window.",
    "I never expected to find anything here, but I kept looking anyway.",
    "Please remember to close the door quietly when you leave tonight.",
]


# ─── 지표 ────────────────────────────────────────────────────────────────────

def to_mono_16k(wav: np.ndarray, sr: int):
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    wav = wav.astype(np.float32)
    if sr != 16000:
        wav = torchaudio.functional.resample(torch.from_numpy(wav).unsqueeze(0), sr, 16000).squeeze(0).numpy()
        sr = 16000
    return wav, sr


def rms_db(wav, eps=1e-10):
    if wav.size == 0:
        return -100.0
    r = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)))
    return -100.0 if r < eps else 20.0 * np.log10(r)


def voicing_ratio(wav, sr, f0_min=60.0, f0_max=600.0):
    audio64 = np.ascontiguousarray(wav, dtype=np.float64)
    f0, _ = pyworld.harvest(audio64, sr, f0_floor=f0_min, f0_ceil=f0_max, frame_period=10.0)
    if len(f0) == 0:
        return 0.0
    return float((f0 > 0).sum() / len(f0))


def hf_lf_ratio(wav, sr, cutoff=2000.0):
    S = np.abs(librosa.stft(wav, n_fft=1024, hop_length=256)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    lf = S[freqs < cutoff].sum()
    hf = S[freqs >= cutoff].sum()
    return float(hf / (lf + 1e-10))


def metrics_of(wav, sr):
    w16, sr16 = to_mono_16k(wav, sr)
    return {
        "voicing_ratio": voicing_ratio(w16, sr16),
        "hf_lf": hf_lf_ratio(w16, sr16),
        "rms_db": rms_db(w16),
    }


# ─── 생성 ────────────────────────────────────────────────────────────────────

@torch.inference_mode()
def generate_one(llm, model_input, device, embed_tokens, sampling=25,
                 max_token_text_ratio=20, min_token_text_ratio=2) -> Optional[torch.Tensor]:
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

    tokens, cache = [], None
    for i in range(max_len):
        y_pred, cache = llm.llm.forward_one_step(
            lm_input,
            masks=torch.tril(torch.ones((1, lm_input.shape[1], lm_input.shape[1]), device=device)).to(torch.bool),
            cache=cache,
        )
        logp = llm.llm_decoder(y_pred[:, -1]).log_softmax(dim=-1)
        top_id = llm.sampling_ids(logp.squeeze(0), tokens, sampling, ignore_eos=(i < min_len))
        if top_id in llm.stop_token_ids:
            break
        tokens.append(top_id)
        lm_input = llm.speech_embedding.weight[top_id].reshape(1, 1, -1)
    if not tokens:
        return None
    return torch.tensor(tokens, dtype=torch.int32, device=device)


@torch.inference_mode()
def tokens_to_audio(cm, speech_tokens, model_input, device):
    token = speech_tokens.unsqueeze(0).to(device, dtype=torch.int32)
    token_len = torch.tensor([speech_tokens.shape[0]], dtype=torch.int32, device=device)
    with torch.cuda.amp.autocast(cm.fp16):
        tts_mel, _ = cm.flow.inference(
            token=token, token_len=token_len,
            prompt_token=model_input['flow_prompt_speech_token'].to(device, dtype=torch.int32),
            prompt_token_len=model_input['flow_prompt_speech_token_len'].to(device),
            prompt_feat=model_input['prompt_speech_feat'].to(device),
            prompt_feat_len=model_input['prompt_speech_feat_len'].to(device),
            embedding=model_input['flow_embedding'].to(device),
            streaming=False, finalize=True,
        )
    audio, _ = cm.hift.inference(speech_feat=tts_mel, cache_source=torch.zeros(1, 1, 0, device=device))
    return audio.cpu()


# ─── 메인 ────────────────────────────────────────────────────────────────────

def summarize(values):
    a = np.array(values, dtype=np.float64)
    return dict(mean=float(a.mean()), std=float(a.std()), min=float(a.min()),
                max=float(a.max()), range=float(a.max() - a.min()))


def run_block(cosyvoice, llm, cm, device, embed_tokens, prompt_text_norm, prompt_wav,
              texts, G, sampling, out_dir, tag):
    """한 prompt에 대해 텍스트 N개 × G generation → 지표 수집. (per-text spread, aggregate) 반환."""
    os.makedirs(out_dir, exist_ok=True)
    per_text = []
    all_vr, all_hf, all_rms = [], [], []
    for ti, raw_text in enumerate(texts):
        chunks = list(cosyvoice.frontend.text_normalize(raw_text, split=True))
        if not chunks:
            continue
        text_chunk = chunks[0]
        model_input = cosyvoice.frontend.frontend_zero_shot(
            text_chunk, prompt_text_norm, prompt_wav, cosyvoice.sample_rate, ''
        )
        vrs, hfs, rmss = [], [], []
        for g in range(G):
            tk = generate_one(llm, model_input, device, embed_tokens, sampling=sampling)
            if tk is None:
                logger.warning(f"[{tag}] text{ti} g{g} 생성 실패")
                continue
            audio = tokens_to_audio(cm, tk, model_input, device)
            wav = audio.squeeze().cpu().float().numpy()
            sf.write(os.path.join(out_dir, f"{tag}_t{ti}_g{g}.wav"), wav, cosyvoice.sample_rate)
            m = metrics_of(wav, cosyvoice.sample_rate)
            vrs.append(m["voicing_ratio"]); hfs.append(m["hf_lf"]); rmss.append(m["rms_db"])
        if not vrs:
            continue
        per_text.append({
            "text": text_chunk[:50],
            "n": len(vrs),
            "voicing": summarize(vrs), "hf_lf": summarize(hfs), "rms_db": summarize(rmss),
            "voicing_vals": [round(v, 3) for v in vrs],
        })
        all_vr += vrs; all_hf += hfs; all_rms += rmss
        logger.info(f"[{tag}] text{ti} '{text_chunk[:40]}...': "
                    f"voicing {summarize(vrs)['min']:.3f}~{summarize(vrs)['max']:.3f} "
                    f"(std {summarize(vrs)['std']:.3f}) | vals={[round(v,2) for v in vrs]}")
    agg = None
    if all_vr:
        agg = {"voicing": summarize(all_vr), "hf_lf": summarize(all_hf), "rms_db": summarize(all_rms),
               "n_total": len(all_vr)}
    return per_text, agg


def main():
    parser = argparse.ArgumentParser(description="Whisper headroom 체크 (token sampling이 phonation을 바꾸는가)")
    parser.add_argument("--whisper-prompt-wav", required=True)
    parser.add_argument("--whisper-prompt-text", required=True)
    parser.add_argument("--modal-prompt-wav", default="asset/zero_shot_prompt.wav")
    parser.add_argument("--modal-prompt-text", default="希望你以后能够做的比我还好呦。")
    parser.add_argument("--texts", nargs="+", default=None)
    parser.add_argument("--n-generations", type=int, default=8)
    parser.add_argument("--sampling", type=int, default=25)
    parser.add_argument("--model-dir", default="pretrained_models/CosyVoice2-0.5B")
    parser.add_argument("--output-dir", default="inference_outputs/whisper_headroom_check")
    args = parser.parse_args()

    texts = args.texts if args.texts else DEFAULT_TEXTS
    G = args.n_generations
    logger.info(f"텍스트 {len(texts)}개 × G={G} × prompt 2종")

    logger.info("CosyVoice2 로딩 (baseline, LoRA 없음)...")
    cosyvoice = AutoModel(model_dir=args.model_dir)
    cm = cosyvoice.model
    device = cm.device
    llm = cm.llm
    embed_tokens = llm.llm.model.model.embed_tokens
    llm.eval()

    wp_norm = cosyvoice.frontend.text_normalize(args.whisper_prompt_text, split=False)
    mp_norm = cosyvoice.frontend.text_normalize(args.modal_prompt_text, split=False)

    logger.info("=== whisper prompt 로 G generations ===")
    wp_per_text, wp_agg = run_block(cosyvoice, llm, cm, device, embed_tokens, wp_norm,
                                     args.whisper_prompt_wav, texts, G, args.sampling,
                                     args.output_dir, "whisper")
    logger.info("=== modal prompt 로 G generations ===")
    mp_per_text, mp_agg = run_block(cosyvoice, llm, cm, device, embed_tokens, mp_norm,
                                     args.modal_prompt_wav, texts, G, args.sampling,
                                     args.output_dir, "modal")

    # ── 리포트 ──
    def fmt_agg(name, agg):
        if agg is None:
            return f"  {name:<22} | (생성 실패)"
        v, h, r = agg["voicing"], agg["hf_lf"], agg["rms_db"]
        return (f"  {name:<22} | voicing: mean={v['mean']:.3f} std={v['std']:.3f} "
                f"range=[{v['min']:.3f},{v['max']:.3f}] | hf/lf std={h['std']:.3f} | "
                f"rms std={r['std']:.2f}dB | n={agg['n_total']}")

    print("\n" + "=" * 120)
    print("WHISPER HEADROOM 체크 결과 (G generation 간 분산 = token sampling이 만든 차이)")
    print("=" * 120)
    print(fmt_agg("whisper prompt", wp_agg))
    print(fmt_agg("modal prompt",   mp_agg))
    print("-" * 120)
    print("  per-text voicing_ratio 값들:")
    for tag, blk in (("whisper", wp_per_text), ("modal", mp_per_text)):
        for pt in blk:
            print(f"    [{tag}] '{pt['text']}...': {pt['voicing_vals']}  (std={pt['voicing']['std']:.3f})")
    print("=" * 120)

    # ── 판정 ──
    print("\n해석:")
    print("  voicing_ratio std/range가 G generation 간에 큰가? (token sampling이 phonation을 바꾸는가)")
    VR_STD_THR = 0.04   # 경험적 임계 (0~1 스케일)
    VR_RANGE_THR = 0.12

    def verdict(name, agg):
        if agg is None:
            print(f"  - {name}: 생성 실패 → 판정 불가")
            return
        v = agg["voicing"]
        has_room = v["std"] >= VR_STD_THR or v["range"] >= VR_RANGE_THR
        tag = "HEADROOM 있음 ✅" if has_room else "headroom 거의 없음 ⚠️"
        print(f"  - {name}: voicing std={v['std']:.3f}, range={v['range']:.3f} → {tag}")

    verdict("whisper prompt", wp_agg)
    verdict("modal prompt",   mp_agg)

    print("\n결론 가이드:")
    print("  - modal prompt 에서 HEADROOM 있음 → 사용자 목표('modal prompt + LoRA → whisper') 실현 가능")
    print("    → whisper LoRA 학습 진행 (acoustic 합성 reward 또는 WavLM classifier)")
    print("  - modal 에선 없고 whisper prompt 에서만 있음 → 'whisper prompt 필수, LoRA는 더 깊게' 로 framing")
    print("  - 둘 다 없음 → whisper는 순전히 prompt/flow 효과 → reward 모델은 eval metric 용으로만, ")
    print("    LoRA 학습은 무의미 (flow conditioning 수정 등 더 큰 작업 필요)")
    print(f"\n  생성된 wav: {args.output_dir}/  (직접 들어보고 generation 간 차이 체감도 병행)")


if __name__ == "__main__":
    main()
