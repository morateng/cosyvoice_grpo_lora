"""
Whisper prompt zero-shot feasibility test
==========================================
질문: CosyVoice2가 whispered prompt audio를 주면 출력에 whisper 특성을 보존하는가?
      (보존하면 → whisper LoRA / reward model 만들 가치 있음.
       안 하면 → frozen flow+vocoder가 phonation을 prompt 음향에 가둠 → token 차원 제어 불가)

동작:
  1. whisper prompt + (비교용) modal prompt 각각으로 동일 텍스트들을 zero-shot 합성
  2. 출력 waveform에서 whisper-ness 지표 측정:
       - voicing_ratio (pyworld F0>0 프레임 비율)  : whisper → 낮음 (핵심 지표)
       - mean_f0 (voiced 평균 F0)                  : whisper → ~0
       - rms_db                                    : whisper → 낮음
       - spectral_flatness (librosa)               : whisper → 높음 (noise-like)
       - spectral_centroid (librosa)               : whisper → 높음 (HF 쏠림)
       - hf_lf_ratio (>2kHz / <2kHz 에너지)        : whisper → 높음
       - hnr (parselmouth, 있으면)                 : whisper → 낮음
  3. prompt audio 자체의 지표도 측정 → "이상적 whisper" 레퍼런스로 비교
  4. 비교 표 + 간단한 판정 출력

준비물:
  --whisper-prompt-wav: 속삭이는 음성 4~8초 (직접 녹음하거나 wTIMIT 등에서 추출).
                        --whisper-prompt-text 에 그 발화 내용.

사용법:
  uv run scripts/test_whisper_prompt_zeroshot.py \\
    --whisper-prompt-wav asset/whisper_prompt.wav \\
    --whisper-prompt-text "this is a whispered sentence"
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

import numpy as np
import torch
import torchaudio
import soundfile as sf
import pyworld
import librosa

from cosyvoice.cli.cosyvoice import AutoModel

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

try:
    import parselmouth
    _HAS_PARSELMOUTH = True
except ImportError:
    _HAS_PARSELMOUTH = False


DEFAULT_TEXTS = [
    "The morning light fell softly across the quiet room.",
    "I never expected to find anything here, but I kept looking.",
    "Please remember to close the door when you leave tonight.",
]


# ─── 지표 ────────────────────────────────────────────────────────────────────

def to_mono_16k(wav: np.ndarray, sr: int) -> tuple:
    """mono float32, 16kHz로 변환."""
    if wav.ndim > 1:
        wav = wav.mean(axis=1) if wav.shape[1] < wav.shape[0] else wav.mean(axis=0)
    wav = wav.astype(np.float32)
    if sr != 16000:
        wav = torchaudio.functional.resample(
            torch.from_numpy(wav).unsqueeze(0), sr, 16000
        ).squeeze(0).numpy()
        sr = 16000
    return wav, sr


def rms_db(wav: np.ndarray, eps: float = 1e-10) -> float:
    if wav.size == 0:
        return -100.0
    r = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)))
    return -100.0 if r < eps else 20.0 * np.log10(r)


def voicing_stats(wav: np.ndarray, sr: int,
                  f0_min: float = 60.0, f0_max: float = 600.0) -> tuple:
    """(voiced_ratio, mean_voiced_f0). 무성/무음이면 (0.0, 0.0)."""
    audio64 = np.ascontiguousarray(wav, dtype=np.float64)
    f0, _ = pyworld.harvest(audio64, sr, f0_floor=f0_min, f0_ceil=f0_max, frame_period=10.0)
    voiced = f0[f0 > 0]
    if len(f0) == 0 or len(voiced) == 0:
        return 0.0, 0.0
    return float(len(voiced) / len(f0)), float(voiced.mean())


def spectral_stats(wav: np.ndarray, sr: int) -> tuple:
    """(spectral_flatness_mean, spectral_centroid_hz_mean, hf_lf_energy_ratio)."""
    S = np.abs(librosa.stft(wav, n_fft=1024, hop_length=256)) ** 2  # power spectrogram
    flat = float(librosa.feature.spectral_flatness(S=np.sqrt(S)).mean())
    cent = float(librosa.feature.spectral_centroid(S=np.sqrt(S), sr=sr).mean())
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    lf = S[freqs < 2000].sum()
    hf = S[freqs >= 2000].sum()
    hf_lf = float(hf / (lf + 1e-10))
    return flat, cent, hf_lf


def harmonics_to_noise(wav: np.ndarray, sr: int) -> float:
    """HNR (dB). parselmouth 없으면 NaN."""
    if not _HAS_PARSELMOUTH:
        return float('nan')
    try:
        snd = parselmouth.Sound(wav.astype(np.float64), sampling_frequency=sr)
        harm = snd.to_harmonicity_cc()
        vals = harm.values[harm.values != -200]  # -200 = undefined
        return float(vals.mean()) if len(vals) else float('nan')
    except Exception:
        return float('nan')


def compute_metrics(wav: np.ndarray, sr: int) -> dict:
    wav16, sr16 = to_mono_16k(wav, sr)
    vr, mf0 = voicing_stats(wav16, sr16)
    flat, cent, hf_lf = spectral_stats(wav16, sr16)
    return {
        "voicing_ratio":      vr,
        "mean_f0_hz":         mf0,
        "rms_db":             rms_db(wav16),
        "spectral_flatness":  flat,
        "spectral_centroid":  cent,
        "hf_lf_ratio":        hf_lf,
        "hnr_db":             harmonics_to_noise(wav16, sr16),
    }


def avg_metrics(metric_list: list) -> dict:
    keys = metric_list[0].keys()
    return {k: float(np.nanmean([m[k] for m in metric_list])) for k in keys}


# ─── 메인 ────────────────────────────────────────────────────────────────────

def synth_and_measure(cosyvoice, texts, prompt_text, prompt_wav, out_dir, tag):
    """각 텍스트를 zero-shot 합성 → 저장 → 지표. 평균 지표 반환."""
    os.makedirs(out_dir, exist_ok=True)
    per_text = []
    for i, text in enumerate(texts):
        chunks = []
        for j in cosyvoice.inference_zero_shot(text, prompt_text, prompt_wav, stream=False):
            chunks.append(j['tts_speech'])
        if not chunks:
            logger.warning(f"[{tag}] text {i} 합성 실패: {text[:40]}")
            continue
        audio = torch.cat(chunks, dim=-1).squeeze().cpu().float().numpy()
        path = os.path.join(out_dir, f"{tag}_{i:02d}.wav")
        sf.write(path, audio, cosyvoice.sample_rate)
        m = compute_metrics(audio, cosyvoice.sample_rate)
        per_text.append(m)
        logger.info(f"[{tag}] text {i}: voicing={m['voicing_ratio']:.2f} "
                    f"f0={m['mean_f0_hz']:.0f}Hz rms={m['rms_db']:.1f}dB "
                    f"flat={m['spectral_flatness']:.3f} hf/lf={m['hf_lf_ratio']:.2f} "
                    f"hnr={m['hnr_db']:.1f} → {path}")
    if not per_text:
        return None
    return avg_metrics(per_text)


def fmt_row(name, m):
    if m is None:
        return f"  {name:<24} | (합성 실패)"
    return (f"  {name:<24} | voicing={m['voicing_ratio']:.3f} | f0={m['mean_f0_hz']:6.1f}Hz | "
            f"rms={m['rms_db']:6.1f}dB | flat={m['spectral_flatness']:.3f} | "
            f"cent={m['spectral_centroid']:6.0f}Hz | hf/lf={m['hf_lf_ratio']:5.2f} | hnr={m['hnr_db']:5.1f}")


def main():
    parser = argparse.ArgumentParser(description="Whisper prompt zero-shot 보존 테스트")
    parser.add_argument("--whisper-prompt-wav", required=True,
                        help="속삭이는 음성 4~8초 wav")
    parser.add_argument("--whisper-prompt-text", required=True,
                        help="whisper prompt 발화 내용")
    parser.add_argument("--modal-prompt-wav", default="asset/zero_shot_prompt.wav",
                        help="비교용 modal prompt wav")
    parser.add_argument("--modal-prompt-text", default="希望你以后能够做的比我还好呦。",
                        help="modal prompt 발화 내용")
    parser.add_argument("--texts", nargs="+", default=None,
                        help="합성할 텍스트들 (미지정 시 기본 3문장)")
    parser.add_argument("--model-dir", default="pretrained_models/CosyVoice2-0.5B")
    parser.add_argument("--output-dir", default="inference_outputs/whisper_zeroshot_test")
    args = parser.parse_args()

    if not _HAS_PARSELMOUTH:
        logger.warning("parselmouth 미설치 — HNR은 NaN으로 표시됩니다 (pip install praat-parselmouth 하면 활성화)")

    texts = args.texts if args.texts else DEFAULT_TEXTS
    logger.info(f"합성 텍스트 {len(texts)}개")

    logger.info("CosyVoice2 로딩...")
    cosyvoice = AutoModel(model_dir=args.model_dir)

    # 0) prompt audio 자체의 지표 (레퍼런스)
    wp_wav, wp_sr = sf.read(args.whisper_prompt_wav)
    mp_wav, mp_sr = sf.read(args.modal_prompt_wav)
    m_whisper_prompt = compute_metrics(wp_wav, wp_sr)
    m_modal_prompt   = compute_metrics(mp_wav, mp_sr)

    # 1) whisper prompt로 합성
    logger.info("=== whisper prompt 로 합성 ===")
    m_whisper_out = synth_and_measure(cosyvoice, texts, args.whisper_prompt_text,
                                       args.whisper_prompt_wav, args.output_dir, "whisper_out")

    # 2) modal prompt로 합성 (비교 기준)
    logger.info("=== modal prompt 로 합성 (비교) ===")
    m_modal_out = synth_and_measure(cosyvoice, texts, args.modal_prompt_text,
                                     args.modal_prompt_wav, args.output_dir, "modal_out")

    # 3) 비교 표
    print("\n" + "=" * 130)
    print("WHISPER PROMPT ZERO-SHOT 보존 테스트 결과")
    print("=" * 130)
    print(fmt_row("[ref] whisper PROMPT",  m_whisper_prompt))
    print(fmt_row("[ref] modal   PROMPT",  m_modal_prompt))
    print("-" * 130)
    print(fmt_row("whisper prompt → OUT",  m_whisper_out))
    print(fmt_row("modal   prompt → OUT",  m_modal_out))
    print("=" * 130)

    # 4) 판정 (voicing_ratio 중심 — whisper의 가장 강한 신호)
    if m_whisper_out is None or m_modal_out is None:
        print("\n판정 불가: 합성 실패한 케이스가 있음.")
        return

    vr_wp   = m_whisper_prompt["voicing_ratio"]
    vr_mp   = m_modal_prompt["voicing_ratio"]
    vr_wout = m_whisper_out["voicing_ratio"]
    vr_mout = m_modal_out["voicing_ratio"]

    # whisper 출력이 modal 출력 대비 얼마나 voicing이 떨어졌나 + prompt 쪽으로 갔나
    print("\n해석:")
    print(f"  voicing_ratio:  whisper_prompt={vr_wp:.3f}  modal_prompt={vr_mp:.3f}  "
          f"| whisper_OUT={vr_wout:.3f}  modal_OUT={vr_mout:.3f}")
    drop = vr_mout - vr_wout
    print(f"  whisper 출력의 voicing 감소량 (modal_OUT 대비): {drop:+.3f}")
    print(f"  flatness:       whisper_OUT={m_whisper_out['spectral_flatness']:.3f}  "
          f"modal_OUT={m_modal_out['spectral_flatness']:.3f}  "
          f"(whisper_prompt={m_whisper_prompt['spectral_flatness']:.3f})")
    print(f"  hf/lf:          whisper_OUT={m_whisper_out['hf_lf_ratio']:.2f}  "
          f"modal_OUT={m_modal_out['hf_lf_ratio']:.2f}  "
          f"(whisper_prompt={m_whisper_prompt['hf_lf_ratio']:.2f})")
    print(f"  rms:            whisper_OUT={m_whisper_out['rms_db']:.1f}dB  "
          f"modal_OUT={m_modal_out['rms_db']:.1f}dB")

    print("\n결론 가이드:")
    print("  - whisper_OUT의 voicing_ratio가 modal_OUT보다 크게 낮고 (~0.3 이상 감소),")
    print("    flatness/hf-lf가 modal_OUT보다 높으며 whisper_PROMPT 쪽에 가까우면")
    print("    → vocoder가 whisper 음향을 일부 전달함 → whisper LoRA / reward model 진행할 가치 있음.")
    print("  - whisper_OUT이 modal_OUT과 거의 같으면")
    print("    → frozen flow+vocoder가 phonation을 prompt에 가둠 → token 차원 whisper 제어는 어려움.")
    print("    (이 경우: flow conditioning 검토하거나 'whisper-like prosody'로 범위 축소)")
    print(f"\n  생성된 wav: {args.output_dir}/  (직접 들어보고 판단도 병행)")


if __name__ == "__main__":
    main()
