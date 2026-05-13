"""
Seed-TTS-eval (영어) 드라이버 — WER + SpkSim
=============================================
seed-tts-eval test_en(1088 utt) 프로토콜로 우리 모델(baseline or +LoRA)을 평가.
표준 평가 모델: WER = Whisper-large-v3, SpkSim = WavLM-large fine-tuned (Seed-TTS 제공).

워크플로:
  1) `--meta`(seedtts_testset/en/meta.lst)의 1088 라인 파싱
  2) 각 라인 (`prompt_text`, `prompt_wav`, `target_text`) → CosyVoice2(+LoRA)로
     zero-shot 생성 → `<output_dir>/wavs/<utt_id>.wav` 저장 (이미 있으면 skip)
  3) `wav_res_ref_text` 파일 생성: `synth_wav | prompt_wav | target_text` 라인
  4) **WER**: seed-tts-eval/run_wer.py subprocess (transformers Whisper-v3, 영어)
  5) **SpkSim**: UniSpeech/verification_pair_list_v2.py subprocess (WavLM-SV ckpt)
  6) WER·SpkSim 결과 파싱 → JSON 요약 (`<output_dir>/results.json`)

사용법:
  # baseline (LoRA 없음)
  uv run eval/eval_seed_tts.py --output-dir eval_results/en/seedtts/baseline

  # fast LoRA
  uv run eval/eval_seed_tts.py \\
      --adapter-path checkpoints/en/fast_lora/step_350/lora_adapter \\
      --output-dir eval_results/en/seedtts/fast

  # 빠른 sanity check: 처음 N개만
  uv run eval/eval_seed_tts.py --subset 50 --output-dir eval_results/en/seedtts/baseline_quick

  # 이미 생성된 wav 재사용 (eval만 다시):
  uv run eval/eval_seed_tts.py --output-dir eval_results/en/seedtts/baseline --skip-gen

전제: seed-tts-eval 데이터·체크포인트 준비됨 (기본 경로 사용):
  third_party/seed-tts-eval/data/seedtts_testset/en/meta.lst
  third_party/seed-tts-eval/ckpt/wavlm_large_finetune.pth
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
import json
import logging
import subprocess
from pathlib import Path
from statistics import mean, stdev

import torch
import torchaudio
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


# ─── meta.lst 파싱 ────────────────────────────────────────────────────────────

def parse_meta(meta_path: Path):
    """seed-tts-eval meta.lst → list of dict(utt_id, prompt_text, prompt_wav_abs, target_text)."""
    rows = []
    meta_dir = meta_path.parent
    for ln in meta_path.read_text(encoding='utf-8').splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split('|')
        if len(parts) < 4:
            logger.warning(f"skip malformed line: {ln[:80]}")
            continue
        utt_id, prompt_text, prompt_wav_rel, target_text = parts[0], parts[1], parts[2], parts[3]
        prompt_wav_abs = prompt_wav_rel if os.path.isabs(prompt_wav_rel) else str(meta_dir / prompt_wav_rel)
        rows.append({
            "utt_id": utt_id,
            "prompt_text": prompt_text,
            "prompt_wav": prompt_wav_abs,
            "target_text": target_text,
        })
    return rows


# ─── 음성 생성 (CosyVoice2 + 선택 LoRA) ──────────────────────────────────────

def generate_all(rows, out_wav_dir: Path, model_dir: str, adapter_path: str | None):
    """LoRA(있으면 적용) + CosyVoice2 zero-shot으로 rows의 target_text를 생성해 wav 저장."""
    from cosyvoice.cli.cosyvoice import AutoModel
    from peft import PeftModel

    logger.info(f"CosyVoice2 로딩: {model_dir}")
    cosyvoice = AutoModel(model_dir=model_dir)

    if adapter_path:
        if not hasattr(torch, 'float8_e8m0fnu'):
            torch.float8_e8m0fnu = None
        logger.info(f"LoRA 어댑터 로딩: {adapter_path}")
        cosyvoice.model.llm.llm.model = PeftModel.from_pretrained(
            cosyvoice.model.llm.llm.model, adapter_path)
        cosyvoice.model.llm.llm.model.eval()
    else:
        logger.info("LoRA 없음 (baseline)")

    sr = cosyvoice.sample_rate
    out_wav_dir.mkdir(parents=True, exist_ok=True)

    n_gen, n_skip, n_fail = 0, 0, 0
    for row in tqdm(rows, desc="generate", unit="utt"):
        out_path = out_wav_dir / f"{row['utt_id']}.wav"
        if out_path.exists():
            n_skip += 1
            continue
        try:
            chunks = []
            for j in cosyvoice.inference_zero_shot(
                    row['target_text'], row['prompt_text'], row['prompt_wav'], stream=False):
                chunks.append(j['tts_speech'])
            if not chunks:
                logger.warning(f"empty generation: {row['utt_id']}")
                n_fail += 1
                continue
            audio = torch.cat(chunks, dim=-1)
            torchaudio.save(str(out_path), audio, sr)
            n_gen += 1
        except Exception as e:
            logger.warning(f"generation 실패 {row['utt_id']}: {e}")
            n_fail += 1
    logger.info(f"generation 결과: 신규 {n_gen} / 재사용 {n_skip} / 실패 {n_fail} (총 {len(rows)})")


# ─── wav_res_ref_text 빌드 (seed-tts-eval 포맷) ──────────────────────────────

def write_wav_res_ref_text(rows, out_wav_dir: Path, list_path: Path):
    """`synth_wav | prompt_wav | target_text` 라인. 누락된 synth는 제외."""
    n = 0
    with open(list_path, 'w', encoding='utf-8') as f:
        for row in rows:
            synth = out_wav_dir / f"{row['utt_id']}.wav"
            if not synth.exists():
                continue
            f.write(f"{synth}|{row['prompt_wav']}|{row['target_text']}\n")
            n += 1
    logger.info(f"wav_res_ref_text 작성: {list_path} ({n} 라인)")
    return n


# ─── WER 계산 (seed-tts-eval/run_wer.py 호출) ────────────────────────────────

def run_wer(list_path: Path, out_path: Path, asr_gpu: int, lang: str = "en"):
    seed_root = Path(PROJECT_ROOT) / "third_party" / "seed-tts-eval"
    script = seed_root / "run_wer.py"
    if not script.exists():
        raise FileNotFoundError(f"seed-tts-eval run_wer.py 못 찾음: {script}")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(asr_gpu)
    logger.info(f"WER 계산 (Whisper-large-v3, GPU={asr_gpu}, {lang}): {list_path}")
    subprocess.run(
        [sys.executable, str(script), str(list_path), str(out_path), lang],
        cwd=str(seed_root), env=env, check=True)


def parse_wer_out(wer_path: Path):
    """run_wer.py 출력: 각 라인 `path\\twer\\ttruth\\thypo\\tinse\\tdele\\tsubs`."""
    wers, insertions, deletions, subs_list, n = [], [], [], [], 0
    with open(wer_path, encoding='utf-8') as f:
        for ln in f:
            parts = ln.rstrip('\n').split('\t')
            if len(parts) < 7:
                continue
            try:
                wers.append(float(parts[1]))
                insertions.append(float(parts[4]))
                deletions.append(float(parts[5]))
                subs_list.append(float(parts[6]))
                n += 1
            except ValueError:
                continue
    return {
        "n": n,
        "wer_mean": mean(wers) if wers else float('nan'),
        "wer_std": stdev(wers) if len(wers) > 1 else 0.0,
        "ins_mean": mean(insertions) if insertions else 0.0,
        "del_mean": mean(deletions) if deletions else 0.0,
        "sub_mean": mean(subs_list) if subs_list else 0.0,
    }


# ─── SpkSim 계산 (UniSpeech verification_pair_list_v2.py 호출) ───────────────

def run_spksim(list_path: Path, out_path: Path, sv_gpu: int, ckpt: Path):
    """list_path 라인의 (wav1=synth, wav2=prompt) 페어로 WavLM-SV cosine 계산."""
    seed_root = Path(PROJECT_ROOT) / "third_party" / "seed-tts-eval"
    sv_dir = seed_root / "thirdparty" / "UniSpeech" / "downstreams" / "speaker_verification"
    script = sv_dir / "verification_pair_list_v2.py"
    if not script.exists():
        raise FileNotFoundError(f"verification_pair_list_v2.py 못 찾음: {script}")
    if not ckpt.exists():
        raise FileNotFoundError(f"WavLM ckpt 못 찾음: {ckpt}")
    logger.info(f"SpkSim 계산 (WavLM-large SV, GPU={sv_gpu}): {list_path}")
    subprocess.run(
        [sys.executable, str(script), str(list_path),
         "--model_name", "wavlm_large",
         "--checkpoint", str(ckpt),
         "--scores", str(out_path),
         "--wav1_start_sr", "0", "--wav2_start_sr", "0",
         "--wav1_end_sr", "-1", "--wav2_end_sr", "-1",
         "--device", f"cuda:{sv_gpu}"],
        cwd=str(sv_dir), check=True)


def parse_spksim_out(scores_path: Path):
    """verification_pair_list_v2.py 출력: `key\\tscore` 라인 + 마지막에 `avg score: X`."""
    sims = []
    with open(scores_path, encoding='utf-8') as f:
        for ln in f:
            ln = ln.rstrip('\n')
            if ln.startswith('avg score:'):
                continue
            parts = ln.split('\t')
            if len(parts) < 2:
                continue
            try:
                sims.append(float(parts[1]))
            except ValueError:
                continue
    return {
        "n": len(sims),
        "spksim_mean": mean(sims) if sims else float('nan'),
        "spksim_std": stdev(sims) if len(sims) > 1 else 0.0,
    }


# ─── 메인 ────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Seed-TTS-eval 영어 평가 드라이버 (WER + SpkSim)")
    p.add_argument("--meta", default=os.path.join(
        PROJECT_ROOT, "third_party", "seed-tts-eval", "data", "seedtts_testset", "en", "meta.lst"))
    p.add_argument("--wavlm-ckpt", default=os.path.join(
        PROJECT_ROOT, "third_party", "seed-tts-eval", "ckpt", "wavlm_large_finetune.pth"))
    p.add_argument("--output-dir", required=True,
                   help="결과 저장 디렉토리 (생성 wav + list + WER/SIM 출력 + results.json)")
    p.add_argument("--model-dir", default="pretrained_models/CosyVoice2-0.5B")
    p.add_argument("--adapter-path", default=None,
                   help="LoRA 어댑터 경로 (None이면 baseline)")
    p.add_argument("--subset", type=int, default=None,
                   help="처음 N개만 평가 (sanity check용; default=전체 1088)")
    p.add_argument("--asr-gpu", type=int, default=0, help="WER용 GPU index (CUDA_VISIBLE_DEVICES)")
    p.add_argument("--sv-gpu",  type=int, default=0, help="SpkSim용 GPU index")
    p.add_argument("--lang",    default="en", choices=["en", "zh"])
    # 부분 재실행
    p.add_argument("--skip-gen", action="store_true", help="음성 생성 skip (이미 있는 wav 사용)")
    p.add_argument("--skip-wer", action="store_true")
    p.add_argument("--skip-sim", action="store_true")
    args = p.parse_args()

    meta_path = Path(args.meta)
    if not meta_path.exists():
        logger.error(f"meta.lst 없음: {meta_path}"); sys.exit(1)
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = out_dir / "wavs"

    rows = parse_meta(meta_path)
    if args.subset is not None:
        rows = rows[:args.subset]
    logger.info(f"평가 샘플 수: {len(rows)} (meta: {meta_path})")

    # 1. 생성
    if not args.skip_gen:
        generate_all(rows, wav_dir, args.model_dir, args.adapter_path)
    else:
        logger.info("--skip-gen: 생성 건너뜀")

    # 2. list 파일
    list_path = out_dir / "wav_res_ref_text.lst"
    n_listed = write_wav_res_ref_text(rows, wav_dir, list_path)
    if n_listed == 0:
        logger.error("생성된 wav가 하나도 없음 — 평가 중단"); sys.exit(1)

    # 3. WER
    wer_out = out_dir / "wer.out"
    wer_summary = None
    if not args.skip_wer:
        run_wer(list_path, wer_out, args.asr_gpu, lang=args.lang)
        wer_summary = parse_wer_out(wer_out)
        logger.info(f"WER 결과: n={wer_summary['n']}, "
                    f"mean={wer_summary['wer_mean']:.4f} ± {wer_summary['wer_std']:.4f}")
    elif wer_out.exists():
        wer_summary = parse_wer_out(wer_out)
        logger.info(f"기존 WER 파싱: mean={wer_summary['wer_mean']:.4f}")

    # 4. SpkSim
    sim_out = out_dir / "spksim.out"
    sim_summary = None
    if not args.skip_sim:
        run_spksim(list_path, sim_out, args.sv_gpu, Path(args.wavlm_ckpt))
        sim_summary = parse_spksim_out(sim_out)
        logger.info(f"SpkSim 결과: n={sim_summary['n']}, "
                    f"mean={sim_summary['spksim_mean']:.4f} ± {sim_summary['spksim_std']:.4f}")
    elif sim_out.exists():
        sim_summary = parse_spksim_out(sim_out)
        logger.info(f"기존 SpkSim 파싱: mean={sim_summary['spksim_mean']:.4f}")

    # 5. 요약 저장
    summary = {
        "meta": str(meta_path),
        "n_samples": len(rows),
        "adapter_path": args.adapter_path,
        "model_dir": args.model_dir,
        "wer": wer_summary,
        "spksim": sim_summary,
    }
    results_path = out_dir / "results.json"
    results_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    logger.info(f"요약 저장: {results_path}")

    print("\n" + "=" * 70)
    print(f"Seed-TTS-eval 결과 ({args.lang}, n={len(rows)})")
    print(f"  adapter: {args.adapter_path or '(baseline)'}")
    if wer_summary:
        print(f"  WER (%):  {wer_summary['wer_mean']*100:.2f} ± {wer_summary['wer_std']*100:.2f}  (n={wer_summary['n']})")
    if sim_summary:
        print(f"  SpkSim :  {sim_summary['spksim_mean']:.4f} ± {sim_summary['spksim_std']:.4f}  (n={sim_summary['n']})")
    print("=" * 70)


if __name__ == "__main__":
    main()
