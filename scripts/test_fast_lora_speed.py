"""
fast_lora 빠른 점검: LoRA 끼웠을 때 실제로 빨라지나 + 여러 화자에 적용되나
==========================================================================
모델을 한 번만 로드하고, 각 prompt 화자에 대해 같은 텍스트를
  - baseline (LoRA OFF, disable_adapter_layers)
  - fast LoRA (LoRA ON)
로 각각 n회 생성 → 토큰 수 / 음성 길이 비교 + wav 저장.

화자: sample_data/en/libritts_{heldout,train}_speakers.json 에서 prompt_wav/prompt_text 로드.
  held-out 화자 = 학습 풀과 중복 X → "여러 화자 일반화" 테스트.

사용법:
  CUDA_VISIBLE_DEVICES=1 uv run scripts/test_fast_lora_speed.py
  CUDA_VISIBLE_DEVICES=1 uv run scripts/test_fast_lora_speed.py \\
      --adapter-path checkpoints/en/fast_lora/step_300/lora_adapter \\
      --speakers 3436,730,1183,6181 --n-per 2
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

import json
import argparse
import logging
from statistics import mean

import torch
import torchaudio
from peft import PeftModel

from cosyvoice.cli.cosyvoice import AutoModel

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


@torch.inference_mode()
def generate_tokens(llm, model_input, device, embed_tokens, sampling=25,
                    max_token_text_ratio=20, min_token_text_ratio=2):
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
            cache=cache)
        logp   = llm.llm_decoder(y_pred[:, -1]).log_softmax(dim=-1)
        top_id = llm.sampling_ids(logp.squeeze(0), tokens, sampling, ignore_eos=(i < min_len))
        if top_id in llm.stop_token_ids:
            break
        tokens.append(top_id)
        lm_input = llm.speech_embedding.weight[top_id].reshape(1, 1, -1)
    if not tokens:
        return None
    return torch.tensor(tokens, dtype=torch.int32, device=device)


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
    audio, _ = cosyvoice_model.hift.inference(speech_feat=tts_mel, cache_source=torch.zeros(1, 1, 0, device=device))
    return audio.cpu()


def load_speaker_map():
    m = {}
    for fn in ("libritts_heldout_speakers.json", "libritts_train_speakers.json"):
        path = os.path.join(PROJECT_ROOT, "sample_data", "en", fn)
        if not os.path.isfile(path):
            continue
        for it in json.load(open(path, encoding="utf-8")):
            sid = str(it.get("speaker_id"))
            m.setdefault(sid, {
                "wav": os.path.join(PROJECT_ROOT, it["prompt_wav"]),
                "text": it["prompt_text"],
                "gender": it.get("gender", "?"),
                "split": "heldout" if "heldout" in fn else "train",
            })
    return m


def main():
    p = argparse.ArgumentParser(description="fast_lora 속도/일반화 빠른 점검")
    p.add_argument("--model-dir", default="pretrained_models/CosyVoice2-0.5B")
    p.add_argument("--adapter-path", default="checkpoints/en/fast_lora/step_300/lora_adapter")
    p.add_argument("--text", default="The committee will reconvene next Thursday to finalize the budget proposal "
                                     "and discuss the remaining agenda items in detail.")
    p.add_argument("--speakers", default="3436,730,1183,6181",
                   help="콤마구분 LibriTTS speaker_id (held-out 권장: 일반화 테스트)")
    p.add_argument("--n-per", type=int, default=2, help="조건당 생성 횟수")
    p.add_argument("--sampling", type=int, default=25)
    p.add_argument("--out-dir", default="inference_outputs/en/fast_lora_test")
    args = p.parse_args()

    out_dir = os.path.join(PROJECT_ROOT, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    spk_map = load_speaker_map()
    speakers = [s.strip() for s in args.speakers.split(",") if s.strip()]
    for s in speakers:
        if s not in spk_map:
            logger.error(f"speaker {s} not found in libritts_*_speakers.json"); sys.exit(1)

    logger.info("CosyVoice2 로딩...")
    cosyvoice       = AutoModel(model_dir=args.model_dir)
    cosyvoice_model = cosyvoice.model
    device          = cosyvoice_model.device
    llm             = cosyvoice_model.llm
    _embed_tokens   = llm.llm.model.model.embed_tokens

    if not hasattr(torch, 'float8_e8m0fnu'):
        torch.float8_e8m0fnu = None
    logger.info(f"LoRA 어댑터 로딩: {args.adapter_path}")
    llm.llm.model = PeftModel.from_pretrained(llm.llm.model, args.adapter_path)
    llm.llm.model.eval()
    llm.eval()

    sr = cosyvoice.sample_rate
    text_chunks = list(cosyvoice.frontend.text_normalize(args.text, split=True))
    if not text_chunks:
        logger.error("텍스트 정규화 결과 비어있음"); return
    logger.info(f"텍스트 청크 {len(text_chunks)}개 (총 {len(args.text)}자): {text_chunks}")

    rows = []
    for sid in speakers:
        sp = spk_map[sid]
        norm_prompt_text = cosyvoice.frontend.text_normalize(sp["text"], split=False)
        # 청크별 model_input 미리 만들기
        chunk_inputs = [cosyvoice.frontend.frontend_zero_shot(c, norm_prompt_text, sp["wav"], sr, '')
                        for c in text_chunks]

        cond_stats = {}
        for cond in ("baseline", "fast_lora"):
            if cond == "baseline":
                llm.llm.model.disable_adapter_layers()
            else:
                llm.llm.model.enable_adapter_layers()
            tok_counts, durs = [], []
            for n in range(args.n_per):
                all_audio, total_tok = [], 0
                for ci, mi in zip(text_chunks, chunk_inputs):
                    st = generate_tokens(llm, mi, device, _embed_tokens, sampling=args.sampling)
                    if st is None:
                        continue
                    total_tok += st.shape[0]
                    all_audio.append(tokens_to_audio(cosyvoice_model, st, mi, device))
                if not all_audio:
                    continue
                audio = torch.cat(all_audio, dim=-1)
                dur = audio.shape[-1] / sr
                tok_counts.append(total_tok); durs.append(dur)
                if n == 0:
                    out_path = os.path.join(out_dir, f"spk{sid}_{cond}.wav")
                    torchaudio.save(out_path, audio, sr)
            cond_stats[cond] = (mean(tok_counts) if tok_counts else float('nan'),
                                mean(durs) if durs else float('nan'))
        llm.llm.model.enable_adapter_layers()  # 원복

        b_tok, b_dur = cond_stats["baseline"]
        l_tok, l_dur = cond_stats["fast_lora"]
        speedup = (b_dur / l_dur) if (l_dur and l_dur == l_dur) else float('nan')
        rows.append((sid, sp["gender"], sp["split"], b_tok, b_dur, l_tok, l_dur, speedup))
        logger.info(f"  spk{sid}({sp['gender']},{sp['split']}): "
                    f"baseline {b_tok:.0f}tok/{b_dur:.2f}s → fast {l_tok:.0f}tok/{l_dur:.2f}s "
                    f"(×{speedup:.2f} faster)")

    print("\n" + "=" * 78)
    print(f"fast_lora 점검 — adapter: {args.adapter_path}")
    print(f"text ({len(args.text)}자): {args.text[:70]}...")
    print("-" * 78)
    print(f"{'spk':>7} {'g':>2} {'split':>8} | {'base_tok':>8} {'base_s':>7} | {'lora_tok':>8} {'lora_s':>7} | {'speedup':>7}")
    for sid, g, sp, bt, bd, lt, ld, su in rows:
        print(f"{sid:>7} {g:>2} {sp:>8} | {bt:>8.0f} {bd:>7.2f} | {lt:>8.0f} {ld:>7.2f} | {su:>6.2f}×")
    print("-" * 78)
    valid = [r for r in rows if r[7] == r[7]]
    if valid:
        print(f"평균 speedup: ×{mean(r[7] for r in valid):.2f}  |  "
              f"평균 토큰 비율(lora/base): {mean(r[5]/r[3] for r in valid if r[3]):.2f}")
    print(f"wav 저장: {out_dir}/  (spk*_baseline.wav vs spk*_fast_lora.wav 들어보기)")
    print("=" * 78)


if __name__ == "__main__":
    main()
