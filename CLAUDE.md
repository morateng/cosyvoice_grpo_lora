# Style-LoRA: Reward-Guided Modular Style Control for AR-TTS via LoRA Composition

## 연구 목표 / 논문 타겟

CosyVoice2 (AR-TTS)에 **GRPO + LoRA**를 적용해 스타일 축마다 독립적 LoRA를 학습, **가중치 조합**으로 연속·다차원 발화 스타일 제어.

**타겟**: **EMNLP 2026 short paper (4 pages)**

### Thesis 프레이밍 (2026-05-13 확정 방향)
- **(A) 메인**: "Modular & composable style space via LoRA arithmetic" — DSP가 못 하는 **연속·다축 합성**을 reward-guided LoRA 산술로. speed/pitch는 building block, **합성·보간 rigor가 centerpiece**.
- **(B) Killer demo**: **DSP가 못 하는 phonation 축**(whisper) — speed/pitch는 WSOLA/PSOLA로 되니까 자체로는 약함. phonation까지 같은 framework로 들어오면 thesis 완성도 ↑.
- **DSP 베이스라인 (2026-05-13 결정: 빼기)** — 메인(A) 합성·보간 + (B) whisper(phonation, DSP 불가)가 thesis면 "왜 resample 안 쓰냐"는 자연 차단됨. 정 불안하면 본문 한 줄("Naïve DSP handles single-axis pitch/speed but not composition or phonation modes")로 처리.

### 핵심 기여
1. **Reward-Guided Style LoRA**: GRPO reward 설계만으로 원하는 스타일 방향 학습 가능 (acoustic features → token-level 행동).
2. **Continuous Style Interpolation**: 같은 축 (+)/(−) LoRA의 선형 보간으로 연속 제어.
3. **Multi-Style Composition**: 독립 축 LoRA들의 합성으로 다차원 스타일 (속도+피치, whisper+fast 등).
4. **Modular & Efficient**: base frozen, 1.08M params (0.22%) LoRA 교체만으로 스타일 전환.

---

## 모델 아키텍처 (스타일 제어 관점)

- **LLM (Qwen2)**: 텍스트 → speech token 시퀀스. 토큰 수=속도, 토큰 패턴=phonation/스타일 결정. **GRPO+LoRA 학습 대상**.
  - 입력: `[SOS, text_emb, task_id, prompt_speech_tokens]` (speaker embedding 없음 → 스타일 제어는 prompt context 의존)
- **Flow + Vocoder (HiFi-GAN)**: speech token → waveform. **Frozen.** prompt_feat(mel) + flow_embedding(CAM++)로 화자 음색·일부 음향 스타일 결정.

---

## 스타일 축 — Reward 설계

| 축 | LoRA (+) | LoRA (−) | Reward | DSP 가능? |
|---|---|---|---|---|
| 속도 | fast (짧은 토큰) | slow (긴 토큰) | token count 정규화 | △ (WSOLA — artifact) |
| 피치 | high pitch | low pitch | pyworld F0 정규화 | △ (PSOLA — formant 왜곡) |
| 에너지 | high RMS | low RMS | RMS dB 정규화 | ✅ (gain) |
| **발성모드 (phonation)** | (loud) | **whisper** | **voicing↓ + flatness↑ + RMS↓** 또는 **WavLM "닮음"** | ❌ (이게 핵심) |
| 명료도 | high clarity | low clarity | CER 기반 | △ |
| 휴지 | many pauses | few pauses | silence ratio | △ |

**Reward 결합**: `reward = α·asr_reward + (1−α)·style_reward`, default α=0.3~0.5
- ko: CER (글자), en: WER (단어).
- **`--asr-hinge h`** (whisper용 특수): `asr_reward = 1 − tanh(scale·max(0, err − h))` — `h`까지 무벌점. 속삭임 인식률 낮은 ASR과의 충돌 완화.

---

## Experiments

### Exp 1: Individual Style LoRA — 양방향
각 축에 (+)/(−) 두 개씩. fast/slow/high/low/whisper. 영어 데이터(LibriTTS) + 다화자 50명 prompt 풀.

### Exp 2: Continuous Interpolation
같은 축 `merged = α·(+) + (1−α)·(−)`, α ∈ {0, .25, .5, .75, 1}. PEFT `add_weighted_adapter(linear)`. Spearman ρ(α, target metric)로 단조성 정량화.

### Exp 3: Multi-Style Composition
서로 다른 축 합성 (속도+피치, whisper+fast). 간섭(interference) 분석 + retention % = composed effect / single-axis effect.

### Exp 4: Multi-Speaker Generalization
- **학습 풀**: LibriTTS-R train.clean.100에서 **50명** (M25+F25), 발화 ≥20, seed=42. batch_item마다 무작위 1명 sampling, GRPO 그룹 G=8 내에선 동일 화자 고정.
- **학습 텍스트**: 전체에서 무작위 **3000** (`sample_data/en/libritts_english_3k.txt`).
- **Held-out**:
  - In-domain unseen: LibriTTS-R **10명** (학습 풀과 겹침 0, seed로 보장).
  - Out-of-domain: **VCTK 10명** (다른 corpus·accent — generalization 핵심 증거, 아직 prompt 준비 안 됨).

### Exp 5: Baseline Comparison
- B1: zero-shot 프롬프트 기반 (프롬프트만으로 스타일 유도)
- B2: Full fine-tuning GRPO
- ~~B3 DSP~~ — 빼기로 결정 (2026-05-13). thesis = 합성·보간 + phonation이면 자연 방어됨.
- B4: 기존 style-TTS (StyleSpeech, PromptTTS) — short paper엔 본문 한 줄로 처리 가능

---

## 발성모드(whisper) 축 — 어려운 축, 진행 중

CosyVoice2 frozen flow가 prompt audio의 음향을 강하게 반영하므로, **modal prompt + LoRA로 whisper를 낼 수 있느냐**가 핵심 질문. 두 경로:
- **경로 A** (flow): whisper prompt의 `prompt_feat` → frozen flow가 whisper로 렌더. LoRA 불가 (flow frozen).
- **경로 B** (LLM tokens): LLM이 무성/breathy token 시퀀스 생성 → flow가 렌더. **LoRA+GRPO 대상.**

### Zero-shot / headroom feasibility (2026-05-11)
- **Zero-shot** (`scripts/test_whisper_prompt_zeroshot.py`): whisper prompt → 출력 voicing 0.766→**0.300**, RMS −22.7→**−28.8 dB**, 귀로 속삭임 ✅. 경로 A 부분 작동.
- **Headroom 체크** (`scripts/check_whisper_headroom.py`, G=8):
  - **whisper prompt**: voicing within-text std 0.07~0.09 + 텍스트 의존성(text마다 0.1~0.6) → **headroom 확실 ✅**.
  - **modal prompt**: voicing 0.68~0.92, within-text std ~0.05 → **modal 영역 내 흔들림뿐**, whisper 영역(0.1)으로 갈 headroom 약함. **modal-only는 stretch goal.**

### Modal-prompt GRPO의 근본 이슈 (2026-05-12 분석)
modal prompt만으로 G개 뽑으면 voicing이 0.68~0.92에 몰림 → reward 거의 상수 → **advantage ≈ 0 → 못 배움.** 우회책 3개 평가:
1. ❌ whisper 음성을 그룹 멤버로 끼움: gradient가 `x_whisper`에 붙어 경로 A만 강화, transfer 안 됨.
2. ✅ **whisper 음성을 reward 기준점(reference)으로만** 사용 — G개는 modal prompt에서 정상 샘플링, reward = "whisper 닮은 정도". 순수 GRPO. **← 현재 채택, 측정 방법 2갈래로 스크립트 분리.**
3. ⏸ Hindsight relabeling / DPO (GRPO 아님): `y_w`=whisper 롤아웃, `y_l`=modal 롤아웃, **둘 다 modal prompt에 condition**해서 `y_w > y_l` 선호 학습. ← 2번이 실패하면 꺼낼 카드.

### Reward 측정 — 2갈래 스크립트 (둘 다 GRPO 구조 동일, reward만 다름)

**(1) acoustic** = `train_code/ko/grpo_train_whisper_lora.py`
- reward = `voicing_ratio↓`(pyworld, w=0.5) + `spectral_flatness↑`(librosa, w=0.3) + `rms_db↓`(w=0.2), 그룹 min-max 정규화 가중합.
- 가드: voicing<0.15 clamp(숨소리 폭주 방지), rms≤floor → reward=0(무음 해킹 방지).
- 추가 데이터 불필요. **PoC 가장 싼 진입점.**

**(2) wavlm "닮음"** = `train_code/ko/grpo_train_whisper_wavlm_lora.py`
- 매 텍스트 T: ① LoRA OFF로 `whisper-prompt + T` → 음성 → WavLM 임베딩 = `ref_emb`, ② LoRA ON으로 `normal-prompt + T` → G개 생성, ③ `cos(WavLM(y_i), ref_emb)` 그룹 정규화 → advantage.
- **전제: `--prompt-wav`(normal)와 `--whisper-prompt-wav`(whisper) 같은 화자.** 다른 화자면 cosine이 phonation 아닌 화자 차이에 끌림.
- 같은 화자 + 같은 텍스트 ref → raw cosine만으로 phonation 거의 isolate (방향벡터·평균 없이 OK).
- `--subtract-prompt-baseline`: `cos(emb−prompt_emb, ref−prompt_emb)` 옵션 (추가 baseline 제거).

### 데이터 (`asset/expresso_whisper/manifest.json`, 총 6 클립)
- **ex01 whisper × 3**: `_00003` (= `asset/whisper_prompt.wav`, "Monday, there's gonna be haze, but Tuesday, look for thunderstorms."), `_00010`, `_00012`.
- **ex01 default × 3** (2026-05-13 fetch): `_00003`, `_00004` (날씨, 6.51s, **wavlm prompt 추천**), `_00009` (joke).
- 검증: ex01 default 평균 F0 ~180Hz (일관, 같은 화자), whisper는 voicing 0.01~0.04 (F0 거의 없음). default가 "남자처럼" 들리고 whisper가 "다른 사람처럼" 들려도 같은 사람 — whisper에서 F0 손실 → gender cue 사라짐. **ex01은 (낮은 톤) 여성**으로 추정 (Expresso 2F+2M 중).
- 더 많은 클립: `fetch_expresso_whisper_prompt.py --styles X,Y --speakers spkID --num N` (`--styles` 인자, 화자 필터, manifest 병합).

### 진행 상황 / 다음 단계
| Step | 상태 |
|---|---|
| Headroom 체크 | ✅ (2026-05-11) |
| `grpo_train_whisper_lora.py`(acoustic) 초안 | ✅ (2026-05-12) |
| `grpo_train_whisper_wavlm_lora.py` 초안 | ✅ (2026-05-12) |
| ex01 normal 클립 fetch | ✅ (2026-05-13) |
| **acoustic PoC `--alpha 0`** | ⚠️ 실행했음 (2026-05-13). voicing/flatness/adv는 의도대로 움직임 ✅ — but **무음 많고 품질 나쁨** = ASR 가드 없어서 reward 해킹 (무음·breathy noise로 voicing↓+flatness↑+rms↓ 동시 만족). |
| **wavlm PoC `--alpha 0`** | 🔄 진행 중 (ex01 default↔whisper 쌍). acoustic-α0과 비교용. |
| 다음 — acoustic 재시도 | `--alpha 0.3 --asr-hinge 0.3 --w-voicing 0.55 --w-flatness 0.35 --w-rms 0.10 --rms-floor-db -40 --kl-coeff 0.02`. RMS 가중치 낮춰 무음 해킹 인센티브 제거 + ASR 가드 + KL ↑로 base 모델에서 너무 멀어지지 않게. |
| 다음 — wavlm 평가 | cos_to_ref↑ AND voicing↓ AND validation 음성이 실제 속삭임이면 → α 가드 켜고 본 학습. cos만 올라가고 voicing 안 움직이면 → reward hacking → `--subtract-prompt-baseline`. |
| 피벗 — 둘 다 실패 시 | **whisper-prompt 고정** 안전빵: `grpo_train_whisper_lora.py --prompt-wav asset/whisper_prompt.wav --prompt-text "Monday, ..."` → "텍스트 무관 일관 깊은 whisper" (headroom 확실). 또는 DPO relabeling. |

---

## 영어 본 학습 — Multi-speaker LoRA 진행 상황

### fast LoRA ✅ 완료 (2026-05-13)
- `checkpoints/en/fast_lora/step_350/lora_adapter` (최종 사용 ckpt). step_50/150/250/300/350 보존. ⚠️ 같은 폴더에 옛 2화자 런(4/22~23)의 `step_100/200/final`이 섞여 있음 — 정리 필요 (`fast_lora_2spk_old/`로 분리 권장).
- **Held-out 4명 검증** (`scripts/test_fast_lora_speed.py`, step 300):
  | spk | gender | base tok/dur | fast tok/dur | speedup |
  |---|---|---|---|---|
  | 3436 | M | 180/7.22s | 113/4.52s | **×1.60** |
  | 730 | F | 199/7.96s | 118/4.72s | **×1.69** |
  | 1183 | F | 184/7.34s | 126/5.06s | **×1.45** |
  | 6181 | M | 210/8.40s | 139/5.56s | **×1.51** |
  | **평균** | | | | **×1.56** (token ratio 0.64) |
- → 단일화자 과적합(한국어 PoC 문제) 해결 + **unseen 화자에 일반화** ✅ (LibriTTS 도메인 내). VCTK OOD는 아직.

### slow LoRA 🔄 학습 중 (2026-05-13)
- `CUDA_VISIBLE_DEVICES=0,1 uv run train_code/en/grpo_train_slow_lora.py --val-text "..." --val-speaker-id 1098` (validation 텍스트·화자 고정 옵션 추가됨).

### high / low LoRA 📋 대기
- 스크립트 준비됨. fast/slow에 backport한 `--val-text`/`--val-speaker-id`/`--val-random-speaker` 추가됨.

### Validation 로깅 개선 (2026-05-13)
- 이전: `audio_log_every`마다 *그 배치의 마지막 텍스트* 로깅 → 매번 달라 추세 안 보임 (fast 학습 중 헷갈렸던 문제).
- 현재: `--val-text`(고정 텍스트, default=데이터셋 첫 문장) + `--val-speaker-id`(고정 화자, default=풀 첫 화자) → 매 step 동일 입력으로 G개 생성, `audio/validation` + 스칼라(`val/mean_tokens`, `val/mean_duration_s` for slow; `f0/validation_mean_hz` for high/low) → 추세 곡선으로 한눈에. `--val-random-speaker` 플래그로 매 step 랜덤 화자 옵션(권장하지 않음 — 추세 노이즈).

---

## EMNLP 2026 Short Paper — Table 계획

**구조** (4쪽 한계 안에서):
- **Table 1 (main)** — Individual Style Control, `table*` 전체 폭. 행: Baseline / +fast / +slow / +high (M, F) / +low (M, F). 열: SPS (syl/s) | F0 mean (Hz) | WER↓ | SpkSim↑ | UTMOS↑. 피치는 성별 분리. **Bold = LoRA가 타깃하는 metric**, `≈` = 다른 metric은 baseline 유지. (DSP 행은 thesis 재정립으로 빠짐)
- **Table 2 / Figure 1** — Interpolation. α ∈ {0, .25, .5, .75, 1}, 두 축(speed M+F, pitch F). Spearman ρ. 공간 빠듯하면 **Figure 1로 곡선**.
- **Table 3** — Composition. fast/high single vs fast+high composed, slow/low single vs slow+low composed. Retention %.
- **Table 4** — Subjective. MOS-Nat, MOS-Style, A/B Preference. N~15~25 raters, 조건당 8~10 발화. ± 95% CI. `\resizebox` 사용 금지.

**Eval 도구 — Seed-TTS-eval 프로토콜 채택 (2026-05-13 완료)**:
모든 평가는 seed-tts-eval `test_en` (1088 utt, CommonVoice 발췌)에서. 다른 TTS 논문(CosyVoice2/Seed-TTS/F5-TTS)과 직접 비교 가능. `third_party/seed-tts-eval/`에 레포·테스트셋·WavLM-SV ckpt 준비됨.

1. **`eval/eval_seed_tts.py`** ← 메인 드라이버. adapter-path 받아 → meta.lst의 1088 라인에 zero-shot 생성 → seed-tts-eval `run_wer.py`(Whisper-large-v3) + UniSpeech `verification_pair_list_v2.py`(WavLM-large-SV) 호출 → `results.json`에 WER·SpkSim 평균. `--subset N`으로 sanity check, `--skip-gen/wer/sim`로 부분 재실행. **출력: `<output_dir>/{wavs/, wav_res_ref_text.lst, wer.out, spksim.out, results.json}`**
2. **`eval/eval_style_metrics.py`** ← 생성된 wav 후처리. `syllapy`로 target text 음절수 세고 wav duration으로 나눠 **SPS**. `pyworld`로 F0 mean/std + voicing_ratio. `--auto-gender-by-prompt-f0`(165Hz threshold)로 M/F 분리 또는 `--speakers-json`로 명시. **출력: `<output_dir>/style_metrics.json`**
3. **`eval/eval_utmos.py`** ← UTMOSv2 (sarulab-speech/UTMOSv2, fusion_stage3) 자연성 MOS. `model.predict(input_dir=...)` 일괄 처리. ⚠️ **whisper LoRA엔 OOD라 낮게 나옴** (학습 MOS 데이터가 modal voice 위주) — 표 caption에 disclaimer 또는 인간 MOS로 보정. **출력: `<output_dir>/utmos.json`**

**한 LoRA 평가 = 위 3개 순차 실행**, 같은 `--output-dir` 공유. 한 폴더에 `results.json + style_metrics.json + utmos.json` 모임 → Table 1 한 행 = `WER, SpkSim, SPS, F0 mean/std, voicing, UTMOS`.

**Deps**: `syllapy`(uv pip install), `utmosv2`(uv pip install git+...), `pyworld`/`librosa`/`jiwer`/`transformers` 기설치.

**제출 시 최소선** (fast/slow + high/low 완료 가정): Table 1 (LoRA 5행 + baseline) + Figure 1 (보간 speed×pitch) + Table 3 (speed×pitch 합성). whisper 되면 Table 1·3에 행 추가 + "phonation까지" 한 문단.

---

## 프로젝트 구조

```
train_code/
  ko/                              # 한국어 PoC + whisper 스크립트
    grpo_train.py                  # 기본 GRPO (CER reward, full ft)
    grpo_train_length.py           # 짧은 토큰 reward (full ft)
    grpo_train_length_lora.py      # fast speech LoRA
    grpo_train_long_lora.py        # slow speech LoRA
    grpo_train_high_pitch_lora.py
    grpo_train_low_pitch_lora.py
    grpo_train_low_energy_lora.py  # low RMS LoRA (whisper headroom proxy)
    grpo_train_whisper_lora.py        # whisper — acoustic reward (voicing↓+flatness↑+rms↓)
    grpo_train_whisper_wavlm_lora.py  # whisper — wavlm "닮음" reward (같은 화자 ref)
  en/                              # 영어 본 학습 (다화자 50명 풀)
    speaker_utils.py               # load_speakers / sample_speaker
    grpo_train_fast_lora.py        # ✅ 학습 완료
    grpo_train_slow_lora.py        # 🔄 학습 중
    grpo_train_high_lora.py        # 📋 대기 (val 옵션 backport 됨)
    grpo_train_low_lora.py         # 📋 대기 (val 옵션 backport 됨)

inference/
  inference_grpo_lora.py           # 단일 LoRA 추론
  inference_lora_interpolation.py  # 같은 축 보간
  inference_lora_composition.py    # 다른 축 합성
  inference_lora_hard_swap.py      # 생성 도중 LoRA 교체
  korean_tts.py

eval/
  eval_cer.py / eval_cer_length.py     # ko (PoC, 보존)
  eval_pitch.py / eval_speaking_rate.py # ko (PoC, 보존 — 생성+측정 통합형)
  eval_seed_tts.py                     # ✅ EMNLP 메인: 1088 생성 + WER + SpkSim
  eval_style_metrics.py                # ✅ 후처리: SPS + F0 + voicing (생성 X)
  eval_utmos.py                        # ✅ 후처리: UTMOSv2 자연성

scripts/
  prepare_libritts_data.py         # LibriTTS-R: 학습 50명 + held-out 10명 + 3k 텍스트
  test_whisper_prompt_zeroshot.py  # whisper prompt zero-shot 측정
  check_whisper_headroom.py        # G generations 간 voicing spread
  fetch_expresso_whisper_prompt.py # Expresso 스타일별 클립 stream 추출 (--styles / --speakers / manifest 병합)
  test_fast_lora_speed.py          # held-out 화자에서 baseline vs fast LoRA 토큰/길이 비교

sample_data/
  ko/  emilia_korean_1k.txt, emilia_korean_test_200.txt, ...
  en/  libritts_english_3k.txt, libritts_train_speakers.json, libritts_heldout_speakers.json

asset/
  zero_shot_prompt.wav             # 중국어 여성 (ko PoC용)
  whisper_prompt.wav               # = expresso_whisper/ex01_whisper_00003.wav
  en_prompts/                      # LibriTTS 50+10 화자 prompt wav
  expresso_whisper/                # Expresso 클립 6개 (whisper 3 + default 3, 전부 ex01) + manifest.json

checkpoints/
  ko/  grpo_*_lora_output/  # PoC 체크포인트 (보존)
  en/
    fast_lora/        ✅ step_350 권장 (옛 2화자 step_100/200/final 섞임 — 정리 필요)
    slow_lora/        🔄 학습 중
    # high_lora/ low_lora/  대기

inference_outputs/  ko/{composition,interpolation,...}, en/fast_lora_test/, whisper_zeroshot_test/, whisper_headroom_check/
eval_results/       ko/{baseline,grpo_final,pitch_*,speaking_rate_*}.json
                    en/seedtts/{baseline,fast,slow,high,low}/{wavs/, results.json, style_metrics.json, utmos.json}  # EMNLP 평가 결과 (학습 끝나고)

third_party/
  Matcha-TTS/
  seed-tts-eval/                       # EMNLP 평가 프로토콜
    data/seedtts_testset/en/           # 1088 발화: meta.lst + prompt-wavs/ + wavs/ (439MB)
    ckpt/wavlm_large_finetune.pth      # WavLM-large SV (1.3GB, Seed-TTS 제공)
    run_wer.py                         # Whisper-v3 전사 + WER (영어/중국어)
    thirdparty/UniSpeech/.../verification_pair_list_v2.py  # WavLM-SV cosine
```

---

## 실행 방법 (프로젝트 루트)

```bash
# 영어 데이터 준비 (학습 50명 + held-out 10명 + 학습 텍스트 3k)
uv run scripts/prepare_libritts_data.py

# 영어 학습 (fast/slow/high/low LoRA) — validation 입력 고정 권장
uv run train_code/en/grpo_train_fast_lora.py    # ✅ 완료
CUDA_VISIBLE_DEVICES=0,1 uv run train_code/en/grpo_train_slow_lora.py \
    --val-text "The committee will reconvene next Thursday to finalize the budget proposal."
CUDA_VISIBLE_DEVICES=0,1 uv run train_code/en/grpo_train_high_lora.py --val-text "..."
CUDA_VISIBLE_DEVICES=0,1 uv run train_code/en/grpo_train_low_lora.py  --val-text "..."

# fast LoRA 점검 (held-out 화자에서 토큰/길이/speedup)
CUDA_VISIBLE_DEVICES=3 uv run scripts/test_fast_lora_speed.py
#   다른 step/화자: --adapter-path checkpoints/en/fast_lora/step_350/lora_adapter --speakers 3436,233,7794,1363

# whisper LoRA PoC — (1) acoustic
CUDA_VISIBLE_DEVICES=2,3 uv run train_code/ko/grpo_train_whisper_lora.py \
    --alpha 0.3 --asr-hinge 0.3 --w-voicing 0.55 --w-flatness 0.35 --w-rms 0.10 \
    --rms-floor-db -40 --kl-coeff 0.02
# whisper LoRA — 안전빵 (whisper prompt 고정, headroom 확실):
CUDA_VISIBLE_DEVICES=2,3 uv run train_code/ko/grpo_train_whisper_lora.py \
    --prompt-wav asset/whisper_prompt.wav \
    --prompt-text "Monday, there's gonna be haze, but Tuesday, look for thunderstorms." \
    --alpha 0.3 --asr-hinge 0.3
# whisper LoRA PoC — (2) wavlm "닮음" (같은 화자 ex01 default↔whisper 쌍)
CUDA_VISIBLE_DEVICES=2,3 uv run train_code/ko/grpo_train_whisper_wavlm_lora.py \
    --data sample_data/en/libritts_english_3k.txt \
    --asr-language en --asr-metric wer --alpha 0.3 --asr-hinge 0.3 \
    --prompt-wav asset/expresso_whisper/ex01_default_00004.wav \
    --prompt-text "Tomorrow in Victorville, it'll be mostly sunny with temperatures between forty six and fifty six." \
    --whisper-prompt-wav asset/whisper_prompt.wav \
    --whisper-prompt-text "Monday, there's gonna be haze, but Tuesday, look for thunderstorms."

# Expresso 클립 추가 fetch
uv run scripts/fetch_expresso_whisper_prompt.py --styles whisper,default --speakers ex01 --num 3

# 한국어 PoC 재현 (참조용)
uv run train_code/ko/grpo_train_length_lora.py --data sample_data/ko/emilia_korean_1k.txt

# 추론
uv run inference/inference_grpo_lora.py --text "..." --adapter-path checkpoints/en/fast_lora/step_350/lora_adapter
uv run inference/inference_lora_interpolation.py --text "..." --alphas 0.0 0.25 0.5 0.75 1.0

# EMNLP 평가 — 한 LoRA(또는 baseline) 풀 평가: 한 폴더에 wavs + 3개 JSON 모임
#   1) seed-tts-eval 1088 생성 + WER(Whisper-v3) + SpkSim(WavLM-large-SV)
uv run eval/eval_seed_tts.py \
    --adapter-path checkpoints/en/fast_lora/step_350/lora_adapter \
    --output-dir eval_results/en/seedtts/fast
#   2) SPS + F0 + voicing (생성된 wav 후처리, 빠름)
uv run eval/eval_style_metrics.py --output-dir eval_results/en/seedtts/fast --auto-gender-by-prompt-f0
#   3) UTMOSv2 자연성 (생성된 wav 후처리)
uv run eval/eval_utmos.py --output-dir eval_results/en/seedtts/fast
# baseline은 --adapter-path 빼고 --output-dir eval_results/en/seedtts/baseline 으로
# subset 빠른 sanity: eval_seed_tts.py --subset 50
```

---

## 기술 스택

- Base: CosyVoice2-0.5B (`pretrained_models/CosyVoice2-0.5B`), LLM = Qwen2 (495M params)
- LoRA: peft, rank=16, alpha=32, target=`q_proj, v_proj` → 1.08M trainable (0.22%)
- RL: GRPO — G=8 (`--n-generations`), PPO-clip (eps=0.2), KL penalty (β=0.01~0.02)
- Reference policy: `disable_adapter_layers()` / `enable_adapter_layers()` (deepcopy 불필요)
- LoRA 보간/합성: PEFT `add_weighted_adapter(combination_type="linear")`
- ASR reward: Whisper large-v3 (`--asr-gpu 1`, 2번째 visible GPU)
- F0: pyworld (dio + stonemask)
- Spectral flatness: librosa
- Speaker embedding (whisper wavlm reward): `microsoft/wavlm-base-plus` via transformers (학습용)
- **SpkSim eval**: WavLM-large + SV fine-tune (Seed-TTS 제공 `wavlm_large_finetune.pth`, 1.3GB) via UniSpeech `verification_pair_list_v2.py`
- **자연성 MOS eval**: UTMOSv2 (sarulab-speech/UTMOSv2, fusion_stage3) — `model.predict(input_dir=...)`, 자동 가중치 다운로드 (~800MB → `~/.cache/utmosv2/`)
- **SPS eval**: `syllapy` (음절수) / wav duration
- 학습 데이터: ko `emilia_korean_1k.txt`, en `libritts_english_3k.txt`
- 평가 데이터: seed-tts-eval `test_en` 1088 utt (`third_party/seed-tts-eval/data/seedtts_testset/en/`)
- Prompt: ko `asset/zero_shot_prompt.wav` (중국어 여성), en `asset/en_prompts/{spk}.wav` (LibriTTS 60명), whisper `asset/whisper_prompt.wav` (ex01)
- 다화자: `train_code/en/speaker_utils.py` — batch_item당 무작위 sampling, G그룹 내 고정
