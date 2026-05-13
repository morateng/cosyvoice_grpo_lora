# import os
# import sys

# # torchcodec에 필요한 FFmpeg/CUDA shared libs 경로를 LD_LIBRARY_PATH에 추가 후 재실행
# _EXTRA_LIB_PATHS = [
#     os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv/lib/python3.11/site-packages/av.libs"),
#     os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv/lib/ffmpeg_links"),
#     "/usr/local/cuda/lib64",
# ]
# _current_ldpath = os.environ.get("LD_LIBRARY_PATH", "")
# _needed = [p for p in _EXTRA_LIB_PATHS if os.path.isdir(p) and p not in _current_ldpath]
# if _needed and "_GRPO_LD_SET" not in os.environ:
#     os.environ["LD_LIBRARY_PATH"] = ":".join(_needed + ([_current_ldpath] if _current_ldpath else []))
#     os.environ["_GRPO_LD_SET"] = "1"
#     os.execv(sys.executable, [sys.executable] + sys.argv)


import os
import sys

# 프로젝트 루트 (inference/ 의 상위 디렉토리)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
sys.path.append(os.path.join(PROJECT_ROOT, 'third_party/Matcha-TTS'))

import torch
# torch.backends.cuda.preferred_blas_library("cublaslt")

from cosyvoice.cli.cosyvoice import AutoModel
import torchaudio


def generate_korean_speech(
    text: str,
    output_path: str = 'original.wav',
    prompt_text: str = "希望你以后能够做的比我还好呦。",
    prompt_wav: str = "./asset/zero_shot_prompt.wav",
):
    cosyvoice = AutoModel(model_dir='pretrained_models/CosyVoice2-0.5B')

    chunks = []
    for j in cosyvoice.inference_zero_shot(text, prompt_text, prompt_wav, stream=False):
        chunks.append(j['tts_speech'])

    audio = torch.cat(chunks, dim=-1)
    torchaudio.save(output_path, audio, cosyvoice.sample_rate)
    print(f'{output_path} 저장 완료 ({audio.shape[-1] / cosyvoice.sample_rate:.2f}초)')


if __name__ == '__main__':
    generate_korean_speech("안녕하세요 테스트를 위한 문장입니다.")
