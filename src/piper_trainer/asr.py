"""Whisper on the GPU through PyTorch.

transcribe.py uses faster-whisper, whose CTranslate2 backend knows CUDA but
not ROCm, so on AMD it runs on the CPU. This one runs wherever torch does.
"""
from __future__ import annotations

import os
import re
import wave
from pathlib import Path

DEFAULT_MODEL = "openai/whisper-large-v3-turbo"
RATE = 16000


def _load(path: Path):
    import numpy as np
    import torch
    import torchaudio.functional as F

    with wave.open(str(path)) as w:
        rate = w.getframerate()
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    audio = torch.from_numpy(a.astype(np.float32) / 32768)
    return F.resample(audio, rate, RATE).numpy()


class Whisper:
    def __init__(self, model: str | None = None):
        import torch
        from transformers import (AutoModelForSpeechSeq2Seq, AutoProcessor)

        name = model or os.environ.get("PIPER_TRAINER_CHECK_MODEL",
                                       DEFAULT_MODEL)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(name)
        # Datasets spell numbers out; without this Whisper answers
        # "neunzehn Komma fünf Grad" with "19,5 °C" and a good clip fails.
        self.no_digits = [i for i in range(self.processor.tokenizer.vocab_size)
                          if re.search(r"[0-9%°€$£]",
                                       self.processor.tokenizer.decode([i]))]
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            name, dtype=self.dtype).to(self.device).eval()
        config = self.model.generation_config
        config.suppress_tokens = sorted(
            {*(config.suppress_tokens or []), *self.no_digits})

    def __call__(self, wavs: list[Path], language: str) -> list[str]:
        import torch

        inputs = self.processor([_load(p) for p in wavs], sampling_rate=RATE,
                                return_tensors="pt",
                                return_attention_mask=True)
        with torch.inference_mode():
            ids = self.model.generate(
                inputs.input_features.to(self.device, self.dtype),
                attention_mask=inputs.attention_mask.to(self.device),
                language=language, task="transcribe", max_new_tokens=200)
        return [t.strip() for t in
                self.processor.batch_decode(ids, skip_special_tokens=True)]
