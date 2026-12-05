"""Server-side speech for the GPI demo.

  speech to text : openai/whisper-large-v3-turbo (fp16, GPU), English, greedy
  text to speech : hexgrad/Kokoro-82M (GPU), 24 kHz

Browser recordings arrive as webm/opus (Chrome, Android) or mp4/aac (Safari,
iPhone); PyAV decodes and resamples them to 16 kHz mono, so no ffmpeg binary is
needed.
"""
from __future__ import annotations

import io
import threading

import av
import numpy as np
import soundfile as sf
import torch

ASR_MODEL = "openai/whisper-large-v3-turbo"
TTS_REPO = "hexgrad/Kokoro-82M"
VOICE = "af_heart"


def decode16k(data: bytes) -> np.ndarray:
    """Any browser audio container -> float32 mono at 16 kHz."""
    out = []
    with av.open(io.BytesIO(data)) as c:
        rs = av.AudioResampler(format="flt", layout="mono", rate=16000)
        for frame in c.decode(audio=0):
            for f in rs.resample(frame):
                out.append(f.to_ndarray().reshape(-1))
        for f in rs.resample(None):
            out.append(f.to_ndarray().reshape(-1))
    return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)


class Speech:
    def __init__(self):
        from kokoro import KPipeline
        from transformers import pipeline
        self.asr = pipeline("automatic-speech-recognition", model=ASR_MODEL,
                            torch_dtype=torch.float16, device="cuda")
        self.tts = KPipeline(lang_code="a", repo_id=TTS_REPO, device="cuda")
        self.lock = threading.Lock()
        wav = self.speak("Ready to answer your questions.")   # warm-up both models
        self.transcribe(wav)

    def transcribe(self, data: bytes) -> str:
        audio = decode16k(data)
        if audio.size < 1600:                     # under 0.1 s
            return ""
        peak = float(np.abs(audio).max())
        if peak > 0:
            audio = audio / peak * 0.9            # quiet phone mics
        with self.lock:
            r = self.asr({"raw": audio, "sampling_rate": 16000},
                         generate_kwargs={"language": "english", "task": "transcribe"},
                         return_timestamps=audio.size > 30 * 16000)
        return r["text"].strip()

    def speak(self, text: str) -> bytes:
        with self.lock:
            parts = [a.cpu().numpy() if torch.is_tensor(a) else np.asarray(a)
                     for _, _, a in self.tts(text, voice=VOICE, speed=1.0)]
        audio = np.concatenate(parts) if parts else np.zeros(2400, np.float32)
        buf = io.BytesIO()
        sf.write(buf, audio, 24000, format="WAV", subtype="PCM_16")
        return buf.getvalue()
