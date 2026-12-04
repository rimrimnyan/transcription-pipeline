"""Shared fixtures: tiny PCM wavs made with the stdlib (no GPU or weights)."""
from __future__ import annotations

import math
import wave

import pytest


def make_wav(path, seconds: float, rate: int = 16000, channels: int = 1):
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = math.ceil(seconds * rate)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\x00\x00" * frames * channels)
    return path


@pytest.fixture
def wav_file(tmp_path):
    return lambda name="a.wav", seconds=1.0, **kw: make_wav(tmp_path / name, seconds, **kw)
