"""Direct tests for ``pipeline.main._validate_audio`` (no CLI monkeypatching)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from pipeline import main


def test_validate_audio_accepts_mono_16k(wav_file):
    audio = wav_file("mono16k.wav", seconds=1.0, rate=16000, channels=1)
    info = main._validate_audio(Path(audio))
    assert info.duration == pytest.approx(1.0)


def test_validate_audio_accepts_stereo(wav_file):
    audio = wav_file("stereo.wav", seconds=1.0, rate=16000, channels=2)
    info = main._validate_audio(Path(audio))
    assert info.duration == pytest.approx(1.0)


def test_validate_audio_accepts_non_16khz(wav_file):
    audio = wav_file("hr.wav", seconds=1.0, rate=44100, channels=1)
    info = main._validate_audio(Path(audio))
    assert info.duration == pytest.approx(1.0)


def test_validate_audio_rejects_non_wav_suffix(tmp_path):
    audio = tmp_path / "clip.mp3"
    audio.write_bytes(b"not audio")
    with pytest.raises(ValueError, match="Expected a \\.wav file"):
        main._validate_audio(audio)


def test_validate_audio_suffix_message_has_no_ffmpeg_hint(tmp_path):
    audio = tmp_path / "clip.mp3"
    audio.write_bytes(b"not audio")
    with pytest.raises(ValueError) as excinfo:
        main._validate_audio(audio)
    assert "ffmpeg" not in str(excinfo.value)


def test_validate_audio_enforces_3600s_limit(wav_file, monkeypatch):
    import soundfile as sf

    audio = wav_file("long.wav", seconds=1.0)
    real_info = sf.info(str(audio))
    monkeypatch.setattr(
        sf, "info", lambda *a, **k: SimpleNamespace(duration=3600.5, samplerate=real_info.samplerate, channels=real_info.channels)
    )
    with pytest.raises(ValueError, match="3600"):
        main._validate_audio(Path(audio))
