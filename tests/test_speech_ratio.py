"""GPU-free tests for the collection-time energy gate (soundfile + numpy only)."""
from __future__ import annotations

import wave

import numpy as np
import pytest
import soundfile as sf

from pipeline.common import (
    GATE_ABSOLUTE_FLOOR_DBFS,
    SpeechRatio,
    speech_ratio,
)


def write_wav(path, samples, rate=16000, subtype="FLOAT"):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(samples, dtype="float32"), rate, subtype=subtype)
    return path


def tone(seconds=1.0, amplitude=0.5, rate=16000):
    t = np.arange(int(seconds * rate)) / rate
    return (amplitude * np.sin(2 * np.pi * 440.0 * t)).astype("float32")


def test_digital_silence_scores_zero(tmp_path):
    audio = write_wav(tmp_path / "silent.wav", np.zeros(16000, dtype="float32"))
    result = speech_ratio(audio)
    assert isinstance(result, SpeechRatio)
    assert result.ratio == pytest.approx(0.0)
    assert result.active_frames == 0
    assert result.max_dbfs == pytest.approx(GATE_ABSOLUTE_FLOOR_DBFS)
    assert result.threshold_dbfs > result.max_dbfs


def test_steady_tone_scores_high(tmp_path):
    audio = write_wav(tmp_path / "tone.wav", tone())
    result = speech_ratio(audio)
    assert result.ratio == pytest.approx(1.0)
    assert result.frames >= 39  # ~25 ms frames at 16 kHz
    assert result.max_dbfs > -10.0
    assert result.threshold_dbfs < result.max_dbfs


def test_quiet_but_nonzero_signal_scores_high(tmp_path):
    audio = write_wav(tmp_path / "quiet.wav", tone(amplitude=0.01))
    result = speech_ratio(audio)
    assert result.ratio == pytest.approx(1.0)
    assert -45.0 < result.max_dbfs < -35.0


def test_ratio_tracks_active_fraction_of_mixed_file(tmp_path):
    samples = np.concatenate([tone(0.2), np.zeros(int(0.8 * 16000), dtype="float32")])
    audio = write_wav(tmp_path / "mixed.wav", samples)
    result = speech_ratio(audio)
    assert result.ratio == pytest.approx(0.2, abs=0.05)
    assert result.active_frames + 0 < result.frames


def test_multichannel_mixdown_keeps_energy(tmp_path):
    signal = tone()
    stereo = np.column_stack([signal, signal])
    result = speech_ratio(write_wav(tmp_path / "stereo.wav", stereo))
    assert result.ratio == pytest.approx(1.0)
    # Out-of-phase channels must not cancel to silence: RMS channel mixdown.
    inverted = np.column_stack([signal, -signal])
    result = speech_ratio(write_wav(tmp_path / "out_of_phase.wav", inverted))
    assert result.ratio == pytest.approx(1.0)


def test_shorter_than_one_frame_still_scores(tmp_path):
    audio = write_wav(tmp_path / "tiny.wav", tone(seconds=0.01))
    result = speech_ratio(audio)
    assert result.frames == 1
    assert result.ratio == pytest.approx(1.0)


def test_empty_wav_scores_zero(tmp_path):
    audio = tmp_path / "empty.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"")
    result = speech_ratio(audio)
    assert result.ratio == pytest.approx(0.0)
    assert result.frames == 0


@pytest.mark.parametrize("rate", [11025, 22050, 44100])
def test_odd_sample_rates_and_int_dtype(tmp_path, rate):
    audio = write_wav(tmp_path / f"rate{rate}.wav", tone(rate=rate), rate=rate,
                      subtype="PCM_16")
    result = speech_ratio(audio)
    assert result.ratio == pytest.approx(1.0)
    assert result.frames > 0


def test_nonfinite_float_samples_do_not_break_measurement(tmp_path):
    samples = tone()
    samples[100:200] = np.nan
    result = speech_ratio(write_wav(tmp_path / "nan.wav", samples))
    assert 0.0 <= result.ratio <= 1.0
    assert np.isfinite(result.max_dbfs)


def test_unreadable_audio_raises_clear_error(tmp_path):
    audio = tmp_path / "broken.wav"
    audio.write_bytes(b"not audio at all")
    with pytest.raises(ValueError, match="Cannot read audio for speech ratio"):
        speech_ratio(audio)
