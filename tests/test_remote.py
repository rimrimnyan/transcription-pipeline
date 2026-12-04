"""GPU-free tests for the yt-dlp download cache and its hash path.

The YoutubeDL class is replaced with a fake, so no network or ffmpeg is needed;
the tests assert the exact options handed to yt-dlp and cache reuse behaviour.
"""
from __future__ import annotations

import hashlib
import sys
from types import SimpleNamespace

import pytest

from pipeline import remote
from pipeline.common import (
    InputSpec,
    build_provenance,
    download_cache_path,
    empty_steps,
    file_hash,
    make_row,
    video_id,
    wav_properties,
)

URL = "https://www.youtube.com/watch?v=abc123XYZ09"
VIDEO = "abc123XYZ09"


@pytest.fixture
def fake_ytdlp(monkeypatch):
    state = {"options": [], "urls": [], "on_download": None}

    class FakeYoutubeDL:
        def __init__(self, options):
            state["options"].append(options)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def download(self, urls):
            state["urls"].extend(urls)
            if state["on_download"]:
                state["on_download"]()

    monkeypatch.setitem(sys.modules, "yt_dlp", SimpleNamespace(YoutubeDL=FakeYoutubeDL))
    return state


def test_ytdlp_options_use_top_level_postprocessor_args(tmp_path, wav_file, fake_ytdlp):
    root = tmp_path / "downloads"
    target = download_cache_path(URL, root)
    fake_ytdlp["on_download"] = lambda: wav_file(target.relative_to(tmp_path), 1.0)

    result = remote.download_audio(URL, root)

    assert result == target == root / f"{VIDEO}.wav"
    assert fake_ytdlp["urls"] == [URL]
    options = fake_ytdlp["options"][0]
    # yt-dlp ignores postprocessor_args nested in a postprocessor entry.
    assert options["postprocessor_args"] == {"ffmpeg": ["-ac", "1", "-ar", "16000"]}
    assert all("postprocessor_args" not in pp for pp in options["postprocessors"])
    assert options["postprocessors"][0]["preferredcodec"] == "wav"
    assert options["outtmpl"] == str(root / f"{video_id(URL)}.%(ext)s")
    assert options["format"] == "bestaudio/best"
    assert options["noplaylist"] is True
    duration, channels, rate = wav_properties(result)
    assert duration == pytest.approx(1.0, abs=0.001)
    assert (channels, rate) == (1, 16000)


def test_valid_cached_download_is_reused_without_network(tmp_path, wav_file, fake_ytdlp):
    root = tmp_path / "downloads"
    target = wav_file("downloads/abc123XYZ09.wav", 1.0)

    result = remote.download_audio(URL, root)

    assert result == target
    assert fake_ytdlp["options"] == []
    assert fake_ytdlp["urls"] == []
    assert file_hash(result) == file_hash(target)
    assert file_hash(result) != hashlib.sha256(URL.encode()).hexdigest()


@pytest.mark.parametrize("bad_format", [
    {"channels": 2},   # stereo cache must not be reused
    {"rate": 8000},    # wrong sample rate must not be reused
    {"seconds": 0},    # empty cache must not be reused
])
def test_stale_cached_download_is_redownloaded(tmp_path, wav_file, fake_ytdlp, bad_format):
    root = tmp_path / "downloads"
    target = root / f"{VIDEO}.wav"
    wav_file(target.relative_to(tmp_path), **bad_format)
    assert not remote._usable(target)

    fake_ytdlp["on_download"] = lambda: wav_file(target.relative_to(tmp_path), 1.0)
    result = remote.download_audio(URL, root)

    assert fake_ytdlp["urls"] == [URL]
    assert result == target
    assert remote._usable(result)
    assert wav_properties(result)[1:] == (1, 16000)


def test_download_row_hashes_downloaded_bytes_not_url(tmp_path, wav_file, fake_ytdlp):
    root = tmp_path / "downloads"
    target = download_cache_path(URL, root)
    fake_ytdlp["on_download"] = lambda: wav_file(target.relative_to(tmp_path), 1.0)

    downloaded = remote.download_audio(URL, root)
    digest = file_hash(downloaded)
    row = make_row(
        InputSpec(URL, str(downloaded), True), digest, empty_steps(), True, None,
        build_provenance("tl", "nemo", "qwen"),
    )

    assert row["path"] == URL
    assert row["local_path"] == str(target)
    assert row["hash"] == hashlib.sha256(target.read_bytes()).hexdigest()
    assert row["hash"] != hashlib.sha256(URL.encode()).hexdigest()


def test_download_without_output_raises(tmp_path, fake_ytdlp):
    with pytest.raises(RuntimeError, match="was not produced"):
        remote.download_audio(URL, tmp_path / "downloads")
