"""Download remote audio into a deterministic, reusable local cache.

yt-dlp and ffmpeg are imported only when a remote input is actually processed,
so local runs and unit tests do not need network access.
"""
from __future__ import annotations

import logging
from pathlib import Path

try:
    from .common import (
        DOWNLOADS_DIR_NAME,
        download_cache_path,
        video_id,
        wav_properties,
    )
except ImportError:  # direct execution: python pipeline/main.py
    from common import (
        DOWNLOADS_DIR_NAME,
        download_cache_path,
        video_id,
        wav_properties,
    )

LOG = logging.getLogger(__name__)
DOWNLOADS_DIR = Path(DOWNLOADS_DIR_NAME)


def _usable(path: Path) -> bool:
    """A cached file is reusable only if it matches the workers' audio format."""
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        duration, channels, rate = wav_properties(path)
        return duration > 0 and channels == 1 and rate == 16000
    except Exception:  # noqa: BLE001 - any unreadable cache file is unusable
        return False


def download_audio(url: str, download_dir: Path | str = DOWNLOADS_DIR) -> Path:
    """Return a mono 16 kHz WAV for ``url``, reusing a cached download.

    The filename is derived from the video ID (or a URL hash for non-YouTube
    links), so reruns reuse ``./downloads/<id>.wav`` instead of downloading.
    """
    import yt_dlp  # lazy: only needed for remote inputs

    root = Path(download_dir)
    target = download_cache_path(url, root)
    if _usable(target):
        LOG.info("Reuse downloaded audio: %s", target)
        return target

    root.mkdir(parents=True, exist_ok=True)
    LOG.info("Downloading %s -> %s", url, target)
    options = {
        "format": "bestaudio/best",
        "outtmpl": str(root / f"{video_id(url)}.%(ext)s"),
        "quiet": True,
        "noplaylist": True,
        # yt-dlp ignores postprocessor_args nested inside a postprocessor
        # entry; this top-level form is what actually reaches ffmpeg.
        "postprocessor_args": {"ffmpeg": ["-ac", "1", "-ar", "16000"]},
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "wav",
        }],
    }
    with yt_dlp.YoutubeDL(options) as ydl:
        ydl.download([url])
    if not _usable(target):
        raise RuntimeError(f"Download/conversion failed: expected {target} was not produced")
    return target
