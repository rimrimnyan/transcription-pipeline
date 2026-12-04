"""Pure input handling tests: txt parsing, globbing, URLs and cache paths."""
from __future__ import annotations

import pytest

from pipeline.common import (
    download_cache_path,
    expand_inputs,
    is_too_short,
    is_url,
    is_youtube_url,
    parse_text_list,
    video_id,
)


def test_parse_text_list_skips_blanks_and_comments():
    text = "\n  # a comment\nhttps://youtu.be/abc123  \n\t\n  local.wav  \n"
    assert parse_text_list(text) == ["https://youtu.be/abc123", "local.wav"]


def test_expand_inputs_recursively_globs_wav_files(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    (tmp_path / "root.wav").touch()
    (nested / "child.wav").touch()
    (nested / "notes.txt").touch()
    (nested / "ignored.mp3").touch()

    specs = expand_inputs([str(tmp_path)])

    assert [s.path for s in specs] == [
        str((nested / "child.wav").resolve()),
        str((tmp_path / "root.wav").resolve()),
    ]
    assert all(s.local_path == s.path and not s.is_remote for s in specs)


def test_expand_inputs_txt_resolves_paths_and_keeps_urls_verbatim(tmp_path, wav_file):
    audio = wav_file("clip.wav")
    listing = tmp_path / "list.txt"
    listing.write_text(
        "# comment\n"
        f"  {audio}  \n"
        "https://www.youtube.com/watch?v=abc123XYZ09\n"
        "\n",
        encoding="utf-8",
    )

    specs = expand_inputs([str(listing)])

    assert len(specs) == 2
    local, remote = specs
    assert local.path == str(audio.resolve())
    assert local.is_remote is False
    assert remote.path == "https://www.youtube.com/watch?v=abc123XYZ09"
    assert remote.local_path is None  # filled only after download
    assert remote.is_remote is True


def test_txt_relative_paths_are_resolved_next_to_the_list(tmp_path, wav_file):
    (tmp_path / "inputs").mkdir()
    audio = wav_file("inputs/elsewhere.wav")
    listing = tmp_path / "inputs" / "list.txt"
    listing.write_text("elsewhere.wav\n", encoding="utf-8")
    # CWD has no elsewhere.wav, so resolution falls back to the txt directory.
    assert expand_inputs([str(listing)])[0].path == str(audio.resolve())


def test_txt_absolute_directory_expands_recursively(tmp_path, wav_file):
    wav_file("clips/a.wav")
    wav_file("clips/nested/b.wav")
    upper = tmp_path / "clips" / "nested" / "C.WAV"
    upper.touch()
    (tmp_path / "clips" / "ignored.mp3").touch()
    listing = tmp_path / "list.txt"
    listing.write_text(f"{tmp_path / 'clips'}\n", encoding="utf-8")

    specs = expand_inputs([str(listing)])

    assert [s.path for s in specs] == [
        str((tmp_path / "clips" / "a.wav").resolve()),
        str((tmp_path / "clips" / "nested" / "C.WAV").resolve()),
        str((tmp_path / "clips" / "nested" / "b.wav").resolve()),
    ]
    assert all(s.local_path == s.path and not s.is_remote for s in specs)


def test_txt_relative_directory_prefers_cwd_then_list_dir(tmp_path, monkeypatch, wav_file):
    # CWD-first: entry matches a directory relative to CWD, not to the list.
    monkeypatch.chdir(tmp_path)
    wav_file("clips/a.wav")
    wav_file("clips/deep/b.wav")
    other = tmp_path / "other"
    other.mkdir()
    listing = other / "list.txt"
    listing.write_text("clips\n", encoding="utf-8")

    specs = expand_inputs([str(listing)])
    assert [s.path for s in specs] == [
        str((tmp_path / "clips" / "a.wav").resolve()),
        str((tmp_path / "clips" / "deep" / "b.wav").resolve()),
    ]

    # Next-to-list: no CWD match, so resolution falls back to the txt directory.
    elsewhere = tmp_path / "lists"
    (elsewhere / "audio" / "sub").mkdir(parents=True)
    (elsewhere / "audio" / "one.wav").touch()
    (elsewhere / "audio" / "sub" / "two.wav").touch()
    listing2 = elsewhere / "list.txt"
    listing2.write_text("audio\n", encoding="utf-8")

    specs2 = expand_inputs([str(listing2)])
    assert [s.path for s in specs2] == [
        str((elsewhere / "audio" / "one.wav").resolve()),
        str((elsewhere / "audio" / "sub" / "two.wav").resolve()),
    ]


def test_expand_inputs_dedupes_last_wins(tmp_path, wav_file):
    audio = wav_file("dup.wav")
    listing = tmp_path / "list.txt"
    listing.write_text(f"{audio}\n{audio}\n", encoding="utf-8")
    specs = expand_inputs([str(audio), str(listing)])
    assert [s.path for s in specs] == [str(audio.resolve())]


def test_expand_inputs_rejects_unsupported_files(tmp_path):
    bad = tmp_path / "song.mp3"
    bad.touch()
    with pytest.raises(ValueError, match="Unsupported input"):
        expand_inputs([str(bad)])
    with pytest.raises(ValueError, match="does not exist"):
        expand_inputs([str(tmp_path / "missing.wav")])


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://www.youtube.com/watch?v=abc123XYZ09", "abc123XYZ09"),
        ("https://youtu.be/abc123XYZ09?t=12", "abc123XYZ09"),
        ("https://www.youtube.com/embed/abc123XYZ09", "abc123XYZ09"),
        ("https://www.youtube.com/shorts/abc123XYZ09", "abc123XYZ09"),
    ],
)
def test_url_detection_and_youtube_video_id(url, expected):
    assert is_url(url)
    assert is_youtube_url(url)
    assert video_id(url) == expected


def test_non_youtube_urls_are_still_detected_with_stable_cache_key():
    url = "https://example.org/audio/track?id=7"
    assert is_url(url)
    assert not is_youtube_url(url)
    assert video_id(url).startswith("url-")
    assert video_id(url) == video_id(url)
    assert video_id(url) != video_id(url + "&x=1")
    assert download_cache_path(url, "downloads").name == f"{video_id(url)}.wav"


def test_local_paths_are_not_mistaken_for_urls(tmp_path):
    local = str(tmp_path / "audio.wav")
    assert not is_url(local)
    assert not is_youtube_url(local)


def test_min_duration_exclusion(tmp_path, wav_file):
    short = wav_file("short.wav", seconds=0.1)
    empty = wav_file("empty.wav", seconds=0)
    good = wav_file("good.wav", seconds=1.0)

    assert is_too_short(short)
    assert is_too_short(empty)
    assert not is_too_short(good)
    assert not is_too_short(short, min_duration=0.05)
    assert is_too_short(good, min_duration=2.0)
