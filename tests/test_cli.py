"""GPU-free CLI smoke tests: batching, caching, isolation, serve and install."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from pipeline import main, store
from pipeline.common import file_hash


@pytest.fixture
def cli_env(tmp_path, monkeypatch, wav_file):
    monkeypatch.chdir(tmp_path)
    long_wav = wav_file("long.wav", 1.0)
    short_wav = wav_file("short.wav", 0.1)
    listing = tmp_path / "list.txt"
    listing.write_text("# links\nhttps://youtu.be/abc123XYZ09\n", encoding="utf-8")
    downloads = tmp_path / "downloads"
    remote_wav = wav_file("downloads/abc123XYZ09.wav", 1.0)
    monkeypatch.setattr(main, "DOWNLOADS_DIR", downloads)
    monkeypatch.setattr(main, "download_audio", lambda url, directory: remote_wav)
    monkeypatch.setattr(main, "_validate_audio", lambda audio: SimpleNamespace(duration=1.0))
    calls: list[str] = []

    def fake_worker(script, *args, env=None):
        calls.append(script)
        target = args[2] if script == "qwen_worker.py" else args[1]
        Path(target).write_text(json.dumps({"script": script}), encoding="utf-8")

    monkeypatch.setattr(main, "_run_worker", fake_worker)
    return SimpleNamespace(
        runner=CliRunner(), long_wav=long_wav, short_wav=short_wav,
        listing=listing, remote_wav=remote_wav, calls=calls, cwd=tmp_path,
    )


def test_run_multiple_inputs_writes_only_parquet(cli_env):
    env = cli_env
    result = env.runner.invoke(main.app, [
        "--log-level", "DEBUG", "run",
        str(env.long_wav), str(env.short_wav), str(env.listing),
    ])
    assert result.exit_code == 0, result.output

    rows = store.read_rows()
    assert {r["path"] for r in rows} == {
        str(env.long_wav.resolve()), "https://youtu.be/abc123XYZ09"
    }
    by_path = {r["path"]: r for r in rows}
    assert by_path["https://youtu.be/abc123XYZ09"]["local_path"] == str(env.remote_wav)
    assert by_path["https://youtu.be/abc123XYZ09"]["hash"] == file_hash(env.remote_wav)
    assert by_path[str(env.long_wav.resolve())]["local_path"] is None
    assert all(r["success"] and r["message"] is None for r in rows)
    assert all(set(json.loads(r[s])) == {"script"} for r in rows for s in ("step1", "step2", "step3"))
    assert len(env.calls) == 6  # three stages for each of two items

    # Too-short wav is excluded entirely and no JSON/TXT/manifest files appear.
    assert str(env.short_wav.resolve()) not in by_path
    for name in ("final.json", "final.txt", "manifest.json", "whisper.json", "nemotron.json"):
        assert not (env.cwd / name).exists()
    assert (env.cwd / "transcripts.parquet").is_file()


def test_unchanged_rows_skip_and_force_reruns(cli_env):
    env = cli_env
    args = ["run", str(env.long_wav), str(env.listing)]
    assert env.runner.invoke(main.app, args).exit_code == 0
    assert len(env.calls) == 6

    env.calls.clear()
    assert env.runner.invoke(main.app, args).exit_code == 0
    assert env.calls == []

    env.calls.clear()
    assert env.runner.invoke(main.app, args + ["--force"]).exit_code == 0
    assert len(env.calls) == 6
    assert len(store.read_rows()) == 2  # upsert, not duplicate


def test_one_failing_item_does_not_abort_the_batch(cli_env, monkeypatch):
    env = cli_env
    original = main._run_worker

    def failing_worker(script, *args, **kwargs):
        if script == "nemotron_worker.py" and str(args[0]) == str(env.long_wav):
            raise subprocess.CalledProcessError(
                1, ["nemotron"], stderr="model exploded\nextra detail"
            )
        return original(script, *args, **kwargs)

    monkeypatch.setattr(main, "_run_worker", failing_worker)
    result = env.runner.invoke(main.app, ["run", str(env.long_wav), str(env.listing)])
    assert result.exit_code == 0, result.output
    rows = {r["path"]: r for r in store.read_rows()}
    assert len(rows) == 2
    failed = rows[str(env.long_wav.resolve())]
    assert failed["success"] is False
    assert "model exploded" in failed["message"]
    assert json.loads(failed["step1"]) == {"script": "whisper_worker.py"}
    assert failed["step2"] is None and failed["step3"] is None
    assert rows["https://youtu.be/abc123XYZ09"]["success"] is True


def test_run_txt_listing_with_directory_expands(cli_env, wav_file):
    env = cli_env
    first = wav_file("clips/a.wav", 1.0)
    second = wav_file("clips/nested/b.wav", 1.0)
    listing = env.cwd / "dirlist.txt"
    listing.write_text(f"{env.cwd / 'clips'}\n", encoding="utf-8")

    result = env.runner.invoke(main.app, ["run", str(listing)])
    assert result.exit_code == 0, result.output

    rows = {r["path"]: r for r in store.read_rows()}
    assert set(rows) == {str(first.resolve()), str(second.resolve())}
    assert all(r["success"] for r in rows.values())
    assert len(env.calls) == 6  # three stages for each of two wavs


def test_min_duration_option_can_include_short_wav(cli_env):
    env = cli_env
    result = env.runner.invoke(main.app, [
        "run", str(env.short_wav), "--min-duration", "0.05",
    ])
    assert result.exit_code == 0, result.output
    assert len(store.read_rows()) == 1


def test_serve_and_install_still_dispatch_helper_scripts(monkeypatch):
    called: list[str] = []
    monkeypatch.setattr(main, "_run_script", lambda name, env=None: called.append(name))
    runner = CliRunner()
    assert runner.invoke(main.app, ["serve", "--gpu", "1"]).exit_code == 0
    assert runner.invoke(main.app, ["install"]).exit_code == 0
    assert called == ["start_nemotron_server.sh", "reinstall_env.sh"]
