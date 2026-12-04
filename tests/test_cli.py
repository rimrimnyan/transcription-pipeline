"""GPU-free CLI smoke tests: batched stages, caching, isolation, serve/install."""
from __future__ import annotations

import json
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
    calls: list[tuple] = []

    def fake_batch(stage, manifest_items, env=None, language="tl", model=None):
        calls.append((stage, [m["key"] for m in manifest_items]))
        outcomes = {}
        for item in manifest_items:
            Path(item["output"]).write_text(json.dumps({"stage": stage}), encoding="utf-8")
            outcomes[item["key"]] = (True, None)
        return outcomes

    monkeypatch.setattr(main, "_run_batch_stage", fake_batch)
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
    assert all(set(json.loads(r[s])) == {"stage"} for r in rows for s in ("step1", "step2", "step3"))
    # One model load per stage for the whole batch (default batch-size 32 fits both).
    assert [stage for stage, _ in env.calls] == ["step1", "step2", "step3"]
    assert all(len(keys) == 2 for _, keys in env.calls)

    # Too-short wav is excluded entirely and no JSON/TXT/manifest files appear.
    assert str(env.short_wav.resolve()) not in by_path
    for name in ("final.json", "final.txt", "manifest.json", "whisper.json", "nemotron.json"):
        assert not (env.cwd / name).exists()
    assert (env.cwd / "transcripts.parquet").is_file()


def test_unchanged_rows_skip_and_force_reruns(cli_env):
    env = cli_env
    args = ["run", str(env.long_wav), str(env.listing)]
    assert env.runner.invoke(main.app, args).exit_code == 0
    assert [s for s, _ in env.calls] == ["step1", "step2", "step3"]

    env.calls.clear()
    assert env.runner.invoke(main.app, args).exit_code == 0
    assert env.calls == []

    env.calls.clear()
    assert env.runner.invoke(main.app, args + ["--force"]).exit_code == 0
    assert [s for s, _ in env.calls] == ["step1", "step2", "step3"]
    assert len(store.read_rows()) == 2  # upsert, not duplicate


def test_one_failing_item_does_not_abort_the_batch(cli_env, monkeypatch):
    fixture = cli_env
    original = main._run_batch_stage
    long_wav = fixture.long_wav

    def failing_batch(stage, manifest_items, env=None, language="tl", model=None):
        if stage == "step2":
            # Fail step2 for the local wav only; succeed for the remote URL.
            long_key = str(long_wav.resolve())
            outcomes = {}
            for item in manifest_items:
                if item["key"] == long_key:
                    outcomes[item["key"]] = (False, "model exploded\nextra detail")
                else:
                    Path(item["output"]).write_text(json.dumps({"stage": stage}),
                                                    encoding="utf-8")
                    outcomes[item["key"]] = (True, None)
            fixture.calls.append((stage, [m["key"] for m in manifest_items]))
            return outcomes
        return original(stage, manifest_items, env=env, language=language, model=model)

    monkeypatch.setattr(main, "_run_batch_stage", failing_batch)
    result = fixture.runner.invoke(main.app, ["run", str(fixture.long_wav), str(fixture.listing)])
    assert result.exit_code == 0, result.output
    rows = {r["path"]: r for r in store.read_rows()}
    assert len(rows) == 2
    failed = rows[str(fixture.long_wav.resolve())]
    assert failed["success"] is False
    assert "model exploded" in failed["message"]
    assert json.loads(failed["step1"]) == {"stage": "step1"}
    assert failed["step2"] is None and failed["step3"] is None
    assert rows["https://youtu.be/abc123XYZ09"]["success"] is True
    # The failed item must skip step3: only the survivor reaches the step3 batch.
    step3_calls = [keys for stage, keys in fixture.calls if stage == "step3"]
    assert len(step3_calls) == 1
    assert step3_calls[0] == ["https://youtu.be/abc123XYZ09"]


def test_batch_size_chunks_items_into_separate_model_loads(cli_env):
    env = cli_env
    result = env.runner.invoke(main.app, [
        "run", str(env.long_wav), str(env.listing), "--batch-size", "1",
    ])
    assert result.exit_code == 0, result.output
    # Stage-major: two items x three stages, one item per chunk = six loads.
    assert len(env.calls) == 6
    assert [s for s, _ in env.calls] == ["step1", "step1", "step2", "step2", "step3", "step3"]
    assert all(len(keys) == 1 for _, keys in env.calls)
    # No step2 call happens before all step1 calls complete, and no step3
    # call happens before all step2 calls complete.
    first_step2 = next(i for i, (s, _) in enumerate(env.calls) if s == "step2")
    last_step1 = max(i for i, (s, _) in enumerate(env.calls) if s == "step1")
    assert first_step2 > last_step1
    first_step3 = next(i for i, (s, _) in enumerate(env.calls) if s == "step3")
    last_step2 = max(i for i, (s, _) in enumerate(env.calls) if s == "step2")
    assert first_step3 > last_step2
    rows = {r["path"]: r for r in store.read_rows()}
    assert len(rows) == 2
    assert all(r["success"] for r in rows.values())


def test_default_batch_size_chunks_at_32(cli_env, wav_file):
    env = cli_env
    wavs = [wav_file(f"many/{i:03d}.wav", 1.0) for i in range(33)]

    result = env.runner.invoke(main.app, ["run"] + [str(w) for w in wavs])
    assert result.exit_code == 0, result.output
    # Stage-major default batch-size 32: 33 items -> [32, 1] chunks within
    # each stage = 6 model loads ordered step1,step1,step2,step2,step3,step3.
    assert len(env.calls) == 6
    assert [s for s, _ in env.calls] == ["step1", "step1", "step2", "step2", "step3", "step3"]
    assert [len(keys) for _, keys in env.calls] == [32, 1, 32, 1, 32, 1]
    for stage in ("step1", "step2", "step3"):
        assert [len(keys) for s, keys in env.calls if s == stage] == [32, 1]
    # No step2 call happens before all step1 calls complete (and likewise
    # no step3 before all step2).
    first_step2 = next(i for i, (s, _) in enumerate(env.calls) if s == "step2")
    last_step1 = max(i for i, (s, _) in enumerate(env.calls) if s == "step1")
    assert first_step2 > last_step1
    first_step3 = next(i for i, (s, _) in enumerate(env.calls) if s == "step3")
    last_step2 = max(i for i, (s, _) in enumerate(env.calls) if s == "step2")
    assert first_step3 > last_step2
    rows = {r["path"]: r for r in store.read_rows()}
    assert len(rows) == 33
    assert all(r["success"] for r in rows.values())

    # Explicit --batch-size 0 still means all items in one batch.
    env.calls.clear()
    result = env.runner.invoke(
        main.app, ["run"] + [str(w) for w in wavs] + ["--batch-size", "0", "--force"]
    )
    assert result.exit_code == 0, result.output
    assert [s for s, _ in env.calls] == ["step1", "step2", "step3"]
    assert all(len(keys) == 33 for _, keys in env.calls)


def test_parquet_is_written_after_each_stage(cli_env, monkeypatch):
    env = cli_env
    writes = []
    real_write = main.write_rows

    def counting_write(rows, path=None):
        writes.append(len(rows))
        if path is None:
            return real_write(rows)
        return real_write(rows, path)

    monkeypatch.setattr(main, "write_rows", counting_write)
    result = env.runner.invoke(main.app, ["run", str(env.long_wav), str(env.listing)])
    assert result.exit_code == 0, result.output
    # Initial interim + 3 stage persists + final write.
    assert len(writes) >= 5


def test_validation_failure_becomes_failed_row_without_processing(cli_env, monkeypatch):
    env = cli_env
    long_key = str(env.long_wav.resolve())

    def validate(audio):
        if Path(audio) == env.long_wav:
            raise ValueError("Cannot read audio: boom")
        return SimpleNamespace(duration=1.0)

    monkeypatch.setattr(main, "_validate_audio", validate)
    result = env.runner.invoke(main.app, ["run", str(env.long_wav), str(env.listing)])
    assert result.exit_code == 0, result.output
    rows = {r["path"]: r for r in store.read_rows()}
    assert rows[long_key]["success"] is False
    assert "boom" in rows[long_key]["message"]
    assert rows[long_key]["step1"] is None
    assert rows["https://youtu.be/abc123XYZ09"]["success"] is True
    # Only the valid item reaches any stage batch.
    for _, keys in env.calls:
        assert long_key not in keys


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
    assert [s for s, _ in env.calls] == ["step1", "step2", "step3"]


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
