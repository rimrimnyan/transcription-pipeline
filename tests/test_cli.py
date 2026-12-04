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

    def fake_batch(stage, manifest_items, env=None, language="tl", model=None, batch_size=32, **kwargs):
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

    def failing_batch(stage, manifest_items, env=None, language="tl", model=None, batch_size=32, **kwargs):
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
        return original(stage, manifest_items, env=env, language=language, model=model, batch_size=batch_size)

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
    # New semantics: one subprocess per stage regardless of --batch-size;
    # batch-size controls only internal flushing inside the worker.
    assert len(env.calls) == 3
    assert [s for s, _ in env.calls] == ["step1", "step2", "step3"]
    assert all(len(keys) == 2 for _, keys in env.calls)
    # No step2 call happens before step1 completes, and no step3 before step2.
    assert [s for s, _ in env.calls].index("step2") > [s for s, _ in env.calls].index("step1")
    assert [s for s, _ in env.calls].index("step3") > [s for s, _ in env.calls].index("step2")
    rows = {r["path"]: r for r in store.read_rows()}
    assert len(rows) == 2
    assert all(r["success"] for r in rows.values())


def test_default_batch_size_chunks_at_32(cli_env, wav_file):
    env = cli_env
    wavs = [wav_file(f"many/{i:03d}.wav", 1.0) for i in range(33)]

    result = env.runner.invoke(main.app, ["run"] + [str(w) for w in wavs])
    assert result.exit_code == 0, result.output
    # New semantics: one subprocess per stage; default --batch-size 32 does
    # NOT create per-chunk subprocesses. Each stage manifest contains all 33
    # items; batch-size only controls internal flushing inside the worker.
    assert len(env.calls) == 3
    assert [s for s, _ in env.calls] == ["step1", "step2", "step3"]
    assert all(len(keys) == 33 for _, keys in env.calls)
    rows = {r["path"]: r for r in store.read_rows()}
    assert len(rows) == 33
    assert all(r["success"] for r in rows.values())

    # Explicit --batch-size 0 still means all items in one internal chunk;
    # subprocess count stays 3 with 33-item manifests.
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


def test_stage_subprocess_crash_preserves_partial_results_and_marks_remainder_failed(
    cli_env, wav_file, monkeypatch
):
    """A stage crash flushes at chunk boundaries; successes are kept, remainder fails."""
    import subprocess

    env = cli_env
    wavs = [wav_file(f"crash/{i}.wav", 1.0) for i in range(3)]
    keys = [str(w.resolve()) for w in wavs]

    # Preserve original fake for non-crashing stages.
    original_fake = env.calls  # list, but we will replace the function

    def crashing_batch(stage, manifest_items, env=None, language="tl", model=None, batch_size=32, **kwargs):
        # Manifest is built in stage order; verify batch_size is forwarded.
        assert batch_size in (32, 1, 0)
        env_fixture = cli_env  # avoid shadowing env param
        env_fixture.calls.append((stage, [m["key"] for m in manifest_items]))
        if stage == "step2":
            # Simulate: worker processed first item, flushed, then died.
            first = manifest_items[0]
            Path(first["output"]).write_text(json.dumps({"stage": stage}), encoding="utf-8")
            partial = [{"key": first["key"], "ok": True, "message": None}]
            err = subprocess.CalledProcessError(1, ["batch_worker"], stderr="worker boom")
            err.partial_outcomes = {first["key"]: (True, None)}  # type: ignore[attr-defined]
            err.partial_list = partial  # type: ignore[attr-defined]
            raise err
        # step1 and step3 behave normally
        outcomes = {}
        for item in manifest_items:
            Path(item["output"]).write_text(json.dumps({"stage": stage}), encoding="utf-8")
            outcomes[item["key"]] = (True, None)
        return outcomes

    monkeypatch.setattr(main, "_run_batch_stage", crashing_batch)

    result = env.runner.invoke(main.app, ["run"] + [str(w) for w in wavs])
    assert result.exit_code == 0, result.output

    rows = {r["path"]: r for r in store.read_rows()}
    assert len(rows) == 3
    # First key had step2 partial success; it should have step1 and step2, and after step3 it completes.
    assert json.loads(rows[keys[0]]["step1"]) == {"stage": "step1"}
    assert json.loads(rows[keys[0]]["step2"]) == {"stage": "step2"}
    assert rows[keys[0]]["success"] is True  # survived to step3
    # Remaining two items never completed step2; marked failed with batch error.
    for k in keys[1:]:
        assert rows[k]["success"] is False
        assert "worker boom" in rows[k]["message"] or "batch" in rows[k]["message"]
        assert json.loads(rows[k]["step1"]) == {"stage": "step1"}
        assert rows[k]["step2"] is None
        assert rows[k]["step3"] is None
    # Failed step2 items excluded from step3: only the survivor reached step3.
    step3_keys = [keys for stage, keys in env.calls if stage == "step3"]
    assert len(step3_keys) == 1
    assert step3_keys[0] == [keys[0]]

    # Parquet was persisted after the partial (crash) and after stages.
    # At minimum: interim + step1 + step2(partial) + step3 + final = 5 writes.
    # We already asserted that via other tests; no need to count here.


def test_rerun_after_step2_failure_skips_cached_step1(cli_env, monkeypatch):
    """A stage-2 failure caches step1; a rerun must not call step1 again for that item."""
    env = cli_env
    long_key = str(env.long_wav.resolve())
    remote_key = "https://youtu.be/abc123XYZ09"

    # First run: step2 fails for the local wav only; remote succeeds fully.
    orig_fake = main._run_batch_stage

    def failing_batch(stage, manifest_items, env=None, language="tl", model=None, batch_size=32, **kwargs):
        # Record every batch call in env.calls (avoid shadowing the env param).
        env_calls = cli_env.calls
        env_calls.append((stage, [m["key"] for m in manifest_items]))
        if stage == "step2":
            outcomes = {}
            for item in manifest_items:
                if item["key"] == long_key:
                    outcomes[item["key"]] = (False, "model exploded")
                else:
                    Path(item["output"]).write_text(json.dumps({"stage": stage}), encoding="utf-8")
                    outcomes[item["key"]] = (True, None)
            return outcomes
        outcomes = {}
        for item in manifest_items:
            Path(item["output"]).write_text(json.dumps({"stage": stage}), encoding="utf-8")
            outcomes[item["key"]] = (True, None)
        return outcomes

    monkeypatch.setattr(main, "_run_batch_stage", failing_batch)

    result = env.runner.invoke(main.app, ["run", str(env.long_wav), str(env.listing)])
    assert result.exit_code == 0, result.output
    rows = {r["path"]: r for r in store.read_rows()}
    assert rows[long_key]["success"] is False
    assert json.loads(rows[long_key]["step1"]) == {"stage": "step1"}
    assert rows[long_key]["step2"] is None and rows[long_key]["step3"] is None
    assert rows[remote_key]["success"] is True

    # Second run: all stages succeed. Step1 should NOT be rerun for the cached item.
    env.calls.clear()

    def succeeding_batch(stage, manifest_items, env=None, language="tl", model=None, batch_size=32, **kwargs):
        cli_env.calls.append((stage, [m["key"] for m in manifest_items]))
        outcomes = {}
        for item in manifest_items:
            Path(item["output"]).write_text(json.dumps({"stage": stage}), encoding="utf-8")
            outcomes[item["key"]] = (True, None)
        return outcomes

    monkeypatch.setattr(main, "_run_batch_stage", succeeding_batch)

    result2 = env.runner.invoke(main.app, ["run", str(env.long_wav), str(env.listing)])
    assert result2.exit_code == 0, result2.output

    # No step1 batch should run: long_wav's step1 is cached, remote is fully cached.
    assert "step1" not in [s for s, _ in env.calls]
    # Only the previously failed item needs step2 and step3.
    assert [keys for s, keys in env.calls if s == "step2"] == [[long_key]]
    assert [keys for s, keys in env.calls if s == "step3"] == [[long_key]]

    rows2 = {r["path"]: r for r in store.read_rows()}
    assert rows2[long_key]["success"] is True
    assert all(json.loads(rows2[long_key][s]) == {"stage": s} for s in ("step1", "step2", "step3"))
    assert rows2[remote_key]["success"] is True
