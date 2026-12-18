"""GPU-free tests for the persistent silence-skip hash cache.

The CLI is exercised with a fake batch runner, so no model or GPU is loaded.
"""
from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf
from typer.testing import CliRunner

from pipeline import main, store
from pipeline.common import (
    NEMOTRON_MODEL,
    QWEN_MODEL,
    STAGES,
    InputSpec,
    build_provenance,
    canonical_json,
    file_hash,
    make_row,
)

SILENT = SimpleNamespace(
    ratio=0.0, max_dbfs=-90.0, noise_floor_dbfs=-90.0, threshold_dbfs=-90.0,
    frames=40, active_frames=0,
)


@pytest.fixture
def cli(tmp_path, monkeypatch, wav_file):
    monkeypatch.chdir(tmp_path)
    calls: list[tuple] = []

    def fake_batch(stage, manifest_items, env=None, language="tl", model=None,
                   batch_size=32, **kwargs):
        calls.append((stage, [item["key"] for item in manifest_items]))
        outcomes = {}
        for item in manifest_items:
            Path(item["output"]).write_text(json.dumps({"stage": stage}), encoding="utf-8")
            outcomes[item["key"]] = (True, None)
        return outcomes

    monkeypatch.setattr(main, "_run_batch_stage", fake_batch)
    return SimpleNamespace(runner=CliRunner(), cwd=tmp_path, wav=wav_file, calls=calls)


def invoke(cli, *inputs, extra=()):
    return cli.runner.invoke(
        main.app, ["--log-level", "INFO", "run", *(str(p) for p in inputs), *extra]
    )


def spy_speech(monkeypatch):
    measured: list[Path] = []

    def measure(audio):
        measured.append(Path(audio))
        return SILENT

    monkeypatch.setattr(main, "speech_ratio", measure)
    return measured


def skip_values():
    return pq.read_table(store.SKIP_HASHES_PATH).column("hash").to_pylist()


def test_silent_hash_recorded_then_skipped_without_measurement(cli, monkeypatch):
    silent = cli.wav("silent.wav", 1.0)
    digest = file_hash(silent)
    measured = spy_speech(monkeypatch)
    assert not store.SKIP_HASHES_PATH.exists()  # created lazily

    first = invoke(cli, silent, extra=["--min-speech-ratio", "0.1"])
    assert first.exit_code == 0, first.output
    assert measured == [silent]
    assert skip_values() == [digest]
    assert store.read_rows() == []
    assert cli.calls == []
    assert "speech ratio" in first.output.lower()
    assert "no parquet row" in first.output

    measured.clear()
    second = invoke(cli, silent, extra=["--min-speech-ratio", "0.1"])
    assert second.exit_code == 0, second.output
    assert measured == []  # no speech re-measurement on a skip-file hit
    assert store.read_rows() == []
    assert cli.calls == []
    assert str(silent.resolve()) in second.output
    assert digest in second.output  # the log names path and hash


def test_force_remeasures_and_does_not_duplicate_hash(cli, monkeypatch):
    silent = cli.wav("silent.wav", 1.0)
    digest = file_hash(silent)
    measured = spy_speech(monkeypatch)
    assert invoke(cli, silent, extra=["--min-speech-ratio", "0.1"]).exit_code == 0
    assert len(measured) == 1

    measured.clear()
    forced = invoke(cli, silent, extra=["--min-speech-ratio", "0.1", "--force"])
    assert forced.exit_code == 0, forced.output
    assert measured == [silent]  # --force bypasses the lookup but still gates
    assert skip_values() == [digest]
    assert store.read_rows() == []
    assert cli.calls == []


def test_duration_skip_is_not_recorded(cli, monkeypatch):
    short = cli.wav("short.wav", 0.1)
    measured = spy_speech(monkeypatch)

    result = invoke(cli, short, extra=["--min-speech-ratio", "0.1"])
    assert result.exit_code == 0, result.output
    assert "duration below --min-duration" in result.output
    assert measured == []
    assert not store.SKIP_HASHES_PATH.exists()
    assert store.read_rows() == []


def test_transcripts_row_wins_over_stale_skip_hash(cli, monkeypatch):
    silent = cli.wav("cached.wav", 1.0)
    digest = file_hash(silent)
    row = make_row(
        InputSpec(path=str(silent.resolve())), digest,
        {stage: canonical_json({"stage": stage}) for stage in STAGES},
        True, None, build_provenance("tl", NEMOTRON_MODEL, QWEN_MODEL),
    )
    store.write_rows([row])
    store.write_skip_hashes([digest])
    measured = spy_speech(monkeypatch)

    result = invoke(cli, silent, extra=["--min-speech-ratio", "0.9"])
    assert result.exit_code == 0, result.output
    assert measured == []
    assert cli.calls == []
    assert "unchanged hash and provenance" in result.output
    assert "previously skipped" not in result.output
    rows = store.read_rows()
    assert len(rows) == 1 and rows[0]["hash"] == digest and rows[0]["success"] is True
    assert skip_values() == [digest]  # cache left untouched, no rewrite


def test_duplicate_hashes_dedupe_and_write_is_atomic(cli, monkeypatch):
    first = cli.wav("a.wav", 1.0)
    second = cli.wav("b.wav", 1.0)
    second.write_bytes(first.read_bytes())
    digest = file_hash(first)
    measured = spy_speech(monkeypatch)
    replaced = []
    original_replace = store.os.replace

    def spy_replace(src, dst):
        replaced.append((Path(src).name, Path(dst).name))
        return original_replace(src, dst)

    monkeypatch.setattr(store.os, "replace", spy_replace)
    result = invoke(cli, first, second, extra=["--min-speech-ratio", "0.1"])
    assert result.exit_code == 0, result.output
    assert len(measured) == 2  # both copies were gated before the end-of-collection write
    assert skip_values() == [digest]
    skip_replaced = [pair for pair in replaced if pair[1] == "skip_hashes.parquet"]
    assert len(skip_replaced) == 1
    assert not list(cli.cwd.glob("*.tmp")) and not list(cli.cwd.glob(".*.tmp"))
    assert store.read_rows() == []
    assert cli.calls == []


@pytest.mark.parametrize("payload", [b"not a parquet", b""])
def test_corrupt_or_empty_file_warns_and_is_repaired(cli, monkeypatch, payload):
    silent = cli.wav("silent.wav", 1.0)
    digest = file_hash(silent)
    store.SKIP_HASHES_PATH.write_bytes(payload)
    measured = spy_speech(monkeypatch)

    result = invoke(cli, silent, extra=["--min-speech-ratio", "0.1"])
    assert result.exit_code == 0, result.output
    assert "Could not read skip_hashes.parquet" in result.output
    assert "treating it as empty" in result.output
    assert measured == [silent]
    assert skip_values() == [digest]
    assert store.read_rows() == []


def test_zero_threshold_still_consults_persisted_skip_file(cli, monkeypatch):
    silent = cli.wav("silent.wav", 1.0)
    digest = file_hash(silent)
    store.write_skip_hashes([digest])
    measured = spy_speech(monkeypatch)

    result = invoke(cli, silent, extra=["--min-speech-ratio", "0.0"])
    assert result.exit_code == 0, result.output
    assert measured == []
    assert digest in result.output
    assert store.read_rows() == []
    assert cli.calls == []


def test_skip_file_schema_is_single_string_column_without_index(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert store.read_skip_hashes() == set()  # missing file is not an error
    path = store.write_skip_hashes(["b", "a", "b"])  # duplicates are deduped on write
    assert path == store.SKIP_HASHES_PATH
    table = pq.read_table(path)
    assert table.schema.names == ["hash"]
    assert table.schema.field("hash").type == pa.string()
    assert table.column("hash").to_pylist() == ["a", "b"]
    assert store.read_skip_hashes() == {"a", "b"}
    assert not list(tmp_path.glob("*.tmp")) and not list(tmp_path.glob(".*.tmp"))


def test_invalid_null_and_empty_hash_values_are_ignored(tmp_path, caplog):
    path = tmp_path / "skip.parquet"
    pq.write_table(
        pa.Table.from_arrays(
            [pa.array(["good", None, "", "good"], type=pa.string())], names=["hash"]
        ),
        path,
    )
    with caplog.at_level(logging.WARNING, logger="transcript"):
        assert store.read_skip_hashes(path) == {"good"}
    assert "Ignored 2 invalid hash value(s)" in caplog.text
    assert str(path) in caplog.text

    caplog.clear()
    numeric = tmp_path / "numeric.parquet"
    pq.write_table(pa.table({"hash": pa.array([1, 2], type=pa.int64())}), numeric)
    with caplog.at_level(logging.WARNING, logger="transcript"):
        assert store.read_skip_hashes(numeric) == set()
    assert "Ignored 2 invalid hash value(s)" in caplog.text


def test_skip_file_without_hash_column_warns_and_is_treated_as_empty(cli, monkeypatch):
    silent = cli.wav("silent.wav", 1.0)
    digest = file_hash(silent)
    pq.write_table(pa.table({"other": ["x"]}), store.SKIP_HASHES_PATH)
    measured = spy_speech(monkeypatch)

    result = invoke(cli, silent, extra=["--min-speech-ratio", "0.1"])
    assert result.exit_code == 0, result.output
    assert "has no 'hash' column; treating it as empty" in result.output
    assert measured == [silent]
    assert skip_values() == [digest]  # repaired by the next silence skip
    assert store.read_rows() == []


def test_remote_input_hashes_download_once_before_skip_lookup(cli, monkeypatch):
    url = "https://youtu.be/abc123XYZ09"
    downloaded = cli.wav("downloads/abc123XYZ09.wav", 1.0)
    digest = file_hash(downloaded)
    monkeypatch.setattr(main, "DOWNLOADS_DIR", cli.cwd / "downloads")
    monkeypatch.setattr(main, "download_audio", lambda _url, _dir: downloaded)
    hashed = []
    real_hash = main.file_hash

    def counting_hash(path):
        hashed.append(Path(path))
        return real_hash(path)

    monkeypatch.setattr(main, "file_hash", counting_hash)
    store.write_skip_hashes([digest])
    measured = spy_speech(monkeypatch)

    result = invoke(cli, url, extra=["--min-speech-ratio", "0.1"])
    assert result.exit_code == 0, result.output
    assert hashed == [downloaded]  # one hash of the downloaded bytes, not the URL
    assert measured == []  # skip-file hit before any speech measurement
    assert digest in result.output
    assert result.output.count("previously skipped") == 1
    assert store.read_rows() == []
    assert cli.calls == []


def test_no_new_skips_does_not_create_skip_file(cli, monkeypatch):
    silent = cli.wav("silent.wav", 1.0)  # gate disabled: no silence skip at all
    measured = spy_speech(monkeypatch)

    result = invoke(cli, silent, extra=["--min-speech-ratio", "0.0"])
    assert result.exit_code == 0, result.output
    assert measured == []
    assert not store.SKIP_HASHES_PATH.exists()
    rows = store.read_rows()
    assert len(rows) == 1 and rows[0]["success"] is True


def test_stale_skip_hashes_with_transcripts_rows_are_pruned(cli, monkeypatch):
    cached = cli.wav("cached.wav", 1.0)
    cached_hash = file_hash(cached)
    cached_row = make_row(
        InputSpec(path=str(cached.resolve())), cached_hash,
        {stage: canonical_json({"stage": stage}) for stage in STAGES},
        True, None, build_provenance("tl", NEMOTRON_MODEL, QWEN_MODEL),
    )
    store.write_rows([cached_row])
    silent = cli.wav("new-silent.wav", 0.9)  # distinct bytes from the cached wav
    new_hash = file_hash(silent)
    assert new_hash != cached_hash
    keeper = "from-another-run"
    store.write_skip_hashes([cached_hash, keeper])
    measured = spy_speech(monkeypatch)

    result = invoke(cli, silent, extra=["--min-speech-ratio", "0.1"])
    assert result.exit_code == 0, result.output
    assert set(skip_values()) == {keeper, new_hash}
    assert cached_hash not in skip_values()
    assert store.read_skip_hashes() == {keeper, new_hash}
    assert measured == [silent]
    rows = store.read_rows()
    assert len(rows) == 1 and rows[0]["path"] == str(cached.resolve())


def test_write_re_reads_skip_file_to_merge_concurrent_additions(cli, monkeypatch):
    silent = cli.wav("silent.wav", 1.0)
    digest = file_hash(silent)
    store.write_skip_hashes(["initial-hash"])
    reads = []
    real_read = main.read_skip_hashes

    def counting_read():
        reads.append(1)
        values = real_read()
        # Simulate another run adding a hash after our initial read.
        return values | {"other-run-hash"} if len(reads) == 2 else values

    monkeypatch.setattr(main, "read_skip_hashes", counting_read)
    spy_speech(monkeypatch)

    result = invoke(cli, silent, extra=["--min-speech-ratio", "0.1"])
    assert result.exit_code == 0, result.output
    assert len(reads) == 2
    assert set(skip_values()) == {"initial-hash", "other-run-hash", digest}


GOOD_STEP3 = {"turns": [{"speaker": "SPEAKER_00", "text": "hello there"}]}


def install_step3_payloads(monkeypatch, cli, payloads_by_name, rows_at_step3=None):
    """Replace the batch runner: step3 payloads chosen by wav file name.

    ``payloads_by_name`` is read at call time, so a test can mutate it
    between runs (e.g. good text first, zero turns under --force later).
    """

    def fake_batch(stage, manifest_items, env=None, language="tl", model=None,
                   batch_size=32, **kwargs):
        cli.calls.append((stage, [item["key"] for item in manifest_items]))
        if stage == "step3" and rows_at_step3 is not None:
            rows_at_step3.append(store.read_rows())
        outcomes = {}
        for item in manifest_items:
            if stage == "step3":
                payload = payloads_by_name.get(Path(item["key"]).name, GOOD_STEP3)
            else:
                payload = {"stage": stage}
            Path(item["output"]).write_text(json.dumps(payload), encoding="utf-8")
            outcomes[item["key"]] = (True, None)
        return outcomes

    monkeypatch.setattr(main, "_run_batch_stage", fake_batch)


def test_zero_text_result_evicted_and_hash_skipped_on_later_runs(cli, monkeypatch):
    no_text = cli.wav("no-text.wav", 1.0)
    good = cli.wav("good.wav", 1.1)  # distinct bytes from no-text.wav
    no_text_digest, good_digest = file_hash(no_text), file_hash(good)
    assert no_text_digest != good_digest
    rows_at_step3 = []
    install_step3_payloads(
        monkeypatch, cli, {"no-text.wav": {"turns": []}}, rows_at_step3)

    result = invoke(cli, no_text, good)
    assert result.exit_code == 0, result.output
    # The step3 batch ran for both items and an interim (pre-step3) row for
    # the no-text item had already been persisted by the earlier flushes...
    assert [stage for stage, _ in cli.calls] == ["step1", "step2", "step3"]
    assert any(
        any(row["path"] == str(no_text.resolve()) for row in rows)
        for rows in rows_at_step3
    )
    # ...but the final parquet has no row for it (interim flush included),
    # while the item with real text is stored untouched.
    rows = store.read_rows()
    assert [row["path"] for row in rows] == [str(good.resolve())]
    assert rows[0]["success"] is True and rows[0]["text"] == "SPEAKER_00: hello there"
    assert rows[0]["hash"] == good_digest
    # Its hash landed in the skip list (written after the evicting
    # transcripts write, so pruning did not remove it); the good hash did not.
    assert skip_values() == [no_text_digest]
    assert "produced no text" in result.output
    assert "skip_hashes.parquet" in result.output

    # Later run: skipped via the skip file with no model work at all.
    cli.calls.clear()
    again = invoke(cli, no_text, good)
    assert again.exit_code == 0, again.output
    assert cli.calls == []
    assert [row["path"] for row in store.read_rows()] == [str(good.resolve())]
    assert skip_values() == [no_text_digest]

    # --force bypasses the skip lookup, reruns, and is re-evicted the same
    # way (no row, no duplicated skip hash).
    cli.calls.clear()
    forced = invoke(cli, no_text, good, extra=["--force"])
    assert forced.exit_code == 0, forced.output
    assert [stage for stage, _ in cli.calls] == ["step1", "step2", "step3"]
    assert [row["path"] for row in store.read_rows()] == [str(good.resolve())]
    assert skip_values() == [no_text_digest]


@pytest.mark.parametrize("payload", [
    {"turns": [{"speaker": "SPEAKER_00", "text": ""}]},
    {"turns": [{"speaker": "SPEAKER_00", "text": "   "}]},
])
def test_blank_turn_text_is_no_text_and_evicted(cli, monkeypatch, payload):
    wav = cli.wav("blank.wav", 1.0)
    digest = file_hash(wav)
    install_step3_payloads(monkeypatch, cli, {"blank.wav": payload})

    result = invoke(cli, wav)
    assert result.exit_code == 0, result.output
    assert store.read_rows() == []
    assert skip_values() == [digest]
    assert "produced no text" in result.output


def test_force_rerun_to_zero_text_removes_preexisting_row(cli, monkeypatch):
    """Eviction must beat the pre-run snapshot, not just the pending row."""
    wav = cli.wav("evict.wav", 1.0)
    digest = file_hash(wav)
    payloads = {"evict.wav": GOOD_STEP3}
    install_step3_payloads(monkeypatch, cli, payloads)

    assert invoke(cli, wav).exit_code == 0
    rows = store.read_rows()
    assert len(rows) == 1 and rows[0]["success"] is True
    assert rows[0]["text"] == "SPEAKER_00: hello there"

    # Same bytes, forced rerun, now zero turns: the previously stored row
    # (in the `existing` snapshot every merge starts from) must not
    # resurrect the item as a success.
    payloads["evict.wav"] = {"turns": []}
    cli.calls.clear()
    result = invoke(cli, wav, extra=["--force"])
    assert result.exit_code == 0, result.output
    assert [stage for stage, _ in cli.calls] == ["step1", "step2", "step3"]
    assert store.read_rows() == []
    assert skip_values() == [digest]
    assert "produced no text" in result.output


def test_legacy_zero_turn_row_reruns_only_step3_then_evicts(cli, monkeypatch):
    """A cached {"turns": []} row is dirty step3, never a clean reuse."""
    wav = cli.wav("legacy.wav", 1.0)
    digest = file_hash(wav)
    row = make_row(
        InputSpec(path=str(wav.resolve())), digest,
        {
            "step1": canonical_json({"stage": "step1"}),
            "step2": canonical_json({"stage": "step2"}),
            "step3": canonical_json({"turns": []}),
        },
        True, None, build_provenance("tl", NEMOTRON_MODEL, QWEN_MODEL),
    )
    store.write_rows([row])
    install_step3_payloads(monkeypatch, cli, {"legacy.wav": {"turns": []}})

    result = invoke(cli, wav)
    assert result.exit_code == 0, result.output
    # Only step3 reran (step1/step2 payloads were clean-seeded from cache)...
    assert cli.calls == [("step3", [str(wav.resolve())])]
    # ...and the zero result evicted the legacy row into the skip list.
    assert store.read_rows() == []
    assert skip_values() == [digest]


def test_partial_step3_crash_still_evicts_zero_text_success(cli, monkeypatch):
    """A step3 success flushed before a worker crash is evicted, not kept."""
    no_text = cli.wav("crash-no-text.wav", 1.0)
    other = cli.wav("crash-other.wav", 1.1)
    no_text_digest = file_hash(no_text)
    no_text_key = str(no_text.resolve())

    def crashing_batch(stage, manifest_items, env=None, language="tl", model=None,
                       batch_size=32, **kwargs):
        cli.calls.append((stage, [item["key"] for item in manifest_items]))
        if stage == "step3":
            first = manifest_items[0]
            assert first["key"] == no_text_key
            Path(first["output"]).write_text(
                json.dumps({"turns": []}), encoding="utf-8")
            err = subprocess.CalledProcessError(1, ["batch_worker"], stderr="worker boom")
            err.partial_outcomes = {first["key"]: (True, None)}  # type: ignore[attr-defined]
            raise err
        outcomes = {}
        for item in manifest_items:
            Path(item["output"]).write_text(json.dumps({"stage": stage}), encoding="utf-8")
            outcomes[item["key"]] = (True, None)
        return outcomes

    monkeypatch.setattr(main, "_run_batch_stage", crashing_batch)
    result = invoke(cli, no_text, other)
    assert result.exit_code == 0, result.output

    # The flushed zero-turn success was evicted + skip-recorded at the
    # crash-path persist; the unprocessed item remains a failure row.
    rows = store.read_rows()
    assert [row["path"] for row in rows] == [str(other.resolve())]
    assert rows[0]["success"] is False
    assert skip_values() == [no_text_digest]
    assert "produced no text" in result.output


def test_skip_write_failure_warns_and_processing_continues(cli, monkeypatch):
    silent = cli.wav("silent.wav", 1.0)
    t = np.arange(16000) / 16000
    loud = cli.cwd / "loud.wav"
    sf.write(str(loud), (0.5 * np.sin(2 * np.pi * 440 * t)).astype("float32"),
             16000, subtype="FLOAT")

    def broken_write(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(main, "write_skip_hashes", broken_write)

    result = invoke(cli, silent, loud, extra=["--min-speech-ratio", "0.1"])
    assert result.exit_code == 0, result.output
    assert "Could not write skip_hashes.parquet" in result.output
    assert "OSError" in result.output and "disk full" in result.output
    assert not store.SKIP_HASHES_PATH.exists()
    # The silent file produced no row/failure, but the loud one was processed.
    rows = store.read_rows()
    assert len(rows) == 1 and rows[0]["path"] == str(loud.resolve())
    assert rows[0]["success"] is True
    assert [stage for stage, _ in cli.calls] == ["step1", "step2", "step3"]
