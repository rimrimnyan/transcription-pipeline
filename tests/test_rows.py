"""Row construction, staleness and upsert semantics (all GPU-free)."""
from __future__ import annotations

import json
import logging

import pytest

from pipeline.common import (
    COLUMNS,
    PROVENANCE_COLUMNS,
    REQUIRED_COLUMNS,
    SOURCE_FILES,
    STAGES,
    InputSpec,
    build_provenance,
    canonical_json,
    dirty_steps,
    empty_steps,
    file_hash,
    is_stale,
    make_row,
    merge_rows,
)


@pytest.fixture
def provenance(tmp_path):
    for name in SOURCE_FILES:
        (tmp_path / name).write_text(name, encoding="utf-8")
    base = build_provenance("tl", "nemo-model", "qwen-model", tmp_path)

    def make(**overrides):
        return {**base, **overrides}

    return make


def test_canonical_json_is_stable_and_parseable():
    value = {"b": 1, "a": "ñ"}
    assert canonical_json(value) == '{"a":"ñ","b":1}'
    assert json.loads(canonical_json(value)) == value


def test_success_and_failure_row_shape(tmp_path, provenance):
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"wav-bytes")
    digest = file_hash(audio)
    steps = empty_steps()
    steps.update({s: canonical_json({"stage": s}) for s in STAGES})
    spec = InputSpec(path=str(audio.resolve()), local_path=str(audio.resolve()))
    prov = provenance()

    ok = make_row(spec, digest, steps, True, None, prov)
    assert set(ok) == set(COLUMNS)
    assert tuple(REQUIRED_COLUMNS + PROVENANCE_COLUMNS) == COLUMNS
    assert ok["path"] == str(audio.resolve())
    assert ok["local_path"] is None  # local inputs have no download path
    assert ok["hash"] == digest
    assert ok["success"] is True and ok["message"] is None
    for stage in STAGES:
        assert json.loads(ok[stage]) == {"stage": stage}
    assert ok["whisper_language"] == "tl"
    assert ok["nemotron_model"] == prov["nemotron_model"]
    assert ok["qwen_model"] == prov["qwen_model"]
    assert ok["pipeline_version"] == prov["pipeline_version"]
    assert ok["schema_version"] == prov["schema_version"]
    assert set(json.loads(ok["source_sha256"])) == set(SOURCE_FILES)

    bad = make_row(spec, digest, {"step1": steps["step1"]}, False, "boom", prov)
    assert bad["success"] is False
    assert bad["message"] == "boom"
    assert bad["step1"] == steps["step1"]
    assert bad["step2"] is None and bad["step3"] is None


def test_remote_row_keeps_url_as_key_and_hashes_downloaded_bytes(provenance):
    url = "https://youtu.be/abc123XYZ09"
    spec = InputSpec(path=url, local_path="/cache/abc123XYZ09.wav", is_remote=True)
    row = make_row(spec, "hash-of-downloaded-bytes", empty_steps(), False, "failed", provenance())
    assert row["path"] == url
    assert row["local_path"] == "/cache/abc123XYZ09.wav"
    assert row["hash"] == "hash-of-downloaded-bytes"
    assert "abc123XYZ09.wav" not in row["hash"]  # never hash the URL string


def test_merge_upserts_by_path_and_dedupes_last_wins(caplog):
    first = {"path": "/a.wav", "step1": "old", "hash": "h1"}
    other = {"path": "/b.wav", "step1": "other", "hash": "h2"}
    updated = {"path": "/a.wav", "step1": "new", "hash": "h3"}

    with caplog.at_level(logging.WARNING):
        merged = merge_rows([first, other], [updated, dict(updated)])
    assert [row["path"] for row in merged] == ["/a.wav", "/b.wav"]
    assert merged[0]["step1"] == "new"
    assert "Duplicate row for /a.wav" in caplog.text


def test_merge_does_not_warn_on_routine_cache_hit_upsert(caplog):
    existing = [{"path": "/a.wav", "step1": "cached"}]
    incoming = [{"path": "/a.wav", "step1": "cached"}]
    with caplog.at_level(logging.WARNING):
        merged = merge_rows(existing, incoming)
    assert len(merged) == 1
    assert "Duplicate row" not in caplog.text


def test_staleness_tracks_hash_provenance_force_and_partial_results(provenance):
    prov = provenance()
    steps = {s: canonical_json({"stage": s}) for s in STAGES}
    row = make_row(
        InputSpec(path="/a.wav"), "h1", steps, True, None, prov
    )

    assert dirty_steps(row, "h1", prov) == []
    assert not is_stale(row, "h1", prov)
    assert dirty_steps(row, "h1", prov, force=True) == list(STAGES)
    assert dirty_steps(row, "h2", prov) == list(STAGES)

    # success=False no longer forces all stages dirty when payloads are valid
    failed = make_row(InputSpec(path="/a.wav"), "h1", steps, False, "boom", prov)
    assert dirty_steps(failed, "h1", prov) == []
    assert not is_stale(failed, "h1", prov)

    assert dirty_steps(row, "h1", provenance(whisper_language="en")) == list(STAGES)
    assert dirty_steps(row, "h1", provenance(nemotron_model="other")) == ["step2", "step3"]
    assert dirty_steps(row, "h1", provenance(qwen_model="other")) == ["step3"]
    assert dirty_steps(row, "h1", provenance(schema_version=2)) == list(STAGES)
    assert dirty_steps(row, "h1", provenance(pipeline_version=99)) == list(STAGES)

    sources = json.loads(prov["source_sha256"])
    sources["qwen_worker.py"] = "changed"
    assert dirty_steps(row, "h1", provenance(source_sha256=canonical_json(sources))) == ["step3"]
    sources["common.py"] = "changed"
    assert dirty_steps(row, "h1", provenance(source_sha256=canonical_json(sources))) == list(STAGES)

    for name in ("store.py", "remote.py"):
        sources = json.loads(prov["source_sha256"])
        sources[name] = "changed"
        assert dirty_steps(row, "h1", provenance(source_sha256=canonical_json(sources))) == list(STAGES)

    partial = dict(row)
    partial["step2"] = None
    assert dirty_steps(partial, "h1", prov) == ["step2", "step3"]
    assert dirty_steps(None, "h1", prov) == list(STAGES)


def test_per_stage_caching_ignores_success_flag(provenance):
    """success=False with valid payloads is payload/provenance-based, not success-based."""
    prov = provenance()
    step1_only = {s: canonical_json({"stage": s}) if s == "step1" else None for s in STAGES}
    step1_and_2 = {s: canonical_json({"stage": s}) if s in ("step1", "step2") else None for s in STAGES}
    all_steps = {s: canonical_json({"stage": s}) for s in STAGES}

    # success=False with valid step1 only -> step1 clean, step2+step3 dirty
    failed_step1 = make_row(InputSpec(path="/a.wav"), "h1", step1_only, False, "step2 boom", prov)
    assert dirty_steps(failed_step1, "h1", prov) == ["step2", "step3"]

    # success=False with valid step1+step2 -> only step3 dirty
    failed_step2 = make_row(InputSpec(path="/a.wav"), "h1", step1_and_2, False, "step3 boom", prov)
    assert dirty_steps(failed_step2, "h1", prov) == ["step3"]

    # success=False with all stages valid -> nothing dirty
    failed_complete = make_row(InputSpec(path="/a.wav"), "h1", all_steps, False, "boom", prov)
    assert dirty_steps(failed_complete, "h1", prov) == []

    # success=False with no steps -> all dirty (failed rows with no steps)
    empty = make_row(InputSpec(path="/a.wav"), "h1", empty_steps(), False, "boom", prov)
    assert dirty_steps(empty, "h1", prov) == list(STAGES)


def test_global_invalidation_overrides_per_stage_caching(provenance):
    prov = provenance()
    steps = {s: canonical_json({"stage": s}) for s in STAGES}
    failed = make_row(InputSpec(path="/a.wav"), "h1", steps, False, "boom", prov)

    # hash change -> all stages dirty regardless of payloads/success
    assert dirty_steps(failed, "h2", prov) == list(STAGES)
    # schema/pipeline version change -> all dirty
    assert dirty_steps(failed, "h1", provenance(schema_version=2)) == list(STAGES)
    assert dirty_steps(failed, "h1", provenance(pipeline_version=99)) == list(STAGES)
    # force -> all dirty
    assert dirty_steps(failed, "h1", prov, force=True) == list(STAGES)
    complete = make_row(InputSpec(path="/a.wav"), "h1", steps, True, None, prov)
    assert dirty_steps(complete, "h2", prov) == list(STAGES)
    assert dirty_steps(complete, "h1", prov, force=True) == list(STAGES)


def test_nemotron_model_change_only_dirties_downstream(provenance):
    prov = provenance()
    steps = {s: canonical_json({"stage": s}) for s in STAGES}
    row = make_row(InputSpec(path="/a.wav"), "h1", steps, True, None, prov)
    assert dirty_steps(row, "h1", provenance(nemotron_model="other")) == ["step2", "step3"]
    # Even when success is False, nemotron_model change leaves step1 clean
    failed = make_row(InputSpec(path="/a.wav"), "h1", steps, False, "boom", prov)
    assert dirty_steps(failed, "h1", provenance(nemotron_model="other")) == ["step2", "step3"]


def test_empty_payload_strings_are_dirty(provenance):
    prov = provenance()
    steps = {s: canonical_json({"stage": s}) for s in STAGES}
    # empty string payload is treated as missing -> dirty
    row_empty_step1 = make_row(InputSpec(path="/a.wav"), "h1", {"step1": "", "step2": steps["step2"], "step3": steps["step3"]}, False, "boom", prov)
    assert dirty_steps(row_empty_step1, "h1", prov) == list(STAGES)  # empty step1 cascades to all
    row_empty_step2 = make_row(InputSpec(path="/a.wav"), "h1", {"step1": steps["step1"], "step2": "", "step3": steps["step3"]}, True, None, prov)
    assert dirty_steps(row_empty_step2, "h1", prov) == ["step2", "step3"]
    row_empty_step3 = make_row(InputSpec(path="/a.wav"), "h1", {"step1": steps["step1"], "step2": steps["step2"], "step3": "   "}, True, None, prov)
    assert dirty_steps(row_empty_step3, "h1", prov) == ["step3"]
    # Also direct dict manipulation with empty string
    row = make_row(InputSpec(path="/a.wav"), "h1", steps, True, None, prov)
    row["step1"] = ""
    assert dirty_steps(row, "h1", prov) == list(STAGES)
    row2 = dict(make_row(InputSpec(path="/a.wav"), "h1", steps, True, None, prov))
    row2["step2"] = ""
    assert dirty_steps(row2, "h1", prov) == ["step2", "step3"]
