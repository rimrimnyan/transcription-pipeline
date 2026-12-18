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
    has_no_transcript_text,
    is_stale,
    make_row,
    merge_rows,
    relocate_row,
    transcript_text,
)

STEP3_TURNS = [
    {"id": 0, "speaker": "SPEAKER_00", "text": "hello there"},
    {"id": 1, "speaker": "SPEAKER_01", "text": "hi"},
    {"id": 2, "speaker": None, "text": "hmm"},
]
STEP3_TEXT = "SPEAKER_00: hello there\nSPEAKER_01: hi\nUNKNOWN: hmm"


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


def test_transcript_text_formats_speaker_labels_and_handles_missing_payloads():
    payload = {"turns": STEP3_TURNS, "note": "final"}
    assert transcript_text(payload) == STEP3_TEXT
    assert transcript_text(canonical_json(payload)) == STEP3_TEXT
    # An integer speaker id is rendered verbatim, as elsewhere in the codebase.
    assert transcript_text({"turns": [{"speaker": 0, "text": "ok"}]}) == "0: ok"
    for missing in (None, "", "   ", "not-json", canonical_json({"stage": "step3"}),
                    canonical_json({"turns": []})):
        assert transcript_text(missing) is None


def test_make_row_derives_text_from_step3_and_keeps_failures_null(provenance):
    prov = provenance()
    spec = InputSpec(path="/a.wav")
    steps = {
        "step1": canonical_json({"stage": "step1"}),
        "step2": canonical_json({"stage": "step2"}),
        "step3": canonical_json({"turns": STEP3_TURNS}),
    }
    ok = make_row(spec, "h1", steps, True, None, prov)
    assert ok["text"] == STEP3_TEXT
    assert set(ok) == set(COLUMNS)

    # No step3 (or an empty/shapeless one) means no transcript, even on success.
    for failed_steps in (empty_steps(), {"step1": steps["step1"]},
                         {"step1": steps["step1"], "step2": steps["step2"]},
                         {**steps, "step3": None},
                         {**steps, "step3": canonical_json({"turns": []})},
                         {**steps, "step3": canonical_json({"stage": "step3"})}):
        row = make_row(spec, "h1", failed_steps, False, "boom", prov)
        assert row["text"] is None
    zero_turns = make_row(spec, "h1", {**steps, "step3": canonical_json({"turns": []})},
                          True, None, prov)
    assert zero_turns["text"] is None


def test_zero_or_blank_turns_are_no_text_and_dirty_step3(provenance):
    """Zero-turn step3 used to be a clean cache hit; it must now be dirty.

    The orchestrator reruns such an item's step3 and, if the result still
    has no text, evicts the row to the skip list -- a cached zero-turn row
    must never simply be reused as a success.
    """
    prov = provenance()
    shapeless = {s: canonical_json({"stage": s}) for s in ("step1", "step2")}

    for step3_payload in (
        {"turns": []},
        {"turns": [{"speaker": "SPEAKER_00", "text": ""}]},
        {"turns": [{"speaker": "SPEAKER_00", "text": "   "}]},
        {"turns": None},
    ):
        payload = canonical_json(step3_payload)
        assert has_no_transcript_text(payload) is True
        row = make_row(InputSpec(path="/a.wav"), "h1",
                       {**shapeless, "step3": payload}, True, None, prov)
        assert row["text"] is None or row["text"].strip().endswith(":")
        assert dirty_steps(row, "h1", prov) == ["step3"]

    # Non-empty text is unaffected, and still a clean cache hit.
    good = make_row(InputSpec(path="/a.wav"), "h1",
                    {**shapeless, "step3": canonical_json({"turns": STEP3_TURNS})},
                    True, None, prov)
    assert has_no_transcript_text(good["step3"]) is False
    assert dirty_steps(good, "h1", prov) == []

    # Shape alone is not silence: missing/shapeless payloads are not
    # no-text (they stay on the usual missing-dirty path only when absent).
    assert has_no_transcript_text(None) is False
    assert has_no_transcript_text(canonical_json({"stage": "step3"})) is False
    assert has_no_transcript_text("not-json") is False


def test_text_is_not_a_stage_for_staleness(provenance):
    prov = provenance()
    steps = {s: canonical_json({"stage": s}) for s in STAGES}
    steps["step3"] = canonical_json({"turns": STEP3_TURNS})
    row = make_row(InputSpec(path="/a.wav"), "h1", steps, True, None, prov)
    assert row["text"] == STEP3_TEXT
    assert dirty_steps(row, "h1", prov) == []

    changed_text = {**row, "text": "SPEAKER_00: a different transcript"}
    assert dirty_steps(changed_text, "h1", prov) == []
    assert "text" not in STAGES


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
    assert ok["text"] is None  # shape-less step3 payloads have no turns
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
    assert bad["text"] is None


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


def _cached_row(provenance, path="/a.wav", digest="h1", local_path=None, remote=False):
    """A fully populated, clean row; pass the provenance() fixture result."""
    steps = {
        "step1": canonical_json({"stage": "step1", "path": path}),
        "step2": canonical_json({"stage": "step2", "path": path}),
        "step3": canonical_json({"turns": STEP3_TURNS}),
    }
    spec = InputSpec(path=path, local_path=local_path, is_remote=remote)
    return make_row(spec, digest, steps, True, None, provenance)


def test_merge_is_content_keyed_and_rewrites_path_on_rename(provenance):
    prov = provenance()
    old = _cached_row(prov)
    incoming = relocate_row(old, InputSpec(path="/b.wav"))

    merged = merge_rows([old], [incoming])

    assert len(merged) == 1
    assert merged[0]["path"] == "/b.wav"
    assert merged[0]["local_path"] is None
    for field in ("step1", "step2", "step3", "text", "success", "message", "hash"):
        assert merged[0][field] == old[field]
    for column in PROVENANCE_COLUMNS:
        assert merged[0][column] == old[column]
    # A path move alone is still a clean cache hit (no stage is dirty).
    assert dirty_steps(merged[0], "h1", prov) == []


def test_merge_keeps_cached_payloads_for_bare_incoming_row(provenance):
    old = _cached_row(provenance())
    merged = merge_rows([old], [{"path": "/b.wav", "local_path": None, "hash": "h1"}])

    assert len(merged) == 1
    assert merged[0]["path"] == "/b.wav"
    assert merged[0]["step1"] == old["step1"]
    assert merged[0]["step2"] == old["step2"]
    assert merged[0]["step3"] == old["step3"]
    assert merged[0]["text"] == STEP3_TEXT
    assert merged[0]["whisper_language"] == old["whisper_language"]


def test_merge_explicit_none_stage_clears_cached_payload_on_rename(provenance):
    prov = provenance()
    old = _cached_row(prov)
    incoming = relocate_row(old, InputSpec(path="/b.wav"))
    # Interim row from an interrupted rerun: no stage payload is available yet.
    for stage in STAGES:
        incoming[stage] = None
    incoming["text"] = "STALE"  # must not survive clearing step3

    merged = merge_rows([old], [incoming])

    assert len(merged) == 1
    assert merged[0]["path"] == "/b.wav"
    assert all(merged[0][stage] is None for stage in STAGES)
    assert merged[0]["text"] is None
    assert dirty_steps(merged[0], "h1", prov) == list(STAGES)


def test_merge_none_hash_rows_only_match_by_path():
    first = {"path": "/a.wav", "hash": None, "step1": "first"}
    second = {"path": "/b.wav", "hash": None, "step1": "second"}
    empty_hash = {"path": "/c.wav", "hash": "", "step1": "third"}

    merged = merge_rows([first, second], [empty_hash])
    assert [row["path"] for row in merged] == ["/a.wav", "/b.wav", "/c.wav"]
    assert [row["step1"] for row in merged] == ["first", "second", "third"]

    # A row without a hash still upserts by path, last one winning.
    updated = {"path": "/a.wav", "hash": None, "step1": "updated"}
    merged = merge_rows([first], [updated])
    assert len(merged) == 1
    assert merged[0]["step1"] == "updated"


def test_merge_in_batch_identical_bytes_collapse_to_last_path(provenance, caplog):
    prov = provenance()
    incoming = []
    for index, path in enumerate(("/a.wav", "/b.wav", "/c.wav")):
        row = _cached_row(prov, path=path, digest="h1")
        row["step1"] = canonical_json({"path": path, "index": index})
        incoming.append(row)

    with caplog.at_level(logging.WARNING):
        merged = merge_rows([], incoming)

    assert len(merged) == 1
    assert merged[0]["path"] == "/c.wav"
    assert json.loads(merged[0]["step1"]) == {"path": "/c.wav", "index": 2}
    assert "Duplicate audio hash" in caplog.text


def test_merge_same_path_changed_bytes_updates_in_place(provenance):
    prov = provenance()
    old = _cached_row(prov, path="/a.wav", digest="h1")
    other = _cached_row(prov, path="/other.wav", digest="h3")
    updated = _cached_row(prov, path="/a.wav", digest="h2")

    merged = merge_rows([old, other], [updated])

    assert [row["path"] for row in merged] == ["/a.wav", "/other.wav"]
    assert merged[0]["hash"] == "h2"
    assert merged[0]["step1"] == updated["step1"]
    assert dirty_steps(merged[0], "h2", prov) == []  # content change is the only signal


def test_merge_hash_match_takes_colliding_path_and_drops_occupant(provenance, caplog):
    prov = provenance()
    moved = _cached_row(prov, path="/a.wav", digest="h1")
    occupant = _cached_row(prov, path="/c.wav", digest="h2")

    with caplog.at_level(logging.WARNING):
        merged = merge_rows([moved, occupant],
                            [relocate_row(moved, InputSpec(path="/c.wav"))])

    assert "Dropping row for /c.wav (hash h2)" in caplog.text
    assert len(merged) == 1
    assert merged[0]["path"] == "/c.wav"
    assert merged[0]["hash"] == "h1"
    assert merged[0]["step1"] == moved["step1"]
    assert merged[0]["text"] == moved["text"]


def test_merge_local_path_follows_rewrite_for_local_and_url(provenance):
    prov = provenance()
    url = "https://youtu.be/abc123XYZ09"
    downloaded = "/downloads/abc123XYZ09.wav"

    # A downloaded row moved onto a local path loses the stale download path.
    remote_row = _cached_row(prov, path=url, digest="h1", local_path=downloaded, remote=True)
    merged = merge_rows([remote_row], [relocate_row(remote_row, InputSpec(path="/local.wav"))])
    assert len(merged) == 1
    assert merged[0]["path"] == "/local.wav"
    assert merged[0]["local_path"] is None

    # A local row moved onto a URL stores that URL's current download path.
    local_row = _cached_row(prov, path="/old.wav", digest="h2")
    url_spec = InputSpec(path=url, local_path=downloaded, is_remote=True)
    merged = merge_rows([local_row], [relocate_row(local_row, url_spec)])
    assert len(merged) == 1
    assert merged[0]["path"] == url
    assert merged[0]["local_path"] == downloaded


def test_merge_relocated_legacy_row_still_backfills_text(provenance):
    old = _cached_row(provenance())
    old.pop("text")  # parquet written before the column existed
    merged = merge_rows([old], [relocate_row(old, InputSpec(path="/b.wav"))])
    assert merged[0]["path"] == "/b.wav"
    assert merged[0]["text"] == STEP3_TEXT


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
