"""Parquet persistence: fixed path, explicit schema and atomic replacement."""
from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline import store
from pipeline.common import (
    COLUMNS,
    InputSpec,
    build_provenance,
    canonical_json,
    make_row,
)


def _row(path, step="{}", success=True, message=None):
    provenance = build_provenance("tl", "nemo", "qwen")
    return make_row(
        InputSpec(path=path), "digest", {"step1": step}, success, message, provenance
    )


def test_schema_matches_required_columns():
    assert store.SCHEMA.names == list(COLUMNS)
    assert store.PARQUET_PATH == store.Path("transcripts.parquet")
    assert str(store.PARQUET_PATH) == "transcripts.parquet"
    assert store.SCHEMA.field("step1").type == pa.string()
    assert store.SCHEMA.field("text").type == pa.string()
    assert store.SCHEMA.names.index("text") == store.SCHEMA.names.index("step3") + 1
    assert store.SCHEMA.field("success").type == pa.bool_()


def test_read_missing_file_returns_empty_list(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert store.read_rows() == []


def test_write_then_read_roundtrip_and_atomic_replace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rows = [_row("/a.wav"), _row("/b.wav")]
    replaced = []
    original = store.os.replace

    def spy(src, dst):
        replaced.append((store.Path(src).name, store.Path(dst).name))
        return original(src, dst)

    monkeypatch.setattr(store.os, "replace", spy)

    store.write_rows(rows)
    assert store.read_rows() == rows
    assert len(replaced) == 1
    assert replaced[0][1] == "transcripts.parquet"
    assert not list(tmp_path.glob(".*.tmp"))

    # Replacing with fewer rows drops the old row and leaves no temp files.
    store.write_rows(rows[:1])
    assert len(store.read_rows()) == 1
    assert len(replaced) == 2
    assert not list(tmp_path.glob(".*.tmp"))


def test_read_rows_tolerates_older_schema_with_missing_columns(tmp_path):
    path = tmp_path / "old.parquet"
    pq.write_table(pa.table({"path": ["/old.wav"], "success": [True]}), path)
    rows = store.read_rows(path)
    assert rows[0]["path"] == "/old.wav"
    assert rows[0]["step1"] is None
    assert rows[0]["text"] is None
    assert rows[0]["source_sha256"] is None


def test_read_rows_backfills_text_from_legacy_step3_payload(tmp_path):
    legacy_schema = pa.schema([f for f in store.SCHEMA if f.name != "text"])
    assert "text" not in legacy_schema.names
    good_step3 = canonical_json({"turns": [
        {"speaker": "SPEAKER_00", "text": "hello there"},
        {"speaker": None, "text": "hmm"},
    ]})
    rows = [
        {"path": "/good.wav", "step3": good_step3, "success": True},
        {"path": "/zero.wav", "step3": canonical_json({"turns": []}), "success": True},
        {"path": "/failed.wav", "success": False},
    ]
    legacy = tmp_path / "old.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=legacy_schema), legacy)

    read = store.read_rows(legacy)
    assert read[0]["text"] == "SPEAKER_00: hello there\nUNKNOWN: hmm"
    assert read[1]["text"] is None  # zero turns: null, not an empty string
    assert read[2]["text"] is None
    assert set(read[0]) == set(COLUMNS)

    # The backfilled value survives a rewrite with the current schema.
    current = tmp_path / "current.parquet"
    store.write_rows(read, current)
    assert store.read_rows(current)[0]["text"] == read[0]["text"]


def test_write_skip_hashes_prunes_only_hashes_with_transcript_rows(tmp_path, monkeypatch):
    """Ordering contract for post-transcription evictions.

    ``write_skip_hashes`` prunes any hash that still has a transcripts row
    (transcript wins). So a no-text hash survives only when the skip write
    happens *after* the evicting transcripts write: with the evicted hash
    absent from ``transcript_hashes`` it is kept, and while the row still
    exists it is pruned -- exactly the pre-existing behavior, unchanged.
    """
    monkeypatch.chdir(tmp_path)
    evicted = "evicted-hash"
    other = "other-hash"

    # After eviction: neither hash has a row, so both survive.
    store.write_skip_hashes([evicted, other], transcript_hashes=set())
    assert store.read_skip_hashes() == {evicted, other}

    # Before eviction (row still present): the hash is pruned, others kept.
    store.write_skip_hashes([evicted, other], transcript_hashes={evicted})
    assert store.read_skip_hashes() == {other}

    # Duplicates collapse and the file stays sorted/unique throughout.
    store.write_skip_hashes([evicted, evicted, other], transcript_hashes=[])
    assert store.read_skip_hashes() == {evicted, other}
