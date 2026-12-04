"""Parquet persistence: fixed path, explicit schema and atomic replacement."""
from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline import store
from pipeline.common import COLUMNS, InputSpec, build_provenance, make_row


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
    assert rows[0]["source_sha256"] is None
