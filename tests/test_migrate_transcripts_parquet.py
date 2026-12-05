"""One-off pyarrow migration: legacy parquet in, current schema and text out."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline import store
from pipeline.common import COLUMNS, canonical_json

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "migrate_transcripts_parquet.py"


def _legacy_parquet(path):
    """Old file: no `text`, no provenance, and an int64 version column."""
    schema = pa.schema([
        ("path", pa.string()),
        ("step3", pa.string()),
        ("success", pa.bool_()),
        ("pipeline_version", pa.int64()),
    ])
    good = canonical_json({"turns": [
        {"speaker": "SPEAKER_00", "text": "hello there"},
        {"speaker": None, "text": "世界"},
    ]})
    rows = [
        {"path": "/good.wav", "step3": good, "success": True, "pipeline_version": 3},
        {"path": "/bad.wav", "step3": "not json", "success": False,
         "pipeline_version": 3},
        {"path": "/none.wav", "step3": None, "success": False, "pipeline_version": 3},
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)
    return rows


def _run(path, *flags):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--path", str(path), *flags],
        cwd=path.parent, capture_output=True, text=True, check=False,
    )


def _load_script_module():
    spec = importlib.util.spec_from_file_location("migrate_transcripts_parquet", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_migration_fills_text_and_aligns_columns(tmp_path):
    path = tmp_path / "transcripts.parquet"
    _legacy_parquet(path)

    result = _run(path)
    assert result.returncode == 0, result.stderr
    assert "rows: 3" in result.stdout
    assert "rows with text: 1" in result.stdout
    assert "rows still null text: 2" in result.stdout

    table = pq.read_table(path)
    assert table.column_names == list(COLUMNS)
    assert table.schema.types == store.SCHEMA.types
    rows = table.to_pylist()
    assert rows[0]["text"] == "SPEAKER_00: hello there\nUNKNOWN: 世界"
    assert rows[1]["text"] is None
    assert rows[2]["text"] is None
    assert rows[0]["path"] == "/good.wav"
    assert rows[0]["schema_version"] is None  # legacy column filled with null
    assert rows[0]["pipeline_version"] == 3  # preserved, cast to int32


def test_backup_keeps_original_and_leaves_no_temp_files(tmp_path):
    path = tmp_path / "transcripts.parquet"
    _legacy_parquet(path)
    backup = path.with_name(path.name + ".bak")

    result = _run(path, "--backup")
    assert result.returncode == 0, result.stderr
    assert f"backup: {backup}" in result.stdout
    assert backup.is_file()
    assert "text" not in pq.read_table(backup).column_names
    assert pq.read_table(path).column_names == list(COLUMNS)
    assert not list(tmp_path.glob(".*.tmp"))


def test_dry_run_changes_nothing(tmp_path):
    path = tmp_path / "transcripts.parquet"
    _legacy_parquet(path)
    before = path.read_bytes()

    result = _run(path, "--dry-run", "--backup")
    assert result.returncode == 0, result.stderr
    assert "dry run: no files written" in result.stdout
    assert path.read_bytes() == before
    assert not path.with_name(path.name + ".bak").exists()


def test_atomic_replace_uses_temp_file(tmp_path, monkeypatch):
    path = tmp_path / "transcripts.parquet"
    _legacy_parquet(path)
    script = _load_script_module()
    replaced = []
    original = script.os.replace

    def spy(src, dst):
        replaced.append((script.Path(src).name, script.Path(dst).name))
        return original(src, dst)

    monkeypatch.setattr(script.os, "replace", spy)
    assert script.main(["--path", str(path)]) == 0
    assert len(replaced) == 1
    assert replaced[0][0].startswith(f".{path.name}.")
    assert replaced[0][0].endswith(".tmp")
    assert replaced[0][1] == path.name
    assert not list(tmp_path.glob(".*.tmp"))


def test_empty_parquet_migrates_to_current_schema(tmp_path):
    path = tmp_path / "transcripts.parquet"
    pq.write_table(pa.table({"path": pa.array([], type=pa.string())}), path)

    result = _run(path)
    assert result.returncode == 0, result.stderr
    assert "rows: 0" in result.stdout
    table = pq.read_table(path)
    assert table.num_rows == 0
    assert table.column_names == list(COLUMNS)
