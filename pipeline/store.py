"""Parquet persistence for transcription results.

The output location is intentionally fixed: ``./transcripts.parquet`` relative
to the current working directory.  Writes go to a temporary file in the same
directory and are then atomically replaced.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

try:
    from .common import COLUMNS, transcript_text
except ImportError:  # direct execution: python pipeline/main.py
    from common import COLUMNS, transcript_text

PARQUET_PATH = Path("transcripts.parquet")

# Step payloads and provenance are JSON strings on purpose: the parquet schema
# stays stable while the serialized stage schemas can evolve independently.
SCHEMA = pa.schema([
    ("path", pa.string()),
    ("local_path", pa.string()),
    ("hash", pa.string()),
    ("step1", pa.string()),
    ("step2", pa.string()),
    ("step3", pa.string()),
    ("text", pa.string()),
    ("success", pa.bool_()),
    ("message", pa.string()),
    ("schema_version", pa.int32()),
    ("whisper_language", pa.string()),
    ("nemotron_model", pa.string()),
    ("qwen_model", pa.string()),
    ("pipeline_version", pa.int32()),
    ("source_sha256", pa.string()),
])

if SCHEMA.names != list(COLUMNS):  # pragma: no cover - guards schema drift
    raise RuntimeError("Parquet schema and common.COLUMNS are out of sync")


def read_rows(path: Path | str = PARQUET_PATH) -> list[dict]:
    """Read existing rows, tolerating older files with missing columns."""
    parquet = Path(path)
    if not parquet.is_file():
        return []
    table = pq.read_table(parquet)
    # Old files have no `text` column. Derive it from their step3 payload before
    # filling missing columns with nulls, so no stage needs to be rerun.
    legacy_text = None
    if "text" not in table.column_names:
        payloads = (table.column("step3").to_pylist()
                    if "step3" in table.column_names else [None] * table.num_rows)
        legacy_text = [transcript_text(payload) for payload in payloads]
    for name in SCHEMA.names:
        if name not in table.column_names:
            field = SCHEMA.field(name)
            values = (pa.array(legacy_text, type=field.type)
                      if name == "text" and legacy_text is not None
                      else pa.nulls(table.num_rows, type=field.type))
            table = table.append_column(field, values)
    return table.select(SCHEMA.names).to_pylist()


def write_rows(rows, path: Path | str = PARQUET_PATH) -> Path:
    """Atomically replace the parquet file with ``rows``."""
    parquet = Path(path)
    parquet.parent.mkdir(parents=True, exist_ok=True)
    normalized = [{name: row.get(name) for name in SCHEMA.names} for row in rows]
    table = pa.Table.from_pylist(normalized, schema=SCHEMA)

    descriptor, temp_name = tempfile.mkstemp(
        dir=str(parquet.parent), prefix=f".{parquet.name}.", suffix=".tmp"
    )
    os.close(descriptor)
    temporary = Path(temp_name)
    try:
        pq.write_table(table, temporary)
        os.replace(temporary, parquet)
    finally:
        if temporary.exists():
            temporary.unlink()
    return parquet
