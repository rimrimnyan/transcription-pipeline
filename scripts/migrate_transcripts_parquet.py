#!/usr/bin/env python3
"""One-off migration of an existing ``transcripts.parquet`` to the current schema.

Uses the pipeline's parquet stack (pyarrow), so no extra dependency is needed.
``text`` is recomputed from each row's ``step3`` payload with the same
``common.transcript_text`` derivation the pipeline uses; legacy columns that
are missing are filled with nulls. Version columns are left untouched because
the format is semantically identical.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from pipeline import store
from pipeline.common import COLUMNS, transcript_text

DEFAULT_PATH = Path("./transcripts.parquet")


def migrate_table(table: pa.Table) -> pa.Table:
    """Return ``table`` with the current column order, types and derived text."""
    if store.SCHEMA.names != list(COLUMNS):  # pragma: no cover - schema drift
        raise RuntimeError("Parquet schema and common.COLUMNS are out of sync")
    payloads = (table.column("step3").to_pylist()
                if "step3" in table.column_names else [None] * table.num_rows)
    texts = [transcript_text(payload) for payload in payloads]
    arrays = []
    for field in store.SCHEMA:
        if field.name == "text":
            arrays.append(pa.array(texts, type=field.type))
        elif field.name in table.column_names:
            column = table.column(field.name)
            arrays.append(column if column.type == field.type
                          else pc.cast(column, field.type))
        else:
            arrays.append(pa.nulls(table.num_rows, type=field.type))
    return pa.Table.from_arrays(arrays, schema=store.SCHEMA)


def write_atomic(table: pa.Table, path: Path) -> Path:
    """Atomically replace ``path`` with ``table`` via a same-directory temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    os.close(descriptor)
    temporary = Path(temp_name)
    try:
        pq.write_table(table, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Backfill text and align an existing transcripts.parquet "
                    "with common.COLUMNS using pyarrow."
    )
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH,
                        help=f"parquet file to migrate (default: {DEFAULT_PATH})")
    parser.add_argument("--backup", action="store_true",
                        help="rename the original to <name>.bak before writing")
    parser.add_argument("--dry-run", action="store_true",
                        help="read and report only; do not change any files")
    args = parser.parse_args(argv)

    migrated = migrate_table(pq.read_table(args.path))
    rows = migrated.num_rows
    texts = migrated.column("text").to_pylist()
    with_text = sum(value is not None for value in texts)
    print(f"path: {args.path}")
    print(f"rows: {rows}")
    print(f"rows with text: {with_text}")
    print(f"rows still null text: {rows - with_text}")
    if args.dry_run:
        print("dry run: no files written")
        return 0

    if args.backup:
        backup = args.path.with_name(args.path.name + ".bak")
        os.replace(args.path, backup)
        print(f"backup: {backup}")
        try:
            write_atomic(migrated, args.path)
        except Exception:
            if not args.path.exists():
                os.replace(backup, args.path)
            raise
    else:
        write_atomic(migrated, args.path)
    print(f"written: {args.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
