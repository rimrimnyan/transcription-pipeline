"""Batch stage runner: load one model once, process a manifest of items.

The orchestrator (``pipeline/main.py``) builds one manifest per (batch, stage)
containing only items that need that stage, runs this script as a subprocess,
and reads the per-item results file.  Per-item failures are recorded in the
results file and the process still exits 0; only a bad manifest or a model-load
failure exits non-zero (the orchestrator then fails every item in the manifest).

Manifest format (JSON list):
  step1: {"key": str, "audio": str, "output": str}
  step2: {"key": str, "audio": str, "output": str, "duration": float}
  step3: {"key": str, "whisper": str, "nemotron": str, "output": str}

Results format (JSON list):
  [{"key": str, "ok": bool, "message": str | None}, ...]
"""
from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

try:
    from .common import read_json, write_json
except ImportError:  # direct execution: python pipeline/batch_worker.py
    from common import read_json, write_json


def _load_step1(language: str):
    try:
        from . import whisper_worker
    except ImportError:
        import whisper_worker
    return whisper_worker.load_model(language)


def _run_step1_item(model, item: dict, language: str) -> None:
    try:
        from . import whisper_worker
    except ImportError:
        import whisper_worker
    data = whisper_worker.transcribe_with_model(model, Path(item["audio"]), language)
    write_json(Path(item["output"]), data)


def _load_step2(model_path: str):
    try:
        from . import nemotron_worker
    except ImportError:
        import nemotron_worker
    return nemotron_worker.load_model(model_path)


def _run_step2_item(model, item: dict, max_tokens: int) -> None:
    try:
        from . import nemotron_worker
    except ImportError:
        import nemotron_worker
    data = nemotron_worker.transcribe_with_model(
        model, Path(item["audio"]), float(item["duration"]), max_tokens
    )
    write_json(Path(item["output"]), data)


def _load_step3(model_path: str):
    try:
        from . import qwen_worker
    except ImportError:
        import qwen_worker
    return qwen_worker.load_model(model_path)


def _run_step3_item(model, item: dict, max_tokens: int) -> None:
    try:
        from . import qwen_worker
    except ImportError:
        import qwen_worker
    whisper_text = read_json(Path(item["whisper"]))["text"]
    nemo = read_json(Path(item["nemotron"]))
    data = qwen_worker.reconcile_with_model(model, whisper_text, nemo, max_tokens)
    write_json(Path(item["output"]), data)


def run_manifest(stage: str, manifest: Path, results: Path,
                 language: str = "tl", model: str | None = None,
                 max_tokens: int = 0) -> list[dict]:
    items = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if not isinstance(items, list):
        raise ValueError(f"Manifest must be a JSON list: {manifest}")

    if stage == "step1":
        loaded = _load_step1(language)
    elif stage == "step2":
        if not model:
            raise ValueError("step2 requires --model")
        loaded = _load_step2(model)
    elif stage == "step3":
        if not model:
            raise ValueError("step3 requires --model")
        loaded = _load_step3(model)
    else:
        raise ValueError(f"Unknown stage: {stage}")

    outcomes: list[dict] = []
    for item in items:
        key = item.get("key", "?")
        try:
            if stage == "step1":
                _run_step1_item(loaded, item, language)
            elif stage == "step2":
                _run_step2_item(loaded, item, max_tokens or 16384)
            else:
                _run_step3_item(loaded, item, max_tokens or 4096)
            outcomes.append({"key": key, "ok": True, "message": None})
            print(f"{stage} OK {key}", flush=True)
        except Exception as exc:  # noqa: BLE001 - record per-item failure, keep batch going
            detail = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            outcomes.append({"key": key, "ok": False, "message": f"{type(exc).__name__}: {detail}"})
            try:
                out = item.get("output")
                if out and Path(out).is_file():
                    Path(out).unlink()
            except OSError:
                pass
            print(f"{stage} FAILED {key}: {detail}", flush=True)
    Path(results).write_text(json.dumps(outcomes, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    failed = sum(1 for o in outcomes if not o["ok"])
    print(f"{stage}: {len(outcomes) - failed} ok, {failed} failed -> {results}", flush=True)
    return outcomes


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("step1", "step2", "step3"))
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--language", default="tl")
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-tokens", type=int, default=0)
    args = parser.parse_args(argv)
    run_manifest(args.stage, args.manifest, args.results,
                 language=args.language, model=args.model,
                 max_tokens=args.max_tokens)


if __name__ == "__main__":
    main()
