"""Batch stage runner: load one model once, process a manifest of items.

The orchestrator (``pipeline/main.py``) builds one manifest per stage
containing **all** items that need that stage, runs this script once per stage
as a subprocess, and reads the per-item results file.  ``--batch-size``
controls internal chunking/flushing only: the model is still loaded once,
every item in the manifest is processed in order, per-item outputs are written
incrementally, and the results file is atomically updated after each internal
chunk and at the end so partial progress survives a crash.  Per-item failures
are recorded in the results file and the process still exits 0; only a bad
manifest or a model-load failure exits non-zero (the orchestrator then fails
every unprocessed item in the manifest).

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
import os
import traceback
from pathlib import Path

try:
    from .common import read_json, write_json
    from .vllm_platform import APPLIED_ENV, ensure_vllm_cuda_platform
except ImportError:  # direct execution: python pipeline/batch_worker.py
    from common import read_json, write_json
    from vllm_platform import APPLIED_ENV, ensure_vllm_cuda_platform

# Spawn safety for the vLLM engine-core process: vLLM may start it with
# the "spawn" start method (step2 always does in this repo), and a spawn
# child re-runs this module top-level as __mp_main__ but does not re-run
# the lazily imported step2/step3 worker modules. When the parent already
# engaged the NVML fallback, pipeline/vllm_platform.py sets APPLIED_ENV,
# which the child inherits; re-calling ensure here makes the patch
# effective in the child before vLLM resolves its platform there. In the
# parent (including step1, which never sets the marker) this is a no-op
# and no torch/vLLM import is triggered. See pipeline/vllm_platform.py.
if os.environ.get(APPLIED_ENV) == "1":
    ensure_vllm_cuda_platform()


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


def _atomic_write_results(path: Path, outcomes: list[dict]) -> None:
    """Atomically write the results JSON so a crash cannot leave a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(outcomes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_manifest(stage: str, manifest: Path, results: Path,
                 language: str = "tl", model: str | None = None,
                 max_tokens: int = 0, batch_size: int = 32) -> list[dict]:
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

    def _should_flush(idx: int) -> bool:
        # 1-based index; flush after each internal chunk and at the end.
        count = idx + 1
        if batch_size and batch_size > 0:
            return (count % batch_size == 0) or (count == len(items))
        return count == len(items)

    for idx, item in enumerate(items):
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
        if _should_flush(idx):
            _atomic_write_results(Path(results), outcomes)
    # Empty manifest: still produce an (empty) results file.
    if not items:
        _atomic_write_results(Path(results), outcomes)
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
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Internal chunk size for flushing results/progress; "
                             "0 means one chunk (flush only at the end).")
    args = parser.parse_args(argv)
    run_manifest(args.stage, args.manifest, args.results,
                 language=args.language, model=args.model,
                 max_tokens=args.max_tokens, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
