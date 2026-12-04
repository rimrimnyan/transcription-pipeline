"""Typer CLI and orchestration for the Whisper + Nemotron + Qwen pipeline.

Execution model: collect all inputs first (expand, download, hash, validate;
no model is loaded), then process the collected items stage by stage in
batches. Each stage chunk runs as one subprocess -- the model is loaded
once, every item in that chunk needing the stage is processed, then the
subprocess exits and unloads before the next chunk/stage starts.
Order is always stage-major across the whole collected set:
``all items step1 (chunked) -> all items step2 (chunked) -> all items step3
(chunked)``. Step2 never starts until every step1 chunk is finished, and
step3 never starts until every step2 chunk is finished.
"""

from __future__ import annotations

import os

# Settings the vLLM subprocesses need; applied before they are started.
os.environ["VLLM_MAX_AUDIO_DECODE_DURATION_S"] = "3600"
os.environ["VLLM_MAX_AUDIO_CLIP_FILESIZE_MB"] = "180"
os.environ["PATH"] = "/usr/local/cuda-13/bin:" + os.environ.get("PATH", "")
os.environ["LD_LIBRARY_PATH"] = "/usr/local/cuda-13/lib64:" + os.environ.get(
    "LD_LIBRARY_PATH", ""
)

import json
import logging
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as dist_version
from pathlib import Path

import typer

try:
    from .common import (
        DOWNLOADS_DIR_NAME,
        NEMOTRON_MODEL,
        QWEN_MODEL,
        STAGES,
        InputSpec,
        build_provenance,
        canonical_json,
        dirty_steps,
        empty_steps,
        expand_inputs,
        file_hash,
        is_too_short,
        make_row,
        merge_rows,
        read_json,
    )
    from .remote import download_audio
    from .store import PARQUET_PATH, read_rows, write_rows
except ImportError:  # direct execution: python pipeline/main.py
    from common import (
        DOWNLOADS_DIR_NAME,
        NEMOTRON_MODEL,
        QWEN_MODEL,
        STAGES,
        InputSpec,
        build_provenance,
        canonical_json,
        dirty_steps,
        empty_steps,
        expand_inputs,
        file_hash,
        is_too_short,
        make_row,
        merge_rows,
        read_json,
    )
    from remote import download_audio
    from store import PARQUET_PATH, read_rows, write_rows

BASE = Path(__file__).resolve().parent
REPO_ROOT = BASE.parent
DOWNLOADS_DIR = Path(DOWNLOADS_DIR_NAME)
LOG = logging.getLogger("transcript")

try:
    __version__ = dist_version("transcript")
except PackageNotFoundError:
    __version__ = "0.1.0"

app = typer.Typer(
    name="transcript",
    help="Whisper + Nemotron CTC + Qwen transcription pipeline.",
    no_args_is_help=True,
)


def _configure_logging(level: str | None) -> None:
    if not level:
        return
    numeric = getattr(logging, level.upper(), None)
    if not isinstance(numeric, int):
        raise typer.BadParameter(f"Invalid log level: {level}", param_hint="--log-level")
    logging.basicConfig(
        level=numeric,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"transcript {__version__}")
        raise typer.Exit()


@app.callback()
def _root(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show the version and exit.",
    ),
    log_level: str = typer.Option(
        "INFO", "--log-level", help="Python logging level (DEBUG, INFO, WARNING, ERROR)."
    ),
) -> None:
    """Transcribe audio with speaker labels into ./transcripts.parquet."""
    _configure_logging(log_level)


def _build_step2_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """Build the step2 (Nemotron/vLLM) subprocess env.

    ``VLLM_WORKER_MULTIPROC_METHOD`` is forced to ``spawn`` (overriding any
    inherited ``fork`` value): importing NeMo's SALM vLLM plugin initializes
    the CUDA driver, and forking an engine process after CUDA init hangs or
    crashes engine-core startup. NeMo only ``setdefault()``s this variable,
    so an inherited ``fork`` would otherwise survive and defeat it.
    """
    env = dict(base) if base is not None else dict(os.environ)
    env.update(
        {
            "VLLM_PLUGINS": "nemo_speechlm",
            "VLLM_MAX_AUDIO_DECODE_DURATION_S": "3600",
            "VLLM_MAX_AUDIO_CLIP_FILESIZE_MB": "180",
            "VLLM_USE_V2_MODEL_RUNNER": "0",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        }
    )
    return env


_CHILD_STDERR_LOG_LIMIT = 16384
_CHILD_STDOUT_TAIL_LIMIT = 4000


def _bounded_tail(text: str | None, limit: int) -> tuple[str, bool, int]:
    """Return (tail, truncated, total_len) for child output logging."""
    if not text:
        return "", False, 0
    total = len(text)
    if total <= limit:
        return text, False, total
    return text[-limit:], True, total


def _log_batch_child_failure(stage: str, returncode, stderr, stdout) -> None:
    """Log a failed batch worker's output once at ERROR.

    The full (bounded) stderr goes here so the root cause is visible at the
    default INFO/ERROR level. Per-item messages stay short on purpose: this
    single log is the canonical place for the traceback, not 32 copies of it
    in every row's message.
    """
    stderr_text = stderr if isinstance(stderr, str) else (str(stderr) if stderr else "")
    stdout_text = stdout if isinstance(stdout, str) else (str(stdout) if stdout else "")
    err_tail, err_trunc, err_total = _bounded_tail(stderr_text.strip(), _CHILD_STDERR_LOG_LIMIT)
    out_tail, out_trunc, out_total = _bounded_tail(stdout_text.strip(), _CHILD_STDOUT_TAIL_LIMIT)
    trunc_note = f" (truncated: showing last {_CHILD_STDERR_LOG_LIMIT} of {err_total} chars)" if err_trunc else ""
    message = (
        f"{stage} batch worker failed (exit {returncode}); "
        f"worker stderr{trunc_note}:\n{err_tail or '<empty>'}"
    )
    if out_tail:
        out_note = f" (truncated: showing last {_CHILD_STDOUT_TAIL_LIMIT} of {out_total} chars)" if out_trunc else ""
        message += f"\n{stage} batch worker stdout tail{out_note}:\n{out_tail}"
    LOG.error(message)


def _run_batch_stage(stage: str, manifest_items: list[dict], env=None,
                     language: str = "tl", model=None) -> dict[str, tuple[bool, str | None]]:
    """Run one stage for a batch of items; one model load per call.

    ``manifest_items`` entries carry ``key`` plus stage I/O paths:
    step1 needs ``audio``/``output``; step2 adds ``duration``; step3 needs
    ``whisper``/``nemotron``/``output``.  Returns ``{key: (ok, message)}``.
    Per-item failures are recorded in the results file (exit 0); a non-zero
    exit (e.g. model-load failure) raises and the caller fails the manifest.
    """
    with tempfile.TemporaryDirectory(prefix=f"transcript-{stage}-") as tmp:
        tmp_path = Path(tmp)
        manifest_path = tmp_path / "manifest.json"
        results_path = tmp_path / "results.json"
        manifest_path.write_text(json.dumps(manifest_items, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
        command = [sys.executable, str(BASE / "batch_worker.py"),
                   "--stage", stage,
                   "--manifest", str(manifest_path),
                   "--results", str(results_path)]
        if stage == "step1":
            command += ["--language", language]
        else:
            command += ["--model", str(model)]
        LOG.info("RUN %s (batch of %d: %s)", " ".join(command), len(manifest_items), stage)
        try:
            result = subprocess.run(
                command, cwd=str(Path.cwd()), env=env,
                capture_output=True, text=True, check=True,
            )
        except subprocess.CalledProcessError as exc:
            # Surface the real child traceback at the default log level: it
            # was previously only emitted at DEBUG on success, so engine-core
            # failures (e.g. RuntimeError from fork+CUDA) were invisible.
            _log_batch_child_failure(stage, exc.returncode, exc.stderr, exc.stdout)
            raise
        if result.returncode != 0:  # defensive: non-zero without check=True
            _log_batch_child_failure(stage, result.returncode, result.stderr, result.stdout)
            raise subprocess.CalledProcessError(
                result.returncode, command, output=result.stdout, stderr=result.stderr,
            )
        if result.stdout.strip():
            LOG.info("%s batch: %s", stage, result.stdout.strip())
        if result.stderr.strip():
            LOG.debug("%s batch stderr: %s", stage, result.stderr.strip())
        if not results_path.is_file():
            raise RuntimeError(f"Batch {stage} produced no results file: {results_path}")
        outcomes = json.loads(results_path.read_text(encoding="utf-8"))
        return {entry["key"]: (bool(entry["ok"]), entry.get("message")) for entry in outcomes}


def _run_script(name: str, env: dict[str, str] | None = None) -> None:
    script = REPO_ROOT / "scripts" / name
    if not script.is_file():
        raise typer.BadParameter(f"Missing helper script: {script}")
    completed = subprocess.run(["bash", str(script)], cwd=REPO_ROOT, env=env, check=False)
    if completed.returncode:
        raise typer.Exit(completed.returncode)


def _validate_audio(audio: Path) -> object:
    """Validate local audio; workers decode and resample internally.

    Per-item error, not a batch abort. Any sample rate / channel count is
    accepted here because the workers convert internally.
    """
    import soundfile as sf  # lazy: helpers and tests stay GPU/weight free

    if audio.suffix.lower() != ".wav":
        raise ValueError("Expected a .wav file.")
    try:
        info = sf.info(str(audio))
    except Exception as exc:
        raise ValueError(f"Cannot read audio: {exc}") from exc
    if info.duration <= 0:
        raise ValueError("Audio duration must be positive")
    if info.duration > 3600:
        raise ValueError(
            "Audio exceeds the 3600-second Nemotron decode limit; split it into "
            "shorter recordings."
        )
    return info


def _error_message(exc: Exception) -> str:
    """Summarize a failure for a row's message without dumping worker logs.

    The full worker stderr is logged once at ERROR by
    ``_log_batch_child_failure``; copying it into every item's message would
    repeat a large traceback once per row, so only the last stderr line is
    kept here as a hint.
    """
    message = f"{type(exc).__name__}: {exc}".strip()
    stderr = getattr(exc, "stderr", None)
    if stderr:
        lines = [ln.strip() for ln in str(stderr).strip().splitlines() if ln.strip()]
        if lines:
            hint = lines[-1][-500:]
            if hint and hint not in message[-500:]:
                message += f" [worker stderr last line: {hint}]"
    if len(message) > 2000:
        message = message[:2000] + "… [truncated]"
    return message


@dataclass
class _Item:
    """One collected item that still needs processing."""

    spec: InputSpec
    audio: Path
    digest: str
    duration: float
    dirty: list[str]
    steps: dict[str, str | None] = field(default_factory=empty_steps)
    failed: bool = False
    message: str | None = None


def _chunk(items: list, batch_size: int) -> list[list]:
    if batch_size and batch_size > 0:
        return [items[i:i + batch_size] for i in range(0, len(items), batch_size)]
    return [items] if items else []


@app.command()
def run(
    inputs: list[str] = typer.Argument(
        ...,
        help="One or more .wav files, .txt lists, directories of .wav files, or URLs.",
    ),
    whisper_language: str = typer.Option(
        "tl", "--whisper-language", "-l",
        help="Whisper language code (e.g. tl, en), or 'auto'.",
    ),
    nemotron_model: Path = typer.Option(
        NEMOTRON_MODEL,
        "--nemotron-model",
        resolve_path=True,
        help="Directory containing the Nemotron model weights.",
    ),
    qwen_model: Path = typer.Option(
        QWEN_MODEL,
        "--qwen-model",
        resolve_path=True,
        help="Directory containing the Qwen model weights.",
    ),
    min_duration: float = typer.Option(
        0.5, "--min-duration", min=0.0,
        help="Skip wav files shorter than this many seconds (inclusive threshold).",
    ),
    force: bool = typer.Option(
        False, "--force", "-f", help="Rerun all stages, ignoring cached results."
    ),
    gpu: int = typer.Option(
        0, "--gpu", min=0, help="CUDA device index used by all stages."
    ),
    batch_size: int = typer.Option(
        32, "--batch-size", min=0,
        help="Items per chunk within each stage (stage-major order: all of step1, "
        "then all of step2, then all of step3). Defaults to 32; 0 means all "
        "eligible items for that stage in one chunk.",
    ),
    log_level: str | None = typer.Option(
        None, "--log-level", help="Override the logging level for this run."
    ),
) -> None:
    """Run all three stages and upsert results into ./transcripts.parquet."""
    _configure_logging(log_level)
    try:
        specs = expand_inputs(inputs)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="INPUTS") from exc
    if not specs:
        LOG.warning("No inputs found; nothing to do")
        return

    existing = read_rows()
    by_path = {row["path"]: row for row in existing}
    provenance = build_provenance(whisper_language, nemotron_model, qwen_model)

    env_base = os.environ.copy()
    env_base["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env_nemo = _build_step2_env(env_base)
    env_other = env_base.copy()
    for key in ("VLLM_PLUGINS", "VLLM_USE_V2_MODEL_RUNNER"):
        env_other.pop(key, None)

    # ---- Phase 1: collection (no model is loaded here) ---------------------
    early_rows: list[dict] = []  # validation/download failures -> success=False
    cached_rows: list[dict] = []  # unchanged path+hash+provenance -> reused as-is
    work_items: list[_Item] = []
    skipped = 0
    for spec in specs:
        steps = empty_steps()
        digest = None
        row_spec = spec
        try:
            if spec.is_remote:
                downloaded = download_audio(spec.path, DOWNLOADS_DIR)
                row_spec = InputSpec(spec.path, str(downloaded), True)
                audio = downloaded
            else:
                audio = Path(spec.local_path or spec.path)

            if not audio.is_file():
                raise FileNotFoundError(f"Audio file not found: {audio}")
            digest = file_hash(audio)
            if is_too_short(audio, min_duration):
                LOG.info(
                    "SKIP %s: duration below --min-duration (%.3fs); no parquet row",
                    spec.path, min_duration,
                )
                skipped += 1
                continue
            info = _validate_audio(audio)
        except Exception as exc:  # noqa: BLE001 - isolate this item's failure
            message = _error_message(exc)
            LOG.error("FAILED %s: %s", spec.path, message)
            early_rows.append(make_row(row_spec, digest, steps, False, message, provenance))
            continue

        old_row = by_path.get(spec.path)
        dirty = dirty_steps(old_row, digest, provenance, force)
        if old_row and not dirty:
            LOG.info("SKIP %s: unchanged path, hash and provenance", spec.path)
            cached_rows.append(old_row)
            continue
        LOG.info("COLLECTED %s (stages: %s)", spec.path, ", ".join(dirty))
        # Seed clean stages from the cache; batch dirs materialize them to files.
        if old_row:
            for stage in STAGES:
                if stage not in dirty and old_row.get(stage):
                    steps[stage] = old_row[stage]
        work_items.append(_Item(spec=row_spec, audio=Path(audio), digest=digest,
                                duration=float(info.duration), dirty=dirty, steps=steps))

    # Rows for work items, keyed by path; updated after every stage so a crash
    # keeps partial step payloads (atomic parquet writes throughout).
    pending_rows: dict[str, dict] = {}

    def _persist() -> None:
        merged = merge_rows(existing, cached_rows + early_rows + list(pending_rows.values()))
        write_rows(merged)

    # Stage-major order across the whole collected set: run step1 over ALL
    # items (chunked by batch_size), then step2 over ALL eligible items
    # (chunked), then step3 over ALL eligible items (chunked). A later stage
    # never starts until every chunk of the earlier stage is finished.
    # Per-item failures skip downstream stages; clean/cached stages are
    # excluded from each stage's manifests. One subprocess/model load runs
    # per stage per chunk, with an atomic parquet persist after each chunk.
    for item in work_items:
        # Interim row: not complete until all dirty stages have run.
        pending_rows[item.spec.path] = make_row(
            item.spec, item.digest, dict(item.steps), False,
            "interrupted: batch did not complete (rerun to resume)", provenance,
        )
    if work_items:
        _persist()

    for stage in STAGES:
        needing_all = [it for it in work_items if not it.failed and stage in it.dirty]
        if not needing_all:
            continue
        chunks = _chunk(needing_all, batch_size)
        LOG.info("STAGE %s: %d item(s) in %d chunk(s) (batch-size %d)",
                 stage, len(needing_all), len(chunks), batch_size)
        for chunk_index, chunk in enumerate(chunks):
            LOG.info("BATCH %s %d/%d: %d item(s)",
                     stage, chunk_index + 1, len(chunks), len(chunk))
            with tempfile.TemporaryDirectory(prefix="transcript-batch-") as batch_dir:
                work = Path(batch_dir)
                # Per-item files for this stage chunk only. Step payloads
                # from earlier stages (or the cache) are re-materialized
                # from item.steps so the stage join has its inputs on disk;
                # earlier chunk temp dirs are already gone at this point.
                paths: dict[str, dict[str, Path]] = {}
                for idx, item in enumerate(chunk):
                    item_dir = work / f"item-{idx}"
                    item_dir.mkdir(parents=True, exist_ok=True)
                    item_paths = {
                        "step1": item_dir / "whisper.json",
                        "step2": item_dir / "nemotron.json",
                        "step3": item_dir / "final.json",
                    }
                    paths[item.spec.path] = item_paths
                    if stage == "step3":
                        if item.steps.get("step1"):
                            item_paths["step1"].write_text(item.steps["step1"], encoding="utf-8")
                        if item.steps.get("step2"):
                            item_paths["step2"].write_text(item.steps["step2"], encoding="utf-8")

                manifest: list[dict] = []
                for it in chunk:
                    p = paths[it.spec.path]
                    if stage == "step1":
                        manifest.append({"key": it.spec.path, "audio": str(it.audio),
                                         "output": str(p["step1"])})
                    elif stage == "step2":
                        manifest.append({"key": it.spec.path, "audio": str(it.audio),
                                         "output": str(p["step2"]),
                                         "duration": it.duration})
                    else:
                        manifest.append({"key": it.spec.path,
                                         "whisper": str(p["step1"]),
                                         "nemotron": str(p["step2"]),
                                         "output": str(p["step3"])})
                env = env_nemo if stage == "step2" else env_other
                model = (nemotron_model if stage == "step2"
                         else qwen_model if stage == "step3" else None)
                try:
                    outcomes = _run_batch_stage(
                        stage, manifest, env=env,
                        language=whisper_language, model=model,
                    )
                except Exception as exc:  # noqa: BLE001 - whole-batch failure
                    message = _error_message(exc)
                    LOG.error("BATCH %s failed for %d item(s): %s",
                              stage, len(chunk), message)
                    for it in chunk:
                        it.failed = True
                        it.message = f"{it.spec.path} [{stage} batch]: {message}"
                        LOG.error("FAILED %s: %s", it.spec.path, it.message)
                        pending_rows[it.spec.path] = make_row(
                            it.spec, it.digest, dict(it.steps), False, it.message, provenance)
                    _persist()
                    continue
                for it in chunk:
                    outcome = outcomes.get(it.spec.path)
                    if outcome is None:
                        it.failed = True
                        it.message = f"{it.spec.path} [{stage}]: missing batch result"
                        LOG.error("FAILED %s: %s", it.spec.path, it.message)
                        continue
                    ok, message = outcome
                    if not ok:
                        it.failed = True
                        it.message = f"{it.spec.path} [{stage}]: {message}"
                        LOG.error("FAILED %s: %s", it.spec.path, it.message)
                        continue
                    target = paths[it.spec.path][stage]
                    try:
                        if not target.is_file():
                            raise RuntimeError(f"Stage {stage} produced no output: {target}")
                        it.steps[stage] = canonical_json(read_json(target))
                        LOG.info("OK %s [%s]", it.spec.path, stage)
                    except Exception as exc:  # noqa: BLE001 - per-item failure
                        it.failed = True
                        it.message = f"{it.spec.path} [{stage}]: {_error_message(exc)}"
                        LOG.error("FAILED %s: %s", it.spec.path, it.message)
                # Refresh interim/final rows for this chunk, then persist.
                for it in chunk:
                    if it.failed:
                        pending_rows[it.spec.path] = make_row(
                            it.spec, it.digest, dict(it.steps), False, it.message, provenance)
                    else:
                        remaining = [s for s in it.dirty
                                     if STAGES.index(s) > STAGES.index(stage)]
                        if remaining:
                            pending_rows[it.spec.path] = make_row(
                                it.spec, it.digest, dict(it.steps), False,
                                "interrupted: batch did not complete (rerun to resume)",
                                provenance)
                        else:
                            pending_rows[it.spec.path] = make_row(
                                it.spec, it.digest, dict(it.steps), True, None, provenance)
                            LOG.info("OK %s", it.spec.path)
                _persist()

    final_work_rows = list(pending_rows.values())
    merged = merge_rows(existing, cached_rows + early_rows + final_work_rows)
    write_rows(merged)
    failed = sum(1 for r in (early_rows + final_work_rows) if not r.get("success"))
    LOG.info(
        "Wrote %d row(s) to %s (%d failed, %d excluded)",
        len(merged), PARQUET_PATH, failed, skipped,
    )


@app.command()
def serve(
    gpu: int = typer.Option(
        0, "--gpu", min=0, help="CUDA device index for the model server."
    ),
) -> None:
    """Serve Nemotron on port 16767 with the CTC timestamp middleware."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    _run_script("start_nemotron_server.sh", env=env)


@app.command()
def install() -> None:
    """Install the Speech, vLLM and transformers stack into this environment."""
    _run_script("reinstall_env.sh")


if __name__ == "__main__":
    app()
