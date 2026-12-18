"""Typer CLI and orchestration for the Whisper + Nemotron + Qwen pipeline.

Execution model: collect all inputs first (expand, download, hash, validate;
no model is loaded), then process the collected items stage by stage. Each
stage runs as **one** subprocess -- the model is loaded once, every item
needing that stage is processed in order, then the subprocess exits and
unloads before the next stage starts. ``--batch-size`` controls internal
chunking inside the worker only (flushing results/progress every N items;
0 means all items in one internal chunk), not subprocess boundaries.
Order is always stage-major across the whole collected set:
``all items step1 -> all items step2 -> all items step3``. Step2 never
starts until the single step1 subprocess is finished, and step3 never starts
until the single step2 subprocess is finished. The worker atomically updates
the results file after each internal chunk (and at the end) so partial
progress survives a crash; if a stage subprocess dies the orchestrator reads
the partial results, keeps successes, and marks remaining items failed.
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
        audio_duration,
        build_provenance,
        canonical_json,
        dirty_steps,
        empty_steps,
        expand_inputs,
        file_hash,
        has_no_transcript_text,
        is_too_short,
        make_row,
        merge_rows,
        read_json,
        relocate_row,
        row_index,
        speech_ratio,
    )
    from .remote import download_audio
    from .store import (
        PARQUET_PATH,
        SKIP_HASHES_PATH,
        read_rows,
        read_skip_hashes,
        write_rows,
        write_skip_hashes,
    )
except ImportError:  # direct execution: python pipeline/main.py
    from common import (
        DOWNLOADS_DIR_NAME,
        NEMOTRON_MODEL,
        QWEN_MODEL,
        STAGES,
        InputSpec,
        audio_duration,
        build_provenance,
        canonical_json,
        dirty_steps,
        empty_steps,
        expand_inputs,
        file_hash,
        has_no_transcript_text,
        is_too_short,
        make_row,
        merge_rows,
        read_json,
        relocate_row,
        row_index,
        speech_ratio,
    )
    from remote import download_audio
    from store import (
        PARQUET_PATH,
        SKIP_HASHES_PATH,
        read_rows,
        read_skip_hashes,
        write_rows,
        write_skip_hashes,
    )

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
                     language: str = "tl", model=None, batch_size: int = 32) -> dict[str, tuple[bool, str | None]]:
    """Run one stage for a batch of items; one model load per stage.

    ``manifest_items`` entries carry ``key`` plus stage I/O paths:
    step1 needs ``audio``/``output``; step2 adds ``duration``; step3 needs
    ``whisper``/``nemotron``/``output``.  ``batch_size`` controls the worker's
    internal chunking/flushing only, not subprocess boundaries. Returns
    ``{key: (ok, message)}``.  Per-item failures are recorded in the results
    file (exit 0); a non-zero exit (e.g. model-load failure) raises and the
    caller fails unprocessed items.  On a crash the partial results file is
    read before the temp dir is cleaned so successes are preserved.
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
                   "--results", str(results_path),
                   "--batch-size", str(batch_size)]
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
            # Preserve partial results flushed at chunk boundaries inside the
            # worker; attach to the exception so the orchestrator can keep
            # successes and mark only the remainder failed.
            if results_path.is_file():
                try:
                    partial = json.loads(results_path.read_text(encoding="utf-8"))
                    if isinstance(partial, list):
                        exc.partial_outcomes = {  # type: ignore[attr-defined]
                            e["key"]: (bool(e["ok"]), e.get("message"))
                            for e in partial if isinstance(e, dict) and "key" in e
                        }
                        exc.partial_list = partial  # type: ignore[attr-defined]
                except Exception as exc_parse:  # noqa: BLE001
                    LOG.warning(
                        "Failed to parse partial results %s: %s",
                        results_path,
                        exc_parse,
                        exc_info=True,
                    )
                    # Fallback: no partial_outcomes attached; caller will
                    # treat all items as batch-failed.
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


def _speech_gate_excludes(audio: Path, path: str, min_speech_ratio: float) -> bool:
    """True when a *new* item falls below the collection-time energy gate.

    The gate is not stage provenance and never touches existing parquet rows;
    callers invoke it only during collection. A failed measurement is a warning
    (not a skip and not a failure row), so audio is never silently dropped
    because of a decoder quirk.
    """
    if min_speech_ratio <= 0:
        return False
    try:
        measured = speech_ratio(audio)
    except Exception as exc:  # noqa: BLE001 - per-item, never abort collection
        LOG.warning("Could not measure speech ratio for %s: %s; proceeding without the gate",
                    path, _error_message(exc))
        return False
    if measured.ratio < min_speech_ratio:
        LOG.info(
            "SKIP %s: speech ratio %.3f below --min-speech-ratio %.3f "
            "(max %.1f dBFS, noise floor %.1f dBFS, %d/%d frames); no parquet row",
            path, measured.ratio, min_speech_ratio, measured.max_dbfs,
            measured.noise_floor_dbfs, measured.active_frames, measured.frames,
        )
        return True
    return False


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
    evicted: bool = False
    message: str | None = None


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
    min_speech_ratio: float = typer.Option(
        0.0, "--min-speech-ratio", min=0.0, max=1.0,
        help="Collection-time energy gate: skip NEW wav files whose active-speech "
             "frame fraction is below this value (0.0 = disabled). Paths already "
             "in the parquet are never gated.",
    ),
    force: bool = typer.Option(
        False, "--force", "-f", help="Rerun all stages, ignoring cached results."
    ),
    gpu: int = typer.Option(
        0, "--gpu", min=0, help="CUDA device index used by all stages."
    ),
    batch_size: int = typer.Option(
        32, "--batch-size", min=0,
        help="Internal chunk size inside each stage subprocess for flushing "
             "results/progress (stage-major order: all of step1, then all of "
             "step2, then all of step3). One model load per stage. Defaults "
             "to 32; 0 means all items for that stage in one internal chunk.",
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
    # Persistent skips (collection speech gate + post-transcription no-text
    # evictions): load once per run (a corrupt file warns once and is treated
    # as empty), accumulate new ones in memory, write the union at the end of
    # collection and after any stage that evicts a no-text item. Cached
    # transcripts always win over this list.
    skipped_hashes = read_skip_hashes()
    new_skip_hashes: set[str] = set()
    # These indexes are only for the collection-time gate/staleness lookup.
    # The parquet itself is always rewritten via merge_rows, which is the one
    # content-aware upsert and rebuilds its own indexes as rows move.
    by_hash, by_path = row_index(existing)
    provenance = build_provenance(whisper_language, nemotron_model, qwen_model)

    env_base = os.environ.copy()
    env_base["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env_nemo = _build_step2_env(env_base)
    env_other = env_base.copy()
    for key in ("VLLM_PLUGINS", "VLLM_USE_V2_MODEL_RUNNER"):
        env_other.pop(key, None)

    # ---- Phase 1: collection (no model is loaded here) ---------------------
    early_rows: list[dict] = []  # validation/download failures -> success=False
    cached_rows: list[dict] = []  # unchanged content+provenance -> reused as-is
    work_items: list[_Item] = []
    # digest -> row/item already representing that content in this run, so
    # byte-identical inputs collapse to one row (the last path wins).
    collected: dict[str, dict | _Item] = {}
    skipped = 0
    for spec in specs:
        # A row at this path passed collection in a previous run. Once the bytes
        # are known, a hash match anywhere upgrades that decision: a moved or
        # renamed file is the same cached row, so it must never be re-validated
        # or speech-gated just because its path changed.
        old_row = by_path.get(spec.path)
        steps = empty_steps()
        digest = None
        duration = 0.0
        row_spec = spec
        try:
            if spec.is_remote:
                downloaded = download_audio(spec.path, DOWNLOADS_DIR)
                row_spec = InputSpec(spec.path, str(downloaded), True)
                audio = downloaded
            else:
                audio = Path(spec.local_path or spec.path)

            if audio.is_file():
                digest = file_hash(audio)
                hash_row = by_hash.get(digest)
                if hash_row is not None:
                    old_row = hash_row

            # Identical bytes already collected in this run: fold this candidate
            # into that row/item and let this (later) path win.
            if digest and digest in collected:
                previous = collected[digest]
                previous_path = previous.spec.path if isinstance(previous, _Item) else previous["path"]
                if isinstance(previous, _Item):
                    previous.spec = row_spec
                else:
                    previous["path"] = row_spec.path
                    previous["local_path"] = row_spec.local_path if row_spec.is_remote else None
                LOG.warning("Duplicate audio hash %s for %s; keeping last path %s",
                            digest, previous_path, row_spec.path)
                continue

            if old_row is not None:
                # Bypass all collection-time gates for an existing row, matched
                # by hash or by path. Only read the header for staleness; even a
                # missing/unreadable file stays with the cache logic instead of
                # becoming a new failure row.
                if not audio.is_file():
                    digest = old_row.get("hash")
                    LOG.warning("Audio file missing for cached row %s: %s", spec.path, audio)
                else:
                    try:
                        duration = audio_duration(audio)
                    except Exception:  # header only; stages report decode errors
                        LOG.debug("Cannot read duration for cached %s", spec.path, exc_info=True)
            else:
                if not audio.is_file():
                    raise FileNotFoundError(f"Audio file not found: {audio}")
                # digest was computed once above; duration skips never reach the
                # skip-hash lookup and are never recorded there.
                if is_too_short(audio, min_duration):
                    LOG.info(
                        "SKIP %s: duration below --min-duration (%.3fs); no parquet row",
                        spec.path, min_duration,
                    )
                    skipped += 1
                    continue
                if digest and digest in skipped_hashes and not force:
                    LOG.info(
                        "SKIP %s: audio hash %s previously skipped "
                        "in %s; no parquet row, no model (use --force to retry)",
                        spec.path, digest, SKIP_HASHES_PATH,
                    )
                    skipped += 1
                    continue
                info = _validate_audio(audio)
                duration = float(info.duration)
                if _speech_gate_excludes(audio, spec.path, min_speech_ratio):
                    if digest:
                        new_skip_hashes.add(digest)
                    skipped += 1
                    continue
        except Exception as exc:  # noqa: BLE001 - isolate this item's failure
            message = _error_message(exc)
            LOG.error("FAILED %s: %s", spec.path, message)
            failure = make_row(row_spec, digest, steps, False, message, provenance)
            early_rows.append(failure)
            if digest:
                collected[digest] = failure
            continue

        dirty = dirty_steps(old_row, digest, provenance, force)
        if old_row and not dirty:
            LOG.info("SKIP %s: unchanged hash and provenance%s", spec.path,
                     f" (row moved from {old_row['path']})"
                     if old_row["path"] != spec.path else "")
            cached = relocate_row(old_row, row_spec)
            cached_rows.append(cached)
            if digest:
                collected[digest] = cached
            continue
        LOG.info("COLLECTED %s (stages: %s)", spec.path, ", ".join(dirty))
        # Seed clean stages from the cache; batch dirs materialize them to files.
        if old_row:
            for stage in STAGES:
                if stage not in dirty and old_row.get(stage):
                    steps[stage] = old_row[stage]
        item = _Item(spec=row_spec, audio=Path(audio), digest=digest,
                     duration=duration, dirty=dirty, steps=steps)
        work_items.append(item)
        if digest:
            collected[digest] = item

    # Persist the union once, after collection and before any stage/model runs.
    # Re-read just before writing so hashes added by another run since the
    # initial read are preserved (there is still a tiny unguarded window: no
    # locking is used and the last writer wins). Hashes with a transcripts row
    # are pruned by the writer, since cached work always wins over this list.
    # A failure to persist is only a warning: it must never abort transcript
    # processing. One temp-file write plus os.replace means a crash can never
    # leave a partially written parquet; with no new skips the file is left
    # untouched (and is not created at all until the first silence skip).
    if new_skip_hashes:
        try:
            current_hashes = read_skip_hashes()
            write_skip_hashes(
                skipped_hashes | current_hashes | new_skip_hashes,
                transcript_hashes=by_hash.keys(),
            )
        except Exception as exc:  # noqa: BLE001 - skip cache is best-effort
            LOG.warning("Could not write %s (%s); continuing without persisting "
                        "the new silence skips: %s",
                        SKIP_HASHES_PATH, type(exc).__name__, exc)
        else:
            LOG.info("Recorded %d new silent hash(es) in %s",
                     len(new_skip_hashes), SKIP_HASHES_PATH)

    # Post-transcription "no text at all" evictions: an item that completes
    # every dirty stage successfully but whose final step3 carries no spoken
    # text (zero/blank turns) leaves no transcripts row at all; its content
    # hash joins the persistent skip list instead, so later runs skip it
    # without rerunning any model (unless --force). Evicted hashes/paths are
    # filtered out of every later persist -- including merges against the
    # pre-run `existing` snapshot and rows flushed interim during earlier
    # stages -- so a removed row can never be resurrected.
    # Rows for work items, keyed by path; updated after every stage so a crash
    # keeps partial step payloads (atomic parquet writes throughout). make_row
    # derives `text` from the step3 payload, so interim rows and failures at or
    # before step3 leave it null.
    pending_rows: dict[str, dict] = {}
    evicted_hashes: set[str] = set()
    evicted_paths: set[str] = set()
    no_text_hashes: set[str] = set()  # evictions not yet flushed to the skip file

    def _is_evicted(row: dict) -> bool:
        digest = row.get("hash")
        return bool(digest and digest in evicted_hashes) or row.get("path") in evicted_paths

    def _record_no_text_eviction(it: _Item) -> None:
        nonlocal skipped
        it.evicted = True
        evicted_paths.add(it.spec.path)
        pending_rows.pop(it.spec.path, None)
        digest = it.digest
        if not digest and it.audio.is_file():
            try:
                digest = file_hash(it.audio)
            except Exception:  # noqa: BLE001 - eviction by path still applies
                digest = None
        if digest:
            it.digest = digest
            evicted_hashes.add(digest)
            no_text_hashes.add(digest)
        skipped += 1
        LOG.info(
            "SKIP %s: transcription produced no text at all (audio hash %s); "
            "evicting any transcripts row and recording the hash in %s",
            it.spec.path, digest, SKIP_HASHES_PATH,
        )

    def _flush_no_text_hashes(transcript_rows) -> None:
        """Persist pending no-text evictions after a transcripts write.

        Must only be called with rows from a persist that already excluded
        the evicted rows: ``write_skip_hashes`` prunes hashes that still
        have a transcripts row, so the removal has to land first or the
        newly added hashes would be pruned straight back out. Re-reads the
        skip file like the collection-time write so concurrent additions
        survive; a failure warns and keeps the hashes pending for the next
        flush point (the end of the run) instead of aborting processing.
        """
        if not no_text_hashes:
            return
        transcript_hashes = {row.get("hash") for row in transcript_rows if row.get("hash")}
        try:
            current_hashes = read_skip_hashes()
            write_skip_hashes(
                skipped_hashes | current_hashes | new_skip_hashes | no_text_hashes,
                transcript_hashes=transcript_hashes,
            )
        except Exception as exc:  # noqa: BLE001 - skip cache is best-effort
            LOG.warning("Could not write %s (%s); continuing without persisting "
                        "the no-text skip(s): %s",
                        SKIP_HASHES_PATH, type(exc).__name__, exc)
        else:
            LOG.info("Recorded %d no-text hash(es) in %s",
                     len(no_text_hashes), SKIP_HASHES_PATH)
            no_text_hashes.clear()

    def _persist() -> list[dict]:
        # merge_rows is the single content-keyed upsert: hash matches relocate
        # rows (including path collisions) and path matches update in place.
        # Evicted (no-text) items are filtered from the merged result so
        # neither the pre-run snapshot nor an interim flush can resurrect them.
        merged = merge_rows(existing, cached_rows + early_rows + list(pending_rows.values()))
        merged = [row for row in merged if not _is_evicted(row)]
        write_rows(merged)
        return merged

    # Stage-major order across the whole collected set: run step1 over ALL
    # items, then step2 over ALL eligible items, then step3 over ALL eligible
    # items. A later stage never starts until the earlier stage's single
    # subprocess is finished. One subprocess/model load runs per stage; the
    # stage's temp dir holds all per-item files and the manifest. The worker
    # flushes results after each internal chunk (controlled by batch_size).
    for item in work_items:
        # Interim row: not complete until all dirty stages have run.
        pending_rows[item.spec.path] = make_row(
            item.spec, item.digest, dict(item.steps), False,
            "interrupted: batch did not complete (rerun to resume)", provenance,
        )
    if work_items:
        _persist()

    for stage in STAGES:
        needing_all = [it for it in work_items
                       if not it.failed and not it.evicted and stage in it.dirty]
        if not needing_all:
            continue
        LOG.info("STAGE %s: %d item(s) (batch-size %d) -> one subprocess, one model load",
                 stage, len(needing_all), batch_size)
        with tempfile.TemporaryDirectory(prefix="transcript-batch-") as batch_dir:
            work = Path(batch_dir)
            # One temp dir per stage. Per-item files for the stage are
            # materialized here; step payloads from earlier stages (or the
            # cache) are re-materialized from item.steps so the stage join
            # has its inputs on disk.
            paths: dict[str, dict[str, Path]] = {}
            for idx, item in enumerate(needing_all):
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
            for it in needing_all:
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
                    batch_size=batch_size,
                )
            except Exception as exc:  # noqa: BLE001 - whole-stage failure (or crash after partial flush)
                message = _error_message(exc)
                LOG.error("BATCH %s failed for %d item(s): %s",
                          stage, len(needing_all), message)
                partial = getattr(exc, "partial_outcomes", None)
                if isinstance(partial, dict) and partial:
                    # Keep successes flushed before the crash; mark only the
                    # remainder/unprocessed as batch-failed.
                    for it in needing_all:
                        key = it.spec.path
                        if key in partial:
                            ok, msg = partial[key]
                            if ok:
                                target = paths[key][stage]
                                try:
                                    if not target.is_file():
                                        raise RuntimeError(f"Stage {stage} produced no output: {target}")
                                    it.steps[stage] = canonical_json(read_json(target))
                                    LOG.info("OK %s [%s] (partial)", key, stage)
                                    # Mark pending row as intermediate or final
                                    remaining = [s for s in it.dirty
                                                 if STAGES.index(s) > STAGES.index(stage)]
                                    if remaining:
                                        pending_rows[key] = make_row(
                                            it.spec, it.digest, dict(it.steps), False,
                                            "interrupted: batch did not complete (rerun to resume)",
                                            provenance)
                                    elif has_no_transcript_text(it.steps.get("step3")):
                                        _record_no_text_eviction(it)
                                    else:
                                        pending_rows[key] = make_row(
                                            it.spec, it.digest, dict(it.steps), True, None, provenance)
                                        LOG.info("OK %s", key)
                                    continue
                                except Exception as exc2:  # noqa: BLE001
                                    it.failed = True
                                    it.message = f"{key} [{stage}]: {_error_message(exc2)}"
                            else:
                                it.failed = True
                                it.message = f"{key} [{stage}]: {msg}"
                            LOG.error("FAILED %s: %s", key, it.message)
                            pending_rows[key] = make_row(
                                it.spec, it.digest, dict(it.steps), False, it.message, provenance)
                        else:
                            it.failed = True
                            it.message = f"{key} [{stage} batch]: {message}"
                            LOG.error("FAILED %s: %s", key, it.message)
                            pending_rows[key] = make_row(
                                it.spec, it.digest, dict(it.steps), False, it.message, provenance)
                else:
                    for it in needing_all:
                        it.failed = True
                        it.message = f"{it.spec.path} [{stage} batch]: {message}"
                        LOG.error("FAILED %s: %s", it.spec.path, it.message)
                        pending_rows[it.spec.path] = make_row(
                            it.spec, it.digest, dict(it.steps), False, it.message, provenance)
                # Persist transcripts first (evictions filtered out), then
                # the skip hashes, so pruning cannot drop the new hashes.
                _flush_no_text_hashes(_persist())
                continue
            for it in needing_all:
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
            # Refresh interim/final rows for this stage, then persist.
            for it in needing_all:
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
                    elif has_no_transcript_text(it.steps.get("step3")):
                        _record_no_text_eviction(it)
                    else:
                        pending_rows[it.spec.path] = make_row(
                            it.spec, it.digest, dict(it.steps), True, None, provenance)
                        LOG.info("OK %s", it.spec.path)
            # Transcripts land first (evictions filtered out); only then
            # flush the new skip hashes, or the writer's pruning (transcript
            # row wins) would remove them again.
            _flush_no_text_hashes(_persist())

    final_work_rows = list(pending_rows.values())
    merged = merge_rows(existing, cached_rows + early_rows + final_work_rows)
    merged = [row for row in merged if not _is_evicted(row)]
    write_rows(merged)
    # Safety-net flush: evictions already flushed after their stage persist
    # above, so this only writes if an earlier flush failed (hashes stay
    # pending) or a later code path evicted without one.
    _flush_no_text_hashes(merged)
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
