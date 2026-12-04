"""Typer CLI and orchestration for the Whisper + Nemotron + Qwen pipeline."""

from __future__ import annotations

import os

# Settings the vLLM subprocesses need; applied before they are started.
os.environ["VLLM_MAX_AUDIO_DECODE_DURATION_S"] = "3600"
os.environ["VLLM_MAX_AUDIO_CLIP_FILESIZE_MB"] = "180"
os.environ["PATH"] = "/usr/local/cuda-13/bin:" + os.environ.get("PATH", "")
os.environ["LD_LIBRARY_PATH"] = "/usr/local/cuda-13/lib64:" + os.environ.get(
    "LD_LIBRARY_PATH", ""
)

import logging
import subprocess
import sys
import tempfile
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as dist_version
from pathlib import Path

import typer

try:
    from .common import (
        DOWNLOADS_DIR_NAME,
        NEMOTRON_MODEL,
        QWEN_MODEL,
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


def _run_worker(script, *arguments, env=None) -> None:
    """Run one stage; ``check=True`` is deliberately inside the item try block."""
    command = [sys.executable, str(BASE / script), *map(str, arguments)]
    LOG.info("RUN %s", " ".join(command))
    result = subprocess.run(
        command, cwd=str(Path.cwd()), env=env, capture_output=True, text=True, check=True
    )
    if result.stdout.strip():
        LOG.info("%s: %s", script, result.stdout.strip())
    if result.stderr.strip():
        LOG.debug("%s stderr: %s", script, result.stderr.strip())


def _run_script(name: str, env: dict[str, str] | None = None) -> None:
    script = REPO_ROOT / "scripts" / name
    if not script.is_file():
        raise typer.BadParameter(f"Missing helper script: {script}")
    completed = subprocess.run(["bash", str(script)], cwd=REPO_ROOT, env=env, check=False)
    if completed.returncode:
        raise typer.Exit(completed.returncode)


def _validate_audio(audio: Path) -> object:
    """Reject audio the workers cannot consume (per-item error, not a batch abort)."""
    import soundfile as sf  # lazy: helpers and tests stay GPU/weight free

    if audio.suffix.lower() != ".wav":
        raise ValueError(
            "Expected a .wav file. Convert first with: "
            "ffmpeg -i INPUT -ac 1 -ar 16000 output.wav"
        )
    try:
        info = sf.info(str(audio))
    except Exception as exc:
        raise ValueError(f"Cannot read audio: {exc}") from exc
    if info.duration <= 0:
        raise ValueError("Audio duration must be positive")
    if info.samplerate != 16000 or info.channels != 1:
        raise ValueError(
            "Expected mono 16 kHz WAV. Convert with: "
            "ffmpeg -i INPUT -ac 1 -ar 16000 output.wav"
        )
    if info.duration > 3600:
        raise ValueError(
            "Audio exceeds the 3600-second Nemotron decode limit; split it into "
            "shorter recordings."
        )
    return info


def _error_message(exc: Exception) -> str:
    """Include worker stderr in the row's message when available."""
    message = f"{type(exc).__name__}: {exc}"
    stderr = getattr(exc, "stderr", None)
    if stderr:
        tail = "\n".join(str(stderr).strip().splitlines()[-20:])
        if tail:
            message += f"\n{tail}"
    return message


def _restore_cached_steps(old_row: dict | None, dirty: list[str], work: Path) -> dict:
    """Recreate cached stage JSON files so clean downstream stages can be skipped."""
    paths = {"step1": work / "whisper.json", "step2": work / "nemotron.json"}
    restored: dict[str, str | None] = {}
    for stage, path in paths.items():
        if stage not in dirty and old_row and old_row.get(stage):
            path.write_text(old_row[stage], encoding="utf-8")
            restored[stage] = old_row[stage]
            LOG.info("SKIP %s for %s (cached in parquet)", stage, old_row["path"])
    return restored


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
    env_nemo = env_base.copy()
    env_nemo.update(
        {
            "VLLM_PLUGINS": "nemo_speechlm",
            "VLLM_MAX_AUDIO_DECODE_DURATION_S": "3600",
            "VLLM_MAX_AUDIO_CLIP_FILESIZE_MB": "180",
            "VLLM_USE_V2_MODEL_RUNNER": "0",
        }
    )
    env_other = env_base.copy()
    for key in ("VLLM_PLUGINS", "VLLM_USE_V2_MODEL_RUNNER"):
        env_other.pop(key, None)

    rows: list[dict] = []
    failed = 0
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
                continue
            info = _validate_audio(audio)

            old_row = by_path.get(spec.path)
            dirty = dirty_steps(old_row, digest, provenance, force)
            if old_row and not dirty:
                LOG.info("SKIP %s: unchanged path, hash and provenance", spec.path)
                rows.append(old_row)
                continue
            LOG.info("PROCESS %s (stages: %s)", spec.path, ", ".join(dirty))

            outputs = {
                "step1": "whisper.json",
                "step2": "nemotron.json",
                "step3": "final.json",
            }
            with tempfile.TemporaryDirectory(prefix="transcript-") as work_dir:
                work = Path(work_dir)
                steps.update(_restore_cached_steps(old_row, dirty, work))
                for stage in ("step1", "step2", "step3"):
                    if stage not in dirty:
                        continue
                    target = work / outputs[stage]
                    if stage == "step1":
                        _run_worker(
                            "whisper_worker.py", audio, target,
                            "--language", whisper_language, env=env_other,
                        )
                    elif stage == "step2":
                        _run_worker(
                            "nemotron_worker.py", audio, target,
                            "--model", nemotron_model, "--duration", info.duration,
                            env=env_nemo,
                        )
                    else:
                        _run_worker(
                            "qwen_worker.py", work / "whisper.json", work / "nemotron.json",
                            target, "--model", qwen_model, env=env_other,
                        )
                    if not target.is_file():
                        raise RuntimeError(f"Stage {stage} produced no output: {target}")
                    steps[stage] = canonical_json(read_json(target))
            rows.append(make_row(row_spec, digest, steps, True, None, provenance))
            LOG.info("OK %s", spec.path)
        except Exception as exc:  # noqa: BLE001 - isolate this item's failure
            failed += 1
            message = _error_message(exc)
            LOG.error("FAILED %s: %s", spec.path, message)
            rows.append(make_row(row_spec, digest, steps, False, message, provenance))

    merged = merge_rows(existing, rows)
    write_rows(merged)
    LOG.info(
        "Wrote %d row(s) to %s (%d failed, %d excluded)",
        len(merged), PARQUET_PATH, failed, len(specs) - len(rows) - failed,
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
