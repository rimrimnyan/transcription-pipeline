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

import hashlib
import json
import subprocess
import sys
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as dist_version
from pathlib import Path

import soundfile as sf
import typer

try:
    from .common import NEMOTRON_MODEL, QWEN_MODEL
except ImportError:  # direct execution: python pipeline/main.py
    from common import NEMOTRON_MODEL, QWEN_MODEL

BASE = Path(__file__).resolve().parent
REPO_ROOT = BASE.parent

try:
    __version__ = dist_version("transcript")
except PackageNotFoundError:
    __version__ = "0.1.0"

app = typer.Typer(
    name="transcript",
    help="Whisper + Nemotron CTC + Qwen transcription pipeline.",
    no_args_is_help=True,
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
) -> None:
    """Transcribe audio with speaker labels, checkpointing each stage."""


def _run_worker(script, *arguments, env=None):
    command = [sys.executable, str(BASE / script), *map(str, arguments)]
    typer.echo("RUN " + " ".join(command))
    subprocess.run(command, cwd=str(Path.cwd()), env=env, check=True)


def _run_script(name: str, env: dict[str, str] | None = None) -> None:
    script = REPO_ROOT / "scripts" / name
    if not script.is_file():
        raise typer.BadParameter(f"Missing helper script: {script}")
    completed = subprocess.run(["bash", str(script)], cwd=REPO_ROOT, env=env)
    if completed.returncode:
        raise typer.Exit(completed.returncode)


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _validate_audio(audio: Path) -> sf.Info:
    if audio.suffix.lower() != ".wav":
        raise typer.BadParameter(
            "Expected a .wav file. Convert first with: "
            "ffmpeg -i INPUT -ac 1 -ar 16000 output.wav",
            param_hint="AUDIO",
        )
    try:
        info = sf.info(str(audio))
    except Exception as exc:
        raise typer.BadParameter(f"Cannot read audio: {exc}", param_hint="AUDIO") from exc
    if info.duration <= 0:
        raise typer.BadParameter("Audio duration must be positive", param_hint="AUDIO")
    if info.samplerate != 16000 or info.channels != 1:
        raise typer.BadParameter(
            "Expected mono 16 kHz WAV. Convert with: "
            "ffmpeg -i INPUT -ac 1 -ar 16000 output.wav",
            param_hint="AUDIO",
        )
    if info.duration > 3600:
        raise typer.BadParameter(
            "Audio exceeds the 3600-second Nemotron decode limit; split it into "
            "shorter recordings.",
            param_hint="AUDIO",
        )
    return info


@app.command()
def run(
    audio: Path = typer.Argument(
        ...,
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
        help="Mono 16 kHz WAV recording to transcribe.",
    ),
    output_dir: Path = typer.Option(
        Path("results"),
        "--output-dir",
        "-o",
        resolve_path=True,
        help="Directory for stage checkpoints and final output.",
    ),
    whisper_language: str = typer.Option(
        "tl",
        "--whisper-language",
        "-l",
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
    force: bool = typer.Option(
        False, "--force", "-f", help="Rerun all stages, ignoring cached results."
    ),
    gpu: int = typer.Option(
        0, "--gpu", min=0, help="CUDA device index used by all stages."
    ),
) -> None:
    """Run all three ASR stages and write a structured transcript."""
    info = _validate_audio(audio)

    out = output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    whisper, nemo, final = (
        out / x for x in ("whisper.json", "nemotron.json", "final.json")
    )
    manifest_path = out / "manifest.json"
    manifest = {
        "audio_sha256": file_hash(audio),
        "whisper_language": whisper_language,
        "nemotron_model": str(nemotron_model.resolve()),
        "qwen_model": str(qwen_model.resolve()),
        "pipeline_version": 2,
        "source_sha256": {
            name: file_hash(BASE / name)
            for name in (
                "common.py",
                "main.py",
                "whisper_worker.py",
                "nemotron_worker.py",
                "qwen_worker.py",
            )
        },
    }
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    # Invalidate downstream results when dependencies change.
    whisper_dirty = (
        force
        or not whisper.is_file()
        or any(
            old.get(k) != manifest[k]
            for k in ("audio_sha256", "whisper_language", "pipeline_version")
        )
        or any(
            old.get("source_sha256", {}).get(k) != manifest["source_sha256"][k]
            for k in ("common.py", "main.py", "whisper_worker.py")
        )
    )
    nemo_dirty = (
        force
        or not nemo.is_file()
        or any(
            old.get(k) != manifest[k]
            for k in ("audio_sha256", "nemotron_model", "pipeline_version")
        )
        or any(
            old.get("source_sha256", {}).get(k) != manifest["source_sha256"][k]
            for k in ("common.py", "main.py", "nemotron_worker.py")
        )
    )
    qwen_dirty = (
        force
        or not final.is_file()
        or not final.with_suffix(".txt").is_file()
        or whisper_dirty
        or nemo_dirty
        or any(old.get(k) != manifest[k] for k in ("qwen_model", "pipeline_version"))
        or any(
            old.get("source_sha256", {}).get(k) != manifest["source_sha256"][k]
            for k in ("common.py", "main.py", "qwen_worker.py")
        )
    )
    # Model process state never persists; every stage uses the selected GPU.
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

    if whisper_dirty:
        _run_worker(
            "whisper_worker.py",
            audio,
            whisper,
            "--language",
            whisper_language,
            env=env_other,
        )
    else:
        typer.echo("SKIP Whisper (cached)")
    if nemo_dirty:
        _run_worker(
            "nemotron_worker.py",
            audio,
            nemo,
            "--model",
            nemotron_model,
            "--duration",
            info.duration,
            env=env_nemo,
        )
    else:
        typer.echo("SKIP Nemotron (cached)")
    if qwen_dirty:
        _run_worker(
            "qwen_worker.py",
            whisper,
            nemo,
            final,
            "--model",
            qwen_model,
            env=env_other,
        )
    else:
        typer.echo("SKIP Qwen (cached)")

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    typer.echo(f"\nRESULT: {final.with_suffix('.txt')}")
    typer.echo(f"STRUCTURED: {final}")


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
