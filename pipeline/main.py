"""Run the ASR stages sequentially in fresh processes; checkpoint each stage."""

import os

# Set before importing vLLM.
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["VLLM_PLUGINS"] = "nemo_speechlm"
os.environ["VLLM_MAX_AUDIO_DECODE_DURATION_S"] = "3600"
os.environ["VLLM_MAX_AUDIO_CLIP_FILESIZE_MB"] = "180"
os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
os.environ["PATH"] = "/usr/local/cuda-13/bin:" + os.environ.get("PATH", "")
os.environ["LD_LIBRARY_PATH"] = "/usr/local/cuda-13/lib64:" + os.environ.get(
    "LD_LIBRARY_PATH", ""
)


import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import soundfile as sf

from common import NEMOTRON_MODEL, QWEN_MODEL

BASE = Path(__file__).resolve().parent


def run(script, *arguments, env=None):
    command = [sys.executable, str(BASE / script), *map(str, arguments)]
    print("RUN", " ".join(command), flush=True)
    subprocess.run(command, cwd=str(Path.cwd()), env=env, check=True)


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Whisper + Nemotron CTC + Qwen")
    parser.add_argument("audio", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--whisper-language", default="tl", help="e.g. tl, en, or auto")
    parser.add_argument("--nemotron-model", default=str(NEMOTRON_MODEL))
    parser.add_argument("--qwen-model", default=str(QWEN_MODEL))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    audio = args.audio.resolve()
    if not audio.is_file():
        parser.error(f"Audio not found: {audio}")
    if audio.suffix.lower() != ".wav":
        parser.error("Provide WAV audio (convert using ffmpeg first)")
    info = sf.info(str(audio))
    if info.duration <= 0:
        parser.error("Audio duration must be positive")
    if info.samplerate != 16000 or info.channels != 1:
        parser.error(
            "Expected mono 16 kHz WAV. Convert: ffmpeg -i INPUT -ac 1 -ar 16000 output.wav"
        )
    if info.duration > 3600:
        parser.error(
            "Audio exceeds configured 3600-second Nemotron decode limit. Split into shorter recordings."
        )

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    whisper, nemo, final = (
        out / x for x in ("whisper.json", "nemotron.json", "final.json")
    )
    manifest_path = out / "manifest.json"
    manifest = {
        "audio_sha256": file_hash(audio),
        "whisper_language": args.whisper_language,
        "nemotron_model": str(Path(args.nemotron_model).resolve()),
        "qwen_model": str(Path(args.qwen_model).resolve()),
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
        args.force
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
        args.force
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
        args.force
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
    # Always run on selected visible GPU; model process state never persists.
    env_base = os.environ.copy()
    env_base.setdefault("CUDA_VISIBLE_DEVICES", "0")
    # Apply CUDA paths in the shell BEFORE Python starts, if required by your installation.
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
        run(
            "whisper_worker.py",
            audio,
            whisper,
            "--language",
            args.whisper_language,
            env=env_other,
        )
    else:
        print("SKIP Whisper (cached)", flush=True)
    if nemo_dirty:
        run(
            "nemotron_worker.py",
            audio,
            nemo,
            "--model",
            args.nemotron_model,
            "--duration",
            info.duration,
            env=env_nemo,
        )
    else:
        print("SKIP Nemotron (cached)", flush=True)
    if qwen_dirty:
        run(
            "qwen_worker.py",
            whisper,
            nemo,
            final,
            "--model",
            args.qwen_model,
            env=env_other,
        )
    else:
        print("SKIP Qwen (cached)", flush=True)

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("\nRESULT:", final.with_suffix(".txt"), flush=True)
    print("STRUCTURED:", final, flush=True)


if __name__ == "__main__":
    main()
