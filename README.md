# Transcription pipeline

Three-stage speech transcription with speaker labels, using Whisper, Nemotron and
Qwen. Each stage is run in its own process and checkpointed, so reruns skip work
whose inputs have not changed.

## Pipeline

1. **Whisper** (`pipeline/whisper_worker.py`) — Docling / Whisper `large-v3`
   transcription. Used as the preferred reference for spoken words.
2. **Nemotron** (`pipeline/nemotron_worker.py`) — NVIDIA Nemotron-3.5-Transcribe-30B-A4B
   via vLLM with the NeMo `nemo_speechlm` plugin. Produces speaker-tagged text and
   CTC word timestamps, which are grouped into turns.
3. **Qwen** (`pipeline/qwen_worker.py`) — Qwen3.6-35B-A3B reconciles Nemotron's
   speaker/timestamp structure with Whisper text anchored by exact token matches.
   Corrections are conservative: unanchored turns keep the Nemotron wording.

`pipeline/main.py` orchestrates the stages, validates the input audio and tracks a
SHA-256 manifest plus source hashes in `manifest.json`. Pass `--force` to rerun
all stages.

## Setup

Requires Python >= 3.13, [uv](https://docs.astral.sh/uv/), an NVIDIA GPU and CUDA 13
(libraries expected under `/usr/local/cuda-13`).

```bash
git submodule update --init --recursive
uv sync
uv run transcript install
```

`uv sync` installs the project in editable mode, which makes the `transcript`
command (and its `run`, `serve`, `install` subcommands) available via `uv run`.
The helper scripts under `scripts/` can also be called directly.

The `transformers` and `Speech` submodules are local source checkouts used during
installation. The two model submodules under `models/` must contain the actual
model weights (from their respective Hugging Face repos) before running the
pipeline; paths are centralized in `pipeline/common.py` and can be overridden with
`--nemotron-model` / `--qwen-model`.

## Usage

```bash
uv run transcript run /path/to/audio.wav --output-dir results --whisper-language tl --gpu 0
```

Run `uv run transcript --help` (or `... run --help`) for all options.

Input must be mono, 16 kHz WAV, at most 3600 seconds. Convert with:

```bash
ffmpeg -i input -ac 1 -ar 16000 output.wav
```

Outputs in `--output-dir`:

- `whisper.json`, `nemotron.json` — intermediate stage outputs
- `final.json` — structured turns with timestamps, speakers and review flags
- `final.txt` — rendered transcript
- `manifest.json` — input and source hashes used for cache invalidation

To serve Nemotron separately on port 16767 (with the CTC timestamp middleware):

```bash
uv run transcript serve --gpu 0
```

## Layout

- `pipeline/main.py` — Typer CLI and stage orchestration
- `pipeline/*_worker.py` — individual stages (run as subprocesses)
- `scripts/` — environment setup and model server
- `tests/fixtures/` — local-only sample audio and transcript data (gitignored)

## Not implemented

Translation and QA. Output is JSON/TXT, not parquet.
