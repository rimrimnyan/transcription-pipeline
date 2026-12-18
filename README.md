# Transcription pipeline

Three-stage speech transcription with speaker labels, using Whisper, Nemotron and
Qwen. Each model is loaded **once per stage** (one subprocess per stage) and results are cached
in Parquet files (`transcripts.parquet` for results, plus a small `skip_hashes.parquet`
silence-skip list) so reruns skip work whose inputs have not changed.

## Pipeline

1. **Whisper** (`pipeline/whisper_worker.py`) — Docling / Whisper `large-v3`
   transcription. Used as the preferred reference for spoken words.
2. **Nemotron** (`pipeline/nemotron_worker.py`) — NVIDIA Nemotron-3.5-Transcribe-30B-A4B
   via vLLM with the NeMo `nemo_speechlm` plugin. Produces speaker-tagged text and
   CTC word timestamps, which are grouped into turns.
3. **Qwen** (`pipeline/qwen_worker.py`) — Qwen3.6-35B-A3B reconciles Nemotron's
   speaker/timestamp structure with Whisper text anchored by exact token matches.
   Corrections are conservative: unanchored turns keep the Nemotron wording.

`pipeline/main.py` runs in two phases. First it **collects** every item (expand
inputs, download remote audio, dedupe, hash, skip too-short files with an INFO
log and no row, consult the persistent silence-skip list, optionally apply the
speech-ratio gate, and verify each new candidate with audio validation; no model
is loaded here). Paths that already have a `transcripts.parquet` row skip these
collection-time checks entirely, and a hash already recorded as silent in
`./skip_hashes.parquet` is skipped before any measurement or model run. Validation
failures become `success=false` rows and are excluded from processing. Then it
processes the collected items in **stage-major order across the whole collected
set**:

- load the step1 model **once**, run step1 over **all** items, exit/unload;
- only after step1 is finished, load the step2 model **once** and run step2
  over all eligible items, exit/unload;
- only after step2 is finished, load the step3 model **once** and run step3
  over all eligible items, exit/unload.

Each stage runs **one subprocess** with **one model load** regardless of
`--batch-size`. `--batch-size` (default 32; 0 means all items) controls
internal chunking **inside** `batch_worker` only: after every N items the
worker atomically flushes the results file and per-item outputs so partial
progress survives a crash, with a final flush at the end. For 33 items with
the default `--batch-size 32`, each stage still runs one subprocess (one model
load) over 33 items; the worker flushes after 32 items and again at 33. Step2
never starts until the step1 subprocess exits, and step3 never starts until
step2 exits. Only one GPU model is resident at a time and each stage
subprocess exits before the next starts (`transcript serve` is not used here).
If a stage subprocess dies, the orchestrator reads the partial results file
flushed at the last chunk boundary, keeps successful items, and marks only the
remaining/unprocessed items failed with the batch error before persisting. A
per-item failure records `success=false` with a message and skips that item's
downstream stages while the rest of the batch continues. Only dirty stages run
per item (cached step JSON is restored for clean stages); the parquet file is
rewritten atomically after collection and after every stage so progress
survives a crash. Internal stage files live in **one temporary directory per
stage** and are removed on exit; the only default output is the parquet file.
Pass `--force` to rerun all stages.

## Output: `./transcripts.parquet`

The output path is hardcoded relative to the current working directory — there is
no output-path flag. No `whisper.json`, `nemotron.json`, `final.json`, `final.txt`
or `manifest.json` files are produced.

| Column | Type | Meaning |
| --- | --- | --- |
| `path` | string | Current location: absolute-resolved local path, or the verbatim remote URL. Rows are keyed by content (`hash`) first; a moved/renamed input rewrites this column on its existing row. |
| `local_path` | string | Downloaded WAV path for remote inputs; `null` for local inputs. |
| `hash` | string | SHA-256 of the local audio bytes (the download for URLs). The URL is never hashed. |
| `step1` | string | Whisper result as a canonical JSON string (`null` if not reached). |
| `step2` | string | Nemotron result (transcript, CTC, turns) as a canonical JSON string. |
| `step3` | string | Qwen result (final turns and review flags) as a canonical JSON string. |
| `text` | string | Final reconciled transcript from `step3`: one `"<speaker>: <turn text>"` line per turn, newline-joined; `null` when there is no valid step3 payload/turns. |
| `success` | bool | Whether all three stages completed for this item. |
| `message` | string | Error message when `success` is false, otherwise `null`. |
| `schema_version` | int | Parquet/serialized-stage schema version; a change forces a rerun. |
| `whisper_language` | string | Language option used for Whisper. |
| `nemotron_model` | string | Resolved Nemotron model path. |
| `qwen_model` | string | Resolved Qwen model path. |
| `pipeline_version` | int | Stage-logic version; a change invalidates cached results. |
| `source_sha256` | string | Canonical JSON map of pipeline source-file hashes (manifest semantics). |

`text` is derived from the `step3` payload (never cached as a stage): the speaker
label is the turn's `speaker` value, or `UNKNOWN` when it is null, followed by
`: ` and the turn text. Rows that fail at or before step3 have `text = null`.
When an older parquet file without the column is read, `text` is backfilled from
its existing step3 payload, so no audio or model result needs to be recomputed
and the version columns are unchanged.

Stage payloads stay JSON strings so the parquet schema stays stable while stage
schemas evolve. The provenance columns are stored per row. Caching is per-stage
and payload/provenance-based — `success` is not a cache signal: a stage is
skipped whenever its output is already present and valid (non-empty JSON string),
even if the row's overall `success` is `False` (so a step2 failure does not
force Whisper to rerun). A row is fully skipped only when no stage is dirty.
Global invalidation still marks all stages dirty when any of these change:
`--force`, missing row, audio hash, `schema_version`, or `pipeline_version`.
Otherwise each stage is decided independently: step1 is dirty if its payload is
missing/empty, `whisper_language` differs, or step1 source hashes differ; step2
if its payload is missing/empty, `nemotron_model` differs, step2 source hashes
differ, or step1 is dirty; step3 if its payload is missing/empty, `qwen_model`
differs, step3 source hashes differ, or step1/step2 are dirty. Downstream
propagation is automatic (dirty step1 → step2 → step3; dirty step2 → step3).
Changing a stage's provenance therefore invalidates that stage and every
downstream stage. Failures are isolated per item: a bad file produces
`success=false` with a useful `message` (and any partial step columns) while
the rest of the batch continues. Writes use a temporary file plus atomic
replace, and rows are deduped **by content, not by path**: SHA-256 audio bytes
identify a row. See [Content-keyed dedupe](#content-keyed-dedupe) below.

## Setup

Requires Python >= 3.13, [uv](https://docs.astral.sh/uv/), an NVIDIA GPU and CUDA 13
(libraries expected under `/usr/local/cuda-13`). `ffmpeg` and `yt-dlp` are needed
for YouTube inputs.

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

Inputs are one or more positional arguments, each of which may be:

- a `.wav` file;
- a `.txt` file containing links or paths, one per line (blank lines and `#`
  comments ignored; relative paths resolve from the CWD, then from the txt file);
- a directory, recursively globbed for `*.wav`;
- an HTTP(S) link (e.g. a YouTube video), downloaded before transcription.

```bash
uv run transcript run clip.wav
uv run transcript run a.wav b.wav recordings/ links.txt
uv run transcript run links.txt --whisper-language tl --gpu 0
uv run transcript run https://www.youtube.com/watch?v=VIDEO_ID
```

Local audio must be WAV, at most 3600 seconds. Any sample rate or channel count
is accepted; the workers decode and resample internally.

Empty and very short recordings are skipped by default (under 0.5 seconds), with
an INFO log line and no parquet row. Change the threshold with `--min-duration`,
or force regeneration with `--force`:

```bash
uv run transcript run recordings/ --min-duration 1.0 --force
```

`--min-speech-ratio` (float in 0..1, default `0.0` = disabled) adds a cheap,
CPU-only **collection-time** energy gate for new files: `pipeline/common.py`
reads the WAV with `soundfile`, mixes channels down to mono, measures short
25 ms frame RMS values in dBFS, and counts frames above
`max(-90 dBFS, noise_floor + 12 dB)` (the noise floor is the 10th percentile;
a steady tone gets a 1 dB margin below its peak). If the resulting active-frame
fraction is below the option, the item is skipped with an INFO log showing the
path, measured ratio, threshold, peak and noise floor — **no parquet row** is
written and it is not marked as a failure. A file whose ratio cannot be
measured (e.g. unreadable audio) logs a warning and proceeds through normal
validation instead of being dropped. No models or new packages are involved.

The gate is a collection-time-only concern and is **not** part of stage
provenance or cache staleness. If a normalized `path` is already in the current
parquet — or if the audio bytes match a row under a *different* path (a rename)
— collection-time checks (duration, validation, and the speech gate) are
bypassed: enabling or tightening `--min-speech-ratio` can never skip, remove,
or fail an already-collected row, even if the file is now silent, short,
unreadable or missing. Its existing row is reused at its current path and the
normal per-stage dirty/staleness logic decides whether any stage reruns (audio
bytes are still hashed when the file is readable, so real audio changes still
invalidate stages; a missing file reuses the stored hash).

```bash
uv run transcript run recordings/ --min-speech-ratio 0.1
```

### Persistent silence skips: `./skip_hashes.parquet`

A file rejected by the speech gate is remembered by its SHA-256 in a second
fixed-path parquet file, `./skip_hashes.parquet` (one string column `hash`, no
index). Later runs skip those exact bytes **before any speech measurement or
model runs**, with an INFO log naming the path and hash — no transcript row, no
failure row, no stage manifest entry. `*.parquet` is gitignored, so neither
output file is committed.

Collection order for each candidate:

1. Expand inputs / download remote audio.
2. Hash the audio once, up front, when the file is readable (for a URL this is
   the downloaded WAV, never the URL string) — the same SHA-256 used for
   transcript dedupe.
3. Skip files below `--min-duration` (INFO log, no row). These are **not**
   recorded in `skip_hashes.parquet`.
4. If that hash already has a `transcripts.parquet` row (content-keyed match;
   a path match also bypasses), cached work wins: the skip list is **not**
   consulted and the usual cache/bypass behavior applies.
5. Otherwise, unless `--force` is set, a hash found in `skip_hashes.parquet` is
   skipped with an INFO log naming the path and hash (`no parquet row, no
   model`). `--force` bypasses only this lookup: duration, validation and the
   speech gate still run as today.
6. For the remaining new candidates, validate the audio and run the speech-ratio
   gate. On failure, log the existing INFO skip and remember the hash; on a
   measurement error, warn and proceed as before.
7. Build stage manifests only from the collected items.

The hash set is loaded once at the start of a run; new rejections accumulate in
memory and the **union of that initial read, a fresh re-read just before the
write, and the new hashes is written once at the end of collection**, before any
model is loaded. Hashes that now have a `transcripts.parquet` row are pruned on
write, since cached work wins over a stale skip entry. Writes are sorted,
deduplicated and atomic (temp file in the same directory plus `os.replace`), so
the file is created lazily on the first silence skip and never churns or ends up
partially written; no `.tmp` leftovers remain. If the write fails, a warning is
logged and the run continues — the skip cache is best-effort and never aborts
transcript processing. If the file is missing, that is fine; if it is empty,
corrupt or unreadable, a warning is logged and it is treated as empty for that
run (the next silence skip rewrites it). Invalid (null/non-string) values are
ignored with a warning.

Concurrent runs are **not locked**: the re-read before writing preserves hashes
added by another run in the usual case, but a tiny race window remains where the
last writer wins. Single-runner use is the expected mode — run one `transcript`
process at a time against a given working directory.

`--min-speech-ratio 0.0` disables the *measurement* but does **not** bypass the
persisted list: previously recorded hashes still skip. To retry a silence false
positive, use `--force` — it re-runs the measurement (and stages) even for a
hash in the list; use a lower threshold at the same time to let the file pass.
If the new measurement still fails, the hash stays in the list (deduplicated).
Once any `transcripts.parquet` row exists for those bytes, that row wins over a
stale skip-hash entry on subsequent runs.

The same skip list also collects audio that passes the collection-time gate
but produces **no text at all** after transcription (a step3 result with zero
turns, or only blank turns): the item completes its stages, leaves no
transcripts row (a previously stored row for those bytes is evicted), and its
hash is recorded in `skip_hashes.parquet` — written after the evicting
transcripts write, so the pruning above cannot drop it — so later runs skip it
without rerunning any model. `--force` bypasses the lookup and re-evicts it
the same way. A cached zero-turn row is treated as dirty step3 rather than a
clean cache hit, so legacy empty results rerun once and are then evicted.

## Content-keyed dedupe

Rows are upserted by **content hash first, path second** (`merge_rows` in
`pipeline/common.py` is the single helper used for every write):

1. A candidate's SHA-256 is computed as usual. If a row with that hash exists,
   it is the same content: a different `path` simply rewrites that row's `path`
   and `local_path` (rename/move), preserving its cached `step1`/`step2`/`step3`
   payloads, `text`, provenance and status — no stage is recomputed just because
   the file moved. A stage key present in the incoming row replaces the cached
   value, including an explicit `null` from an interrupted rerun (so a crash
   does not leave the row looking clean), and `text` is re-derived from the
   resulting `step3`. A hash match also wins a path collision: any unrelated
   row already occupying the new path is dropped (with a warning), leaving one
   row per path and one per content.
2. If no hash matches, the existing row at the same `path` is updated in place.
   Changed bytes at a known path make the audio hash stale, so every stage is
   dirty and reruns normally.
3. Otherwise a new row is appended. Within one run, byte-identical inputs
   collapse to a single row and the **last path in input order wins** (this also
   applies to a file that moves twice). For URL inputs `local_path` follows the
   same rewrite: it is the current download path; for local inputs it stays
   `null`.

**Caveat (deliberate):** two distinct inputs that are byte-identical copies
collapse into one row — only one path survives, the most recent one. This is
the cost of content-keyed dedupe; keep distinct bytes if you need two rows.

Items are processed in stage-major order with **one model load per stage**.
`--batch-size` defaults to 32 but now controls only internal flushing/progress
inside `batch_worker` (every N items), not subprocess boundaries: `32` and `0`
both run one subprocess per stage with one model load; `32` flushes results to
disk after every 32 items (and at the end) so a crash preserves completed
chunks, while `0` means one internal chunk (flush only at the end). Stage-major
ordering (`all of step1 -> all of step2 -> all of step3`) plus the
one-model-at-a-time guarantee still hold across the whole collected set:

```bash
uv run transcript run recordings/ --batch-size 8   # flush/progress every 8 items
uv run transcript run recordings/ --batch-size 0   # flush only at stage end
```

### Remote / YouTube inputs

Remote links are downloaded with `yt-dlp` and converted by `ffmpeg` to mono 16 kHz
WAV. Downloads are cached under `./downloads` using a deterministic filename from
the video ID (e.g. `downloads/VIDEO_ID.wav`) and reused on later runs. The row's
`path` is the original URL, `local_path` is the cached WAV, and `hash` is computed
from that downloaded file.

### Logging

Progress and errors go to Python logging at INFO by default; there are no result
text/JSON files to read. Adjust verbosity on either the root or `run` command:

```bash
uv run transcript --log-level DEBUG run audio.wav
uv run transcript run audio.wav --log-level WARNING
```

To serve Nemotron separately on port 16767 (with the CTC timestamp middleware):

```bash
uv run transcript serve --gpu 0
```

## Troubleshooting

### NVML / driver mismatch: `RuntimeError: Device string must not be empty`

On a host whose NVIDIA driver and userspace libraries mismatch, vLLM's
platform probe (`pynvml`) can fail even though CUDA itself works
(`torch.cuda.is_available()` is true). vLLM then selects
`UnspecifiedPlatform` with `device_type=""` and model load dies with
`RuntimeError: Device string must not be empty` in step2/step3.

As a stopgap, `pipeline/vllm_platform.py` (`ensure_vllm_cuda_platform()`,
called at import time by `pipeline/nemotron_worker.py` and
`pipeline/qwen_worker.py`, and re-applied in spawned engine-core children
via `pipeline/batch_worker.py`) detects exactly that case — CUDA available
but vLLM resolved to `UnspecifiedPlatform` — and forces the CUDA platform
qualname, which makes vLLM use its non-NVML CUDA platform. It does nothing
on healthy hosts, CPU-only machines, or when you set the opt-out
`TRANSCRIPT_NO_VLLM_PLATFORM_FALLBACK=1`. When the fallback engages it logs
a WARNING (`NVML platform detection failed; forcing vLLM CUDA platform
(non-NVML mode)`).

This is only a stopgap: under the non-NVML platform, NVML/NVLink-dependent
features degrade (e.g. NUMA detection). Fix the driver/userspace mismatch
properly rather than relying on the fallback long-term.

## Layout

- `pipeline/main.py` — Typer CLI, collect-then-batch orchestration and error isolation
- `pipeline/common.py` — pure helpers: input expansion, rows, merge, staleness, audio checks
- `pipeline/store.py` — parquet schema, atomic read/write for `./transcripts.parquet`
  and the single-column `./skip_hashes.parquet` cache
- `pipeline/remote.py` — yt-dlp/ffmpeg download cache
- `pipeline/batch_worker.py` — batch entry point: loads one model once, loops a manifest, records per-item errors
- `pipeline/vllm_platform.py` — guardrailed NVML-broken-host fallback forcing vLLM's CUDA (non-NVML) platform for step2/step3; see Troubleshooting
- `pipeline/*_worker.py` — individual stages (importable `load_model`/`transcribe`/`reconcile` plus thin single-file CLI)
- `scripts/` — environment setup and model server
- `tests/` — GPU-free unit and CLI tests (`uv run pytest`)

## Not implemented

Translation and QA.
