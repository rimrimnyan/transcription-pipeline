"""Shared serialization, pure orchestration helpers, and transcript validation.

Everything in this module is GPU-free.  The helpers for input expansion, row
construction and upserting are intentionally side-effect-light so they can be
unit tested without model weights or a parquet writer.
"""
import hashlib
import json
import logging
import re
import wave
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = Path(__file__).resolve().parent
NEMOTRON_MODEL = REPO_ROOT / "models/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B"
QWEN_MODEL = REPO_ROOT / "models/Qwen3.6-35B-A3B"

SPEAKER_RE = re.compile(r"<spk:(\d+)>")
TOKEN_RE = re.compile(r"\b[\w]+(?:['’][\w]+)*\b", re.UNICODE)

LOG = logging.getLogger(__name__)

# Bump SCHEMA_VERSION when the parquet layout or a serialized stage changes in
# a way that cannot be backfilled on read (additive derived columns such as
# `text` do not require it). Bump PIPELINE_VERSION when stage logic changes in
# a way that invalidates previously computed downstream results.
SCHEMA_VERSION = 1
PIPELINE_VERSION = 3
MIN_DURATION = 0.5
DOWNLOADS_DIR_NAME = "downloads"
SOURCE_FILES = (
    "common.py",
    "main.py",
    "store.py",
    "remote.py",
    "batch_worker.py",
    "whisper_worker.py",
    "nemotron_worker.py",
    "qwen_worker.py",
    "vllm_platform.py",
)

# Dedupe is content-keyed: `hash` (SHA-256 of the audio bytes) is the primary
# identity and `path` is the mutable location/fallback key. Identical bytes
# anywhere share one row; a rename/move rewrites that row's path in place.
PATH_KEY = "path"
STAGES = ("step1", "step2", "step3")
REQUIRED_COLUMNS = (
    "path", "local_path", "hash", "step1", "step2", "step3", "text", "success", "message",
)
PROVENANCE_COLUMNS = (
    "schema_version",
    "whisper_language",
    "nemotron_model",
    "qwen_model",
    "pipeline_version",
    "source_sha256",
)
COLUMNS = REQUIRED_COLUMNS + PROVENANCE_COLUMNS

# Which provenance fields invalidate which stage.  A dirty stage invalidates
# everything downstream of it (see ``dirty_steps``).
STAGE_PROVENANCE = {
    "step1": ("whisper_language",),
    "step2": ("nemotron_model",),
    "step3": ("qwen_model",),
}
STAGE_SOURCES = {
    # store.py affects every serialized result; remote.py affects the audio
    # bytes a stage sees for downloaded inputs; batch_worker.py drives every
    # stage subprocess.
    "step1": ("common.py", "main.py", "store.py", "remote.py", "batch_worker.py", "whisper_worker.py"),
    "step2": ("common.py", "main.py", "store.py", "remote.py", "batch_worker.py", "nemotron_worker.py", "vllm_platform.py"),
    "step3": ("common.py", "main.py", "store.py", "remote.py", "batch_worker.py", "qwen_worker.py", "vllm_platform.py"),
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def normalize_words(alignment, duration):
    """Validate CTC timestamps without guessing keys or fabricating timing."""
    if not isinstance(alignment, dict):
        raise ValueError(f"CTC must be a dictionary, got {type(alignment).__name__}")
    if alignment.get("error"):
        raise RuntimeError(f"CTC error: {alignment['error']}")
    raw = alignment.get("words")
    if not isinstance(raw, list) or not raw:
        raise RuntimeError("CTC returned no word timestamps. Verify checkpoint/runner compatibility.")
    words = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"Invalid CTC word at {index}: {item!r}")
        text = str(item.get("word") or "").strip()
        if not text:
            continue
        try:
            start, end = float(item["start"]), float(item["end"])
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"Missing/invalid time at CTC word {index}") from exc
        if not (0 <= start <= end <= duration + 1.0):
            raise ValueError(f"CTC time out of range at {index}: {start}, {end}")
        speaker = item.get("speaker")
        if speaker is not None:
            speaker = str(speaker)
        words.append({"word": text, "start": start, "end": end, "speaker": speaker})
    if not words:
        raise RuntimeError("CTC contains no nonempty words")
    # Preserve the original sequence order. Do not silently sort/reset overlapping speech.
    return words


def make_turns(words, max_gap=1.2, max_words=90):
    turns = []
    current = None
    for w in words:
        speaker = w["speaker"]
        if (current is None or speaker != current["speaker"]
                or w["start"] - current["end"] > max_gap
                or len(current["words"]) >= max_words):
            current = {"id": len(turns), "speaker": speaker,
                       "start": w["start"], "end": w["end"], "words": []}
            turns.append(current)
        current["words"].append(w["word"])
        current["end"] = max(current["end"], w["end"])
    for t in turns:
        t["nemotron_text"] = " ".join(t.pop("words"))
    return turns


def token_spans(text):
    return [(m.group(), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def whisper_windows(turns, whisper_text):
    """Anchor Nemotron turns against Whisper via exact normalized token matches.

    Returns windows only where there are enough anchors. Unanchored turns get an
    empty reference, avoiding fabricated Whisper-to-speaker alignment.
    """
    n_tokens = []
    boundaries = [0]
    for t in turns:
        tokens = token_spans(t["nemotron_text"])
        n_tokens.extend([x[0].casefold() for x in tokens])
        boundaries.append(len(n_tokens))
    w_tokens = token_spans(whisper_text)
    w_norm = [x[0].casefold() for x in w_tokens]
    matcher = SequenceMatcher(None, n_tokens, w_norm, autojunk=False)
    anchors = {}
    for block in matcher.get_matching_blocks():
        for j in range(block.size):
            anchors[block.a + j] = block.b + j
    windows = []
    for k, t in enumerate(turns):
        a, b = boundaries[k], boundaries[k + 1]
        direct = [(i, anchors[i]) for i in range(a, b) if i in anchors]
        if not direct or not w_tokens:
            windows.append({"text": "", "anchored": False, "anchor_count": 0})
            continue
        first, last = direct[0][1], direct[-1][1]
        # A modest context margin is useful for ASR disagreements. Qwen is asked
        # to use it as context, NOT to copy all of it into the given turn.
        lo = max(0, first - 5)
        hi = min(len(w_tokens) - 1, last + 5)
        windows.append({"text": whisper_text[w_tokens[lo][1]:w_tokens[hi][2]],
                        "anchored": True, "anchor_count": len(direct)})
    return windows


def word_similarity(a, b):
    x = [m.group().casefold() for m in TOKEN_RE.finditer(a)]
    y = [m.group().casefold() for m in TOKEN_RE.finditer(b)]
    if not x and not y:
        return 1.0
    return SequenceMatcher(None, x, y, autojunk=False).ratio()


def text_render(turns):
    lines = []
    for t in turns:
        label = t["speaker"] or "<spk:unknown>"
        lines.append(f"[{t['start']:.2f}-{t['end']:.2f}] {label} {t['text']}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Pure helpers for the parquet pipeline (no GPU / model dependencies)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InputSpec:
    """One unit of work after expanding CLI inputs.

    ``path`` is the input's normalized location: an absolute-resolved local
    path, or a verbatim remote URL. Rows are keyed by audio content first
    (``hash``) and by ``path`` second; a moved input relocates its existing row
    rather than creating a new one. ``local_path`` is only set for remote
    inputs, where it names the downloaded audio; it is filled in by the
    download step and follows any later path rewrite.
    """

    path: str
    local_path: str | None = None
    is_remote: bool = False


def canonical_json(value) -> str:
    """Deterministic JSON string used for the serialized stage columns."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def transcript_text(step3: str | dict | None) -> str | None:
    """Derive the plain-text transcript from a serialized step3 payload.

    Step3 turns carry ``speaker`` (string or null) and ``text``. Each turn
    becomes one ``"<speaker>: <turn text>"`` line, newline-joined in turn order.
    Missing, malformed or zero-turn payloads yield ``None`` (not an empty
    string). This is a pure derivation, never a cached stage: callers recompute
    it from step3 instead of keying staleness off the result.
    """
    if not step3:
        return None
    try:
        payload = json.loads(step3) if isinstance(step3, str) else step3
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    lines = []
    for turn in payload.get("turns") or []:
        if not isinstance(turn, dict):
            continue
        speaker = turn.get("speaker")
        label = "UNKNOWN" if speaker is None or speaker == "" else str(speaker)
        lines.append(f"{label}: {turn.get('text') or ''}")
    return "\n".join(lines) if lines else None


def has_no_transcript_text(step3: str | dict | None) -> bool:
    """True when a step3 payload explicitly carries no spoken text.

    This is the post-transcription "no text at all" signal: a payload whose
    ``turns`` are empty (``{"turns": []}``, for which ``transcript_text``
    yields ``None``) or whose turns are all blank. Only an explicit ``turns``
    key counts -- a missing/shapeless payload (no ``turns`` key, unparsable,
    or ``None``) is *not* evidence of silence, so it is never evicted or
    dirtied on shape alone; missing payloads are handled by the usual
    dirty/missing logic instead.
    """
    if step3 is None:
        return False
    try:
        payload = json.loads(step3) if isinstance(step3, str) else step3
    except (TypeError, ValueError):
        return False
    if not isinstance(payload, dict) or "turns" not in payload:
        return False
    turns = payload.get("turns")
    if not isinstance(turns, list) or not turns:
        return True
    return not any(
        isinstance(turn, dict) and str(turn.get("text") or "").strip()
        for turn in turns
    )


def backfill_text(row: dict) -> dict:
    """Return ``row`` with ``text`` derived from step3 when the key is absent.

    Used for legacy rows written before ``text`` existed. Rows that already
    carry the column (including an explicit ``None``) are left untouched.
    """
    if "text" in row:
        return row
    return {**row, "text": transcript_text(row.get("step3"))}


def is_url(text: str) -> bool:
    """Return True for http(s) links (YouTube or any yt-dlp supported site)."""
    parsed = urlparse(text.strip())
    return parsed.scheme.lower() in ("http", "https") and bool(parsed.netloc)


def is_youtube_url(text: str) -> bool:
    host = urlparse(text.strip()).hostname or ""
    host = host.lower().removeprefix("www.")
    return host in ("youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be")


def video_id(url: str) -> str:
    """Deterministic, filesystem-safe cache key for a remote URL.

    YouTube IDs are used verbatim; other URLs get a stable hash of the URL so
    yt-dlp's other supported sites also have a reusable cache filename.
    """
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower().removeprefix("www.")
    candidate = None
    if host == "youtu.be":
        candidate = parsed.path.lstrip("/").split("/")[0]
    elif host.endswith("youtube.com"):
        query = parse_qs(parsed.query).get("v", [])
        if query:
            candidate = query[0]
        else:
            for prefix in ("embed", "shorts", "live"):
                marker = f"/{prefix}/"
                if marker in parsed.path:
                    candidate = parsed.path.split(marker, 1)[1].split("/")[0]
                    break
    if candidate and re.fullmatch(r"[\w-]{6,}", candidate):
        return candidate
    return "url-" + hashlib.sha256(url.strip().encode("utf-8")).hexdigest()[:16]


def download_cache_path(url: str, download_dir: Path | str) -> Path:
    """Cache path for a remote URL, e.g. ``downloads/<video-id>.wav``."""
    return Path(download_dir) / f"{video_id(url)}.wav"


def normalize_path(value: str | Path) -> str:
    """Absolute-resolved local path, or a verbatim URL (the parquet key)."""
    text = str(value).strip()
    if is_url(text):
        return text
    return str(Path(text).expanduser().resolve())


def parse_text_list(text: str) -> list[str]:
    """Parse a txt input: one link/path per line, no blanks or # comments."""
    entries = []
    for line in text.splitlines():
        item = line.strip()
        if not item or item.startswith("#"):
            continue
        entries.append(item)
    return entries


def read_text_list(path: Path | str) -> list[str]:
    return parse_text_list(Path(path).read_text(encoding="utf-8"))


def _resolve_txt_entry(entry: str, txt_path: Path) -> Path:
    """Resolve a txt entry relative to CWD, then relative to the txt file."""
    candidate = Path(entry).expanduser()
    if candidate.is_absolute() or candidate.exists():
        return candidate.resolve()
    return (txt_path.parent / candidate).resolve()


def _specs_for_local_path(path: Path) -> list[InputSpec]:
    """Expand a resolved local path: directories recurse, otherwise one spec."""
    if path.is_dir():
        wavs = set(path.rglob("*.wav")) | set(path.rglob("*.WAV"))
        return [InputSpec(path=normalize_path(wav), local_path=normalize_path(wav))
                for wav in sorted(wavs)]
    key = normalize_path(path)
    return [InputSpec(path=key, local_path=key)]


def expand_inputs(inputs) -> list[InputSpec]:
    """Expand CLI inputs into deduplicated work items.

    Supports audio files (.wav), directories (recursive ``*.wav``), txt files
    (links or paths, one per line), and URLs (remote, downloaded later).  The
    last occurrence of a duplicate key wins; each duplicate is logged.
    """
    found: dict[str, InputSpec] = {}
    for raw in inputs:
        text = str(raw).strip()
        if not text:
            continue
        if is_url(text):
            specs = [InputSpec(path=text, is_remote=True)]
        else:
            path = Path(text).expanduser()
            if path.is_dir():
                specs = _specs_for_local_path(path)
            elif path.is_file():
                suffix = path.suffix.lower()
                if suffix == ".wav":
                    key = normalize_path(path)
                    specs = [InputSpec(path=key, local_path=key)]
                elif suffix == ".txt":
                    specs = []
                    for entry in read_text_list(path):
                        if is_url(entry):
                            specs.append(InputSpec(path=entry, is_remote=True))
                        else:
                            specs.extend(_specs_for_local_path(_resolve_txt_entry(entry, path)))
                else:
                    raise ValueError(f"Unsupported input (expected .wav, .txt, directory or URL): {text}")
            else:
                raise ValueError(f"Input does not exist: {text}")
        for spec in specs:
            if spec.path in found:
                LOG.warning("Duplicate input %s; keeping the last occurrence", spec.path)
            found[spec.path] = spec
    return list(found.values())


def file_hash(path: Path | str) -> str:
    """SHA-256 of file bytes.  Never call this with a URL."""
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def wav_properties(path: Path | str) -> tuple[float, int, int]:
    """Return ``(duration, channels, sample_rate)`` from the WAV header.

    PCM WAVs are read with the stdlib ``wave`` module. When ``wave`` cannot
    parse the header, fall back to ``soundfile`` so a WAV the workers can
    decode does not fail earlier with a raw ``wave`` error.
    """
    try:
        with wave.open(str(path), "rb") as wav:
            rate = wav.getframerate()
            if rate <= 0:
                raise ValueError(f"Invalid sample rate in {path}")
            return wav.getnframes() / rate, wav.getnchannels(), rate
    except Exception as wave_exc:
        try:
            import soundfile as sf  # lazy: keep imports light for tests
        except ImportError:
            raise wave_exc
        try:
            info = sf.info(str(path))
        except Exception:
            raise wave_exc from None
        if info.samplerate <= 0:
            raise ValueError(f"Invalid sample rate in {path}")
        return info.duration, info.channels, info.samplerate


def audio_duration(path: Path | str) -> float:
    """Duration in seconds from the WAV header (stdlib only)."""
    return wav_properties(path)[0]


def is_too_short(path: Path | str, min_duration: float = MIN_DURATION) -> bool:
    """True when a wav is empty or shorter than ``min_duration`` seconds."""
    return audio_duration(path) < min_duration


# Collection-time energy gate. This is deliberately NOT part of stage
# provenance: it only decides whether a *new* path enters the parquet. Existing
# rows bypass it, and changing these constants never invalidates a stage.
GATE_FRAME_SECONDS = 0.025        # 25 ms RMS frames
GATE_NOISE_PERCENTILE = 10.0      # low percentile = the file's noise floor
GATE_NOISE_MARGIN_DBFS = 12.0
GATE_ABSOLUTE_FLOOR_DBFS = -90.0  # below this, a file counts as silent
GATE_PEAK_HYSTERESIS_DBFS = 1.0   # keep steady signals above their own floor


@dataclass(frozen=True)
class SpeechRatio:
    """Result of the cheap CPU-only energy gate.

    ``ratio`` is the fraction of short frames whose RMS energy clears
    ``threshold_dbfs``. The remaining fields make the collection-time decision
    auditable (logged at INFO when a new item is skipped).
    """

    ratio: float
    max_dbfs: float
    noise_floor_dbfs: float
    threshold_dbfs: float
    frames: int
    active_frames: int


def speech_ratio(path: Path | str) -> SpeechRatio:
    """Estimate the active-speech fraction of a wav with no model or GPU.

    The file is read through ``soundfile`` (int and float WAVs both become
    floats), mixed down to mono with per-sample RMS so out-of-phase channels do
    not cancel, and split into ~25 ms frames. A frame is active when its RMS
    in dBFS exceeds ``max(GATE_ABSOLUTE_FLOOR_DBFS, noise_floor + margin)``,
    where the noise floor is a low percentile of the frame energies. A constant
    signal (steady tone/noise) gets a 1 dB margin below its own peak so it is
    not mistaken for silence; genuinely silent/empty files score 0.

    Raises ``ValueError`` with a clear message when the audio is unreadable, so
    the caller can warn and proceed instead of silently dropping the item.
    """
    import numpy as np  # lazy: keep the pure helpers import-light
    import soundfile as sf

    try:
        samples, samplerate = sf.read(str(path), dtype="float64", always_2d=True)
    except Exception as exc:
        raise ValueError(f"Cannot read audio for speech ratio: {exc}") from exc
    if samplerate <= 0:
        raise ValueError(f"Invalid sample rate in {path}")

    # Non-finite samples (possible in float WAVs) must not poison the RMS.
    samples = np.nan_to_num(samples, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    mono = np.sqrt(np.mean(samples * samples, axis=1))
    if mono.size == 0:  # zero-length wav: nothing to measure
        return SpeechRatio(0.0, GATE_ABSOLUTE_FLOOR_DBFS, GATE_ABSOLUTE_FLOOR_DBFS,
                           GATE_ABSOLUTE_FLOOR_DBFS, 0, 0)

    frame_len = max(1, round(samplerate * GATE_FRAME_SECONDS))
    n_frames = mono.size // frame_len
    if n_frames == 0:  # shorter than one frame: use the whole clip as one frame
        frames = mono.reshape(1, -1)
    else:
        frames = mono[:n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    # Clamp the dBFS scale so digital silence is finite and deterministic.
    amplitude_floor = 10.0 ** (GATE_ABSOLUTE_FLOOR_DBFS / 20.0)
    dbfs = 20.0 * np.log10(np.maximum(rms, amplitude_floor))
    max_dbfs = float(dbfs.max())
    noise_floor_dbfs = float(np.percentile(dbfs, GATE_NOISE_PERCENTILE))
    threshold_dbfs = max(GATE_ABSOLUTE_FLOOR_DBFS,
                         noise_floor_dbfs + GATE_NOISE_MARGIN_DBFS)
    if max_dbfs > GATE_ABSOLUTE_FLOOR_DBFS and threshold_dbfs >= max_dbfs:
        # A steady tone has no quiet frames to calibrate against; keep it active.
        threshold_dbfs = max_dbfs - GATE_PEAK_HYSTERESIS_DBFS
    active = dbfs >= threshold_dbfs
    active_frames = int(np.count_nonzero(active))
    return SpeechRatio(
        ratio=active_frames / active.size,
        max_dbfs=max_dbfs,
        noise_floor_dbfs=noise_floor_dbfs,
        threshold_dbfs=threshold_dbfs,
        frames=int(active.size),
        active_frames=active_frames,
    )


def source_hashes(source_dir: Path | str | None = None) -> dict[str, str]:
    """Hash the pipeline source files, mirroring the old manifest semantics."""
    directory = Path(source_dir) if source_dir is not None else SOURCE_DIR
    return {name: file_hash(directory / name) for name in SOURCE_FILES}


def build_provenance(
    whisper_language: str,
    nemotron_model: str | Path,
    qwen_model: str | Path,
    source_dir: Path | str | None = None,
) -> dict:
    """Values stored on each row and compared for cache invalidation."""
    return {
        "schema_version": SCHEMA_VERSION,
        "whisper_language": whisper_language,
        "nemotron_model": str(Path(nemotron_model).resolve()),
        "qwen_model": str(Path(qwen_model).resolve()),
        "pipeline_version": PIPELINE_VERSION,
        "source_sha256": canonical_json(source_hashes(source_dir)),
    }


def empty_steps() -> dict[str, str | None]:
    return {stage: None for stage in STAGES}


def make_row(
    spec: InputSpec,
    digest: str | None,
    steps: dict[str, str | None],
    success: bool,
    message: str | None,
    provenance: dict,
) -> dict:
    """Build a parquet row with the exact required and provenance columns."""
    row = {
        "path": spec.path,
        # Local inputs have no downloaded counterpart; the URL is never hashed.
        "local_path": spec.local_path if spec.is_remote else None,
        "hash": digest,
        "success": bool(success),
        "message": None if success else str(message),
    }
    for stage in STAGES:
        row[stage] = steps.get(stage)
    # Derived from step3 only: null until step3 produces a valid payload, so
    # failure rows and interim (pre-step3) rows never carry a transcript.
    row["text"] = transcript_text(steps.get("step3"))
    for column in PROVENANCE_COLUMNS:
        row[column] = provenance.get(column)
    return {column: row.get(column) for column in COLUMNS}


def _row_hash(row: dict) -> str | None:
    """Content key of a row; None when hashing failed before the row was made."""
    digest = row.get("hash")
    return digest if digest else None


def row_index(rows) -> tuple[dict[str, dict], dict[str, dict]]:
    """Build ``(by_hash, by_path)`` lookups with last-wins ordering.

    Both maps point at the same row objects. Callers that change a row's
    ``path``/``hash`` must rebuild them; ``merge_rows`` does that internally.
    """
    by_hash: dict[str, dict] = {}
    by_path: dict[str, dict] = {}
    for row in rows:
        key = row.get(PATH_KEY)
        if key is None:
            raise ValueError(f"Row is missing the path key {PATH_KEY!r}: {row!r}")
        by_path[key] = row
        digest = _row_hash(row)
        if digest:
            by_hash[digest] = row
    return by_hash, by_path


def relocate_row(row: dict, spec: InputSpec) -> dict:
    """Copy ``row`` with ``path``/``local_path`` pointing at ``spec``.

    Stage payloads, ``text``, provenance and status are untouched: a rename is
    a cache hit, not a reason to recompute. Local inputs get ``local_path=None``;
    remote inputs get the current download path.
    """
    moved = dict(row)
    moved[PATH_KEY] = spec.path
    moved["local_path"] = spec.local_path if spec.is_remote else None
    return moved


def merge_rows(existing, incoming) -> list[dict]:
    """Content-keyed upsert of ``incoming`` into ``existing``; last row wins.

    Lookup order: first ``hash`` (identical bytes anywhere are one row — when
    the path differs the row is moved in place and stage keys present in the
    incoming row replace the cached ones); then ``path`` (same path, different
    bytes updates that row, whose stages go stale via the hash check in
    ``dirty_steps``); otherwise append a new row.

    A moved row owns its new path even if a different row occupied it: that
    occupant is dropped, leaving exactly one row per path and per content.
    In-batch duplicates collapse the same way (last path wins). Existing row
    order is preserved and genuinely new rows are appended in input order.
    Positions are tracked by identity so repeated upserts stay O(n), not O(n²).
    """
    rows: list[dict | None] = []  # None marks a dropped slot; positions stay stable
    by_hash: dict[str, dict] = {}
    by_path: dict[str, dict] = {}
    positions: dict[int, int] = {}  # id(row) -> slot in `rows`

    def remember(row: dict, position: int) -> None:
        positions[id(row)] = position
        by_path[row[PATH_KEY]] = row
        digest = _row_hash(row)
        if digest:
            by_hash[digest] = row

    def forget(row: dict) -> None:
        if by_path.get(row[PATH_KEY]) is row:
            del by_path[row[PATH_KEY]]
        digest = _row_hash(row)
        if digest and by_hash.get(digest) is row:
            del by_hash[digest]
        positions.pop(id(row), None)

    def append(row: dict) -> None:
        rows.append(row)
        remember(row, len(rows) - 1)

    def replace(target: dict, new_row: dict) -> None:
        position = positions[id(target)]
        forget(target)
        rows[position] = new_row
        remember(new_row, position)

    def drop(row: dict) -> None:
        rows[positions[id(row)]] = None
        forget(row)

    def moved_row(target: dict, row: dict) -> dict:
        """Retarget a hash-matched row: only stage keys present in ``row`` win.

        An explicit ``None`` (e.g. an interim row from an interrupted rerun)
        clears the cached payload instead of resurrecting stale stage bytes;
        an absent key falls back to the target's cached payload. ``text`` is
        re-derived from the resulting step3 so clearing step3 clears the
        transcript too.
        """
        moved = dict(target)
        moved[PATH_KEY] = row[PATH_KEY]
        moved["local_path"] = row.get("local_path")
        for stage in STAGES:
            if stage in row:
                moved[stage] = row[stage]
        for column in ("success", "message") + PROVENANCE_COLUMNS:
            if column in row:
                moved[column] = row[column]
        moved["text"] = transcript_text(moved.get("step3"))
        return moved

    def upsert(row: dict) -> None:
        key = row.get(PATH_KEY)
        if key is None:
            raise ValueError(f"Row is missing the path key {PATH_KEY!r}: {row!r}")
        row = backfill_text(row)
        digest = _row_hash(row)
        target = by_hash.get(digest) if digest else None
        by_hash_match = target is not None
        if target is None:
            target = by_path.get(key)
        if target is None:
            append(row)
            return
        relocated = by_hash_match and target[PATH_KEY] != key
        new_row = moved_row(target, row) if relocated else row
        # The incoming row owns this path; an unrelated occupant is dropped.
        occupant = by_path.get(key)
        if occupant is not None and occupant is not target:
            LOG.warning("Dropping row for %s (hash %s); path taken by hash %s",
                        occupant[PATH_KEY], _row_hash(occupant), digest)
            drop(occupant)
        replace(target, new_row)

    for row in existing:
        upsert(row)

    seen_paths: set[str] = set()
    seen_hashes: set[str] = set()
    for row in incoming:
        key = row.get(PATH_KEY)
        digest = _row_hash(row)
        if key in seen_paths:
            LOG.warning("Duplicate row for %s; keeping the last one", key)
        elif digest and digest in seen_hashes:
            LOG.warning("Duplicate audio hash for %s; keeping the last path", key)
        seen_paths.add(key)
        if digest:
            seen_hashes.add(digest)
        upsert(row)
    return [row for row in rows if row is not None]


def dirty_steps(
    row: dict | None,
    digest: str | None,
    provenance: dict,
    force: bool = False,
) -> list[str]:
    """Stages needing a rerun for ``(path, hash, provenance)``.

    Global invalidation (``force``, missing row, audio hash change,
    ``schema_version`` or ``pipeline_version`` change) marks every stage
    dirty.  Otherwise each stage is decided independently from its payload
    and provenance, with downstream propagation (dirty step1 -> step2 ->
    step3, dirty step2 -> step3).  ``row.success`` is never used as a
    global dirty signal: a stage is skipped whenever its output is already
    present and valid, even if the row's overall ``success`` is False.
    """
    if (force or not row
            or row.get("hash") != digest
            or row.get("schema_version") != provenance.get("schema_version")
            or row.get("pipeline_version") != provenance.get("pipeline_version")):
        return list(STAGES)

    dirty: set[str] = set()
    try:
        old_sources = json.loads(row.get("source_sha256") or "{}")
    except (TypeError, ValueError):
        old_sources = {}
    try:
        new_sources = json.loads(provenance.get("source_sha256") or "{}")
    except (TypeError, ValueError):
        new_sources = {}

    # Per-stage dirtiness: payload missing/empty, provenance field, or
    # source hashes for that stage.
    for stage in STAGES:
        payload = row.get(stage)
        # Treat None, missing key, or empty/whitespace-only string as missing.
        if payload is None or (isinstance(payload, str) and not payload.strip()):
            dirty.add(stage)
            continue
        # A zero-turn (or all-blank-turn) step3 payload was a clean cache hit
        # under shape-only checks; treat it as dirty so the item reruns step3
        # and the orchestrator can evict it to the skip list instead of
        # resurrecting a success row with no text.
        if stage == "step3" and has_no_transcript_text(payload):
            dirty.add(stage)
            continue
        if any(row.get(field) != provenance.get(field) for field in STAGE_PROVENANCE[stage]):
            dirty.add(stage)
            continue
        if any(old_sources.get(name) != new_sources.get(name)
               for name in STAGE_SOURCES[stage]):
            dirty.add(stage)

    # Downstream stages consume upstream output; always recompute them together.
    if "step1" in dirty:
        dirty.add("step2")
    if "step2" in dirty:
        dirty.add("step3")
    return [stage for stage in STAGES if stage in dirty]


def is_stale(
    row: dict | None,
    digest: str | None,
    provenance: dict,
    force: bool = False,
) -> bool:
    """True when an item must be reprocessed (see ``dirty_steps``)."""
    return bool(dirty_steps(row, digest, provenance, force))
