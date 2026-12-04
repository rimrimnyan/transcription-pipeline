"""Shared serialization, CTC normalization, and transcript validation."""
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NEMOTRON_MODEL = REPO_ROOT / "models/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B"
QWEN_MODEL = REPO_ROOT / "models/Qwen3.6-35B-A3B"

SPEAKER_RE = re.compile(r"<spk:(\d+)>")
TOKEN_RE = re.compile(r"\b[\w]+(?:['’][\w]+)*\b", re.UNICODE)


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
