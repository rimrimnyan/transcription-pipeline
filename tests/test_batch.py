"""GPU-free tests for pipeline/batch_worker.py: one load, per-item isolation."""
from __future__ import annotations

import json
from pathlib import Path

from pipeline import batch_worker


def test_step1_loads_once_and_records_per_item_failure(tmp_path, monkeypatch):
    from pipeline import whisper_worker

    loads = []
    monkeypatch.setattr(whisper_worker, "load_model",
                        lambda language: loads.append(language) or object())
    calls = []

    def fake_transcribe(converter, audio, language):
        calls.append(Path(audio).name)
        if Path(audio).name == "bad.wav":
            raise RuntimeError("bad audio")
        return {"text": f"ok {Path(audio).name}", "language": language}

    monkeypatch.setattr(whisper_worker, "transcribe_with_model", fake_transcribe)

    good_out = tmp_path / "good.json"
    bad_out = tmp_path / "bad.json"
    manifest = tmp_path / "manifest.json"
    results = tmp_path / "results.json"
    manifest.write_text(json.dumps([
        {"key": "good", "audio": str(tmp_path / "good.wav"), "output": str(good_out)},
        {"key": "bad", "audio": str(tmp_path / "bad.wav"), "output": str(bad_out)},
    ]), encoding="utf-8")

    outcomes = batch_worker.run_manifest("step1", manifest, results, language="tl")

    assert len(loads) == 1  # model loaded once for the batch
    assert sorted(calls) == ["bad.wav", "good.wav"]
    assert {o["key"]: o["ok"] for o in outcomes} == {"good": True, "bad": False}
    assert json.loads(results.read_text(encoding="utf-8")) == outcomes
    assert json.loads(good_out.read_text(encoding="utf-8"))["text"].startswith("ok")
    assert not bad_out.is_file()  # partial output removed on failure
    assert "RuntimeError" in [o for o in outcomes if not o["ok"]][0]["message"]


def test_step3_loads_once_and_writes_outputs(tmp_path, monkeypatch):
    from pipeline import qwen_worker

    loads = []
    monkeypatch.setattr(qwen_worker, "load_model",
                        lambda model: loads.append(model) or object())
    # A realistic successful step3 payload carries a turn; a zero-turn
    # payload is still ok=True at the worker level and is evicted to the
    # skip list by the orchestrator in pipeline/main.py (covered there).
    monkeypatch.setattr(qwen_worker, "reconcile_with_model",
                        lambda llm, text, nemo, max_tokens=4096: {
                            "turns": [{"id": 0, "speaker": "SPEAKER_00", "text": "hello"}],
                            "ok": True})

    whisper = tmp_path / "w.json"
    nemotron = tmp_path / "n.json"
    out = tmp_path / "f.json"
    whisper.write_text(json.dumps({"text": "hello"}), encoding="utf-8")
    nemotron.write_text(json.dumps({
        "turns": [{"id": 0, "speaker": "SPEAKER_00", "start": 0.0, "end": 1.0,
                   "nemotron_text": "hello"}],
        "ctc": {},
    }), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    results = tmp_path / "results.json"
    manifest.write_text(json.dumps([
        {"key": "a", "whisper": str(whisper), "nemotron": str(nemotron), "output": str(out)},
    ]), encoding="utf-8")

    outcomes = batch_worker.run_manifest("step3", manifest, results, model="qwen-model")
    assert len(loads) == 1
    assert outcomes == [{"key": "a", "ok": True, "message": None}]
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["turns"][0]["text"] == "hello"


def test_step1_batch_size_32_loads_once_and_flushes_at_chunk_boundaries(tmp_path, monkeypatch):
    """33 items with --batch-size 32 loads the model once and flushes after each chunk."""
    from pipeline import whisper_worker

    loads = []
    monkeypatch.setattr(whisper_worker, "load_model",
                        lambda language: loads.append(language) or object())
    monkeypatch.setattr(whisper_worker, "transcribe_with_model",
                        lambda model, audio, language: {"text": "ok", "language": language})

    flush_sizes: list[int] = []
    orig = batch_worker._atomic_write_results

    def counting(path, outcomes):
        flush_sizes.append(len(outcomes))
        return orig(path, outcomes)

    monkeypatch.setattr(batch_worker, "_atomic_write_results", counting)

    items = []
    for i in range(33):
        out = tmp_path / f"out{i}.json"
        items.append({"key": f"k{i:02d}", "audio": str(tmp_path / f"a{i}.wav"), "output": str(out)})
    manifest = tmp_path / "manifest.json"
    results = tmp_path / "results.json"
    manifest.write_text(json.dumps(items), encoding="utf-8")

    outcomes = batch_worker.run_manifest("step1", manifest, results, language="tl", batch_size=32)

    assert len(loads) == 1, "model loaded exactly once for the whole manifest"
    assert len(outcomes) == 33
    assert all(o["ok"] for o in outcomes)
    # Flush after first internal chunk (32) and at the end (33).
    assert flush_sizes == [32, 33]
    # Results file contains all outcomes after final flush.
    written = json.loads(results.read_text(encoding="utf-8"))
    assert len(written) == 33

    # batch-size 0 means one internal chunk: single flush at the end.
    flush_sizes.clear()
    results2 = tmp_path / "results2.json"
    outcomes2 = batch_worker.run_manifest("step1", manifest, results2, language="tl", batch_size=0)
    assert len(loads) == 2
    assert flush_sizes == [33]
    assert len(json.loads(results2.read_text(encoding="utf-8"))) == 33
