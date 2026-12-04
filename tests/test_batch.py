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
    monkeypatch.setattr(qwen_worker, "reconcile_with_model",
                        lambda llm, text, nemo, max_tokens=4096: {"turns": [], "ok": True})

    whisper = tmp_path / "w.json"
    nemotron = tmp_path / "n.json"
    out = tmp_path / "f.json"
    whisper.write_text(json.dumps({"text": "hello"}), encoding="utf-8")
    nemotron.write_text(json.dumps({"turns": [], "ctc": {}}), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    results = tmp_path / "results.json"
    manifest.write_text(json.dumps([
        {"key": "a", "whisper": str(whisper), "nemotron": str(nemotron), "output": str(out)},
    ]), encoding="utf-8")

    outcomes = batch_worker.run_manifest("step3", manifest, results, model="qwen-model")
    assert len(loads) == 1
    assert outcomes == [{"key": "a", "ok": True, "message": None}]
    assert json.loads(out.read_text(encoding="utf-8"))["ok"] is True
