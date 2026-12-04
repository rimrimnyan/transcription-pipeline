"""GPU-free tests for step2 env + batch failure diagnostics (pipeline/main.py)."""
from __future__ import annotations

import logging
import subprocess

import pytest

from pipeline import main


def test_step2_env_forces_spawn_over_inherited_fork(monkeypatch):
    base = {"VLLM_WORKER_MULTIPROC_METHOD": "fork", "OTHER": "keep"}
    env = main._build_step2_env(base)
    assert env["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
    assert env["OTHER"] == "keep"
    # Caller-supplied base must not be mutated.
    assert base["VLLM_WORKER_MULTIPROC_METHOD"] == "fork"

    # Inherited os.environ value is overridden too.
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    assert main._build_step2_env()["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"


def test_batch_stage_logs_worker_stderr_at_error(caplog, monkeypatch):
    stderr = (
        "Traceback (most recent call last):\n"
        '  File ".../vllm/v1/engine/core.py", line 1, in start\n'
        "RuntimeError: Engine core initialization failed. "
        "See root cause above. Failed core proc(s): {}"
    )
    stdout = "step2 starting"

    def fake_run(*args, **kwargs):
        raise subprocess.CalledProcessError(
            1, args[0] if args else "cmd", output=stdout, stderr=stderr
        )

    monkeypatch.setattr(main.subprocess, "run", fake_run)
    with caplog.at_level(logging.ERROR, logger="transcript"):
        with pytest.raises(subprocess.CalledProcessError):
            main._run_batch_stage(
                "step2",
                [{"key": "a", "audio": "a.wav", "output": "a.json", "duration": 1.0}],
                env={}, model="some-model",
            )
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert errors, "expected worker stderr to be logged at ERROR"
    joined = "\n".join(r.getMessage() for r in errors)
    assert "RuntimeError: Engine core initialization failed" in joined
    assert "step2 starting" in joined  # short stdout tail is included


def test_batch_stage_truncates_huge_stderr(caplog, monkeypatch):
    tail_marker = "ROOT-CAUSE-TAIL-12345"
    big_stderr = "X" * (main._CHILD_STDERR_LOG_LIMIT + 5000) + tail_marker

    def fake_run(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "cmd", stderr=big_stderr)

    monkeypatch.setattr(main.subprocess, "run", fake_run)
    with caplog.at_level(logging.ERROR, logger="transcript"):
        with pytest.raises(subprocess.CalledProcessError):
            main._run_batch_stage(
                "step2",
                [{"key": "a", "audio": "a.wav", "output": "a.json", "duration": 1.0}],
                env={}, model="some-model",
            )
    joined = "\n".join(
        r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR
    )
    assert "truncated" in joined
    assert tail_marker in joined
    assert big_stderr not in joined  # bounded tail, not the full blob


def test_error_message_keeps_item_message_short():
    long_stderr = "".join(f"filler line {i}\n" for i in range(500)) + "root cause line"
    exc = subprocess.CalledProcessError(1, "cmd", stderr=long_stderr)
    message = main._error_message(exc)
    assert "root cause line" in message
    assert "filler line 0" not in message
    assert len(message) <= 2500


def test_run_batch_stage_extracts_partial_results_from_disk_on_crash(
    caplog, monkeypatch
):
    """Real _run_batch_stage must read flushed partial results.json from disk."""
    import json
    from pathlib import Path

    partial = [
        {"key": "a", "ok": True, "message": None},
        {"key": "b", "ok": False, "message": "oops"},
    ]

    def fake_run(cmd, cwd=None, env=None, capture_output=None, text=None, check=None):
        # Find --results path and simulate worker flushing before crash.
        assert "--results" in cmd
        results_path = Path(cmd[cmd.index("--results") + 1])
        results_path.write_text(json.dumps(partial), encoding="utf-8")
        raise subprocess.CalledProcessError(1, cmd, stderr="worker boom", output="out")

    monkeypatch.setattr(main.subprocess, "run", fake_run)
    with caplog.at_level(logging.ERROR, logger="transcript"):
        with pytest.raises(subprocess.CalledProcessError) as excinfo:
            main._run_batch_stage(
                "step1",
                [
                    {"key": "a", "audio": "a.wav", "output": "a.json"},
                    {"key": "b", "audio": "b.wav", "output": "b.json"},
                    {"key": "c", "audio": "c.wav", "output": "c.json"},
                ],
                env={},
            )
    # Partial successes are attached from the on-disk file, not hand-crafted.
    assert hasattr(excinfo.value, "partial_outcomes")
    assert excinfo.value.partial_outcomes == {"a": (True, None), "b": (False, "oops")}
    assert hasattr(excinfo.value, "partial_list")
    assert excinfo.value.partial_list == partial
    # 'c' was not flushed, so not in partial.
    assert "c" not in excinfo.value.partial_outcomes


def test_run_batch_stage_logs_warning_on_corrupt_partial_results(
    caplog, monkeypatch
):
    """Corrupt results.json should log a warning and not attach partial_outcomes."""
    from pathlib import Path

    def fake_run(cmd, cwd=None, env=None, capture_output=None, text=None, check=None):
        results_path = Path(cmd[cmd.index("--results") + 1])
        results_path.write_text("not-json{{{", encoding="utf-8")
        raise subprocess.CalledProcessError(1, cmd, stderr="boom", output="out")

    monkeypatch.setattr(main.subprocess, "run", fake_run)
    with caplog.at_level(logging.WARNING, logger="transcript"):
        with pytest.raises(subprocess.CalledProcessError) as excinfo:
            main._run_batch_stage(
                "step1",
                [{"key": "a", "audio": "a.wav", "output": "a.json"}],
                env={},
            )
    assert not hasattr(excinfo.value, "partial_outcomes")
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("Failed to parse partial results" in r.getMessage() for r in warnings)
