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
