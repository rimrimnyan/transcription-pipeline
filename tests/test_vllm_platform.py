"""GPU-free tests for pipeline/vllm_platform.py (NVML-broken-host fallback).

Fake ``torch`` / ``vllm.platforms`` modules are injected into ``sys.modules``,
so no real torch, CUDA or vLLM is required.
"""
from __future__ import annotations

import logging
import os
import sys
import types
from pathlib import Path

import pytest

from pipeline import vllm_platform as vp

UNSPECIFIED = vp.UNSPECIFIED_PLATFORM_QUALNAME
CUDA = vp.CUDA_PLATFORM_QUALNAME
REAL_PLATFORMS = [
    CUDA,
    "vllm.platforms.rocm.RocmPlatform",
    "vllm.platforms.xpu.XPUPlatform",
    "vllm.platforms.cpu.CpuPlatform",
    "vllm.platforms.zen_cpu.ZenCpuPlatform",
]


@pytest.fixture(autouse=True)
def reset_state(monkeypatch):
    monkeypatch.setattr(vp, "_applied", False)
    monkeypatch.delenv(vp.OPT_OUT_ENV, raising=False)
    monkeypatch.delenv(vp.APPLIED_ENV, raising=False)


def _fake_torch(cuda_available=True):
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: cuda_available)
    return torch


def _fake_platforms(qualname=UNSPECIFIED, *, raises=None):
    platforms = types.ModuleType("vllm.platforms")
    calls = {"resolve": 0}

    def resolve():
        calls["resolve"] += 1
        if raises is not None:
            raise raises
        return qualname

    platforms.resolve_current_platform_cls_qualname = resolve
    platforms.__dict__["_current_platform"] = None
    return platforms, calls


def _install(monkeypatch, *, cuda_available=True, qualname=UNSPECIFIED, raises=None):
    platforms, calls = _fake_platforms(qualname, raises=raises)
    vllm = types.ModuleType("vllm")
    vllm.platforms = platforms
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda_available))
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)
    return platforms, calls


# --- pure decision helper ---------------------------------------------------

@pytest.mark.parametrize("qualname", REAL_PLATFORMS + [None, "", "something.else.Platform"])
def test_should_force_cuda_false_for_real_or_unknown_platforms(qualname):
    assert vp._should_force_cuda(qualname, cuda_available=True) is False


def test_should_force_cuda_only_for_unspecified_with_cuda():
    assert vp._should_force_cuda(UNSPECIFIED, cuda_available=True) is True
    assert vp._should_force_cuda(UNSPECIFIED, cuda_available=False) is False


# --- ensure_vllm_cuda_platform ----------------------------------------------

def test_forces_cuda_for_unspecified_when_cuda_available(monkeypatch, caplog):
    platforms, calls = _install(monkeypatch)
    with caplog.at_level(logging.WARNING, logger=vp.LOG.name):
        assert vp.ensure_vllm_cuda_platform() is True
    assert platforms.resolve_current_platform_cls_qualname() == CUDA
    assert calls["resolve"] == 1  # patched function does not re-probe
    assert os.environ[vp.APPLIED_ENV] == "1"
    assert "NVML platform detection failed" in caplog.text


@pytest.mark.parametrize("qualname", REAL_PLATFORMS)
def test_does_not_force_real_platforms(monkeypatch, qualname):
    platforms, _ = _install(monkeypatch, qualname=qualname)
    original = platforms.resolve_current_platform_cls_qualname
    assert vp.ensure_vllm_cuda_platform() is False
    assert platforms.resolve_current_platform_cls_qualname is original
    assert vp.APPLIED_ENV not in os.environ


def test_does_not_force_when_cuda_unavailable(monkeypatch):
    platforms, calls = _install(monkeypatch, cuda_available=False)
    assert vp.ensure_vllm_cuda_platform() is False
    assert calls["resolve"] == 0  # CUDA check short-circuits before vLLM
    assert platforms.resolve_current_platform_cls_qualname() == UNSPECIFIED


@pytest.mark.parametrize("value", ["1", "true", "yes", "on"])
def test_env_opt_out(monkeypatch, value):
    platforms, calls = _install(monkeypatch)
    monkeypatch.setenv(vp.OPT_OUT_ENV, value)
    assert vp.ensure_vllm_cuda_platform() is False
    assert calls["resolve"] == 0
    assert platforms.resolve_current_platform_cls_qualname() == UNSPECIFIED
    assert vp.APPLIED_ENV not in os.environ


def test_idempotent_second_call_does_not_reprobe_or_relog(monkeypatch, caplog):
    platforms, calls = _install(monkeypatch)
    with caplog.at_level(logging.WARNING, logger=vp.LOG.name):
        assert vp.ensure_vllm_cuda_platform() is True
        assert vp.ensure_vllm_cuda_platform() is True
    assert calls["resolve"] == 1
    assert platforms.resolve_current_platform_cls_qualname() == CUDA
    assert caplog.text.count("NVML platform detection failed") == 1


def test_cached_unspecified_platform_is_dropped(monkeypatch):
    platforms, _ = _install(monkeypatch)

    class UnspecifiedPlatform:
        device_type = ""

    UnspecifiedPlatform.__module__ = "vllm.platforms.interface"
    UnspecifiedPlatform.__qualname__ = "UnspecifiedPlatform"
    platforms.__dict__["_current_platform"] = UnspecifiedPlatform()
    assert vp.ensure_vllm_cuda_platform() is True
    assert platforms.__dict__["_current_platform"] is None
    assert platforms.resolve_current_platform_cls_qualname() == CUDA


def test_no_crash_when_torch_import_fails(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # import raises ImportError
    assert vp.ensure_vllm_cuda_platform() is False


def test_no_crash_when_vllm_platforms_import_fails(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(True))
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.platforms", None)
    assert vp.ensure_vllm_cuda_platform() is False
    assert vp.APPLIED_ENV not in os.environ


def test_no_crash_when_resolution_raises(monkeypatch):
    platforms, _ = _install(monkeypatch, raises=RuntimeError("probe boom"))
    original = platforms.resolve_current_platform_cls_qualname
    assert vp.ensure_vllm_cuda_platform() is False
    assert platforms.resolve_current_platform_cls_qualname is original
    assert vp.APPLIED_ENV not in os.environ


def test_no_crash_when_cuda_check_raises(monkeypatch):
    torch = types.ModuleType("torch")

    def boom():
        raise RuntimeError("driver boom")

    torch.cuda = types.SimpleNamespace(is_available=boom)
    monkeypatch.setitem(sys.modules, "torch", torch)
    assert vp.ensure_vllm_cuda_platform() is False


# --- import-order guards in the worker modules -------------------------------

def _read(name):
    return (Path(__file__).parent.parent / "pipeline" / name).read_text(encoding="utf-8")


@pytest.mark.parametrize("worker", ["qwen_worker.py", "nemotron_worker.py"])
def test_workers_call_ensure_before_any_vllm_import(worker):
    src = _read(worker)
    call_at = src.index("ensure_vllm_cuda_platform()")
    # vLLM is only imported lazily inside functions, after the call above.
    assert src.index("from vllm import") > call_at


def test_batch_worker_reengages_only_via_applied_marker():
    src = _read("batch_worker.py")
    assert "from vllm import" not in src  # no module-level vLLM dependency
    assert 'os.environ.get(APPLIED_ENV) == "1"' in src
    assert "ensure_vllm_cuda_platform()" in src
