"""Guardrailed vLLM CUDA-platform fallback for hosts with broken NVML.

On a host whose NVIDIA driver/userspace versions mismatch, vLLM's platform
probe (pynvml) fails even though CUDA itself works (``torch.cuda`` is
available). The probe then selects ``UnspecifiedPlatform`` with
``device_type=""``, and vLLM later dies with
``RuntimeError: Device string must not be empty`` when it calls
``torch.device("")``.

``ensure_vllm_cuda_platform()`` is called at import time by the vLLM worker
modules (``nemotron_worker`` / ``qwen_worker``, before their lazy
``from vllm import LLM``) and, in spawned children, via ``batch_worker``.
It patches ``vllm.platforms.resolve_current_platform_cls_qualname`` to
return the CUDA platform qualname *only* when CUDA is available and vLLM
currently resolves to ``UnspecifiedPlatform``. The CUDA qualname itself
auto-selects ``NonNvmlCudaPlatform`` when NVML init fails
(``vllm/platforms/cuda.py``), which is exactly the degraded mode wanted
here. When a real platform (cuda/rocm/xpu/cpu/...) resolves, or CUDA is
unavailable, this module does nothing. Set
``TRANSCRIPT_NO_VLLM_PLATFORM_FALLBACK=1`` to opt out entirely. The
function is idempotent and never raises: any import/resolution failure is
logged at DEBUG and swallowed, leaving vLLM's normal behaviour in place.

Spawn safety: vLLM creates its engine-core process via
``vllm.v1.engine.utils`` using ``get_mp_context()``
(``vllm/utils/system_utils.py``), whose default start method is ``fork``
but which forces ``spawn`` when CUDA is already initialized, in Ray, with
NUMA binding, or on WSL; this repo additionally forces ``spawn`` for
step2 (``pipeline/main.py:_build_step2_env``). A plain monkeypatch in the
parent is inherited by ``fork`` children but lost in ``spawn`` children,
which re-resolve the platform from scratch. When the fallback engages
this module therefore also sets the ``TRANSCRIPT_VLLM_PLATFORM_FALLBACK``
marker env var, which spawned children inherit. ``batch_worker`` (the
``__main__`` module for the production stage subprocesses, and re-run
top-level as ``__mp_main__`` in spawn children) re-calls
``ensure_vllm_cuda_platform()`` when that marker is present, so the child
re-probes and re-patches before vLLM resolves its platform there. Direct
execution of a worker script gets the same effect from its own top-level
call. A foreign ``__main__`` that merely imports a worker module is not
covered automatically; such a caller should call
``ensure_vllm_cuda_platform()`` at its own top level.
"""
from __future__ import annotations

import logging
import os

LOG = logging.getLogger(__name__)

OPT_OUT_ENV = "TRANSCRIPT_NO_VLLM_PLATFORM_FALLBACK"
APPLIED_ENV = "TRANSCRIPT_VLLM_PLATFORM_FALLBACK"
CUDA_PLATFORM_QUALNAME = "vllm.platforms.cuda.CudaPlatform"
UNSPECIFIED_PLATFORM_QUALNAME = "vllm.platforms.interface.UnspecifiedPlatform"

_applied = False


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _should_force_cuda(qualname: object, cuda_available: bool) -> bool:
    """Pure decision: force CUDA only for UnspecifiedPlatform + usable CUDA."""
    return bool(cuda_available) and qualname == UNSPECIFIED_PLATFORM_QUALNAME


def _forced_cuda_qualname() -> str:
    return CUDA_PLATFORM_QUALNAME


def ensure_vllm_cuda_platform() -> bool:
    """Engage the NVML fallback if needed; return True iff it is in effect.

    Safe to call repeatedly and at import time: torch/vLLM imports are lazy
    (inside this function), a CPU-only or CUDA-less host returns quickly,
    and any failure is logged at DEBUG and swallowed.
    """
    global _applied
    if _applied:
        return True
    if _env_truthy(OPT_OUT_ENV):
        LOG.debug("vLLM platform fallback opted out via %s", OPT_OUT_ENV)
        return False

    try:
        import importlib

        torch = importlib.import_module("torch")
        cuda_available = bool(torch.cuda.is_available())
    except Exception:  # fallback must never break imports
        LOG.debug("torch unavailable; skipping vLLM platform fallback", exc_info=True)
        return False
    if not cuda_available:
        LOG.debug("CUDA unavailable; skipping vLLM platform fallback")
        return False

    try:
        platforms = importlib.import_module("vllm.platforms")
        qualname = platforms.resolve_current_platform_cls_qualname()
    except Exception:  # fallback must never break imports
        LOG.debug("vLLM platform resolution failed; skipping fallback", exc_info=True)
        return False

    if not _should_force_cuda(qualname, cuda_available):
        LOG.debug("vLLM platform resolved to %r; no fallback needed", qualname)
        return False

    platforms.resolve_current_platform_cls_qualname = _forced_cuda_qualname
    # If an UnspecifiedPlatform was already cached as current_platform
    # (accessed before this call), drop the cache so the next access
    # re-resolves through the patched function instead of reusing it.
    try:
        cached = platforms.__dict__.get("_current_platform")
        if cached is not None and (
            f"{type(cached).__module__}.{type(cached).__qualname__}"
            == UNSPECIFIED_PLATFORM_QUALNAME
        ):
            platforms.__dict__["_current_platform"] = None
    except Exception:  # cache reset is best-effort only
        LOG.debug("Could not reset cached vLLM platform", exc_info=True)

    _applied = True
    os.environ[APPLIED_ENV] = "1"
    LOG.warning(
        "NVML platform detection failed; forcing vLLM CUDA platform (non-NVML mode)"
    )
    return True
