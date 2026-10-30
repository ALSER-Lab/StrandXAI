"""Work around the broken hipBLASLt gfx90a kernels in ``pytorch/2.10.0``.

The cluster module ships hipBLASLt code objects for gfx90a that the HIP runtime
cannot map::

    hipModuleLoad ( .../hipblaslt/library/Kernels.so-000-gfx90a.hsaco )
    hip_fatbin.cpp:473 : Cannot map the file descriptor

Unlike the rocBLAS bundle in the same install, the hipBLASLt one carries no
``-xnack+``/``-xnack-`` variants, so the runtime has nothing to fall back on and
every GEMM aborts with ``hipErrorFileNotFound``. Convolutions are unaffected,
because MIOpen does not go through hipBLASLt.

rocBLAS's own gfx90a kernels in the same install are intact, so the fix is to
keep every GEMM off hipBLASLt. Two separate switches are needed, and neither is
sufficient alone:

``DISABLE_ADDMM_CUDA_LT=1``
    Keeps the *fused* ``addmm`` path (``gemm_and_bias``) off hipBLASLt. This is
    the variable this build actually reads — ``DISABLE_ADDMM_HIP_LT`` and
    ``TORCH_BLAS_PREFER_HIPBLASLT`` do not appear in ``libtorch_hip.so`` and are
    silently ignored. It is read on the first ``addmm`` call, so it must be in
    the environment before that happens; setting it at import time is enough.

``preferred_blas_library("hipblas")``
    Routes the plain GEMM path to rocBLAS. Without it, ``torch.matmul`` still
    fails even with the variable above set.

Both are no-ops off ROCm, so importing this module is harmless elsewhere. Set
``STRANDXAI_SKIP_ROCM_COMPAT=1`` to opt out, e.g. once the module is fixed
site-side.
"""

from __future__ import annotations

import os

__all__ = ["apply_env_workaround", "configure_blas_backend", "workaround_state"]

_ENV_FLAG = "STRANDXAI_SKIP_ROCM_COMPAT"
_ADDMM_ENV = "DISABLE_ADDMM_CUDA_LT"
_PREFERRED_BLAS = "hipblas"

_state: dict[str, object] = {"env_applied": False, "backend_applied": False}


def _disabled() -> bool:
    return os.environ.get(_ENV_FLAG, "") not in ("", "0")


def apply_env_workaround() -> bool:
    """Set ``DISABLE_ADDMM_CUDA_LT`` before torch reads it. Idempotent.

    Called at import time of :mod:`strandxai.nn`, which runs before the first
    ``addmm``. An explicit value already in the environment is left alone.
    """
    if _disabled():
        return False
    if _ADDMM_ENV not in os.environ:
        os.environ[_ADDMM_ENV] = "1"
    _state["env_applied"] = os.environ.get(_ADDMM_ENV) == "1"
    return bool(_state["env_applied"])


def configure_blas_backend() -> bool:
    """Point torch's GEMM path at rocBLAS. Returns whether it was applied.

    Safe to call repeatedly, and a no-op on CPU-only or CUDA builds.
    """
    if _disabled():
        return False
    try:
        import torch
    except ImportError:
        return False
    if getattr(torch.version, "hip", None) is None:
        return False
    try:
        torch.backends.cuda.preferred_blas_library(_PREFERRED_BLAS)
    except Exception:
        # Never let a compatibility shim break a run on a healthy install.
        return False
    _state["backend_applied"] = True
    return True


def workaround_state() -> dict[str, object]:
    """What was actually applied, for the run's environment record."""
    return {
        "disabled": _disabled(),
        "addmm_env": os.environ.get(_ADDMM_ENV),
        "preferred_blas": _PREFERRED_BLAS if _state["backend_applied"] else None,
        **{k: bool(v) for k, v in _state.items()},
    }
