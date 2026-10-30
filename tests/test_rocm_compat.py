"""Tests for the hipBLASLt workaround required by the cluster's pytorch module.

See ``strandxai.nn.rocm_compat`` for why it exists. These tests pin the two
switches it sets, because a silent regression here does not raise — it just
makes every GPU run abort with ``hipErrorFileNotFound``.
"""

from __future__ import annotations

import os

import pytest

from strandxai.nn import rocm_compat


def test_env_workaround_sets_the_variable_this_build_reads(monkeypatch):
    monkeypatch.delenv("DISABLE_ADDMM_CUDA_LT", raising=False)
    monkeypatch.delenv("STRANDXAI_SKIP_ROCM_COMPAT", raising=False)
    assert rocm_compat.apply_env_workaround() is True
    assert os.environ["DISABLE_ADDMM_CUDA_LT"] == "1"


def test_env_workaround_respects_an_explicit_value(monkeypatch):
    monkeypatch.setenv("DISABLE_ADDMM_CUDA_LT", "0")
    monkeypatch.delenv("STRANDXAI_SKIP_ROCM_COMPAT", raising=False)
    rocm_compat.apply_env_workaround()
    assert os.environ["DISABLE_ADDMM_CUDA_LT"] == "0"


def test_opt_out_disables_both_switches(monkeypatch):
    monkeypatch.setenv("STRANDXAI_SKIP_ROCM_COMPAT", "1")
    monkeypatch.delenv("DISABLE_ADDMM_CUDA_LT", raising=False)
    assert rocm_compat.apply_env_workaround() is False
    assert rocm_compat.configure_blas_backend() is False
    assert "DISABLE_ADDMM_CUDA_LT" not in os.environ


def test_importing_the_package_applies_the_env_workaround():
    import strandxai.nn  # noqa: F401

    assert os.environ.get("DISABLE_ADDMM_CUDA_LT") == "1"


def test_workaround_state_is_json_serialisable():
    import json

    state = rocm_compat.workaround_state()
    json.loads(json.dumps(state))
    assert "preferred_blas" in state and "addmm_env" in state


def test_blas_backend_is_rocblas_on_rocm():
    torch = pytest.importorskip("torch")
    if getattr(torch.version, "hip", None) is None:
        pytest.skip("not a ROCm build")
    assert rocm_compat.configure_blas_backend() is True
    assert "cublas" in str(torch.backends.cuda.preferred_blas_library()).lower()
