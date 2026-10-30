"""PyTorch baselines for StrandXAI.

Kept in its own subpackage so that ``strandxai.data`` — the Step 1 benchmark —
stays importable without PyTorch installed.
"""

# Must run before anything imports torch: the cluster's pytorch/2.10.0 ships
# unmappable hipBLASLt gfx90a kernels, and the addmm switch is read on first use.
from strandxai.nn.rocm_compat import apply_env_workaround, configure_blas_backend

apply_env_workaround()

from strandxai.nn.cnn import CNNConfig, DNACNN, build_model
from strandxai.nn.dataset import (
    OneHotSequenceDataset,
    build_dataloaders,
    encode_one_hot,
    load_records,
    validate_splits,
)
from strandxai.nn.metrics import (
    classification_metrics,
    confusion_matrix,
    rc_consistency_metrics,
    roc_auc,
)

configure_blas_backend()

__all__ = [
    "CNNConfig",
    "DNACNN",
    "OneHotSequenceDataset",
    "build_dataloaders",
    "build_model",
    "classification_metrics",
    "configure_blas_backend",
    "confusion_matrix",
    "encode_one_hot",
    "load_records",
    "rc_consistency_metrics",
    "roc_auc",
    "validate_splits",
]
