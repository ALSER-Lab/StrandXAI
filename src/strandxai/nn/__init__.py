"""PyTorch baselines for StrandXAI.

Kept in its own subpackage so that ``strandxai.data`` — the Step 1 benchmark —
stays importable without PyTorch installed.
"""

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

__all__ = [
    "CNNConfig",
    "DNACNN",
    "OneHotSequenceDataset",
    "build_dataloaders",
    "build_model",
    "classification_metrics",
    "confusion_matrix",
    "encode_one_hot",
    "load_records",
    "rc_consistency_metrics",
    "roc_auc",
    "validate_splits",
]
