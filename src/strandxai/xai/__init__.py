"""Genomic XAI attribution for StrandXAI (Step 3).

Importing :mod:`strandxai.nn` first is deliberate: it applies the ROCm BLAS
workaround (see ``strandxai.nn.rocm_compat``) before anything here touches a
GPU, and every attribution method runs through the Step 2 models.
"""

from __future__ import annotations

import strandxai.nn  # noqa: F401  - applies the ROCm BLAS workaround on import

from strandxai.xai.alignment import (
    COMPLEMENT_CHANNEL_ORDER,
    align_channel_attribution,
    align_nucleotide_attribution,
    complement_one_hot,
)
from strandxai.xai.attribution import (
    completeness_gap,
    deeplift,
    in_silico_mutagenesis,
    input_x_gradient,
    integrated_gradients,
    project_to_nucleotide,
    saliency,
)
from strandxai.xai.consistency import (
    cosine_similarity,
    rc_consistency_metrics,
    spearman_correlation,
    top_k_overlap,
)
from strandxai.xai.localization import (
    average_precision,
    first_hit_rank,
    localization_metrics,
    precision_at_k,
    random_reference,
    rank_order,
    recall_at_k,
)
from strandxai.xai.models import (
    CheckpointEntry,
    load_manifest,
    load_model,
    verify_checkpoint,
    weights_fingerprint,
)

__all__ = [
    "COMPLEMENT_CHANNEL_ORDER",
    "CheckpointEntry",
    "align_channel_attribution",
    "align_nucleotide_attribution",
    "average_precision",
    "completeness_gap",
    "complement_one_hot",
    "cosine_similarity",
    "deeplift",
    "first_hit_rank",
    "in_silico_mutagenesis",
    "input_x_gradient",
    "integrated_gradients",
    "load_manifest",
    "load_model",
    "localization_metrics",
    "precision_at_k",
    "project_to_nucleotide",
    "random_reference",
    "rank_order",
    "rc_consistency_metrics",
    "recall_at_k",
    "saliency",
    "spearman_correlation",
    "top_k_overlap",
    "verify_checkpoint",
    "weights_fingerprint",
]
