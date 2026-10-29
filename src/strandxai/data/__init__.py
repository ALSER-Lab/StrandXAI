"""Synthetic DNA benchmark with known discriminative motif positions."""

from strandxai.data.alphabet import (
    ALPHABET,
    gc_content,
    nucleotide_composition,
    random_sequence,
    reverse_complement,
    validate_sequence,
)
from strandxai.data.motifs import (
    contains_motif,
    label_sequence,
    motif_occurrences,
    rc_interval,
)
from strandxai.data.records import SequenceRecord, attribution_mask
from strandxai.data.synthetic import SyntheticConfig, generate_dataset
from strandxai.data.splits import assign_pair_splits
from strandxai.data.validation import validate_dataset

__all__ = [
    "ALPHABET",
    "SequenceRecord",
    "SyntheticConfig",
    "assign_pair_splits",
    "attribution_mask",
    "contains_motif",
    "gc_content",
    "generate_dataset",
    "label_sequence",
    "motif_occurrences",
    "nucleotide_composition",
    "random_sequence",
    "rc_interval",
    "reverse_complement",
    "validate_dataset",
    "validate_sequence",
]
