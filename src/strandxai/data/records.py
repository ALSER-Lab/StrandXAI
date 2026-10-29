"""The record schema written to disk, plus ground-truth attribution masks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from strandxai.data.alphabet import nucleotide_composition

POSITIVE_ROLE = "positive"
NEGATIVE_ROLE = "matched_negative"


@dataclass(frozen=True)
class SequenceRecord:
    """One benchmark example.

    All coordinates are zero-based half-open ``[start, end)`` offsets.
    ``motif_*`` fields are ``None`` for negatives, which carry no motif. The
    ``segment_*`` fields are always populated: they mark the span that was
    planted (motif for positives, composition-matched shuffle for negatives),
    so the same window can be compared across a matched pair.
    """

    record_id: str
    pair_id: str
    role: str
    split: str
    label: int
    length: int
    sequence: str
    rc_sequence: str
    segment_start: int
    segment_end: int
    rc_segment_start: int
    rc_segment_end: int
    motif_start: int | None
    motif_end: int | None
    motif_strand: str | None
    rc_motif_start: int | None
    rc_motif_end: int | None
    rc_motif_strand: str | None
    generation: dict[str, Any] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json_dict(cls, payload: dict[str, Any]) -> "SequenceRecord":
        return cls(**payload)

    @property
    def composition(self) -> dict[str, int]:
        return nucleotide_composition(self.sequence)


def attribution_mask(record: SequenceRecord, *, reverse: bool = False) -> np.ndarray:
    """Ground-truth importance mask over positions.

    Ones mark the label-determining motif span, zeros everything else. The mask
    of a negative is all zeros: nothing in a negative causes its label. Pass
    ``reverse=True`` for the mask aligned to ``record.rc_sequence``.
    """
    mask = np.zeros(record.length, dtype=np.int8)
    start = record.rc_motif_start if reverse else record.motif_start
    end = record.rc_motif_end if reverse else record.motif_end
    if start is not None and end is not None:
        mask[start:end] = 1
    return mask
