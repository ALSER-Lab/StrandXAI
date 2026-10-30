"""What each perturbation operator actually does to a sequence.

A faithfulness score is only interpretable if the perturbed input is still the
kind of thing the model was trained on. Rather than asserting that an operator
is "distribution-preserving", this module measures it: composition shift,
dinucleotide shift, whether the motif survived, whether the operator
*accidentally created* a motif occurrence, and whether the result is even
valid DNA.

The unintended-motif check matters more than it looks. An operator that
destroys the planted motif at one position while creating a new one elsewhere
has not removed the evidence — it has moved it, and the resulting faithfulness
score is measuring the wrong thing.
"""

from __future__ import annotations

import numpy as np

__all__ = ["MOTIF", "count_motif_occurrences", "decode", "validity_metrics"]

BASES = np.array(list("ACGT"))
MOTIF = "ACGTTGCA"


def decode(one_hot: np.ndarray) -> list[str]:
    """``(B, 4, L)`` -> sequence strings. All-zero columns decode to ``'-'``.

    The placeholder is deliberate: a zero-masked position is not a nucleotide,
    and silently calling it 'A' (its argmax) would make an invalid input look
    like valid DNA in every downstream count.
    """
    one_hot = np.asarray(one_hot)
    present = one_hot.sum(axis=1) > 0
    indices = one_hot.argmax(axis=1)
    out = []
    for b in range(one_hot.shape[0]):
        chars = np.where(present[b], BASES[indices[b]], "-")
        out.append("".join(chars))
    return out


def _reverse_complement(sequence: str) -> str:
    return sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def count_motif_occurrences(sequence: str, motif: str = MOTIF) -> int:
    """Occurrences of the motif or its reverse complement, overlapping."""
    targets = {motif, _reverse_complement(motif)}
    total = 0
    for target in targets:
        start = 0
        while True:
            found = sequence.find(target, start)
            if found < 0:
                break
            total += 1
            start = found + 1
    return total


def _base_frequencies(sequence: str) -> np.ndarray:
    counts = np.array([sequence.count(base) for base in "ACGT"], dtype=np.float64)
    total = counts.sum()
    return counts / total if total else counts


def _dinucleotide_frequencies(sequence: str) -> np.ndarray:
    counts = np.zeros(16, dtype=np.float64)
    index = {base: i for i, base in enumerate("ACGT")}
    for a, b in zip(sequence, sequence[1:]):
        if a in index and b in index:
            counts[index[a] * 4 + index[b]] += 1
    total = counts.sum()
    return counts / total if total else counts


def _gc(sequence: str) -> float:
    valid = [c for c in sequence if c in "ACGT"]
    if not valid:
        return float("nan")
    return sum(1 for c in valid if c in "GC") / len(valid)


def validity_metrics(
    original: np.ndarray,
    perturbed: np.ndarray,
    *,
    operator: str,
    selected: np.ndarray | None = None,
) -> dict[str, float | bool | str]:
    """Per-sequence record of what an operator did. Means are taken later."""
    original_seqs = decode(original)
    perturbed_seqs = decode(perturbed)
    rows = []
    for i, (before, after) in enumerate(zip(original_seqs, perturbed_seqs)):
        n_selected = int(selected[i].sum()) if selected is not None else len(before)
        changed = sum(1 for a, b in zip(before, after) if a != b)
        unchanged_replacements = n_selected - changed
        valid = set(after) <= set("ACGT")
        before_motifs = count_motif_occurrences(before)
        after_motifs = count_motif_occurrences(after)
        rows.append(
            {
                "operator": operator,
                "n_selected": n_selected,
                "n_changed": changed,
                "fraction_unchanged_replacements": (
                    unchanged_replacements / n_selected if n_selected else float("nan")
                ),
                "gc_before": _gc(before),
                "gc_after": _gc(after),
                "gc_difference": _gc(after) - _gc(before),
                "composition_l1": float(
                    np.abs(_base_frequencies(after) - _base_frequencies(before)).sum()
                ),
                "dinucleotide_l1": float(
                    np.abs(
                        _dinucleotide_frequencies(after)
                        - _dinucleotide_frequencies(before)
                    ).sum()
                ),
                "motif_occurrences_before": before_motifs,
                "motif_occurrences_after": after_motifs,
                "motif_destroyed": bool(before_motifs > 0 and after_motifs == 0),
                "motif_created": bool(after_motifs > before_motifs),
                "valid_one_hot_dna": bool(valid),
            }
        )
    return rows
