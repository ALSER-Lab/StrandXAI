"""DNA alphabet primitives.

All sequences are upper-case strings over {A, C, G, T}. Ambiguity codes are not
supported on purpose: the benchmark is fully synthetic, so every base is known.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

ALPHABET: str = "ACGT"
COMPLEMENT: dict[str, str] = {"A": "T", "C": "G", "G": "C", "T": "A"}

_RC_TABLE = str.maketrans("ACGT", "TGCA")
_ALPHABET_SET = frozenset(ALPHABET)
_INDEX = {base: i for i, base in enumerate(ALPHABET)}


def is_valid_sequence(seq: str) -> bool:
    """True if ``seq`` is a non-empty string over the DNA alphabet."""
    return len(seq) > 0 and _ALPHABET_SET.issuperset(seq)


def validate_sequence(seq: str) -> str:
    """Return ``seq`` unchanged, raising ``ValueError`` if it is not valid DNA."""
    if not isinstance(seq, str):
        raise TypeError(f"expected str, got {type(seq).__name__}")
    if not is_valid_sequence(seq):
        bad = sorted(set(seq) - _ALPHABET_SET)
        raise ValueError(
            f"sequence is empty or contains non-ACGT characters: {bad or 'empty'}"
        )
    return seq


def reverse_complement(seq: str) -> str:
    """Reverse complement of ``seq``.

    This is an involution: ``reverse_complement(reverse_complement(s)) == s``.
    """
    return validate_sequence(seq).translate(_RC_TABLE)[::-1]


def nucleotide_composition(seq: str) -> dict[str, int]:
    """Counts of A/C/G/T in ``seq``, always with all four keys present."""
    counts = Counter(validate_sequence(seq))
    return {base: int(counts.get(base, 0)) for base in ALPHABET}


def gc_content(seq: str) -> float:
    """Fraction of G or C bases in ``seq``."""
    comp = nucleotide_composition(seq)
    return (comp["G"] + comp["C"]) / len(seq)


def random_sequence(rng: np.random.Generator, length: int) -> str:
    """Draw a background sequence of ``length`` i.i.d. uniform bases."""
    if length <= 0:
        raise ValueError(f"length must be positive, got {length}")
    idx = rng.integers(0, len(ALPHABET), size=length)
    return "".join(ALPHABET[i] for i in idx)


def one_hot(seq: str, dtype: type = np.float32) -> np.ndarray:
    """One-hot encode ``seq`` as an ``(len(seq), 4)`` array in ACGT column order."""
    validate_sequence(seq)
    out = np.zeros((len(seq), len(ALPHABET)), dtype=dtype)
    out[np.arange(len(seq)), [_INDEX[b] for b in seq]] = 1
    return out
