"""Mapping attribution maps between a sequence and its reverse complement.

Comparing an explanation of ``s`` with an explanation of ``rc(s)`` requires
putting both in the same coordinate system. Two things change under reverse
complementation, and conflating them is the easiest way to manufacture a
spurious "inconsistency" result:

**Position.** Position ``i`` of ``s`` is position ``L - 1 - i`` of ``rc(s)``.
This is the ``k = 1`` case of the interval algebra in
``docs/experiment_protocol.md`` §5: ``[s, s+k) -> [L-s-k, L-s)``.

**Identity.** The base at that position is complemented, so channel ``A`` of
``s`` corresponds to channel ``T`` of ``rc(s)``. With channels in ACGT order
the complement permutation is simply the reversed channel order,
``[3, 2, 1, 0]``.

Nucleotide-level maps need only the positional flip, because the nucleotide
projection has already resolved identity (the observed base at ``i`` is the
complement of the observed base at ``L - 1 - i``). Channel-level maps need
both. Both mappings are involutions, which the tests assert directly.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "COMPLEMENT_CHANNEL_ORDER",
    "align_channel_attribution",
    "align_nucleotide_attribution",
    "complement_one_hot",
]

#: ACGT -> TGCA. Index ``c`` holds the channel of the complementary base.
COMPLEMENT_CHANNEL_ORDER = (3, 2, 1, 0)


def align_nucleotide_attribution(attribution: np.ndarray) -> np.ndarray:
    """Map a ``(..., L)`` nucleotide-level RC map into forward coordinates.

    ``aligned[..., i] == attribution[..., L - 1 - i]``.
    """
    attribution = np.asarray(attribution)
    if attribution.ndim < 1:
        raise ValueError("expected at least a 1-D (..., L) array")
    return attribution[..., ::-1].copy()


def align_channel_attribution(attribution: np.ndarray) -> np.ndarray:
    """Map a ``(..., 4, L)`` channel-level RC map into forward coordinates.

    Reverses positions *and* undoes base complementation::

        aligned[..., c, i] == attribution[..., complement(c), L - 1 - i]
    """
    attribution = np.asarray(attribution)
    if attribution.ndim < 2 or attribution.shape[-2] != 4:
        raise ValueError(
            f"expected (..., 4, L) channel attribution, got {attribution.shape}"
        )
    return attribution[..., list(COMPLEMENT_CHANNEL_ORDER), ::-1].copy()


def complement_one_hot(one_hot: np.ndarray) -> np.ndarray:
    """Reverse-complement a ``(..., 4, L)`` one-hot encoding.

    Same algebra as :func:`align_channel_attribution`; kept separate because
    encoding ``rc_sequence`` directly and complementing the forward encoding
    must agree, and the tests check that they do on real records.
    """
    return align_channel_attribution(one_hot)
