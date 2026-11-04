"""Step 11c - repeat-stratified read-mapping certification feasibility study.

Deterministic worst-case certification and probabilistic Phred-aware risk bounds
are different objects and are never mixed. See ``mapping`` for the distinction.
"""

from .mapping import (
    BASES,
    CandidateOverflow,
    SeedIndex,
    best_two_loci,
    dedupe_loci,
    encode,
    fitting_distance_batch,
    fitting_distance_matrix,
    pigeonhole_seed_length,
    poisson_binomial_tail,
    revcomp,
    unique_winner,
)
from .search import SearchResult, search_read
from .reads import ReadSim, phred_to_prob, prob_to_phred

__all__ = [
    "BASES",
    "CandidateOverflow",
    "ReadSim",
    "SearchResult",
    "SeedIndex",
    "best_two_loci",
    "dedupe_loci",
    "encode",
    "fitting_distance_batch",
    "fitting_distance_matrix",
    "phred_to_prob",
    "pigeonhole_seed_length",
    "poisson_binomial_tail",
    "prob_to_phred",
    "revcomp",
    "search_read",
    "unique_winner",
]
