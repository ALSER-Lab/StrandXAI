"""Simulated FASTQ reads with an explicitly declared sequencing-error model.

MODEL STATEMENT (this is the model the probabilistic bounds are stated against;
no probabilistic result in this study is valid outside it):

  * Per-base substitution errors are independent Bernoulli with probability
    p_i = 10^(-Q_i/10), where Q_i is the Phred score at read position i.
  * Phred scores describe BASE-CALL (substitution) errors only. They say nothing
    about indels. An optional indel rate is therefore declared SEPARATELY and is
    deliberately NOT covered by any Phred-derived bound -- used to show where such
    bounds break.
  * Quality declines along the read in the usual Illumina fashion, with a per-read
    offset so the dataset spans a range of qualities.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mapping import revcomp

__all__ = ["ReadSim", "phred_to_prob", "prob_to_phred"]


def phred_to_prob(q: np.ndarray) -> np.ndarray:
    return np.power(10.0, -np.asarray(q, float) / 10.0)


def prob_to_phred(p: np.ndarray) -> np.ndarray:
    return -10.0 * np.log10(np.maximum(np.asarray(p, float), 1e-12))


@dataclass
class ReadSim:
    """Draws reads from a reference at known positions with calibrated qualities."""

    ref: np.ndarray
    read_len: int = 150
    q_start: float = 38.0
    q_end: float = 24.0
    q_read_sigma: float = 3.0
    q_base_sigma: float = 1.5
    q_min: float = 2.0
    q_max: float = 41.0
    indel_rate: float = 0.0
    seed: int = 0

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)

    def quality_profile(self, n: int) -> np.ndarray:
        """(n, read_len) Phred scores: a declining profile plus read and base noise."""
        x = np.arange(self.read_len) / max(self.read_len - 1, 1)
        base = self.q_start - (self.q_start - self.q_end) * (x ** 2)
        off = self.rng.normal(0.0, self.q_read_sigma, size=(n, 1))
        jitter = self.rng.normal(0.0, self.q_base_sigma, size=(n, self.read_len))
        q = base[None, :] + off + jitter
        return np.clip(np.round(q), self.q_min, self.q_max)

    def sample(self, n: int):
        """Return reads, qualities, true start positions, strands and error counts."""
        L = self.read_len
        valid_hi = len(self.ref) - L
        starts = self.rng.integers(0, valid_hi, size=n)
        strands = self.rng.integers(0, 2, size=n)
        qual = self.quality_profile(n)
        perr = phred_to_prob(qual)

        reads = np.empty((n, L), np.uint8)
        n_sub = np.zeros(n, np.int32)
        n_indel = np.zeros(n, np.int32)
        for i in range(n):
            seg = self.ref[starts[i]:starts[i] + L].copy()
            if strands[i] == 1:
                seg = revcomp(seg)
            hit = self.rng.random(L) < perr[i]
            if np.any(hit):
                # a substitution error calls one of the three OTHER bases
                shift = self.rng.integers(1, 4, size=int(hit.sum()))
                seg[hit] = (seg[hit].astype(np.int16) + shift) % 4
                n_sub[i] = int(hit.sum())
            if self.indel_rate > 0:
                nev = self.rng.poisson(self.indel_rate * L)
                for _ in range(int(nev)):
                    pos = int(self.rng.integers(0, len(seg)))
                    if self.rng.random() < 0.5 and len(seg) > 1:
                        seg = np.delete(seg, pos)
                    else:
                        seg = np.insert(seg, pos, self.rng.integers(0, 4))
                    n_indel[i] += 1
                seg = seg[:L] if len(seg) >= L else np.concatenate(
                    [seg, self.rng.integers(0, 4, size=L - len(seg)).astype(np.uint8)])
            reads[i] = seg
        return reads, qual, starts, strands, n_sub, n_indel

    def calibration_check(self, n: int = 20000):
        """Verify the simulator is calibrated: observed error rate per Phred bin."""
        qual = self.quality_profile(n)
        perr = phred_to_prob(qual)
        hit = self.rng.random(qual.shape) < perr
        rows = []
        for qv in np.unique(qual.astype(int)):
            m = qual.astype(int) == qv
            if m.sum() < 200:
                continue
            rows.append((int(qv), float(phred_to_prob(np.array([qv]))[0]),
                         float(hit[m].mean()), int(m.sum())))
        return rows
