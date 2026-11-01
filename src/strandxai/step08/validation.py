"""Step 8 — falsification tests and matched comparisons.

Two of this project's headline results are load-bearing for the manuscript, so
Step 8 tries to break them rather than restate them.

**The strand result.** Steps 2–7 report that models agree with themselves on a
sequence and its reverse complement barely more often than chance. That claim
is only meaningful if the pipeline computing it is correct. Three things could
fake it: a wrong reverse-complement transform, a coordinate misalignment, or
mishandled class labels. :func:`strand_pipeline_falsification` checks all three
by running *known-answer* models through the exact same evaluation path.

**The background-dependence result.** Step 7 compared 12,000 real-background
records against 4,000 synthetic ones — different sizes, so the comparison was
not matched. :func:`matched_subsamples` draws size-, balance- and
length-matched subsets repeatedly so the comparison varies background only.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable

import numpy as np
import torch
from torch import nn

from strandxai.data.synthetic_v2 import label_v2b, motif_masks
from strandxai.nn.dataset import encode_one_hot
from strandxai.xai.alignment import align_nucleotide_attribution

__all__ = [
    "SymmetricByConstruction",
    "matched_subsamples",
    "strand_pipeline_falsification",
    "stratified_rc_report",
]


class SymmetricByConstruction(nn.Module):
    """A model that is reverse-complement equivariant **by construction**.

    Its score is ``f(x) + f(rc(x))``, which is invariant to swapping a sequence
    with its reverse complement. Any correct evaluation pipeline must therefore
    report ~100 % strand agreement for it. If the pipeline instead reports
    chance, the fault is in the pipeline, not in the models — which is exactly
    the alternative explanation this test exists to exclude.
    """

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Reverse complement of a one-hot batch: reverse positions and the
        # ACGT channel order (A<->T, C<->G).
        rc = torch.flip(x, dims=[1, 2])
        return self.inner(x) + self.inner(rc)


class AsymmetricByConstruction(nn.Module):
    """A deliberately strand-dependent model, as the opposite control.

    Scores the forward strand only, through a position-weighted sum that has no
    reason to be symmetric. A correct pipeline should report *low* agreement
    here, confirming it can distinguish the two cases rather than always
    reporting one answer.
    """

    def __init__(self, length: int, seed: int = 0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.register_buffer("weight", torch.randn(4, length, generator=generator))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x * self.weight).flatten(1).sum(dim=1)


def _agreement(model: nn.Module, forward: np.ndarray, reverse: np.ndarray,
               device: torch.device, batch_size: int = 256) -> dict[str, float]:
    def _scores(array):
        out = []
        with torch.no_grad():
            tensor = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))
            for start in range(0, len(tensor), batch_size):
                logits = model(tensor[start : start + batch_size].to(device))
                out.append((logits.squeeze(-1) if logits.dim() > 1 else logits).cpu())
        logits = torch.cat(out).numpy().astype(np.float64)
        return logits, 1.0 / (1.0 + np.exp(-logits))

    logit_f, prob_f = _scores(forward)
    logit_r, prob_r = _scores(reverse)
    return {
        "agreement_rate": float(((prob_f >= 0.5) == (prob_r >= 0.5)).mean()),
        "mean_abs_prob_difference": float(np.abs(prob_f - prob_r).mean()),
        "max_abs_prob_difference": float(np.abs(prob_f - prob_r).max()),
        "mean_abs_logit_difference": float(np.abs(logit_f - logit_r).mean()),
    }


def strand_pipeline_falsification(
    records, *, device: torch.device, length: int, seed: int = 808
) -> dict[str, Any]:
    """Run known-answer models through the real evaluation path.

    Returns the three independent checks the strand claim depends on.
    """
    from strandxai.nn.cnn import CNNConfig, build_model

    rows = [r for r in records if r.split == "test"][:600]
    forward = encode_one_hot([r.sequence for r in rows], length).numpy()
    reverse = encode_one_hot([r.rc_sequence for r in rows], length).numpy()

    torch.manual_seed(seed)
    inner = build_model(CNNConfig()).eval().to(device)
    symmetric = SymmetricByConstruction(inner).eval().to(device)
    asymmetric = AsymmetricByConstruction(length, seed=seed).eval().to(device)

    checks: dict[str, Any] = {}

    # 1. Can the pipeline report high agreement at all?
    checks["symmetric_by_construction"] = {
        **_agreement(symmetric, forward, reverse, device),
        "expected": "~1.0 — invariant by construction",
    }
    # 2. Can it report low agreement?
    checks["asymmetric_by_construction"] = {
        **_agreement(asymmetric, forward, reverse, device),
        "expected": "low — strand-dependent by construction",
    }
    # 3. Is the RC transform itself an involution that preserves labels?
    double = encode_one_hot(
        [r.rc_sequence for r in rows], length
    ).numpy()[:, ::-1, ::-1].copy()
    checks["rc_transform"] = {
        "double_rc_equals_original": bool(np.array_equal(double, forward)),
        "labels_invariant_under_rc": all(
            label_v2b(r.rc_sequence, r.generation["motif_a"], r.generation["motif_b"],
                      tuple(r.generation["gap_range"])) == r.label
            for r in rows
        ),
        "masks_align_under_rc": all(
            np.array_equal(
                align_nucleotide_attribution(motif_masks(r, reverse=True)["combined"]),
                motif_masks(r)["combined"],
            )
            for r in rows if r.label == 1
        ),
        "expected": "all True",
    }
    checks["n_sequences"] = len(rows)
    checks["verdict"] = (
        "pipeline validated"
        if checks["symmetric_by_construction"]["agreement_rate"] > 0.99
        and checks["rc_transform"]["double_rc_equals_original"]
        and checks["rc_transform"]["labels_invariant_under_rc"]
        and checks["rc_transform"]["masks_align_under_rc"]
        else "PIPELINE SUSPECT"
    )
    return checks


def stratified_rc_report(
    model: nn.Module, records, *, device: torch.device, length: int,
    label_of: Callable[[Any], int] | None = None,
) -> list[dict[str, Any]]:
    """Forward/RC accuracy and agreement, stratified by correctness and confidence."""
    forward = encode_one_hot([r.sequence for r in records], length).numpy()
    reverse = encode_one_hot([r.rc_sequence for r in records], length).numpy()
    labels = np.array([(label_of(r) if label_of else r.label) for r in records])

    def _probs(array):
        out = []
        with torch.no_grad():
            tensor = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))
            for start in range(0, len(tensor), 256):
                logits = model(tensor[start : start + 256].to(device))
                out.append((logits.squeeze(-1) if logits.dim() > 1 else logits).cpu())
        logits = torch.cat(out).numpy().astype(np.float64)
        return logits, 1.0 / (1.0 + np.exp(-logits))

    logit_f, prob_f = _probs(forward)
    logit_r, prob_r = _probs(reverse)
    predicted_f = (prob_f >= 0.5).astype(int)
    predicted_r = (prob_r >= 0.5).astype(int)
    correct = predicted_f == labels
    confidence = np.abs(prob_f - 0.5) * 2

    strata = {
        "all": np.ones(len(records), dtype=bool),
        "forward_correct": correct,
        "forward_incorrect": ~correct,
        "high_confidence": confidence >= 0.9,
        "low_confidence": confidence < 0.5,
    }
    rows = []
    for name, mask in strata.items():
        if not mask.any():
            continue
        rows.append({
            "stratum": name, "n": int(mask.sum()),
            "accuracy_forward": float((predicted_f[mask] == labels[mask]).mean()),
            "accuracy_reverse": float((predicted_r[mask] == labels[mask]).mean()),
            "agreement_rate": float((predicted_f[mask] == predicted_r[mask]).mean()),
            "mean_abs_prob_difference": float(np.abs(prob_f[mask] - prob_r[mask]).mean()),
            "mean_abs_logit_difference": float(np.abs(logit_f[mask] - logit_r[mask]).mean()),
        })
    return rows


def matched_subsamples(
    records_a, records_b, *, n_pairs: int, n_draws: int, seed: int = 808
) -> list[tuple[list, list]]:
    """Repeated size-, balance- and split-matched subsamples of two datasets.

    Sampling is at the **pair** level so a positive and its matched negative
    are never separated, and the per-split pair counts of the two arms are
    forced equal — the control Step 7 lacked.
    """
    rng = np.random.default_rng(seed)

    def _pairs(records):
        grouped: dict[str, list] = defaultdict(list)
        for record in records:
            grouped[record.pair_id].append(record)
        by_split: dict[str, list[str]] = defaultdict(list)
        for pair_id, members in grouped.items():
            by_split[members[0].split].append(pair_id)
        return grouped, by_split

    grouped_a, split_a = _pairs(records_a)
    grouped_b, split_b = _pairs(records_b)
    quota = {
        split: min(len(split_a[split]), len(split_b[split]), n_pairs)
        for split in ("train", "val", "test")
    }

    draws = []
    for draw in range(n_draws):
        picked = []
        for grouped, by_split in ((grouped_a, split_a), (grouped_b, split_b)):
            subset = []
            for split, count in quota.items():
                ids = sorted(by_split[split])
                chosen = rng.choice(len(ids), size=count, replace=False)
                for index in chosen:
                    subset.extend(grouped[ids[int(index)]])
            picked.append(subset)
        draws.append((picked[0], picked[1]))
    return draws
