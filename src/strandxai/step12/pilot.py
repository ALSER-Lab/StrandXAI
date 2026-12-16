"""The 150 bp pilot: fit the declared readouts, evaluate, and localize.

Nothing in here selects anything on a test result. Probes are fitted on training
features, ``C`` is chosen on validation AUROC, and the threshold is the declared
0.5 for both orientations.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from strandxai.data.synthetic_v2 import motif_masks
from strandxai.step06a_matched_xai.scoring import rowwise_pearson, topk_indices
from strandxai.step12.encoders import SPECS, BRIDGE_SPEC, FrozenEncoder
from strandxai.step12.evaluate import (
    THRESHOLD,
    negative_kind,
    prediction_endpoints,
    strand_endpoints,
)
from strandxai.step12.ism import ism_map, tie_count_at_k
from strandxai.step12.probe import OriginalHead, fit_probe

__all__ = ["build_regimes", "run_predictions", "run_localization", "bc_reference"]

LENGTH = 150


# ------------------------------------------------------------ regimes -----


def build_regimes(split_index: dict, labels: np.ndarray, seeds=(0, 1, 2)) -> list[dict]:
    """Declare which (regime, seed) combinations exist and which are duplicates.

    ``forward_only`` and ``rc_augmented_fixed_both`` are deterministic: the
    training feature matrix does not depend on the seed, so all three seeds
    give bitwise-identical fits. They are emitted ONCE with n_effective_fits=1
    rather than three times.
    """
    regimes = [
        {"regime": "forward_only", "seed": 0, "n_effective_fits": 1, "deterministic": True},
        {
            "regime": "rc_augmented_fixed_both",
            "seed": 0,
            "n_effective_fits": 1,
            "deterministic": True,
        },
    ]
    for seed in seeds:
        regimes.append(
            {
                "regime": "rc_augmented_resampled",
                "seed": seed,
                "n_effective_fits": 1,
                "deterministic": False,
            }
        )
    return regimes


def training_matrix(
    regime: str,
    seed: int,
    forward: np.ndarray,
    rc: np.ndarray,
    train_rows: np.ndarray,
    labels: np.ndarray,
):
    """Build the training features for one regime."""
    y = labels[train_rows]
    if regime == "forward_only":
        return forward[train_rows], y
    if regime == "rc_augmented_fixed_both":
        return np.concatenate([forward[train_rows], rc[train_rows]], axis=0), np.concatenate([y, y])
    if regime == "rc_augmented_resampled":
        rng = np.random.default_rng(seed)
        pick_rc = rng.random(len(train_rows)) < 0.5
        chosen = np.where(pick_rc[:, None], rc[train_rows], forward[train_rows])
        return chosen, y
    raise ValueError(f"unknown regime {regime!r}")


# -------------------------------------------------------- predictions -----


def run_predictions(key: str, pooling: str, load_features, records, seeds=(0, 1, 2)) -> list[dict]:
    """Fit every declared regime and evaluate forward and RC test inputs."""
    fwd = load_features(key, "forward", pooling)
    rc = load_features(key, "rc", pooling)
    assert list(fwd["record_id"]) == list(rc["record_id"]), "feature row order differs"
    by_id = {r.record_id: r for r in records}
    order = [by_id[rid] for rid in fwd["record_id"]]

    split = fwd["split"]
    labels = fwd["label"].astype(int)
    train_rows = np.flatnonzero(split == "train")
    val_rows = np.flatnonzero(split == "val")
    test_rows = np.flatnonzero(split == "test")

    f_feat, r_feat = fwd["features"], rc["features"]
    test_records = [order[i] for i in test_rows]
    kinds = [negative_kind(r) for r in test_records]
    pair_ids = np.array([r.pair_id for r in test_records])

    rows: list[dict] = []
    fingerprints: dict[str, str] = {}
    for spec in build_regimes({}, labels, seeds):
        regime, seed = spec["regime"], spec["seed"]
        x_train, y_train = training_matrix(
            regime, seed, f_feat, r_feat, train_rows, labels
        )
        probe = fit_probe(x_train, y_train, f_feat[val_rows], labels[val_rows])
        fingerprints[f"{regime}:seed{seed}"] = probe.fingerprint()

        p_fwd = probe.proba(f_feat[test_rows])
        p_rc = probe.proba(r_feat[test_rows])
        for orientation, probabilities in (("forward", p_fwd), ("rc", p_rc)):
            row = {
                "model": key,
                "pooling": pooling,
                "regime": regime,
                "seed": seed,
                "n_effective_fits": spec["n_effective_fits"],
                "deterministic_regime": spec["deterministic"],
                "orientation": orientation,
                "C": probe.C,
                "val_auroc": probe.val_auroc,
                "probe_fingerprint": probe.fingerprint(),
                "threshold": THRESHOLD,
            }
            row.update(prediction_endpoints(labels[test_rows], kinds, probabilities))
            rows.append(row)
        strand = strand_endpoints(p_fwd, p_rc)
        for row in rows[-2:]:
            row.update(strand)
        # Keep the raw paired probabilities for the paired diagnostic.
        rows[-1]["_pair_ids"] = pair_ids
        rows[-1]["_p_forward"] = p_fwd
        rows[-1]["_p_rc"] = p_rc
        rows[-1]["_test_ids"] = np.array([r.record_id for r in test_records])
    return rows, fingerprints


# -------------------------------------------------------- localization ----


def run_localization(
    key: str,
    pooling: str,
    load_features,
    records,
    subset,
    device: str,
    batch_size: int = 256,
) -> tuple[list[dict], dict]:
    """Base-level ISM on the forward-only probe, forward and RC orientations."""
    fwd = load_features(key, "forward", pooling)
    rc = load_features(key, "rc", pooling)
    labels = fwd["label"].astype(int)
    split = fwd["split"]
    train_rows = np.flatnonzero(split == "train")
    val_rows = np.flatnonzero(split == "val")
    probe = fit_probe(
        fwd["features"][train_rows],
        labels[train_rows],
        fwd["features"][val_rows],
        labels[val_rows],
    )

    spec = SPECS[key] if key in SPECS else BRIDGE_SPEC
    encoder = FrozenEncoder(spec, device=device)

    def score_fn(sequences: list[str]) -> np.ndarray:
        features = encoder.pooled(sequences, pooling, batch_size)
        return probe.logit(features)

    rows: list[dict] = []
    timing = {"n_sequences": 0, "seconds": 0.0}
    started = time.time()
    for record in subset:
        mask = motif_masks(record)["combined"]
        mask_a = motif_masks(record)["motif_a"]
        mask_b = motif_masks(record)["motif_b"]

        forward_map = ism_map(record.sequence, score_fn, batch_size=batch_size)
        rc_map = ism_map(record.rc_sequence, score_fn, batch_size=batch_size)
        # Align the RC map back to forward coordinates: RC position j is forward
        # position L-1-j, so reversing the vector is the alignment.
        rc_aligned = rc_map[::-1].copy()
        timing["n_sequences"] += 2 * (len(record.sequence) * 3 + 1)

        top_f = topk_indices(forward_map[None, :], 16)[0]
        top_r = topk_indices(rc_aligned[None, :], 16)[0]
        hits_a = int(mask_a[top_f].sum())
        hits_b = int(mask_b[top_f].sum())

        constant_f = bool(np.ptp(forward_map) < 1e-12)
        constant_r = bool(np.ptp(rc_aligned) < 1e-12)
        if constant_f or constant_r:
            strand_r = float("nan")  # undefined, preserved rather than imputed
        else:
            strand_r = float(
                rowwise_pearson(forward_map[None, :], rc_aligned[None, :])[0]
            )

        rows.append(
            {
                "model": key,
                "pooling": pooling,
                "method": "in_silico_mutagenesis",
                "record_id": record.record_id,
                "gap": record.generation.get("gap"),
                "p16": int(mask[top_f].sum()) / 16.0,
                "cov_a": hits_a / 8.0,
                "cov_b": hits_b / 8.0,
                "both_half": float(hits_a >= 4 and hits_b >= 4),
                "both_any": float(hits_a >= 1 and hits_b >= 1),
                "rc_p16": int(mask[top_r].sum()) / 16.0,
                "strand_r": strand_r,
                "strand_top16_overlap": len(set(top_f) & set(top_r)) / 16.0,
                "constant_map_forward": constant_f,
                "constant_map_rc": constant_r,
                "ties_at_k_forward": tie_count_at_k(forward_map, 16),
                "ties_at_k_rc": tie_count_at_k(rc_aligned, 16),
                "prob_forward": float(probe.proba(
                    load_row(fwd, record.record_id)
                )[0]),
                "prob_rc": float(probe.proba(load_row(rc, record.record_id))[0]),
            }
        )
    timing["seconds"] = time.time() - started
    del encoder
    return rows, timing


def load_row(bundle: dict, record_id: str) -> np.ndarray:
    index = int(np.flatnonzero(bundle["record_id"] == record_id)[0])
    return bundle["features"][index : index + 1]


# ------------------------------------------------------- B/C reference ----


def bc_reference(path: Path, subset_ids: list[str]) -> list[dict]:
    """Recompute B/C localization at 150 bp from Step 6A's SAVED outputs.

    No CNN is retrained and nothing is re-attributed. Restricted to 150 bp, ISM,
    replicate 1 and the same 60 record ids, so the comparison is matched.
    """
    import pandas as pd

    if not path.exists():
        return []
    frame = pd.read_csv(path)
    keep = frame[
        (frame["replicate"] == 1)
        & (frame["length_bp"] == LENGTH)
        & (frame["method"] == "in_silico_mutagenesis")
        & (frame["record_id"].isin(subset_ids))
    ]
    out = []
    for (arch, model), group in keep.groupby(["architecture", "model"]):
        out.append(
            {
                "system": arch,
                "regime": model,
                "n": int(len(group)),
                "n_records": int(group["record_id"].nunique()),
                "n_seeds": int(group["seed"].nunique()),
                "p16_mean": float(group["p16"].mean()),
                "cov_a_mean": float(group["cov_a"].mean()),
                "cov_b_mean": float(group["cov_b"].mean()),
                "both_half_mean": float(group["both_half"].mean()),
                "both_any_mean": float(group["both_any"].mean()),
                "strand_r_mean": float(group["strand_r"].mean()),
                "strand_top16_overlap_mean": float(group["strand_top16_overlap"].mean()),
                "rc_p16_mean": float(group["rc_p16"].mean()),
                "prob_forward_mean": float(group["prob_forward"].mean()),
            }
        )
    return out
