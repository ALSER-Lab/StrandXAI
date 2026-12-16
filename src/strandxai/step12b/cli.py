"""Step 12B: does a position-preserving readout recover spacing?

Declared secondary experiment. Decision rules are in
``results/step_12b/preregistration.md``, committed before any result here existed.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import strandxai.nn  # noqa: F401  -- ROCm GEMM workaround before torch is used

from strandxai.step12.cli import OUT_ARRAYS, load_features, load_v2b, subset60
from strandxai.step12.encoders import SPECS, FrozenEncoder
from strandxai.step12.evaluate import (
    THRESHOLD,
    negative_kind,
    paired_bootstrap_ci,
    prediction_endpoints,
)
from strandxai.step12.probe import _auroc, fit_probe
from strandxai.step12b.features import (
    binned_representation,
    onehot_bins,
    random_projection,
)

LENGTH = 150
D_PROJ = 64
BIN_LADDER = (2, 5, 10, 25)
PROJ_SEED = {"nt500m": 90210, "dnabert2": 90211, "hyenadna": 90212}
SHUFFLE_SEED = 777


def build_arms(key: str, records, device: str, batch_size: int) -> dict:
    """Every arm's feature matrix, built on the SAME record order."""
    sequences = [r.sequence for r in records]
    arms: dict[str, np.ndarray] = {}
    diagnostics: dict[str, object] = {}

    # Encoder-free arms: no forward pass needed.
    arms["onehot_composition"] = np.stack([onehot_bins(s, 1).ravel() for s in sequences])
    arms["onehot_bins25"] = np.stack([onehot_bins(s, 25).ravel() for s in sequences])
    index = {b: i for i, b in enumerate("ACGT")}
    full = np.zeros((len(sequences), LENGTH, 4), dtype=np.float32)
    for row, seq in enumerate(sequences):
        for position, base in enumerate(seq):
            if base in index:
                full[row, position, index[base]] = 1.0
    arms["onehot_full"] = full.reshape(len(sequences), -1)

    # The Step 12 baseline, read from its cache -- this arm must reproduce Step 12.
    arms["mean_full"] = load_features(key, "forward", "mean")["features"]

    spec = SPECS[key]
    encoder = FrozenEncoder(spec, device=device)
    hidden = int(arms["mean_full"].shape[1])
    projection = random_projection(hidden, D_PROJ, PROJ_SEED[key])

    started = time.time()
    finest, valid = binned_representation(
        encoder, sequences, n_bins=max(BIN_LADDER), projection=projection,
        length=LENGTH, batch_size=batch_size,
    )
    diagnostics["seconds_to_regenerate_positional"] = round(time.time() - started, 1)
    diagnostics["finest_shape"] = list(finest.shape)
    diagnostics["empty_bin_rate_at_25"] = float(1.0 - valid.mean())

    # Coarser ladders are means of the finest bins, so every arm is a pooling of
    # the SAME regenerated representation and differs only in resolution.
    for k in BIN_LADDER:
        if max(BIN_LADDER) % k == 0:
            group = max(BIN_LADDER) // k
            coarse = finest.reshape(len(sequences), k, group, D_PROJ).mean(axis=2)
        else:
            coarse, _ = binned_representation(
                encoder, sequences, n_bins=k, projection=projection,
                length=LENGTH, batch_size=batch_size,
            )
        arms[f"bins{k}_proj"] = coarse.reshape(len(sequences), -1)
    arms["mean_proj"] = finest.mean(axis=1)

    # Capacity control: identical dimension and classifier, position destroyed by
    # an INDEPENDENT permutation per sequence (a fixed one would change nothing).
    rng = np.random.default_rng(SHUFFLE_SEED)
    shuffled = finest.copy()
    for row in range(len(sequences)):
        shuffled[row] = shuffled[row][rng.permutation(max(BIN_LADDER))]
    arms["bins25_proj_shuffled"] = shuffled.reshape(len(sequences), -1)

    del encoder
    import torch

    if device == "cuda":
        torch.cuda.empty_cache()
    return arms, diagnostics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="strandxai.step12b")
    parser.add_argument("--models", nargs="+", default=list(SPECS))
    parser.add_argument("--out", default="results/step_12b")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args(argv)

    import pandas as pd

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_v2b()
    bundle = load_features(args.models[0], "forward", "mean")
    order = {rid: i for i, rid in enumerate(bundle["record_id"])}
    records = sorted(records, key=lambda r: order[r.record_id])
    split = np.array([r.split for r in records])
    labels = np.array([r.label for r in records]).astype(int)
    tr, va, te = (np.flatnonzero(split == s) for s in ("train", "val", "test"))
    test_records = [records[i] for i in te]
    kinds = [negative_kind(r) for r in test_records]
    pair_ids = np.array([r.pair_id for r in test_records])
    is_pos = labels[te] == 1
    is_bad = np.array([k == "bad_spacing" for k in kinds])
    two_class = is_pos | is_bad

    rows, baseline_scores, diagnostics = [], {}, {}
    for key in args.models:
        arms, diag = build_arms(key, records, args.device, args.batch_size)
        diagnostics[key] = diag
        for arm, features in arms.items():
            probe = fit_probe(features[tr], labels[tr], features[va], labels[va])
            scores = probe.proba(features[te])
            row = {
                "model": key,
                "arm": arm,
                "n_features": int(features.shape[1]),
                "C": probe.C,
                "val_auroc": probe.val_auroc,
            }
            row.update(prediction_endpoints(labels[te], kinds, scores))
            rows.append(row)
            if arm in ("mean_full", "bins25_proj_shuffled"):
                baseline_scores[(key, arm)] = scores
            baseline_scores[(key, arm)] = scores
        print(f"{key}: {len(arms)} arms done", flush=True)

    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "arm_metrics.csv", index=False)

    # Paired bootstrap of the DIFFERENCE on the same test examples, versus both
    # the Step 12 baseline and the capacity control.
    comparisons = []
    rng_groups = pair_ids[two_class]
    labels_two = labels[te][two_class]
    for key in args.models:
        for arm in [f"bins{k}_proj" for k in BIN_LADDER] + ["mean_proj", "onehot_full",
                                                            "onehot_bins25",
                                                            "bins25_proj_shuffled"]:
            if (key, arm) not in baseline_scores:
                continue
            for reference in ("mean_full", "bins25_proj_shuffled"):
                if arm == reference:
                    continue
                a = baseline_scores[(key, arm)][two_class]
                b = baseline_scores[(key, reference)][two_class]
                point = _auroc(labels_two, a) - _auroc(labels_two, b)
                unique = np.unique(rng_groups)
                index_of = {g: np.flatnonzero(rng_groups == g) for g in unique}
                rng = np.random.default_rng(1212)
                draws = np.empty(2000)
                for i in range(2000):
                    picked = rng.choice(unique, size=len(unique), replace=True)
                    sel = np.concatenate([index_of[g] for g in picked])
                    draws[i] = _auroc(labels_two[sel], a[sel]) - _auroc(labels_two[sel], b[sel])
                comparisons.append({
                    "model": key, "arm": arm, "reference": reference,
                    "delta_auroc_pos_vs_bad": point,
                    "ci_low": float(np.quantile(draws, 0.025)),
                    "ci_high": float(np.quantile(draws, 0.975)),
                    "excludes_zero": bool(
                        np.quantile(draws, 0.025) > 0 or np.quantile(draws, 0.975) < 0
                    ),
                })
    pd.DataFrame(comparisons).to_csv(out_dir / "paired_comparisons.csv", index=False)
    (out_dir / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2, default=str))
    print(json.dumps(diagnostics, indent=1, default=str))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
