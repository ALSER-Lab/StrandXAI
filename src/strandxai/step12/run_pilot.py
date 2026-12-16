"""The 150 bp pilot runner: predictions, localization, bridge, diagnostics."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from strandxai.step12.encoders import BRIDGE_SPEC, SPECS
from strandxai.step12.evaluate import (
    THRESHOLD,
    negative_kind,
    paired_bootstrap_ci,
    prediction_endpoints,
    trivial_baseline,
)
from strandxai.step12.pilot import bc_reference, run_localization, run_predictions
from strandxai.step12.probe import OriginalHead, fit_probe

__all__ = ["run"]

RAW_KEYS = ("_pair_ids", "_p_forward", "_p_rc", "_test_ids")


def _strip(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in row.items() if not k.startswith("_")} for row in rows]


def run(
    model_keys: list[str],
    out_dir: Path,
    load_features,
    records,
    subset,
    device: str,
    batch_size: int,
    do_localization: bool = True,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {"threshold": THRESHOLD, "timing": {}, "missing": []}

    test_records = [r for r in records if r.split == "test"]
    labels = np.array([r.label for r in test_records])
    kinds = [negative_kind(r) for r in test_records]
    summary["trivial_baselines"] = {
        "all_negative": trivial_baseline(labels, kinds, "all_negative"),
        "all_positive": trivial_baseline(labels, kinds, "all_positive"),
    }

    # ---- predictions -----------------------------------------------------
    pred_rows: list[dict] = []
    raw: dict[tuple, dict] = {}
    fingerprints: dict[str, dict] = {}
    for key in model_keys:
        spec = SPECS[key] if key in SPECS else BRIDGE_SPEC
        poolings = ["mean"] + (["cls"] if spec.has_cls else [])
        for pooling in poolings:
            started = time.time()
            try:
                rows, prints = run_predictions(key, pooling, load_features, records)
            except Exception as exc:
                summary["missing"].append(
                    {"stage": "predictions", "model": key, "pooling": pooling,
                     "error": f"{type(exc).__name__}: {exc}"}
                )
                continue
            fingerprints[f"{key}:{pooling}"] = prints
            for row in rows:
                if "_p_forward" in row:
                    raw[(key, pooling, row["regime"], row["seed"])] = {
                        "pair_ids": row["_pair_ids"],
                        "p_forward": row["_p_forward"],
                        "p_rc": row["_p_rc"],
                        "test_ids": row["_test_ids"],
                    }
            pred_rows.extend(_strip(rows))
            summary["timing"][f"predictions:{key}:{pooling}"] = round(
                time.time() - started, 1
            )
    pd.DataFrame(pred_rows).to_csv(out_dir / "prediction_metrics.csv", index=False)
    summary["probe_fingerprints"] = fingerprints

    # Did the deterministic regimes really collapse across seeds?
    seed_check = {}
    for name, prints in fingerprints.items():
        forward = [v for k, v in prints.items() if k.startswith("forward_only")]
        resampled = [v for k, v in prints.items() if k.startswith("rc_augmented_resampled")]
        seed_check[name] = {
            "forward_only_fingerprints": sorted(set(forward)),
            "rc_resampled_n_distinct": len(set(resampled)),
            "rc_resampled_n_fits": len(resampled),
        }
    summary["seed_determinism"] = seed_check

    # ---- localization ----------------------------------------------------
    loc_rows: list[dict] = []
    if do_localization:
        for key in model_keys:
            started = time.time()
            try:
                rows, timing = run_localization(
                    key, "mean", load_features, records, subset, device, batch_size
                )
            except Exception as exc:
                summary["missing"].append(
                    {"stage": "localization", "model": key,
                     "error": f"{type(exc).__name__}: {exc}"}
                )
                continue
            loc_rows.extend(rows)
            summary["timing"][f"localization:{key}"] = round(time.time() - started, 1)
            summary["timing"][f"localization:{key}:n_forwards"] = timing["n_sequences"]
        if loc_rows:
            pd.DataFrame(loc_rows).to_csv(
                out_dir / "localization_per_sequence.csv", index=False
            )

    # ---- B/C reference at 150 bp from SAVED Step 6A outputs --------------
    import os

    bc_path = (
        Path(os.environ.get("WORK", "/work1/malser/ssalemghahfarokhi1"))
        / "strandxai/outputs/step_06a_matched_xai/per_sequence_scores.csv.gz"
    )
    subset_ids = [r.record_id for r in subset]
    bc = bc_reference(bc_path, subset_ids)
    if bc:
        pd.DataFrame(bc).to_csv(out_dir / "bc_reference_150bp.csv", index=False)
    else:
        summary["missing"].append({"stage": "bc_reference", "path": str(bc_path)})

    # ---- paired diagnostic ----------------------------------------------
    diagnostics = []
    if loc_rows:
        loc = pd.DataFrame(loc_rows)
        by_pair_pos = {r.record_id: r for r in subset}
        neg_by_pair = {
            r.pair_id: r
            for r in records
            if r.split == "test" and r.label == 0 and negative_kind(r) == "bad_spacing"
        }
        for key in loc["model"].unique():
            entry = raw.get((key, "mean", "forward_only", 0))
            if entry is None:
                continue
            prob_of = dict(zip(entry["test_ids"], entry["p_forward"]))
            sub = loc[loc["model"] == key]
            both, accepted, both_and_accepted, n = 0, 0, 0, 0
            for _, row in sub.iterrows():
                positive = by_pair_pos[row["record_id"]]
                negative = neg_by_pair.get(positive.pair_id)
                if negative is None:
                    continue  # this positive's partner is not a bad_spacing negative
                n += 1
                is_both = row["both_half"] >= 1.0
                is_accepted = prob_of.get(negative.record_id, 0.0) >= THRESHOLD
                both += int(is_both)
                accepted += int(is_accepted)
                both_and_accepted += int(is_both and is_accepted)
            diagnostics.append(
                {
                    "model": key,
                    "n_matched_pairs_in_subset": n,
                    "both_motifs_detected_on_positive": both / n if n else float("nan"),
                    "matched_invalid_accepted": accepted / n if n else float("nan"),
                    "both_detected_AND_invalid_accepted": (
                        both_and_accepted / n if n else float("nan")
                    ),
                }
            )
        if diagnostics:
            pd.DataFrame(diagnostics).to_csv(
                out_dir / "paired_diagnostic.csv", index=False
            )
    summary["paired_diagnostic_note"] = (
        "Each row is an individual-level count over VERIFIED matched pairs "
        "(same background, same motif A and B instances, only the gap differs). "
        "It is never inferred from group averages."
    )

    # ---- uncertainty on the two primary endpoints ------------------------
    ci_rows = []
    for (key, pooling, regime, seed), entry in raw.items():
        if pooling != "mean" or regime != "forward_only":
            continue
        ids = list(entry["test_ids"])
        rec_by_id = {r.record_id: r for r in test_records}
        order = [rec_by_id[i] for i in ids]
        pair_ids = np.array([r.pair_id for r in order])
        lab = np.array([r.label for r in order])
        knd = np.array(
            [negative_kind(r) if r.label == 0 else "positive" for r in order], dtype=object
        )
        for orientation, probs in (
            ("forward", entry["p_forward"]),
            ("rc", entry["p_rc"]),
        ):
            predicted = probs >= THRESHOLD
            for endpoint, mask, values in (
                ("valid_positive_recall", lab == 1, None),
                ("invalid_gap_rejection", knd == "bad_spacing", None),
            ):
                vals = (
                    predicted[mask].astype(float)
                    if endpoint == "valid_positive_recall"
                    else (~predicted[mask]).astype(float)
                )
                if vals.size == 0:
                    continue
                point, low, high = paired_bootstrap_ci(vals, pair_ids[mask])
                ci_rows.append(
                    {
                        "model": key,
                        "pooling": pooling,
                        "regime": regime,
                        "orientation": orientation,
                        "endpoint": endpoint,
                        "n": int(vals.size),
                        "estimate": point,
                        "ci_low": low,
                        "ci_high": high,
                    }
                )
    if ci_rows:
        pd.DataFrame(ci_rows).to_csv(out_dir / "uncertainty.csv", index=False)

    (out_dir / "pilot_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def run_bridge(load_features, records, out_dir: Path) -> list[dict]:
    """Separate POOLING effects from CLASSIFIER-HEAD effects on one encoder.

    Three readouts on the cached NT-50M encoder and one split:
    masked-mean + logistic, CLS + logistic, and the checkpoint's own
    CLS + tanh-MLP head trained by SGD with Step 6B's settings.

    This does NOT reproduce Step 6B: Step 6B recomputed the encoder each epoch
    through AutoModelForSequenceClassification and trained on the full stack's
    own forward path. No claim of exact reproduction is made.
    """
    test_records = [r for r in records if r.split == "test"]
    kinds = [negative_kind(r) for r in test_records]
    rows = []
    for pooling in ("mean", "cls"):
        bundle = load_features("nt50m", "forward", pooling)
        labels = bundle["label"].astype(int)
        split = bundle["split"]
        tr, va, te = (np.flatnonzero(split == s) for s in ("train", "val", "test"))
        features = bundle["features"]

        probe = fit_probe(features[tr], labels[tr], features[va], labels[va])
        row = {
            "readout": f"{pooling}_logistic",
            "pooling": pooling,
            "head": "linear logistic (standardised)",
            "val_auroc": probe.val_auroc,
            "C": probe.C,
        }
        row.update(prediction_endpoints(labels[te], kinds, probe.proba(features[te])))
        rows.append(row)

        if pooling == "cls":
            head = OriginalHead(hidden=features.shape[1]).fit(
                features[tr], labels[tr], features[va], labels[va]
            )
            row = {
                "readout": "orig_head_cls_tanh_mlp_sgd",
                "pooling": "cls",
                "head": "EsmClassificationHead (dropout-dense-tanh-dropout-out_proj), AdamW 40ep",
                "val_auroc": head.val_auroc,
                "C": None,
            }
            row.update(
                prediction_endpoints(labels[te], kinds, head.proba(features[te]))
            )
            rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / "bridge_nt50m_pooling_vs_head.csv", index=False)
    return rows
