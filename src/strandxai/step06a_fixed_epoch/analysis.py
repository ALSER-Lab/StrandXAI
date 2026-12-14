"""Statistics, tables and figures for Step 6A-FixedEpoch (numpy only; no GPU).

Design of the inference, decided before results were seen:

* The unit is a **paired condition** (length x augmentation x seed): B and C
  trained from identical initial weights on identical minibatches. 12 pairs.
* C-B differences are computed within each pair, on the *same* test sequences.
* Uncertainty: a **crossed bootstrap**. Each replicate resamples (i) the three
  seeds with replacement — one draw shared by all four strata, because the same
  seed integer gives the same initial weights in every stratum — and (ii) test
  sequences with replacement within each subtype — one draw per length shared by
  every run of that length, because all of them are scored on the same
  sequences. Test sequences are therefore never counted as independent
  observations across seeds or architectures.
* Exact sign-flip permutation test on the 12 condition-level differences, and
  the same test on the 3 seed-level differences (min attainable p = 0.25),
  reported side by side because three seeds limit what can be concluded.
* Epoch 60 is the only test checkpoint used for inference. Earlier epochs are
  descriptive; nothing is selected on test data.
"""

from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np

from strandxai.nn.experiment import REPO_ROOT

ARCHS = ("B_undilated", "C_dilated")
LABEL = {"B_undilated": "B (undilated, RF 25 bp)", "C_dilated": "C (dilated, RF 71 bp)"}
KINDS = ("positive", "a_only", "b_only", "bad_spacing")
ENDPOINTS = (
    "acc_bad_spacing", "accuracy", "roc_auc", "auprc", "positive_accuracy",
    "acc_a_only", "acc_b_only", "balanced_accuracy",
)
PRIMARY = "acc_bad_spacing"


# ------------------------------------------------------------------ helpers


def _read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open() as fh:
        return list(csv.DictReader(fh))


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def _mean_sd(x) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else float("nan")


def batch_metric(name: str, y: np.ndarray, p: np.ndarray, kinds: np.ndarray) -> np.ndarray:
    """Metric for each row of ``p`` (shape (R, n)); ``y``/``kinds`` (R, n) or (n,)."""
    y = np.broadcast_to(y, p.shape)
    kinds = np.broadcast_to(kinds, p.shape)
    pred = p >= 0.5
    correct = pred == (y == 1)
    if name == "accuracy":
        return correct.mean(1)
    if name.startswith("acc_"):
        m = kinds == name[4:]
        return (correct * m).sum(1) / m.sum(1)
    if name == "positive_accuracy":
        m = y == 1
        return (correct * m).sum(1) / m.sum(1)
    if name == "balanced_accuracy":
        pos = y == 1
        return 0.5 * ((correct * pos).sum(1) / pos.sum(1) + (correct * ~pos).sum(1) / (~pos).sum(1))
    if name == "roc_auc":
        from scipy.stats import rankdata

        ranks = rankdata(p, axis=1)
        pos = y == 1
        n_pos = pos.sum(1)
        n_neg = (~pos).sum(1)
        return ((ranks * pos).sum(1) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    if name == "auprc":  # average precision, as sklearn.metrics.average_precision_score
        order = np.argsort(-p, axis=1, kind="mergesort")
        ys = np.take_along_axis(y == 1, order, 1)
        ps = np.take_along_axis(p, order, 1)
        tp = np.cumsum(ys, 1)
        k = np.arange(1, p.shape[1] + 1)
        # Only the last position of each tied block counts as a threshold.
        last = np.ones_like(ps, dtype=bool)
        last[:, :-1] = ps[:, 1:] != ps[:, :-1]
        precision = tp / k
        n_pos = ys.sum(1, keepdims=True)
        recall = tp / n_pos
        prev_recall = np.zeros_like(recall)
        # recall at the previous threshold (previous 'last' position)
        rec_thr = np.where(last, recall, np.nan)
        rec_ffill = _ffill(rec_thr)
        prev_recall[:, 1:] = rec_ffill[:, :-1]
        prev_recall = np.nan_to_num(prev_recall, nan=0.0)
        return np.where(last, (recall - prev_recall) * precision, 0.0).sum(1)
    raise KeyError(name)


def _ffill(a: np.ndarray) -> np.ndarray:
    mask = np.isnan(a)
    idx = np.where(~mask, np.arange(a.shape[1]), 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    out = a[np.arange(a.shape[0])[:, None], idx]
    out[np.isnan(out)] = np.nan
    return out


def _stratified_indices(kinds: np.ndarray, n_boot: int, rng) -> np.ndarray:
    parts = []
    for kind in KINDS:
        pool = np.flatnonzero(kinds == kind)
        parts.append(pool[rng.integers(0, len(pool), size=(n_boot, len(pool)))])
    return np.concatenate(parts, axis=1)


def sign_flip_p(diffs: np.ndarray) -> float:
    """Exact two-sided sign-flip permutation p for the mean of paired diffs."""
    diffs = np.asarray(diffs, dtype=float)
    obs = abs(diffs.mean())
    signs = np.array(list(itertools.product((1, -1), repeat=len(diffs))))
    null = np.abs((signs * diffs).mean(1))
    return float(np.mean(null >= obs - 1e-12))


# ------------------------------------------------------------------ loading


def load_runs(results_dir: Path) -> dict[tuple, dict[str, Any]]:
    runs = {}
    for path in sorted((results_dir / "runs").glob("*.json")):
        r = json.loads(path.read_text())
        if r.get("status") != "complete":
            continue
        r["_pred"] = dict(np.load(results_dir / "predictions" / f"{r['run_id']}.npz", allow_pickle=False))
        runs[(r["architecture"], r["length"], r["model"], r["seed"])] = r
    return runs


# ----------------------------------------------------------------- analysis


def run_analysis(results_dir: Path, config_path: str | None = None, *, make_figures: bool = True) -> dict[str, Any]:
    from strandxai.step06a_fixed_epoch.runner import load_config

    config = load_config(config_path)
    results_dir = Path(results_dir)
    runs = load_runs(results_dir)
    lengths, models, seeds = config["lengths"], config["models"], config["seeds"]
    E = int(config["primary_epoch"])
    ep_key = f"test_prob_forward_ep{E:02d}"
    conditions = [(L, m, s) for L in lengths for m in models for s in seeds]
    complete = [c for c in conditions if all((a, *c) in runs for a in ARCHS)]
    an = config["analysis"]

    # ---- 1. per-run tables -------------------------------------------------
    per_run, history_rows = [], []
    for (arch, L, m, s), r in sorted(runs.items()):
        for ep, t in sorted(r["test"].items(), key=lambda kv: int(kv[0])):
            h = r["history"][int(ep) - 1]
            per_run.append({
                "architecture": arch, "length_bp": L, "model": m, "seed": s, "epoch": int(ep),
                "optimizer_updates": h["optimizer_updates"],
                "primary_checkpoint": int(ep) == E,
                **{f"test_{k}": v for k, v in t["forward"].items()},
                "test_reverse_accuracy": t["reverse"]["accuracy"],
                "test_reverse_acc_bad_spacing": t["reverse"]["acc_bad_spacing"],
                "test_rc_agreement_rate": t["rc_agreement_rate"],
                **{k: v for k, v in h.items() if k.startswith(("val_", "train"))},
            })
        for h in r["history"]:
            history_rows.append({"architecture": arch, "length_bp": L, "model": m, "seed": s, **h})
    _write_csv(per_run, results_dir / "per_run_checkpoint_metrics.csv")
    _write_csv(history_rows, results_dir / "per_epoch_history.csv")

    # ---- 2. matching checks ------------------------------------------------
    checks = []
    for c in complete:
        B, C = runs[("B_undilated", *c)], runs[("C_dilated", *c)]
        checks.append({
            "length_bp": c[0], "model": c[1], "seed": c[2],
            "initial_weights_identical": B["initial_fingerprint"] == C["initial_fingerprint"],
            "minibatch_order_identical": B["batch_order_digests"] == C["batch_order_digests"],
            "augmented_inputs_identical": B["batch_input_digests"] == C["batch_input_digests"],
            "updates_B": B["n_updates"], "updates_C": C["n_updates"],
            "updates_identical": B["n_updates"] == C["n_updates"],
            "epochs_B": B["epochs_run"], "epochs_C": C["epochs_run"],
            "n_parameters_B": B["n_parameters"], "n_parameters_C": C["n_parameters"],
            "train_seconds_B": B["train_seconds"], "train_seconds_C": C["train_seconds"],
            "replay_B_bitwise": B["replay"].get("bitwise_identical"),
            "replay_C_bitwise": C["replay"].get("bitwise_identical"),
            "replay_B_max_abs_weight_diff": B["replay"].get("max_abs_weight_diff"),
            "replay_C_max_abs_weight_diff": C["replay"].get("max_abs_weight_diff"),
            "replay_B_test_decisions_agree": B["replay"].get("test_decision_agreement"),
            "replay_C_test_decisions_agree": C["replay"].get("test_decision_agreement"),
        })
    _write_csv(checks, results_dir / "matching_checks.csv")

    # ---- 3. point estimates at epoch 60 -------------------------------------
    def val(arch, c, endpoint):
        return float(runs[(arch, *c)]["test"][str(E)]["forward"][endpoint])

    paired = []
    for c in complete:
        row = {"length_bp": c[0], "model": c[1], "seed": c[2], "epoch": E}
        for ep in ENDPOINTS + ("loss",):
            b, cc = val("B_undilated", c, ep), val("C_dilated", c, ep)
            row[f"B_{ep}"], row[f"C_{ep}"], row[f"diff_{ep}"] = b, cc, cc - b
        for k in ("val_loss", "train_loss", "train_eval_loss", "val_acc_bad_spacing", "train_eval_acc_bad_spacing"):
            b = runs[("B_undilated", *c)]["history"][E - 1][k]
            cc = runs[("C_dilated", *c)]["history"][E - 1][k]
            row[f"B_{k}"], row[f"C_{k}"], row[f"diff_{k}"] = b, cc, cc - b
        row["updates_B"] = runs[("B_undilated", *c)]["n_updates"]
        row["updates_C"] = runs[("C_dilated", *c)]["n_updates"]
        paired.append(row)

    # ---- 4. crossed bootstrap ------------------------------------------------
    rng = np.random.default_rng(int(an["bootstrap_seed"]))
    alpha = 1 - float(an["ci_level"])
    seed_draws = {}
    item_draws = {}
    boot: dict[str, dict] = {}
    for ep in ENDPOINTS:
        n_boot = int(an["n_bootstrap_primary"] if ep == PRIMARY else an["n_bootstrap_secondary"])
        if n_boot not in seed_draws:
            seed_draws[n_boot] = rng.integers(0, len(seeds), size=(n_boot, len(seeds)))
            item_draws[n_boot] = {}
            for L in lengths:
                any_run = next(r for k, r in runs.items() if k[1] == L)["_pred"]
                item_draws[n_boot][L] = _stratified_indices(any_run["test_kinds"], n_boot, rng)
        sd = seed_draws[n_boot]
        # per-condition bootstrap differences, shape (n_boot,)
        per_cond = {}
        for c in complete:
            L = c[0]
            idx = item_draws[n_boot][L]
            pB = runs[("B_undilated", *c)]["_pred"]
            pC = runs[("C_dilated", *c)]["_pred"]
            y, kinds = pB["test_labels"][idx], pB["test_kinds"][idx]
            mB = batch_metric(ep, y, pB[ep_key].astype(float)[idx], kinds)
            mC = batch_metric(ep, y, pC[ep_key].astype(float)[idx], kinds)
            per_cond[c] = mC - mB
        strata = {}
        for L in lengths:
            for m in models:
                present = [s for s in seeds if (L, m, s) in per_cond]
                if not present:
                    continue
                cols = np.stack([per_cond[(L, m, s)] for s in present], 1)  # (n_boot, n_seeds)
                draw = sd if len(present) == len(seeds) else rng.integers(0, len(present), size=(n_boot, len(present)))
                strata[(L, m)] = np.take_along_axis(cols, draw, 1).mean(1)  # resample seeds
        overall = np.mean(np.stack(list(strata.values()), 1), 1)
        boot[ep] = {"per_condition": per_cond, "strata": strata, "overall": overall, "n_boot": n_boot}

    def ci(x):
        lo, hi = np.quantile(x, [alpha / 2, 1 - alpha / 2])
        return float(lo), float(hi)

    for row in paired:
        c = (row["length_bp"], row["model"], row["seed"])
        lo, hi = ci(boot[PRIMARY]["per_condition"][c])
        row["primary_diff_item_bootstrap_ci_low"], row["primary_diff_item_bootstrap_ci_high"] = lo, hi
    _write_csv(paired, results_dir / "paired_differences_epoch60.csv")

    summary_rows = []
    for ep in ENDPOINTS + ("loss", "val_loss", "train_loss"):
        groups = [((L, m), [c for c in complete if c[:2] == (L, m)]) for L in lengths for m in models]
        groups.append((("all", "all"), complete))
        for (L, m), conds in groups:
            if not conds:
                continue
            bvals = [r[f"B_{ep}"] for r in paired if (r["length_bp"], r["model"], r["seed"]) in conds]
            cvals = [r[f"C_{ep}"] for r in paired if (r["length_bp"], r["model"], r["seed"]) in conds]
            d = np.array(cvals) - np.array(bvals)
            row = {
                "endpoint": ep, "length_bp": L, "model": m, "n_pairs": len(conds),
                "B_mean": _mean_sd(bvals)[0], "B_sd": _mean_sd(bvals)[1],
                "C_mean": _mean_sd(cvals)[0], "C_sd": _mean_sd(cvals)[1],
                "diff_mean": float(d.mean()), "diff_sd": _mean_sd(d)[1],
                "diff_min": float(d.min()), "diff_max": float(d.max()),
                "n_C_better": int((d > 0).sum()), "n_tie": int((d == 0).sum()), "n_B_better": int((d < 0).sum()),
            }
            if ep in boot:
                dist = boot[ep]["overall"] if L == "all" else boot[ep]["strata"][(L, m)]
                row["ci_low"], row["ci_high"] = ci(dist)
                row["ci_method"] = f"crossed bootstrap (seeds x test items), {boot[ep]['n_boot']} reps"
            if L == "all":
                row["sign_flip_p_12_conditions"] = sign_flip_p(d)
                seed_level = [np.mean([d[i] for i, c in enumerate(conds) if c[2] == s]) for s in seeds]
                seed_level = [x for x in seed_level if np.isfinite(x)]
                row["seed_level_diffs"] = ";".join(f"{x:.4f}" for x in seed_level)
                row["sign_flip_p_3_seeds"] = sign_flip_p(np.array(seed_level))
            summary_rows.append(row)
    _write_csv(summary_rows, results_dir / "stratified_summary_epoch60.csv")

    # ---- 5. learning-curve / catch-up summaries (validation; test descriptive) -
    curve_rows = []
    for arch in ARCHS:
        for L in lengths:
            for m in models:
                for ep in config["checkpoint_epochs"]:
                    sel = [runs[(arch, L, m, s)] for s in seeds if (arch, L, m, s) in runs]
                    if not sel:
                        continue
                    h = [r["history"][ep - 1] for r in sel]
                    t = [r["test"][str(ep)]["forward"] for r in sel]
                    curve_rows.append({
                        "architecture": arch, "length_bp": L, "model": m, "epoch": ep,
                        "updates": h[0]["optimizer_updates"],
                        "val_acc_bad_spacing_mean": np.mean([x["val_acc_bad_spacing"] for x in h]),
                        "val_accuracy_mean": np.mean([x["val_accuracy"] for x in h]),
                        "val_roc_auc_mean": np.mean([x["val_roc_auc"] for x in h]),
                        "val_loss_mean": np.mean([x["val_loss"] for x in h]),
                        "train_loss_mean": np.mean([x["train_loss"] for x in h]),
                        "train_eval_acc_bad_spacing_mean": np.mean([x["train_eval_acc_bad_spacing"] for x in h]),
                        "test_acc_bad_spacing_mean_DESCRIPTIVE": np.mean([x["acc_bad_spacing"] for x in t]),
                        "test_accuracy_mean_DESCRIPTIVE": np.mean([x["accuracy"] for x in t]),
                    })
    _write_csv(curve_rows, results_dir / "checkpoint_trajectory_summary.csv")

    catch_up = []
    for (arch, L, m, s), r in sorted(runs.items()):
        vb = np.array([h["val_acc_bad_spacing"] for h in r["history"]])
        epochs = np.arange(1, len(vb) + 1)
        late = epochs > len(vb) - 20
        slope = float(np.polyfit(epochs[late], vb[late], 1)[0]) if late.sum() > 2 else float("nan")
        catch_up.append({
            "architecture": arch, "length_bp": L, "model": m, "seed": s,
            "val_bad_spacing_ep10": float(vb[9]), "val_bad_spacing_ep60": float(vb[-1]),
            "val_bad_spacing_max": float(vb.max()), "val_bad_spacing_argmax_epoch": int(vb.argmax() + 1),
            "val_bad_spacing_slope_last20_per_epoch": slope,
            "train_eval_bad_spacing_ep60": r["history"][-1]["train_eval_acc_bad_spacing"],
            "train_eval_accuracy_ep60": r["history"][-1]["train_eval_accuracy"],
            "train_loss_ep60": r["history"][-1]["train_loss"],
            "val_loss_min": float(min(h["val_loss"] for h in r["history"])),
            "val_loss_argmin_epoch": int(np.argmin([h["val_loss"] for h in r["history"]]) + 1),
            "val_loss_ep60": r["history"][-1]["val_loss"],
        })
    _write_csv(catch_up, results_dir / "catch_up_validation.csv")

    # ---- 6. original (early stopping) vs fixed epoch -------------------------
    audit_path = results_dir / "original_audit.csv"
    orig_rows = []
    if audit_path.exists():
        audit = {(r["architecture"], int(r["length_bp"]), r["model"], int(r["seed"])): r for r in _read_csv(audit_path)}
        sub = {}
        for r in _read_csv(REPO_ROOT / "results" / "step_06a" / "negative_subtype_analysis.csv"):
            sub.setdefault((r["architecture"], int(r["length_bp"]), r["model"], int(r["seed"])), {})[r["negative_kind"]] = float(r["accuracy"])
        cls = {(r["architecture"], int(r["length_bp"]), r["model"], int(r["seed"])): r
               for r in _read_csv(REPO_ROOT / "results" / "step_06a" / "classification_metrics.csv")}
        for key, r in sorted(runs.items()):
            a = audit.get(key)
            if a is None:
                continue
            f = r["test"][str(E)]["forward"]
            orig_rows.append({
                "architecture": key[0], "length_bp": key[1], "model": key[2], "seed": key[3],
                "orig_epochs_completed": int(a["epochs_completed"]),
                "orig_best_epoch": int(a["best_val_epoch"]),
                "orig_early_stopped": a["early_stopped"],
                "orig_updates_completed": int(a["optimizer_updates_completed"]),
                "orig_updates_to_selected_checkpoint": int(a["optimizer_updates_to_best"]),
                "orig_test_accuracy": float(cls[key]["accuracy"]),
                "orig_test_roc_auc": float(cls[key]["roc_auc"]),
                "orig_test_acc_bad_spacing": sub[key]["bad_spacing"],
                "fixed_epochs": r["epochs_run"], "fixed_updates": r["n_updates"],
                "fixed_test_accuracy": f["accuracy"], "fixed_test_roc_auc": f["roc_auc"],
                "fixed_test_acc_bad_spacing": f["acc_bad_spacing"],
                "change_acc_bad_spacing": f["acc_bad_spacing"] - sub[key]["bad_spacing"],
                "change_accuracy": f["accuracy"] - float(cls[key]["accuracy"]),
            })
        _write_csv(orig_rows, results_dir / "original_vs_fixed.csv")

    # Original C-B gap (Step 6A) vs fixed C-B gap, same 12 conditions.
    gap_rows = []
    for ep_name, ok, fk in (("acc_bad_spacing", "orig_test_acc_bad_spacing", "fixed_test_acc_bad_spacing"),
                            ("accuracy", "orig_test_accuracy", "fixed_test_accuracy"),
                            ("roc_auc", "orig_test_roc_auc", "fixed_test_roc_auc")):
        idx = {(r["architecture"], r["length_bp"], r["model"], r["seed"]): r for r in orig_rows}
        od, fd = [], []
        for c in complete:
            if ("B_undilated", *c) in idx and ("C_dilated", *c) in idx:
                od.append(idx[("C_dilated", *c)][ok] - idx[("B_undilated", *c)][ok])
                fd.append(idx[("C_dilated", *c)][fk] - idx[("B_undilated", *c)][fk])
        if od:
            gap_rows.append({
                "endpoint": ep_name, "n_pairs": len(od),
                "orig_gap_mean": float(np.mean(od)), "orig_gap_sd": _mean_sd(od)[1],
                "fixed_gap_mean": float(np.mean(fd)), "fixed_gap_sd": _mean_sd(fd)[1],
                "change_in_gap": float(np.mean(fd) - np.mean(od)),
            })
    _write_csv(gap_rows, results_dir / "gap_original_vs_fixed.csv")

    out = {
        "n_runs_complete": len(runs),
        "n_pairs_complete": len(complete),
        "primary_epoch": E,
        "primary_endpoint": PRIMARY,
        "summary": summary_rows,
        "gap_original_vs_fixed": gap_rows,
        "matching_checks_all_pass": bool(checks) and all(
            c["initial_weights_identical"] and c["minibatch_order_identical"]
            and c["augmented_inputs_identical"] and c["updates_identical"] for c in checks
        ),
        "config": config,
    }
    (results_dir / "analysis_summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    if make_figures:
        from strandxai.step06a_fixed_epoch.figures import make_all

        make_all(results_dir, runs, config, orig_rows)
    print(f"[analyze] {len(runs)} runs, {len(complete)} complete pairs -> {results_dir}")
    for r in summary_rows:
        if r["endpoint"] in (PRIMARY, "accuracy") :
            print(f"  {r['endpoint']:16s} L{r['length_bp']} {r['model']:13s} B {r['B_mean']:.3f}±{r['B_sd']:.3f} "
                  f"C {r['C_mean']:.3f}±{r['C_sd']:.3f} diff {r['diff_mean']:+.3f} "
                  f"CI [{r.get('ci_low', float('nan')):+.3f},{r.get('ci_high', float('nan')):+.3f}] "
                  f"C>B {r['n_C_better']}/{r['n_pairs']}")
    return out
