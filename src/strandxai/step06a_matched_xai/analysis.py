"""Analysis for Step 6A Matched XAI (numpy; runs after the GPU attribution stage).

Units, resampling and tests are fixed in ``configs/step06a_matched_xai.json``.
The primary comparison uses replicate 1, the 60-positive subset per length
(identical sequences for all 7 methods and both models), forward maps and
precision@16 against the combined motif A+B mask.
"""

from __future__ import annotations

import csv
import gzip
import itertools
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from strandxai.nn.experiment import REPO_ROOT
from strandxai.step06a_matched_xai.attribute import ARCHS, load_config, work_root
from strandxai.step06a_matched_xai.scoring import control_rows, score_array_file, verify_masks

METRICS = ("p16", "cov_a", "cov_b", "both_half", "both_any", "legacy_p8",
           "rc_p16", "strand_r", "strand_top16_overlap")
LENGTHS = (150, 300)
MODELS = ("standard", "rc_augmented")
SEEDS = (0, 1, 2)
LABEL = {"B_undilated": "B", "C_dilated": "C"}


# ------------------------------------------------------------------ io


def _write_csv(rows, path: Path, gz: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    opener = gzip.open if gz else open
    with opener(path, "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def _read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open() as fh:
        return list(csv.DictReader(fh))


def sign_flip_p(d) -> float:
    d = np.asarray(d, dtype=float)
    obs = abs(d.mean())
    signs = np.array(list(itertools.product((1, -1), repeat=len(d))))
    return float(np.mean(np.abs((signs * d).mean(1)) >= obs - 1e-12))


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


# ----------------------------------------------------------- scoring stage


def score_all(config, out_dir: Path, records_by_id: dict) -> list[dict]:
    """Per-sequence rows for every replicate/architecture/checkpoint/method."""
    rows: list[dict] = []
    for rep in config["replicates"]:
        for arch in ARCHS:
            for path in sorted((out_dir / f"replicate_{rep}" / arch / "arrays").glob("L*_seed*.npz")):
                stem = path.stem  # L150_standard_seed0
                L, rest = stem[1:].split("_", 1)
                model, seed = rest.rsplit("_seed", 1)
                for r in score_array_file(path, records_by_id):
                    rows.append({"replicate": rep, "architecture": arch, "length_bp": int(L),
                                 "model": model, "seed": int(seed), **r})
    return rows


def duplicate_check(config, out_dir: Path) -> list[dict]:
    """saliency_signed vs input_x_gradient arrays, per checkpoint."""
    out = []
    for rep in config["replicates"]:
        for arch in ARCHS:
            for path in sorted((out_dir / f"replicate_{rep}" / arch / "arrays").glob("L*_seed*.npz")):
                a = np.load(path)
                for orient in ("forward", "rc_aligned"):
                    s = a[f"saliency_signed__{orient}"].astype(np.float64)
                    x = a[f"input_x_gradient__{orient}"].astype(np.float64)
                    out.append({"replicate": rep, "architecture": arch, "checkpoint": path.stem,
                                "orientation": orient, "max_abs_diff": float(np.abs(s - x).max()),
                                "max_abs_value": float(np.abs(s).max())})
    return out


# ---------------------------------------------------------------- bootstrap


class Crossed:
    """Crossed bootstrap over seeds (shared) and items (one draw per length)."""

    def __init__(self, item_ids: dict[int, list[str]], n_boot: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.n_boot = n_boot
        self.seed_draw = rng.integers(0, len(SEEDS), size=(n_boot, len(SEEDS)))
        self.item_draw = {L: rng.integers(0, len(ids), size=(n_boot, len(ids))) for L, ids in item_ids.items()}
        self.item_ids = item_ids

    def stratum_means(self, per_cond: dict[tuple, np.ndarray]) -> dict[tuple, np.ndarray]:
        """per_cond[(stratum..., L, seed)] -> item vector (aligned to item_ids[L]).
        Returns bootstrap distribution of the seed-mean of item-means per stratum."""
        strata = defaultdict(dict)
        for key, vec in per_cond.items():
            *stratum, L, seed = key
            boot = np.nanmean(vec[self.item_draw[L]], axis=1)  # (n_boot,)
            strata[(*stratum, L)][seed] = boot
        out = {}
        for s, by_seed in strata.items():
            cols = np.stack([by_seed[x] for x in SEEDS], 1)
            out[s] = np.take_along_axis(cols, self.seed_draw, 1).mean(1)
        return out


def _ci(x, level=0.95):
    a = (1 - level) / 2
    lo, hi = np.nanquantile(x, [a, 1 - a])
    return float(lo), float(hi)


# ------------------------------------------------------------------ analysis


def run_analysis(results_dir: Path | None = None, *, out_dir: Path | None = None,
                 config_path=None, n_boot: int | None = None, make_figures: bool = True) -> dict:
    from strandxai.nn.dataset import load_records
    from strandxai.step05.pipeline import data_dir_for

    config = load_config(config_path)
    results_dir = Path(results_dir or REPO_ROOT / "results" / "step_06a_matched_xai")
    results_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(out_dir or work_root())
    st = config["statistics"]
    n_boot = int(n_boot or st["n_bootstrap"])
    distinct = list(config["distinct_methods"])
    margin = float(st["practical_equivalence_margin"])

    records = load_records(data_dir_for(config["benchmark"]))
    by_id = {r.record_id: r for r in records}
    test_pos = {L: sorted([r for r in records if r.split == "test" and r.label == 1 and r.length == L],
                          key=lambda r: r.record_id) for L in LENGTHS}
    subset_ids = {L: [r.record_id for r in test_pos[L][:60]] for L in LENGTHS}
    full_ids = {L: [r.record_id for r in test_pos[L]] for L in LENGTHS}
    summary: dict[str, Any] = {}

    # ---- 0. verification ---------------------------------------------------
    mask_checks = {str(L): verify_masks(test_pos[L]) for L in LENGTHS}
    att = {}
    for rep in config["replicates"]:
        for arch in ARCHS:
            p = out_dir / f"replicate_{rep}" / arch / "attribution_summary.json"
            if p.exists():
                att[(rep, arch)] = json.loads(p.read_text())
    for (rep, arch), a in att.items():
        stored = a["sampling"]["positive_subset_ids"]
        assert all(stored[str(L)] == subset_ids[L] for L in LENGTHS), "subset ids differ from the pipeline's"
    verification = {
        "mask_checks": mask_checks,
        "checkpoints_verified": {f"{r}/{a}": all(c["all_ok"] for c in v["checkpoint_checks"]) for (r, a), v in att.items()},
        "pipeline_sha_verified": {f"{r}/{a}": all(c["matches"] for c in v["pipeline_checkpoint_verification"]) for (r, a), v in att.items()},
        "classification_reproduced": {f"{r}/{a}": all(c["reproduces"] for c in v["classification_reproduction"]) for (r, a), v in att.items()},
        "max_abs_prob_diff": max((c["max_abs_prob_diff"] for v in att.values() for c in v["classification_reproduction"]), default=None),
        "methods_available": {f"{r}/{a}": sorted(k for k, m in v["method_availability"].items() if m.get("available")) for (r, a), v in att.items()},
    }
    _write_csv([c for v in att.values() for c in v["classification_reproduction"]], results_dir / "classification_reproduction.csv")
    _write_csv([c for v in att.values() for c in v["checkpoint_checks"]], results_dir / "checkpoint_verification.csv")

    # ---- 1. score -------------------------------------------------------------
    rows = score_all(config, out_dir, by_id)
    _write_csv(rows, out_dir / "per_sequence_scores.csv.gz", gz=True)
    dup = duplicate_check(config, out_dir)
    _write_csv(dup, results_dir / "duplicate_method_check.csv")
    verification["signed_saliency_equals_input_x_gradient_max_abs_diff"] = max(d["max_abs_diff"] for d in dup)

    # index: (rep, arch, L, model, seed, method) -> {record_id: row}
    idx: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        idx[(r["replicate"], r["architecture"], r["length_bp"], r["model"], r["seed"], r["method"])][r["record_id"]] = r

    # Cross-check: independent scorer vs the pipeline's own precision@16.
    xcheck = []
    for (rep, arch), a in att.items():
        for p in a["pipeline_localization_means"]:
            if p["orientation"] != "forward":
                continue
            key = (rep, arch, int(p["length_bp"]), p["model"], int(p["seed"]), p["method"])
            ids = [i for i in idx[key] if (i in set(subset_ids[key[2]])) == bool(p["in_paired_subset"])]
            mine = float(np.mean([idx[key][i]["p16"] for i in ids]))
            xcheck.append({"replicate": rep, "architecture": arch, "key": str(key[2:]), "in_subset": p["in_paired_subset"],
                           "pipeline": p["precision_at_k_mean"], "independent": mine,
                           "abs_diff": abs(mine - p["precision_at_k_mean"])})
    _write_csv(xcheck, results_dir / "scorer_crosscheck.csv")
    verification["scorer_vs_pipeline_max_abs_diff"] = max((x["abs_diff"] for x in xcheck), default=None)

    # ---- 2. classification per run (from the fixed-epoch records) ----------
    clf = {}
    for rep, spec in config["replicates"].items():
        for path in (REPO_ROOT / spec["fixed_epoch_results"] / "runs").glob("*.json"):
            run = json.loads(path.read_text())
            f = run["test"]["60"]["forward"]
            clf[(rep, run["architecture"], run["length"], run["model"], run["seed"])] = {
                "bad_spacing_acc": f["acc_bad_spacing"], "accuracy": f["accuracy"], "roc_auc": f["roc_auc"]}

    # ---- 3. per-run summaries (all sets) -----------------------------------
    methods_all = sorted({k[5] for k in idx})

    def item_vec(key, ids, metric):
        d = idx.get(key, {})
        return np.array([d[i][metric] if i in d else np.nan for i in ids], dtype=float)

    run_rows = []
    for key in sorted(idx):
        rep, arch, L, model, seed, method = key
        d = idx[key]
        sets = {"primary_subset60": subset_ids[L], "full150": full_ids[L] if method != "in_silico_mutagenesis" else None,
                "correct_only_subset60": [i for i in subset_ids[L] if i in d and d[i]["correct_forward"]]}
        partner = ("C_dilated" if arch == "B_undilated" else "B_undilated")
        dp = idx.get((rep, partner, L, model, seed, method), {})
        sets["jointly_correct_subset60"] = [i for i in subset_ids[L] if i in d and i in dp
                                            and d[i]["correct_forward"] and dp[i]["correct_forward"]]
        for set_name, ids in sets.items():
            if not ids or not all(i in d for i in ids):
                continue
            row = {"replicate": rep, "architecture": arch, "length_bp": L, "model": model, "seed": seed,
                   "method": method, "example_set": set_name, "n": len(ids),
                   **{m: float(np.nanmean([d[i][m] for i in ids])) for m in METRICS},
                   **{f"clf_{k}": v for k, v in clf.get((rep, arch, L, model, seed), {}).items()}}
            run_rows.append(row)
    # controls (model-free; same per length for every run)
    ctrl = []
    g = test_pos[150][0].generation
    for L in LENGTHS:
        for set_name, recs in (("primary_subset60", test_pos[L][:60]), ("full150", test_pos[L])):
            cr = control_rows(recs, g["motif_a"], g["motif_b"], seed=int(st["bootstrap_seed"]))
            by = defaultdict(list)
            for r in cr:
                by[r["method"]].append(r)
            for m, rs in by.items():
                ctrl.append({"length_bp": L, "example_set": set_name, "method": m, "n": len(rs),
                             **{k: float(np.mean([r[k] for r in rs])) for k in ("p16", "cov_a", "cov_b", "both_half", "both_any", "legacy_p8")}})
            ctrl.append({"length_bp": L, "example_set": set_name, "method": "control_random_closed_form",
                         "n": len(recs), "p16": 16 / L, "legacy_p8": 8 / L})
    _write_csv(run_rows, results_dir / "per_run_localization.csv")
    _write_csv(ctrl, results_dir / "controls.csv")

    # ---- 4. primary paired statistics ---------------------------------------
    boot = Crossed(subset_ids, n_boot, int(st["bootstrap_seed"]))
    boot_full = Crossed(full_ids, max(2000, n_boot // 5), int(st["bootstrap_seed"]) + 1)

    def paired_table(rep: str, metric: str, ids_by_L: dict, bt: Crossed, methods: list[str], set_name: str):
        out, dists, pvals = [], {}, {}
        for method in methods + ["MEAN_OVER_DISTINCT_METHODS"]:
            per_cond, vals = {}, defaultdict(dict)
            for L in LENGTHS:
                for model in MODELS:
                    for seed in SEEDS:
                        def vec(arch):
                            if method == "MEAN_OVER_DISTINCT_METHODS":
                                return np.nanmean(np.stack([item_vec((rep, arch, L, model, seed, m), ids_by_L[L], metric)
                                                            for m in distinct if not (set_name == "full150" and m == "in_silico_mutagenesis")]), 0)
                            return item_vec((rep, arch, L, model, seed, method), ids_by_L[L], metric)
                        vb, vc = vec("B_undilated"), vec("C_dilated")
                        if np.all(np.isnan(vb)) or np.all(np.isnan(vc)):
                            continue
                        per_cond[(model, L, seed)] = vc - vb
                        vals["B"][(model, L, seed)] = float(np.nanmean(vb))
                        vals["C"][(model, L, seed)] = float(np.nanmean(vc))
            if len(per_cond) != 12:
                continue
            strata = bt.stratum_means(per_cond)
            overall = np.mean(np.stack(list(strata.values()), 1), 1)
            dists[method] = (strata, overall)
            d12 = np.array([vals["C"][k] - vals["B"][k] for k in sorted(per_cond)])
            seed_level = [np.mean([vals["C"][k] - vals["B"][k] for k in per_cond if k[2] == s]) for s in SEEDS]
            pvals[method] = sign_flip_p(d12)
            for (model, L), dist in list(strata.items()) + [(("all", "all"), overall)]:
                keys = [k for k in per_cond if (model == "all" or (k[0] == model and k[1] == L))]
                b = np.array([vals["B"][k] for k in keys])
                c = np.array([vals["C"][k] for k in keys])
                lo, hi = _ci(dist, st["ci_level"])
                verdict = ("C higher" if lo > 0 else "B higher" if hi < 0 else
                           ("practically equivalent (CI within ±%.2f)" % margin) if (lo > -margin and hi < margin)
                           else "inconclusive")
                out.append({
                    "replicate": rep, "example_set": set_name, "metric": metric, "method": method,
                    "length_bp": L, "model": model, "n_pairs": len(keys),
                    "B_mean": float(b.mean()), "B_sd": float(b.std(ddof=1)),
                    "C_mean": float(c.mean()), "C_sd": float(c.std(ddof=1)),
                    "diff_mean": float((c - b).mean()), "ci_low": lo, "ci_high": hi,
                    "n_C_higher": int((c > b).sum()), "n_tie": int((c == b).sum()),
                    "verdict": verdict,
                    **({"sign_flip_p_12": pvals[method], "seed_level_diffs": ";".join(f"{x:.4f}" for x in seed_level),
                        "sign_flip_p_3_seeds": sign_flip_p(seed_level)} if model == "all" else {}),
                })
        adj = holm({m: p for m, p in pvals.items() if m in distinct})
        for r in out:
            if r["model"] == "all" and r["method"] in adj:
                r["holm_p_12"] = adj[r["method"]]
        return out, dists

    tables = []
    dists_primary = {}
    for rep in config["replicates"]:
        for metric in ("p16", "cov_a", "cov_b", "both_half", "both_any", "legacy_p8", "strand_r", "rc_p16"):
            t, d = paired_table(rep, metric, subset_ids, boot, distinct, "primary_subset60")
            tables += t
            if rep == "1":
                dists_primary[metric] = d
        grad = [m for m in distinct if m != "in_silico_mutagenesis"]
        t, _ = paired_table(rep, "p16", full_ids, boot_full, grad, "full150")
        tables += t
    _write_csv(tables, results_dir / "paired_B_vs_C.csv")

    # ---- 5. rankings and spread (P@16 vs legacy P@8) ------------------------
    rank_rows, spread_rows = [], []
    for rep in config["replicates"]:
        for metric in ("p16", "legacy_p8"):
            for arch in ARCHS:
                means = {}
                per_cond_rank = defaultdict(list)
                for m in distinct:
                    v = [r[metric] for r in run_rows if r["replicate"] == rep and r["architecture"] == arch
                         and r["method"] == m and r["example_set"] == "primary_subset60"]
                    means[m] = float(np.mean(v))
                for L in LENGTHS:
                    for model in MODELS:
                        for seed in SEEDS:
                            vals = {m: next(r[metric] for r in run_rows if r["replicate"] == rep and r["architecture"] == arch
                                            and r["method"] == m and r["example_set"] == "primary_subset60"
                                            and r["length_bp"] == L and r["model"] == model and r["seed"] == seed)
                                    for m in distinct}
                            order = sorted(vals, key=lambda k: -vals[k])
                            for m in distinct:
                                per_cond_rank[m].append(order.index(m) + 1)
                order = sorted(means, key=lambda k: -means[k])
                for m in distinct:
                    rank_rows.append({"replicate": rep, "metric": metric, "architecture": arch, "method": m,
                                      "mean": means[m], "rank_of_mean": order.index(m) + 1,
                                      "mean_rank_over_12": float(np.mean(per_cond_rank[m])),
                                      "n_times_first": int(sum(x == 1 for x in per_cond_rank[m]))})
                spread_rows.append({"replicate": rep, "metric": metric, "architecture": arch,
                                    "spread_max_minus_min": max(means.values()) - min(means.values()),
                                    "best": order[0], "worst": order[-1], "mean_over_methods": float(np.mean(list(means.values())))})
    # bootstrap of the spread difference C - B (primary replicate)
    for metric in ("p16", "legacy_p8"):
        d = dists_primary[metric]
        # recompute absolute (not difference) bootstrap means per method per arch
        abs_boot = {}
        for arch in ARCHS:
            M = []
            for m in distinct:
                per_cond = {(model, L, seed): item_vec(("1", arch, L, model, seed, m), subset_ids[L], metric)
                            for L in LENGTHS for model in MODELS for seed in SEEDS}
                strata = boot.stratum_means(per_cond)
                M.append(np.mean(np.stack(list(strata.values()), 1), 1))
            M = np.stack(M, 0)
            abs_boot[arch] = M.max(0) - M.min(0)
        diff = abs_boot["C_dilated"] - abs_boot["B_undilated"]
        lo, hi = _ci(diff, st["ci_level"])
        spread_rows.append({"replicate": "1", "metric": metric, "architecture": "C_minus_B",
                            "spread_max_minus_min": float(np.mean(diff)), "ci_low": lo, "ci_high": hi})
    _write_csv(rank_rows, results_dir / "method_rankings.csv")
    _write_csv(spread_rows, results_dir / "method_spread.csv")

    # ---- 6. Q-B/C: classification vs localization, per run --------------------
    rel = []
    for rep in config["replicates"]:
        for m in distinct + ["MEAN"]:
            pts = []
            for arch in ARCHS:
                for L in LENGTHS:
                    for model in MODELS:
                        for seed in SEEDS:
                            if m == "MEAN":
                                v = np.mean([r["p16"] for r in run_rows if r["replicate"] == rep and r["architecture"] == arch
                                             and r["length_bp"] == L and r["model"] == model and r["seed"] == seed
                                             and r["example_set"] == "primary_subset60" and r["method"] in distinct])
                            else:
                                v = next(r["p16"] for r in run_rows if r["replicate"] == rep and r["architecture"] == arch
                                         and r["length_bp"] == L and r["model"] == model and r["seed"] == seed
                                         and r["example_set"] == "primary_subset60" and r["method"] == m)
                            pts.append((arch, clf[(rep, arch, L, model, seed)]["bad_spacing_acc"], v))
            from scipy.stats import spearmanr

            def rho(sel):
                x = [p[1] for p in sel]
                y = [p[2] for p in sel]
                return float(spearmanr(x, y).statistic) if len(set(y)) > 1 else float("nan")
            rel.append({"replicate": rep, "method": m,
                        "spearman_all_24": rho(pts),
                        "spearman_within_B_12": rho([p for p in pts if p[0] == "B_undilated"]),
                        "spearman_within_C_12": rho([p for p in pts if p[0] == "C_dilated"])})
    _write_csv(rel, results_dir / "classification_vs_localization.csv")

    # ---- 7. Q-D: RC augmentation (rc - standard), within architecture ---------
    aug_rows = []
    bt = boot
    for rep in config["replicates"]:
        for metric in ("p16", "strand_r", "strand_top16_overlap", "rc_p16"):
            for arch in ARCHS:
                for method in distinct + ["MEAN"]:
                    per_cond, s_vals, r_vals = {}, {}, {}
                    for L in LENGTHS:
                        for seed in SEEDS:
                            def v(model):
                                if method == "MEAN":
                                    return np.nanmean(np.stack([item_vec((rep, arch, L, model, seed, m), subset_ids[L], metric) for m in distinct]), 0)
                                return item_vec((rep, arch, L, model, seed, method), subset_ids[L], metric)
                            vs, vr = v("standard"), v("rc_augmented")
                            per_cond[("x", L, seed)] = vr - vs
                            s_vals[(L, seed)] = float(np.nanmean(vs))
                            r_vals[(L, seed)] = float(np.nanmean(vr))
                    strata = bt.stratum_means(per_cond)
                    overall = np.mean(np.stack(list(strata.values()), 1), 1)
                    lo, hi = _ci(overall, st["ci_level"])
                    d6 = np.array([r_vals[k] - s_vals[k] for k in sorted(s_vals)])
                    aug_rows.append({"replicate": rep, "metric": metric, "architecture": arch, "method": method,
                                     "standard_mean": float(np.mean(list(s_vals.values()))),
                                     "standard_sd": float(np.std(list(s_vals.values()), ddof=1)),
                                     "rc_aug_mean": float(np.mean(list(r_vals.values()))),
                                     "rc_aug_sd": float(np.std(list(r_vals.values()), ddof=1)),
                                     "diff_rc_minus_standard": float(d6.mean()), "ci_low": lo, "ci_high": hi,
                                     "n_rc_higher_of_6": int((d6 > 0).sum()), "sign_flip_p_6": sign_flip_p(d6)})
    _write_csv(aug_rows, results_dir / "rc_augmentation_effect.csv")

    # ---- 8. Q-E: legacy scoring reproduced on the ORIGINAL Step 6A arrays ------
    legacy_rows = legacy_reproduction(by_id)
    _write_csv(legacy_rows, results_dir / "legacy_step06a_reproduction.csv")

    # ---- 9. Q-F: replicate agreement --------------------------------------------
    rep_rows = []
    for arch in ARCHS:
        for m in methods_all:
            for L in LENGTHS:
                for model in MODELS:
                    for seed in SEEDS:
                        a = item_vec(("1", arch, L, model, seed, m), subset_ids[L], "p16")
                        b = item_vec(("2", arch, L, model, seed, m), subset_ids[L], "p16")
                        if np.all(np.isnan(a)) or np.all(np.isnan(b)):
                            continue
                        rep_rows.append({"architecture": arch, "method": m, "length_bp": L, "model": model, "seed": seed,
                                         "rep1_p16": float(np.nanmean(a)), "rep2_p16": float(np.nanmean(b)),
                                         "identical_per_sequence": bool(np.array_equal(a, b))})
    _write_csv(rep_rows, results_dir / "replicate_agreement.csv")

    # ---- 10. preliminary CPU (review) vs cluster, full set, gradient methods ----
    prelim = []
    for arch, tag in (("B_undilated", "B"), ("C_dilated", "C")):
        p = REPO_ROOT / "review" / "2026-12_localization_and_strand_fixes" / "results" / f"standard_loc_both_masks_6a_{tag}.csv"
        if not p.exists():
            continue
        rows_p = [r for r in _read_csv(p) if r["map"].endswith("__forward")]
        by_m = defaultdict(list)
        for r in rows_p:
            by_m[r["map"].split("__")[0]].append(float(r["p16_combined"]))
        for m, v in sorted(by_m.items()):
            now = [r["p16"] for r in run_rows if r["replicate"] == "1" and r["architecture"] == arch
                   and r["method"] == m and r["example_set"] == "full150"]
            prelim.append({"architecture": arch, "method": m,
                           "preliminary_cpu_early_stopped_p16": float(np.mean(v)), "n_ckpt_prelim": len(v),
                           "fixed_epoch_cluster_p16": float(np.mean(now)) if now else float("nan"), "n_ckpt_now": len(now)})
    _write_csv(prelim, results_dir / "preliminary_cpu_comparison.csv")

    summary.update({"verification": verification, "n_sequence_rows": len(rows),
                    "n_bootstrap": n_boot, "config": config})
    (results_dir / "analysis_summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    if make_figures:
        from strandxai.step06a_matched_xai.figures import make_all

        make_all(results_dir, out_dir, config, run_rows, rank_rows, aug_rows, ctrl, clf, subset_ids, by_id)
    _print_headline(tables, spread_rows, verification)
    return summary


def legacy_reproduction(by_id) -> list[dict]:
    """Motif-A@8 on Step 6A's original arrays vs the committed xai_localization.csv;
    also precision@16 on the same arrays (original checkpoints, corrected scoring)."""
    import os

    work = Path(os.environ.get("WORK", "")) / "strandxai" / "outputs" / "step_06a"
    committed = {}
    for r in _read_csv(REPO_ROOT / "results" / "step_06a" / "xai_localization.csv"):
        if r["architecture"] in ARCHS and not r.get("orientation"):
            committed[(r["architecture"], int(r["length_bp"]), r["model"], r["method"])] = float(r["precision_at_k_mean"])
    out = []
    agg = defaultdict(lambda: defaultdict(list))
    for arch in ARCHS:
        for path in sorted((work / arch / "attributions").glob("L*_seed*.npz")):
            L = int(path.stem[1:].split("_", 1)[0])
            if L not in LENGTHS:
                continue
            model = "rc_augmented" if "rc_augmented" in path.stem else "standard"
            for r in score_array_file(path, by_id):
                agg[(arch, L, model, r["method"])]["legacy_p8"].append(r["legacy_p8"])
                agg[(arch, L, model, r["method"])]["p16"].append(r["p16"])
    for key, v in sorted(agg.items()):
        c = committed.get(key)
        mine = float(np.mean(v["legacy_p8"]))
        out.append({"architecture": key[0], "length_bp": key[1], "model": key[2], "method": key[3],
                    "n_rows": len(v["legacy_p8"]), "legacy_p8_recomputed": mine, "legacy_p8_committed": c,
                    "abs_diff": abs(mine - c) if c is not None else None,
                    "original_ckpt_p16_corrected": float(np.mean(v["p16"]))})
    return out


def _print_headline(tables, spread_rows, verification):
    print("[6a-xai] verification:", json.dumps({k: v for k, v in verification.items() if k != "mask_checks"}, default=str)[:1200])
    for r in tables:
        if r["replicate"] == "1" and r["metric"] == "p16" and r["model"] == "all" and r["example_set"] == "primary_subset60":
            print(f"  P@16 {r['method']:30s} B {r['B_mean']:.3f} C {r['C_mean']:.3f} C-B {r['diff_mean']:+.3f} "
                  f"[{r['ci_low']:+.3f},{r['ci_high']:+.3f}] C>B {r['n_C_higher']}/12 p12 {r.get('sign_flip_p_12', float('nan')):.4f} "
                  f"{r['verdict']}")
    for r in spread_rows:
        print("  spread", r)
