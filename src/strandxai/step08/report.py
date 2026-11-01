"""Step 8 result files."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from strandxai.step05.report import paired_difference

__all__ = ["write_all"]
PRIMARY = "deletion_auc_normalised"


def _finite(values: Iterable[Any]) -> list[float]:
    out = []
    for v in values:
        if v is None:
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(f):
            out.append(f)
    return out


def _write_csv(rows: Sequence[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return path
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)
    return path


def write_all(results: dict[str, Any], out_dir: Path | str) -> dict[str, Path]:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    # ---------------- matched comparison ----------------
    classification, localization, faith = [], [], []
    for payload in results.get("matched", {}).get("runs", []):
        background, draw = payload["background"], payload["draw"]
        for run in payload.get("training", {}).get("results", []):
            m = run["metrics_forward"]
            classification.append({
                "background": background, "draw": draw, "model": run["model"],
                "seed": run["seed"], "n_records": payload["n_records"],
                "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                "roc_auc": m["roc_auc"],
                "rc_agreement_rate": run["rc_consistency"]["agreement_rate"],
                "rc_mean_abs_prob_diff": run["rc_consistency"]["mean_abs_prob_diff"]})
        for row in payload.get("attribution", {}).get("localization", []):
            if row.get("orientation") == "forward" and row.get("label") == 1:
                localization.append({"background": background, "draw": draw, **row})
        for row in payload.get("faithfulness", {}).get("rows", []):
            if row["population"] == "positive":
                faith.append({"background": background, "draw": draw, **row})

    written["matched_classification"] = _write_csv(
        classification, out_dir / "matched_classification.csv")

    # XAI localization: per background x method, averaged within draw then across
    loc_rows = []
    by_cell = defaultdict(lambda: defaultdict(list))
    for row in localization:
        by_cell[(row["background"], row["method"])][row["draw"]].append(
            row.get("precision_at_k"))
    for (background, method), draws in sorted(by_cell.items()):
        per_draw = [np.mean(_finite(v)) for v in draws.values() if _finite(v)]
        if not per_draw:
            continue
        loc_rows.append({
            "background": background, "method": method, "n_draws": len(per_draw),
            "precision_at_k_mean": float(np.mean(per_draw)),
            "precision_at_k_sd": float(np.std(per_draw, ddof=1)) if len(per_draw) > 1 else float("nan")})
    written["matched_xai_localization"] = _write_csv(
        loc_rows, out_dir / "matched_xai_localization.csv")

    # Does the Step 7 background-dependent reversal survive matching?
    reversal = []
    methods = sorted({r["method"] for r in loc_rows})
    for method in methods:
        real = next((r for r in loc_rows if r["background"] == "real" and r["method"] == method), None)
        synth = next((r for r in loc_rows if r["background"] == "synth" and r["method"] == method), None)
        if real and synth:
            reversal.append({
                "method": method,
                "real_precision": real["precision_at_k_mean"],
                "synth_precision": synth["precision_at_k_mean"],
                "difference_real_minus_synth": real["precision_at_k_mean"] - synth["precision_at_k_mean"]})
    for background in ("real", "synth"):
        cell = [r for r in loc_rows if r["background"] == background]
        if cell:
            best = max(cell, key=lambda r: r["precision_at_k_mean"])
            worst = min(cell, key=lambda r: r["precision_at_k_mean"])
            reversal.append({
                "method": f"__SUMMARY_{background}", "real_precision": best["precision_at_k_mean"],
                "synth_precision": worst["precision_at_k_mean"],
                "difference_real_minus_synth": best["precision_at_k_mean"] - worst["precision_at_k_mean"],
                "best_method": best["method"], "worst_method": worst["method"]})
    written["background_reversal"] = _write_csv(
        reversal, out_dir / "background_reversal.csv")

    # ---------------- evaluator rankings ----------------
    from strandxai.faithfulness.rankings import rank_methods, ranking_disagreement

    ranking_rows, disagreement, paired = [], [], []
    for background in sorted({r["background"] for r in faith}):
        by_operator = {}
        for operator in sorted({r["operator"] for r in faith if r["background"] == background}):
            per_method, scores = {}, {}
            for method in sorted({r["method"] for r in faith if r["background"] == background}):
                acc = defaultdict(list)
                for r in faith:
                    if (r["background"], r["operator"], r["method"]) != (background, operator, method):
                        continue
                    try:
                        v = float(r.get(PRIMARY))
                    except (TypeError, ValueError):
                        continue
                    if np.isfinite(v):
                        acc[r["record_id"]].append(v)
                if not acc:
                    continue
                per_method[method] = {k: float(np.mean(v)) for k, v in acc.items()}
                scores[method] = float(np.mean(list(per_method[method].values())))
            if not scores:
                continue
            ranks = rank_methods(scores, higher_is_better=False)
            by_operator[operator] = ranks
            for method, rank in ranks.items():
                ranking_rows.append({"background": background, "operator": operator,
                                     "method": method, "score": scores[method], "rank": rank})
            for a, b in combinations(sorted(per_method), 2):
                stats = paired_difference(per_method[a], per_method[b],
                                          n_resamples=2000, seed=808)
                paired.append({"background": background, "operator": operator,
                               "method_a": a, "method_b": b, **stats})
        for row in ranking_disagreement(by_operator):
            disagreement.append({"background": background, **row})
    written["matched_evaluator_rankings"] = _write_csv(
        ranking_rows, out_dir / "matched_evaluator_rankings.csv")
    written["matched_evaluator_disagreement"] = _write_csv(
        disagreement, out_dir / "matched_evaluator_disagreement.csv")
    written["matched_paired_comparisons"] = _write_csv(
        paired, out_dir / "matched_paired_comparisons.csv")

    if results.get("leakage"):
        written["leakage_rows"] = _write_csv(
            results["leakage"]["rows"], out_dir / "leakage_audit.csv")

    summary = {
        "step": 8,
        "falsification_verdict": results.get("falsification", {}).get("verdict"),
        "n_matched_runs": len(results.get("matched", {}).get("runs", [])),
        "n_classification_rows": len(classification),
        "n_faithfulness_rows": len(faith),
        "leakage_overall_fraction_placed": (
            results.get("leakage", {}).get("summary", {}).get("overall_fraction_placed")),
        "runtime_seconds": results.get("runtime_seconds"),
    }
    (out_dir / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2, default=float) + "\n")
    written["experiment_summary"] = out_dir / "experiment_summary.json"
    return written
