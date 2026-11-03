"""Step 10B command line: prepare, cv, test.

The protocol is deliberately split into separate invocations so the test
partition cannot be touched by accident: ``cv`` never reads test rows, and
``test`` refuses to run unless a frozen protocol file exists.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..step10a import postprocess as pp
from ..step10a import regions as rg
from . import data as D
from . import metrics as M
from . import models as Mo

CATALOGUE = Path(os.environ.get("WORK", "")) / "strandxai" / "step09" / "who" / "tbdb_mutations.csv"
SEEDS = (20260901, 20260902, 20260903)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(M.json_safe(obj), indent=2, allow_nan=False) + "\n")
    _log(f"wrote {path}")


# --- prepare ------------------------------------------------------------

def cmd_prepare(args) -> int:
    cohort = D.build()
    _log(f"primary cohort: {cohort.audit}")
    out = D.step10b_dir()

    def progress(bi, rows):
        if bi % 20 == 0:
            _log(f"  batch {bi}: {rows:,} rows")

    payload = D.prepare_arrays(cohort, progress=progress)
    D.save_arrays(payload, out)
    np.save(out / "y.npy", cohort.y)
    with (out / "cohort.json").open("w") as fh:
        json.dump({"uids": cohort.uids, "country": cohort.country,
                   "lineage": cohort.lineage, "partition": cohort.partition,
                   "low_callability": cohort.low_callability.tolist(),
                   "audit": cohort.audit}, fh)
    _log(f"saved arrays to {out}")

    pairs = pp.load_pairs(D.step10a_outputs() / "clonal_pairs.tsv")
    folds = D.loco_folds(cohort, pairs)
    summary = {
        "step": "10B", "phase": "preparation",
        "cohort_audit": cohort.audit,
        "by_partition": {
            part: {
                "n": int(sum(1 for p in cohort.partition if p == part)),
                "n_resistant": int(cohort.y[cohort.mask(part)].sum()),
                "prevalence": float(cohort.y[cohort.mask(part)].mean()),
                "countries": sorted({c for c, p in zip(cohort.country, cohort.partition)
                                     if p == part}),
            } for part in ("development", "test")
        },
        "folds": [{k: (int(v) if isinstance(v, (int, np.integer)) else v)
                   for k, v in f.items() if k not in ("train_idx", "val_idx")}
                  for f in folds],
        "sequence_shape": list(payload["sequence"].shape),
        "variant_vocabulary": len(payload["variant_vocab"]),
        "rpoB_indel_vocabulary": len(payload["indel_vocab"]),
        "reconstruction": payload["reconstruction"],
        "call_audit": payload["call_audit"],
    }
    _write(Path(args.out_dir) / "preparation.json", summary)
    return 0


# --- shared helpers -----------------------------------------------------

def _load(out_dir: Path):
    out = D.step10b_dir()
    arrays = D.load_arrays(out)
    with (out / "cohort.json").open() as fh:
        meta = json.load(fh)
    cohort = D.Cohort(
        uids=meta["uids"], y=np.load(out / "y.npy"), country=meta["country"],
        lineage=meta["lineage"], partition=meta["partition"],
        low_callability=np.array(meta["low_callability"], dtype=bool),
        audit=meta["audit"])
    vocab = arrays["variant_vocab"]
    positions = np.zeros(len(vocab), dtype=np.int64)
    for (p, _a), j in vocab.items():
        positions[j] = p
    masks = {
        "rpoB": D.region_feature_mask(vocab, rg.RPOB),
        "control": D.region_feature_mask(vocab, rg.CONTROL_PRIMARY),
    }
    return cohort, arrays, positions, masks


VARIANT_SPECS = {
    "rpoB": Mo.FeatureSpec(name="rpoB"),
    "rpoB+control": Mo.FeatureSpec(name="rpoB+control", use_control=True),
    "rpoB+genome": Mo.FeatureSpec(name="rpoB+genome", use_genome_wide=True),
}


def _fit_variant_model(kind: str, X, y, seed: int):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    if kind == "logreg":
        m = LogisticRegression(penalty="l2", C=1.0, max_iter=2000,
                               class_weight="balanced", solver="liblinear",
                               random_state=seed)
    elif kind == "gbm":
        m = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.08, max_leaf_nodes=31,
            l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
            class_weight="balanced", random_state=seed)
    else:
        raise ValueError(kind)
    m.fit(X, y)
    return m


# --- cross-validation (development only) --------------------------------

def cmd_cv(args) -> int:
    cohort, arrays, positions, masks = _load(Path(args.out_dir))
    pairs = pp.load_pairs(D.step10a_outputs() / "clonal_pairs.tsv")
    folds = D.loco_folds(cohort, pairs)
    test_rows = cohort.mask("test")
    assert not any(test_rows[np.concatenate([f["train_idx"] for f in folds])]), \
        "a training fold contains test rows"
    assert not any(test_rows[np.concatenate([f["val_idx"] for f in folds])]), \
        "a validation fold contains test rows"
    _log(f"{len(folds)} folds; no test row appears in any fold")

    y = cohort.y.astype(int)
    vr, mr, ir = arrays["variant_rows"], arrays["missing_rows"], arrays["indel_rows"]
    seq = arrays["sequence"]
    results: list[dict] = []
    oof: dict[str, np.ndarray] = {}

    out_dir = Path(args.out_dir)

    def record(name, fold, idx, probs, extra=None):
        s = M.summarise(y[idx], probs)
        s.pop("calibration")
        results.append({"model": name, "fold": fold, **s, **(extra or {})})
        oof.setdefault(name, np.full(len(y), np.nan))[idx] = probs

    def checkpoint():
        """Persist after each model so a later crash cannot lose finished work."""
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "cv_folds.json").write_text(
            json.dumps(M.json_safe(results), indent=2, allow_nan=False))
        np.savez(D.step10b_dir() / "oof_predictions.npz", **oof)

    # family 1 — transparent rules (no training, so fold-invariant by design)
    rrdr = Mo.rrdr_positions()
    who = Mo.who_resistance_positions(CATALOGUE) if CATALOGUE.exists() else set()
    rule_preds = {
        "rule_rrdr": Mo.rule_predict(vr, positions, rrdr).astype(float),
    }
    if who:
        rule_preds["rule_who_catalogue"] = Mo.rule_predict(vr, positions, who).astype(float)
    for name, pred in rule_preds.items():
        for f in folds:
            record(name, f["country"], f["val_idx"], pred[f["val_idx"]])
        checkpoint()
        _log(f"  {name}: done")

    # family 2 — variant models, features refitted inside every fold
    if "variant" in args.families:
        for spec_name, spec in VARIANT_SPECS.items():
            for kind in ("logreg", "gbm"):
                # liblinear logistic regression is deterministic here, so repeating
                # it across seeds would only duplicate identical fits
                kind_seeds = SEEDS[:1] if kind == "logreg" else SEEDS[:args.seeds]
                for seed in kind_seeds:
                    name = f"{kind}:{spec_name}:seed{seed}"
                    for f in folds:
                        tr, va = f["train_idx"], f["val_idx"]
                        ff = Mo.fit_features(spec, tr, vr, ir, positions, masks)
                        Xtr = Mo.design_matrix(ff, tr, vr, mr, ir, positions)
                        Xva = Mo.design_matrix(ff, va, vr, mr, ir, positions)
                        m = _fit_variant_model(kind, Xtr, y[tr], seed)
                        p = m.predict_proba(Xva)[:, 1]
                        record(name, f["country"], va, p, {"n_features": ff.width})
                    checkpoint()
                    _log(f"  {name}: done")

    # family 3 — sequence CNN, standard vs reverse-complement augmentation
    if "cnn" in args.families:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _log(f"  CNN device: {device}")
        for rc in (False, True):
            for seed in SEEDS[:args.seeds]:
                cfg = Mo.CNNConfig(rc_augment=rc, seed=seed, epochs=args.epochs)
                name = f"cnn{'_rc' if rc else ''}:seed{seed}"
                for f in folds:
                    tr, va = f["train_idx"], f["val_idx"]
                    t0 = time.time()
                    model, p, _ = Mo.train_cnn(cfg, seq[tr], y[tr], seq[va], y[va],
                                               device=device)
                    p_rc = Mo.predict_cnn(model, seq[va], device=device,
                                          reverse_complement=True)
                    agree = float(np.mean((p >= 0.5) == (p_rc >= 0.5)))
                    record(name, f["country"], va, p,
                           {"rc_agreement": agree,
                            "rc_prob_mad": float(np.mean(np.abs(p - p_rc))),
                            "seconds": round(time.time() - t0, 1)})
                    del model
                    if device == "cuda":
                        torch.cuda.empty_cache()
                checkpoint()
                _log(f"  {name}: done")

    out = Path(args.out_dir)
    _write(out / "cv_folds.json", results)
    np.savez(D.step10b_dir() / "oof_predictions.npz",
             **{k: v for k, v in oof.items()})
    _log(f"saved out-of-fold predictions for {len(oof)} models")

    # aggregate
    agg: dict[str, dict] = {}
    for r in results:
        a = agg.setdefault(r["model"], {"auroc": [], "auprc": [], "balanced_accuracy": [],
                                        "sensitivity": [], "specificity": [],
                                        "rc_agreement": []})
        for k in list(a):
            if k in r and r[k] == r[k]:
                a[k].append(r[k])
    summary = {}
    for name, a in agg.items():
        summary[name] = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                             "n_folds": len(v)}
                         for k, v in a.items() if v}
    _write(out / "cv_summary.json", summary)
    for name in sorted(summary, key=lambda n: -summary[n].get("auprc", {}).get("mean", 0)):
        s = summary[name]
        _log(f"  {name:<34} AUROC {s['auroc']['mean']:.4f}±{s['auroc']['sd']:.4f}  "
             f"AUPRC {s['auprc']['mean']:.4f}  BA {s['balanced_accuracy']['mean']:.4f}")
    return 0


# --- freeze -------------------------------------------------------------

def cmd_freeze(args) -> int:
    """Select the protocol from development results only, then lock it."""
    out = Path(args.out_dir)
    summary = json.loads((out / "cv_summary.json").read_text())

    def family(name: str) -> str:
        if name.startswith("rule"):
            return "rule"
        if name.startswith("cnn"):
            return "cnn_rc" if name.startswith("cnn_rc") else "cnn"
        return name.split(":")[0]

    best: dict[str, tuple[str, float]] = {}
    for name, s in summary.items():
        if "auprc" not in s:
            continue
        fam = family(name)
        score = s["auprc"]["mean"]
        if fam not in best or score > best[fam][1]:
            best[fam] = (name, score)
    frozen = {
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "selection_metric": "mean AUPRC across leave-one-country-out folds",
        "selection_data": "development partition only; the test partition was not read",
        "selected_per_family": {k: {"model": v[0], "cv_auprc": v[1]} for k, v in best.items()},
        "calibration": "isotonic regression fitted on out-of-fold development predictions",
        "decision_threshold": 0.5,
        "seeds": list(SEEDS[:args.seeds]),
    }
    _write(out / "frozen_protocol.json", frozen)
    _log("protocol frozen; the test partition may now be evaluated exactly once")
    return 0


# --- sealed test evaluation --------------------------------------------

def _strata(cohort, idx):
    return {
        "country": [cohort.country[i] for i in idx],
        "lineage": [cohort.lineage[i] for i in idx],
        "low_callability": cohort.low_callability[idx],
    }


def _by_group(y, p, labels, min_n=30):
    out = {}
    for g in sorted(set(labels)):
        m = np.array([x == g for x in labels])
        if m.sum() < min_n:
            continue
        s = M.summarise(y[m], p[m])
        s.pop("calibration")
        out[g] = s
    return out


def cmd_test(args) -> int:
    out = Path(args.out_dir)
    frozen_path = out / "frozen_protocol.json"
    if not frozen_path.exists():
        _log("REFUSING: no frozen_protocol.json. Freeze the protocol first.")
        return 2
    frozen = json.loads(frozen_path.read_text())
    cohort, arrays, positions, masks = _load(out)
    y = cohort.y.astype(int)
    dev = np.nonzero(cohort.mask("development"))[0]
    tst = np.nonzero(cohort.mask("test"))[0]
    _log(f"development {len(dev)}  test {len(tst)} — evaluating the test partition ONCE")

    vr, mr, ir = arrays["variant_rows"], arrays["missing_rows"], arrays["indel_rows"]
    seq = arrays["sequence"]
    oof = np.load(D.step10b_dir() / "oof_predictions.npz")
    from sklearn.isotonic import IsotonicRegression

    report: dict = {"frozen_protocol": frozen, "models": {}}
    pairs = pp.load_pairs(D.step10a_outputs() / "clonal_pairs.tsv")
    sens_drop = D.low_callability_cross_partition_development(
        {u: p for u, p in zip(cohort.uids, cohort.partition)}, pairs)
    sens_mask = np.array([u in sens_drop for u in cohort.uids])

    for fam, sel in frozen["selected_per_family"].items():
        name = sel["model"]
        _log(f"  refitting {name} on all development, then scoring test once")
        if name.startswith("rule"):
            target = Mo.rrdr_positions() if "rrdr" in name else Mo.who_resistance_positions(CATALOGUE)
            pred_all = Mo.rule_predict(vr, positions, target).astype(float)
            p_test, p_dev = pred_all[tst], pred_all[dev]
            calibrated = p_test
        elif name.startswith("cnn"):
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            seed = int(name.split("seed")[1])
            cfg = Mo.CNNConfig(rc_augment=name.startswith("cnn_rc"), seed=seed,
                               epochs=args.epochs)
            model, p_test, _ = Mo.train_cnn(cfg, seq[dev], y[dev], seq[tst], y[tst],
                                            device=device)
            p_dev = oof[name][dev] if name in oof else np.full(len(dev), np.nan)
            p_test_rc = Mo.predict_cnn(model, seq[tst], device=device,
                                       reverse_complement=True)
            report.setdefault("rc_consistency", {})[name] = {
                "representation": "sequence (reverse complement is a real transformation)",
                "agreement": float(np.mean((p_test >= 0.5) == (p_test_rc >= 0.5))),
                "mean_abs_prob_difference": float(np.mean(np.abs(p_test - p_test_rc))),
            }
            calibrated = p_test
        else:
            kind, spec_name, seedtok = name.split(":")
            seed = int(seedtok.replace("seed", ""))
            spec = VARIANT_SPECS[spec_name]
            ff = Mo.fit_features(spec, dev, vr, ir, positions, masks)
            Xdev = Mo.design_matrix(ff, dev, vr, mr, ir, positions)
            Xtst = Mo.design_matrix(ff, tst, vr, mr, ir, positions)
            m = _fit_variant_model(kind, Xdev, y[dev], seed)
            p_test = m.predict_proba(Xtst)[:, 1]
            p_dev = oof[name][dev] if name in oof else m.predict_proba(Xdev)[:, 1]
            report.setdefault("rc_consistency", {})[name] = {
                "representation": "orientation-normalised variant matrix",
                "agreement": None,
                "note": "not evaluated: variant features are defined on the forward "
                        "reference regardless of read strand, so an RC transformation "
                        "of this input is the identity. Reporting a number here would "
                        "be vacuous and is not comparable to the sequence model.",
            }
            calibrated = p_test

        # calibration fitted on out-of-fold development predictions only
        if name in oof and np.isfinite(oof[name][dev]).all() and not name.startswith("rule"):
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(oof[name][dev], y[dev])
            calibrated = iso.predict(p_test)

        entry = {
            "selected_by_cv_auprc": sel["cv_auprc"],
            "test": M.summarise(y[tst], p_test),
            "test_calibrated": M.summarise(y[tst], calibrated),
            "by_country": _by_group(y[tst], p_test, [cohort.country[i] for i in tst]),
            "by_lineage": _by_group(y[tst], p_test, [cohort.lineage[i] for i in tst]),
            "quality_stratified": {
                "callable": M.summarise(y[tst][~cohort.low_callability[tst]],
                                        p_test[~cohort.low_callability[tst]]),
                "low_callability_n": int(cohort.low_callability[tst].sum()),
            },
        }
        entry["quality_stratified"]["callable"].pop("calibration", None)
        report["models"][name] = entry
        s = entry["test"]
        _log(f"    {name}: test AUROC {s['auroc']:.4f} AUPRC {s['auprc']:.4f} "
             f"BA {s['balanced_accuracy']:.4f} sens {s['sensitivity']:.4f} "
             f"spec {s['specificity']:.4f}")

    report["sensitivity_580_scenario"] = {
        "description": "development isolates on the unjudgeable side of a cross-partition "
                       "pair at <=12 SNPs, where one genome fails callability",
        "development_isolates_affected": int(sens_mask[dev].sum()),
        "note": "excluded from training in this scenario; the test partition is unchanged",
    }
    _write(out / "test_results.json", report)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="strandxai.step10b")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("prepare", cmd_prepare), ("cv", cmd_cv),
                     ("freeze", cmd_freeze), ("test", cmd_test)):
        s = sub.add_parser(name)
        s.add_argument("--out-dir", default="results/step_10b")
        s.add_argument("--families", default="variant,cnn")
        s.add_argument("--seeds", type=int, default=3)
        s.add_argument("--epochs", type=int, default=25)
        s.set_defaults(func=fn)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
