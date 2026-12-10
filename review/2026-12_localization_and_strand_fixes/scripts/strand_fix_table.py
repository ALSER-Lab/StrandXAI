#!/usr/bin/env python3
"""Strand-fix comparison table (F2 + P5) on Step 6A V2-B, from the CPU reruns of 2026-12-04.

Rows per architecture: no fix (standard training), augmentation (rc_augmented), test-time averaging
(standard checkpoints, logits and maps averaged over both strands), strand-symmetric by design (conjoined,
standard training). Means over 3 seeds x 2 lengths; maps over all methods present in both runs.

Usage: strand_fix_table.py <plain_attr_root> <conj_attr_root> <data_dir_v2b> <out.csv> [results_dir]
  results_dir holds the classification and rc_average CSVs (default: ../results).
  attr roots contain <arch>/attributions/*.npz. Needs PYTHONPATH -> StrandXAI src copy.
"""
import csv, glob, statistics as st, sys
from pathlib import Path
import numpy as np
from strandxai.nn.dataset import load_records
from strandxai.data.synthetic_v2 import motif_masks
from strandxai.xai.localization import precision_at_k

plain, conj, data, out = sys.argv[1:5]
R = Path(sys.argv[5]) if len(sys.argv) > 5 else Path(__file__).resolve().parent.parent / "results"
lookup = {r.record_id: r for r in load_records(data)}


def maps(root, arch, model, avg=False):
    """p16 (combined mask) and fwd-vs-rc map correlation, averaged over arrays and methods."""
    p16, corr = [], []
    for p in sorted(glob.glob(f"{root}/{arch}/attributions/L*_{model}_seed*.npz")):
        a = np.load(p, allow_pickle=True)
        ids = [str(x) for x in a["record_ids"]]
        pos = [i for i, r in enumerate(ids) if lookup[r].label == 1]
        mC = [motif_masks(lookup[ids[i]])["combined"] for i in pos]
        for k in a.files:
            if not k.endswith("__forward") or a[k].shape[0] != len(ids):
                continue  # ISM covers a 60-sequence subset without its own ids; excluded, as in loc_both_masks.py
            f, r = a[k].astype(float), a[k.replace("__forward", "__rc_aligned")].astype(float)
            m = (f + r) / 2 if avg else f
            s = np.abs(m[pos])
            p16.append(np.mean([precision_at_k(s[j], mC[j], 16) for j in range(len(pos))]))
            if avg:
                corr.append(1.0)  # averaged map is identical for x and rc(x) by construction
            else:
                fc, rc = f - f.mean(1, keepdims=True), r - r.mean(1, keepdims=True)
                den = np.sqrt((fc ** 2).sum(1) * (rc ** 2).sum(1))
                corr.append(np.nanmean(np.where(den > 0, (fc * rc).sum(1) / np.where(den > 0, den, 1), np.nan)))
    return float(np.mean(p16)), float(np.mean(corr))


def cls(path, arch, model):
    rows = [r for r in csv.DictReader(open(path)) if r["architecture"] == arch and r["model"] == model]
    return (st.mean(float(r["accuracy"]) for r in rows), st.mean(float(r["roc_auc"]) for r in rows),
            st.mean(float(r["rc_agreement_rate"]) for r in rows))


rows = []
for arch in ("B_undilated", "C_dilated"):
    avg = [r for r in csv.DictReader(open(R / f"rc_average_6a_{arch}.csv")) if r["model"] == "standard"]
    specs = [
        ("no fix", cls(R / "standard_classification_metrics.csv", arch, "standard"), maps(plain, arch, "standard")),
        ("augmentation", cls(R / "standard_classification_metrics.csv", arch, "rc_augmented"),
         maps(plain, arch, "rc_augmented")),
        ("test-time averaging", (st.mean(float(r["acc_avg"]) for r in avg), st.mean(float(r["auroc_avg"]) for r in avg), 1.0),
         maps(plain, arch, "standard", avg=True)),
        ("strand-symmetric by design", cls(R / "symmetric_classification_metrics.csv", arch, "standard"),
         maps(conj, arch, "standard")),
    ]
    for fix, (acc, auc, agree), (p16, corr) in specs:
        rows.append({"architecture": arch, "fix": fix, "accuracy": round(acc, 3), "auroc": round(auc, 3),
                     "prediction_strand_agreement": round(agree, 3), "map_strand_correlation": round(corr, 3),
                     "localization_combined_p16": round(p16, 3)})
        print(rows[-1])
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
