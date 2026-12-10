#!/usr/bin/env python3
"""Explanation strand agreement: for each attribution array (one checkpoint) and method, the mean per-sequence
Pearson correlation between the forward map and the reverse-complement map aligned back to forward coordinates
(keys `<method>__forward` and `<method>__rc_aligned` in the Step 5/6A .npz arrays). 1.0 = identical maps.

Usage: map_strand_agreement.py <out.csv> <arrays.npz>...
"""
import csv, sys
from pathlib import Path
import numpy as np

out, *arrays = sys.argv[1:]
rows = []
for p in arrays:
    a = np.load(p, allow_pickle=True)
    for k in a.files:
        if not k.endswith("__forward") or k.replace("__forward", "__rc_aligned") not in a.files:
            continue
        f, r = a[k].astype(float), a[k.replace("__forward", "__rc_aligned")].astype(float)
        if f.ndim != 2:
            continue
        fc, rc = f - f.mean(1, keepdims=True), r - r.mean(1, keepdims=True)
        den = np.sqrt((fc ** 2).sum(1) * (rc ** 2).sum(1))
        corr = np.where(den > 0, (fc * rc).sum(1) / np.where(den > 0, den, 1), np.nan)
        rows.append({"array": Path(p).stem, "method": k.replace("__forward", ""), "n": len(f),
                     "pearson_mean": float(np.nanmean(corr)),
                     "max_abs_diff": float(np.abs(f - r).max())})
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"{len(rows)} rows -> {out}")
