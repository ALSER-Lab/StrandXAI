#!/usr/bin/env python3
"""Score V2-B attribution maps against motif A at k=8 (the scoring in results/ before the fix)
and against the combined A+B mask at k=16 (the scoring described in the paper).

Usage: loc_both_masks.py <data_dir_v2b> <out.csv> <arrays.npz>...
"""
import csv, sys, re
from pathlib import Path
import numpy as np
from strandxai.nn.dataset import load_records
from strandxai.data.synthetic_v2 import motif_masks
from strandxai.xai.localization import precision_at_k

data, out, *arrays = sys.argv[1:]
lookup = {r.record_id: r for r in load_records(data)}
rows = []
for p in arrays:
    a = np.load(p, allow_pickle=True)
    ids = [str(x) for x in a["record_ids"]]
    pos = [i for i, rid in enumerate(ids) if lookup[rid].label == 1]
    mA = np.stack([motif_masks(lookup[ids[i]])["motif_a"] for i in pos])
    mC = np.stack([motif_masks(lookup[ids[i]])["combined"] for i in pos])
    for key in a.files:
        if key in ("record_ids", "labels", "motif_mask", "prob_forward", "prob_rc"): continue
        x = a[key]
        if x.ndim != 2 or x.shape[0] != len(ids): continue
        s = np.abs(x[pos])  # rank by magnitude, as xai/localization.py::localization_metrics does
        rows.append({"array": Path(p).stem, "map": key, "n_pos": len(pos),
                     "p8_motifA": float(np.mean([precision_at_k(s[j], mA[j], 8) for j in range(len(pos))])),
                     "p16_combined": float(np.mean([precision_at_k(s[j], mC[j], 16) for j in range(len(pos))])),
                     "p8_combined": float(np.mean([precision_at_k(s[j], mC[j], 8) for j in range(len(pos))]))})
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"wrote {len(rows)} rows to {out}")
