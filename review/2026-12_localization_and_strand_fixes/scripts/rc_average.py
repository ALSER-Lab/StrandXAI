#!/usr/bin/env python3
"""Test-time RC averaging ("post-hoc conjoined") on existing checkpoints.

Usage: rc_average.py <checkpoint_manifest.json> <data_dir> <out.csv>
Run from the repo root with PYTHONPATH=src. Reads only; writes one CSV.
For each checkpoint and the test split: forward-only, reverse-only and averaged
(mean of forward and RC logits) AUROC and accuracy, plus RC agreement of the raw model.
The averaged model is RC-invariant by construction, so its agreement is 1 by definition.
"""
import csv, sys
import numpy as np, torch
from strandxai.nn.dataset import encode_one_hot, load_records
from strandxai.nn.metrics import roc_auc
from strandxai.xai.models import load_manifest, load_model

man, data, out = sys.argv[1:4]
records = [r for r in load_records(data) if r.split == "test"]
rows = []
for e in load_manifest(man):
    rs = [r for r in records if r.length == e.length_bp]
    y = np.array([r.label for r in rs])
    m = load_model(e, torch.device("cpu"))
    with torch.no_grad():
        lf = m(encode_one_hot([r.sequence for r in rs], e.length_bp)).squeeze(-1).numpy()
        lr = m(encode_one_hot([r.rc_sequence for r in rs], e.length_bp)).squeeze(-1).numpy()
    la = (lf + lr) / 2
    acc = lambda l: float(((l > 0).astype(int) == y).mean())
    rows.append({"key": e.key, "length_bp": e.length_bp, "model": e.model, "seed": e.seed,
                 "auroc_fwd": roc_auc(y, lf), "auroc_rev": roc_auc(y, lr), "auroc_avg": roc_auc(y, la),
                 "acc_fwd": acc(lf), "acc_rev": acc(lr), "acc_avg": acc(la),
                 "raw_rc_agreement": float(((lf > 0) == (lr > 0)).mean()),
                 "raw_mean_abs_prob_diff": float(np.abs(1/(1+np.exp(-lf)) - 1/(1+np.exp(-lr))).mean())})
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
