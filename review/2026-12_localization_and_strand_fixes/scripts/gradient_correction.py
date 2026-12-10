#!/usr/bin/env python3
"""Gradient correction (Majdandzic et al. 2023) on saliency maps of V2-B checkpoints.

One-hot DNA lives on a simplex: at each position exactly one of A, C, G, T is 1. The raw input gradient also has a
component orthogonal to that simplex, which no real sequence change can follow. The correction removes it by
subtracting the per-position mean over the 4 channels: g_corr[c, i] = g[c, i] - mean_c g[:, i].

For each checkpoint and every test sequence: saliency at the observed base (raw and corrected), on the forward
sequence and on its reverse complement aligned back. Scored on positives with the combined A+B mask:
precision@16 (|score| ranking), and forward-vs-RC map Pearson r on all sequences.

Usage: gradient_correction.py <checkpoint_manifest.json> <data_dir_v2b> <out.csv>
Run from the repo root with PYTHONPATH=src (add the rcdesign.py folder and use `rcdesign.py exec` for the
strand-symmetric model).
"""
import csv, sys
import numpy as np, torch
from strandxai.nn.dataset import encode_one_hot, load_records
from strandxai.data.synthetic_v2 import motif_masks
from strandxai.xai.localization import precision_at_k
from strandxai.xai.models import load_manifest, load_model

man, data, out = sys.argv[1:4]
records = sorted((r for r in load_records(data) if r.split == "test"), key=lambda r: r.record_id)


def grads(model, x, bs=256):
    out = []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs].clone().requires_grad_(True)
        model(xb).sum().backward()
        out.append(xb.grad.detach())
    return torch.cat(out).numpy()


def observed(g, x):  # value at the base that is present: (N, L)
    return (g * x).sum(1)


def corr_rows(a, b):
    ac, bc = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    den = np.sqrt((ac ** 2).sum(1) * (bc ** 2).sum(1))
    return np.where(den > 0, (ac * bc).sum(1) / np.where(den > 0, den, 1), np.nan)


rows = []
for e in load_manifest(man):
    rs = [r for r in records if r.length == e.length_bp]
    xf = encode_one_hot([r.sequence for r in rs], e.length_bp)
    xr = encode_one_hot([r.rc_sequence for r in rs], e.length_bp)
    m = load_model(e, torch.device("cpu"))
    gf, gr = grads(m, xf), grads(m, xr)
    pos = [i for i, r in enumerate(rs) if r.label == 1]
    mC = [motif_masks(rs[i])["combined"] for i in pos]
    for name, f_g, r_g in (("raw", gf, gr),
                           ("corrected", gf - gf.mean(1, keepdims=True), gr - gr.mean(1, keepdims=True))):
        f = observed(f_g, xf.numpy())
        r = observed(r_g, xr.numpy())[:, ::-1]  # RC map aligned to forward coordinates
        p16 = np.mean([precision_at_k(np.abs(f[i]), mC[j], 16) for j, i in enumerate(pos)])
        rows.append({"key": e.key, "length_bp": e.length_bp, "model": e.model, "seed": e.seed, "gradient": name,
                     "p16_combined": float(p16), "map_strand_r": float(np.nanmean(corr_rows(f, r))),
                     "off_simplex_share": float(np.mean(np.abs(gf.mean(1))) / np.mean(np.abs(gf)))})
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
