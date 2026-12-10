#!/usr/bin/env python3
"""DeepLIFT and IG with dinucleotide-shuffled references (DeepSHAP style) vs zero/uniform.

Usage: shuffled_refs.py <checkpoint_manifest.json> <data_dir_v2b> <out.csv> [n_refs=10] [n_pos=60]
Run from the repo root with PYTHONPATH=src. For each checkpoint, the first n_pos test positives per
length (ascending record_id, the pipeline's subset rule), attributions averaged over n_refs
dinucleotide-shuffled copies of each input, projected to the observed base, ranked by |score|
as xai/localization.py does. Scores: precision@8 vs motif A and precision@16 vs the combined mask.
"""
import csv, sys
import numpy as np, torch
from strandxai.nn.dataset import encode_one_hot, load_records
from strandxai.data.synthetic_v2 import motif_masks
from strandxai.xai import attribution as attr
from strandxai.xai.localization import precision_at_k
from strandxai.xai.models import load_manifest, load_model


def dinuc_shuffle(seq: str, rng: np.random.Generator) -> str:
    """Altschul-Erikson dinucleotide shuffle (random Eulerian path, last-edge tree)."""
    edges = {}
    for a, b in zip(seq, seq[1:]):
        edges.setdefault(a, []).append(b)
    last = seq[-1]
    while True:  # random spanning arborescence into `last`
        nodes = [n for n in edges if n != last]
        last_edge = {}
        for n in nodes:
            last_edge[n] = edges[n][rng.integers(len(edges[n]))]
        # check every node reaches `last` through last_edge
        ok = True
        for n in nodes:
            seen, cur = set(), n
            while cur != last:
                if cur in seen or cur not in last_edge: ok = False; break
                seen.add(cur); cur = last_edge[cur]
            if not ok: break
        if ok: break
    order = {}
    for n, outs in edges.items():
        outs = list(outs)
        if n in last_edge:
            outs.remove(last_edge[n])
            rng.shuffle(outs); outs.append(last_edge[n])
        else:
            rng.shuffle(outs)
        order[n] = outs
    out, cur = [seq[0]], seq[0]
    idx = {n: 0 for n in order}
    for _ in range(len(seq) - 1):
        nxt = order[cur][idx[cur]]; idx[cur] += 1
        out.append(nxt); cur = nxt
    return "".join(out)


def main():
    man, data, out = sys.argv[1:4]
    n_refs = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    n_pos = int(sys.argv[5]) if len(sys.argv) > 5 else 60
    rng = np.random.default_rng(20261129)
    test = sorted([r for r in load_records(data) if r.split == "test" and r.label == 1], key=lambda r: r.record_id)
    rows = []
    for e in load_manifest(man):
        rs = [r for r in test if r.length == e.length_bp][:n_pos]
        x = encode_one_hot([r.sequence for r in rs], e.length_bp)
        mA = np.stack([motif_masks(r)["motif_a"] for r in rs]); mC = np.stack([motif_masks(r)["combined"] for r in rs])
        # sanity: shuffles keep dinucleotide counts
        s0 = dinuc_shuffle(rs[0].sequence, rng)
        assert sorted(zip(s0, s0[1:])) == sorted(zip(rs[0].sequence, rs[0].sequence[1:]))
        model = load_model(e, torch.device("cpu"))
        maps = {}
        for name, fn in (("deeplift", lambda b: attr.deeplift(model, x, baseline=b)),
                         ("ig", lambda b: attr.integrated_gradients(model, x, baseline=b, steps=32))):
            for base in ("zero", "uniform"):
                if name == "deeplift" and base == "uniform": continue
                maps[f"{name}_{base}"] = fn(base).detach()
            acc = torch.zeros_like(x)
            for _ in range(n_refs):
                b = encode_one_hot([dinuc_shuffle(r.sequence, rng) for r in rs], e.length_bp)
                acc += fn(b).detach()
            maps[f"{name}_dinuc{n_refs}"] = acc / n_refs
        for k, a in maps.items():
            nuc = np.abs(attr.project_to_nucleotide(a.numpy(), x.numpy(), projection="observed"))
            rows.append({"key": e.key, "model": e.model, "length_bp": e.length_bp, "method": k, "n": len(rs),
                         "p8_motifA": float(np.mean([precision_at_k(nuc[i], mA[i], 8) for i in range(len(rs))])),
                         "p16_combined": float(np.mean([precision_at_k(nuc[i], mC[i], 16) for i in range(len(rs))]))})
        print(e.key, {r["method"]: round(r["p16_combined"], 3) for r in rows[-len(maps):]}, flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
