"""Per-sequence scoring of saved attribution arrays (CPU, numpy only).

Every metric is defined in ``configs/step06a_matched_xai.json`` and computed
here from the per-nucleotide arrays written by ``xai.experiment``. Ranking is by
|attribution| with ties broken by ascending position, identical to
``xai.localization.rank_order`` (a stable sort of ``-|score|``), which the tests
assert. The mask is built per record from the generator's stored spans.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np

from strandxai.data.motifs import motif_occurrences
from strandxai.data.synthetic_v2 import motif_masks
from strandxai.xai.alignment import align_nucleotide_attribution
from strandxai.xai.experiment import localization_k, localization_mask

GRADIENT_METHODS = (
    "saliency_signed", "saliency_l2", "input_x_gradient", "integrated_gradients_zero",
    "integrated_gradients_uniform", "deeplift_zero",
)
ISM = "in_silico_mutagenesis"


def topk_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """(n, L) scores -> (n, k) top positions by |score|, ties -> lower index first."""
    mag = np.abs(np.asarray(scores, dtype=np.float64))
    return np.argsort(-mag, axis=1, kind="stable")[:, :k]


def _hits(top: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.take_along_axis(mask, top, axis=1).sum(1)


def rowwise_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (a * b).sum(1) / den, np.nan)


def record_masks(records: list) -> dict[str, np.ndarray]:
    """Stacked motif A, motif B, combined and legacy masks for a list of positives."""
    a = np.stack([motif_masks(r)["motif_a"] for r in records]).astype(np.int64)
    b = np.stack([motif_masks(r)["motif_b"] for r in records]).astype(np.int64)
    combined = np.stack([localization_mask(r) for r in records]).astype(np.int64)
    k = np.array([localization_k(r, localization_mask(r), 8) for r in records])
    return {"a": a, "b": b, "combined": combined, "k": k}


def verify_masks(records: list) -> dict[str, Any]:
    """Every positive has 16 evidence positions = A ∪ B, A ∩ B = ∅, k = 16, and the
    RC-coordinate mask aligned back to forward coordinates equals the forward mask."""
    m = record_masks(records)
    rc_combined = np.stack([motif_masks(r, reverse=True)["combined"] for r in records])
    rc_a = np.stack([motif_masks(r, reverse=True)["motif_a"] for r in records])
    seq_ok = []
    for r in records:
        g = r.generation
        s0, s1 = g["a_span"]
        r0, r1 = g["rc_a_span"]
        from strandxai.data.alphabet import reverse_complement
        seq_ok.append(r.rc_sequence[r0:r1] == reverse_complement(r.sequence[s0:s1]))
    return {
        "n_positives": len(records),
        "all_sizes_16": bool(np.all(m["combined"].sum(1) == 16)),
        "union_equals_a_plus_b": bool(np.array_equal(m["combined"], np.clip(m["a"] + m["b"], 0, 1))),
        "motifs_disjoint": bool(np.all((m["a"] * m["b"]).sum(1) == 0)),
        "k_is_16": bool(np.all(m["k"] == 16)),
        "rc_mask_aligns_to_forward": bool(np.array_equal(align_nucleotide_attribution(rc_combined), m["combined"])),
        "rc_motif_a_aligns_to_forward": bool(np.array_equal(align_nucleotide_attribution(rc_a), m["a"])),
        "rc_sequence_motif_text_matches": bool(all(seq_ok)),
    }


def score_maps(maps: np.ndarray, masks: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Localization metrics for (n, L) maps against stacked masks of the same rows."""
    top16 = topk_indices(maps, 16)
    top8 = topk_indices(maps, 8)
    hits_a = _hits(top16, masks["a"])
    hits_b = _hits(top16, masks["b"])
    hits_c = _hits(top16, masks["combined"])
    return {
        "p16": hits_c / 16.0,
        "cov_a": hits_a / 8.0,
        "cov_b": hits_b / 8.0,
        "both_half": ((hits_a >= 4) & (hits_b >= 4)).astype(float),
        "both_any": ((hits_a >= 1) & (hits_b >= 1)).astype(float),
        "legacy_p8": _hits(top8, masks["a"]) / 8.0,
    }


def score_array_file(path: Path, records_by_id: dict, *, methods: Iterable[str] | None = None) -> list[dict]:
    """Per (method, positive sequence) rows for one checkpoint's array file."""
    arrays = np.load(path, allow_pickle=True)
    ids = [str(r) for r in arrays["record_ids"]]
    labels = np.asarray(arrays["labels"]).astype(int)
    prob_f = np.asarray(arrays["prob_forward"], dtype=float)
    prob_r = np.asarray(arrays["prob_rc"], dtype=float)
    available = sorted({k.split("__")[0] for k in arrays.files if k.endswith("__forward")})
    rows: list[dict] = []
    for method in (methods or available):
        if f"{method}__forward" not in arrays.files:
            continue
        index = np.asarray(arrays[f"{method}__index"])
        fwd = np.asarray(arrays[f"{method}__forward"], dtype=np.float64)
        rca = np.asarray(arrays[f"{method}__rc_aligned"], dtype=np.float64)
        pos = labels[index] == 1
        if not pos.any():
            continue
        idx = index[pos]
        recs = [records_by_id[ids[i]] for i in idx]
        masks = record_masks(recs)
        f = score_maps(fwd[pos], masks)
        r = score_maps(rca[pos], masks)
        r_corr = rowwise_pearson(fwd[pos], rca[pos])
        t_f, t_r = topk_indices(fwd[pos], 16), topk_indices(rca[pos], 16)
        overlap = np.array([len(set(a) & set(b)) / 16.0 for a, b in zip(t_f, t_r)])
        for j, i in enumerate(idx):
            rec = recs[j]
            rows.append({
                "method": method, "record_id": ids[i],
                "gap": int(rec.generation.get("gap", -1)) if rec.generation.get("gap") is not None else -1,
                "prob_forward": prob_f[i], "prob_rc": prob_r[i],
                "correct_forward": bool(prob_f[i] >= 0.5),
                **{k: float(v[j]) for k, v in f.items()},
                "rc_p16": float(r["p16"][j]), "rc_legacy_p8": float(r["legacy_p8"][j]),
                "strand_r": float(r_corr[j]), "strand_top16_overlap": float(overlap[j]),
            })
    return rows


def control_rows(records: list, motif_a: str, motif_b: str, seed: int = 0) -> list[dict]:
    """Oracle, random-permutation and model-free motif-scan maps on the same positives."""
    masks = record_masks(records)
    n, L = masks["combined"].shape
    rng = np.random.default_rng(seed)
    scan = np.zeros((n, L))
    for j, rec in enumerate(records):
        for motif in (motif_a, motif_b):
            for start, _strand in motif_occurrences(rec.sequence, motif):
                scan[j, start : start + len(motif)] = 1.0
    maps = {
        "control_oracle": masks["combined"].astype(float),
        "control_random": rng.random((n, L)),
        "control_motif_scan": scan,
    }
    rows = []
    for name, m in maps.items():
        s = score_maps(m, masks)
        for j, rec in enumerate(records):
            rows.append({"method": name, "record_id": rec.record_id, **{k: float(v[j]) for k, v in s.items()}})
    return rows
