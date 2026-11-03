"""Cohort, feature and sequence preparation for Step 10B.

Every exclusion is applied explicitly and counted, so the analysis cohort is a
deterministic function of the Step 10A audit outputs.

Exclusions, in order:

1. **Leakage purge.** Development isolates within 12 SNPs of any test isolate,
   on valid pairs only (Step 10A corrective audit). 926 isolates.
2. **Missing variant data.** The 235 isolates with no rows in
   ``VARIANTS.parquet``. They cannot be featurised at all, so they are
   excluded from the primary analysis and reported separately.

Retained but flagged: the 531 isolates that fail genome-level callability.
They are kept because excluding them would discard real data on a quality
criterion that is not itself an outcome, and results are reported stratified
by that flag.
"""

from __future__ import annotations

import collections
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..step10a import clonality as cl
from ..step10a import postprocess as pp
from ..step10a import regions as rg
from ..step10a import representations as rp
from ..step10a.cohort import assign_partition, build_cohort
from ..step10a.paths import r3_file, work_root

LEAKAGE_THRESHOLD = 12
BASE_SEED = 20260901


def step10a_outputs() -> Path:
    return work_root() / "outputs" / "step_10a"


def step10b_dir() -> Path:
    d = work_root() / "step10b"
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass
class Cohort:
    uids: list[str]
    y: np.ndarray            # 1 = resistant
    country: list[str]
    lineage: list[str]
    partition: list[str]     # "development" | "test"
    low_callability: np.ndarray
    audit: dict

    def mask(self, part: str) -> np.ndarray:
        return np.array([p == part for p in self.partition])


def load_exclusions() -> dict:
    with (step10a_outputs() / "excluded_sets.json").open() as fh:
        return json.load(fh)


def leakage_purged_development(assign: dict, pairs: list[pp.Pair],
                               threshold: int = LEAKAGE_THRESHOLD) -> set[str]:
    """Development isolates within `threshold` SNPs of any test isolate."""
    drop: set[str] = set()
    for p in pairs:
        if not pp.valid(p) or p.distance > threshold:
            continue
        if p.partition_a == p.partition_b:
            continue
        for u in (p.a, p.b):
            if assign.get(u) == "development":
                drop.add(u)
    return drop


def low_callability_cross_partition_development(assign: dict, pairs: list[pp.Pair],
                                                threshold: int = LEAKAGE_THRESHOLD) -> set[str]:
    """Development side of cross-partition pairs that are unjudgeable.

    These pairs are close enough to matter but involve a genome that fails
    callability, so relatedness can be neither confirmed nor excluded. They
    drive the prespecified sensitivity analysis rather than the primary cohort.
    """
    out: set[str] = set()
    for p in pairs:
        if pp.valid(p) or p.distance > threshold:
            continue
        if p.partition_a == p.partition_b:
            continue
        for u in (p.a, p.b):
            if assign.get(u) == "development":
                out.add(u)
    return out


def build(threshold: int = LEAKAGE_THRESHOLD) -> Cohort:
    cohort, _ = build_cohort()
    meta = {r.uniqueid: r for r in cohort}
    assign = assign_partition(cohort)
    pairs = pp.load_pairs(step10a_outputs() / "clonal_pairs.tsv")
    ex = load_exclusions()
    novar = set(ex["no_variant_rows"])
    lowq = set(ex["low_callability"])

    purged = leakage_purged_development(assign, pairs, threshold)
    keep = [u for u in sorted(meta) if u not in purged and u not in novar]

    audit = {
        "eligible_cohort": len(meta),
        "excluded_leakage_purge": len(purged),
        "leakage_threshold_snps": threshold,
        "excluded_missing_variant_data": len(novar),
        "excluded_missing_variant_by_partition": {
            "development": sum(1 for u in novar if assign[u] == "development"),
            "test": sum(1 for u in novar if assign[u] == "test"),
        },
        "primary_cohort": len(keep),
        "low_callability_retained": sum(1 for u in keep if u in lowq),
        "sensitivity_580_development_isolates": len(
            low_callability_cross_partition_development(assign, pairs, threshold)
            & set(keep)),
    }
    return Cohort(
        uids=keep,
        y=np.array([meta[u].resistant for u in keep], dtype=np.int8),
        country=[meta[u].country for u in keep],
        lineage=[meta[u].lineage for u in keep],
        partition=[assign[u] for u in keep],
        low_callability=np.array([u in lowq for u in keep], dtype=bool),
        audit=audit,
    )


# --- folds --------------------------------------------------------------

def loco_folds(cohort: Cohort, pairs: list[pp.Pair], *,
               threshold: int = LEAKAGE_THRESHOLD) -> list[dict]:
    """Leave-one-country-out folds over development, with neighbour purging.

    Holding out a country is not enough on its own: a training isolate can be
    a clonal neighbour of a validation isolate even when the two sit in
    different countries. Such training isolates are removed from the fold, by
    the same rule and threshold used for the development/test boundary.
    """
    dev_idx = [i for i, p in enumerate(cohort.partition) if p == "development"]
    pos = {cohort.uids[i]: i for i in dev_idx}
    neighbours: dict[str, set[str]] = collections.defaultdict(set)
    for p in pairs:
        if not pp.valid(p) or p.distance > threshold:
            continue
        if p.a in pos and p.b in pos:
            neighbours[p.a].add(p.b)
            neighbours[p.b].add(p.a)

    countries = sorted({cohort.country[i] for i in dev_idx})
    folds = []
    for c in countries:
        val = [i for i in dev_idx if cohort.country[i] == c]
        val_uids = {cohort.uids[i] for i in val}
        train = []
        purged = 0
        for i in dev_idx:
            if cohort.country[i] == c:
                continue
            if neighbours.get(cohort.uids[i], set()) & val_uids:
                purged += 1
                continue
            train.append(i)
        folds.append({
            "country": c,
            "train_idx": np.array(train, dtype=np.int64),
            "val_idx": np.array(val, dtype=np.int64),
            "neighbours_purged_from_train": purged,
            "n_train": len(train), "n_val": len(val),
            "val_prevalence": float(cohort.y[val].mean()) if val else None,
        })
    return folds


# --- feature and sequence construction ----------------------------------

BASE_INDEX = {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4}
N_CODE = 4


def _load_reference() -> str:
    parts = []
    with r3_file("NC_000962.3.fasta").open() as fh:
        for line in fh:
            if not line.startswith(">"):
                parts.append(line.strip())
    return "".join(parts).upper()


def prepare_arrays(cohort: Cohort, *, progress=None) -> dict:
    """Build sequences and raw variant sets. No feature selection happens here.

    Feature *selection* is deliberately absent: it must be refitted inside each
    training fold, so this stage only records what was observed.
    """
    reference = _load_reference()
    rg.validate_rpob(reference)
    wanted = set(cohort.uids)
    calls, audit = cl.load_calls(wanted, progress=progress)
    for uid in wanted:
        calls.setdefault(uid, cl.IsolateCalls())

    n = len(cohort.uids)
    seq = np.empty((n, rg.RPOB.length), dtype=np.uint8)
    report = rp.ReconstructionReport()
    for i, uid in enumerate(cohort.uids):
        s = rp.reconstruct_region(reference, rg.RPOB, calls[uid], report=report)
        seq[i] = np.frombuffer(s.encode(), dtype=np.uint8)
    # map ASCII to 0..4 once, vectorised
    lut = np.full(256, N_CODE, dtype=np.uint8)
    for b, v in BASE_INDEX.items():
        lut[ord(b)] = v
    seq = lut[seq]

    # raw variant records: vocabulary is global, selection is per fold
    vocab: dict[tuple[int, int], int] = {}
    rows: list[np.ndarray] = []
    miss_rows: list[np.ndarray] = []
    for uid in cohort.uids:
        rec = calls[uid]
        ids = []
        for p, a in rec.snps.items():
            key = (p, a)
            j = vocab.get(key)
            if j is None:
                j = vocab[key] = len(vocab)
            ids.append(j)
        rows.append(np.array(sorted(ids), dtype=np.int32))
        skip = rec.null_positions | rec.minor_positions
        miss_rows.append(np.array(sorted(skip), dtype=np.int32))

    indel_rows = []
    indel_vocab: dict[tuple[int, str], int] = {}
    for uid in cohort.uids:
        ids = []
        for p, v in calls[uid].indels.items():
            if rg.RPOB.start <= p <= rg.RPOB.end:
                key = (p, str(v))
                j = indel_vocab.get(key)
                if j is None:
                    j = indel_vocab[key] = len(indel_vocab)
                ids.append(j)
        indel_rows.append(np.array(sorted(ids), dtype=np.int32))

    return {
        "sequence": seq,
        "variant_rows": rows,
        "missing_rows": miss_rows,
        "variant_vocab": vocab,
        "indel_rows": indel_rows,
        "indel_vocab": indel_vocab,
        "call_audit": audit.as_dict(),
        "reconstruction": report.as_dict(),
    }


def save_arrays(payload: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "sequence.npy", payload["sequence"])
    for name in ("variant_rows", "missing_rows", "indel_rows"):
        rows = payload[name]
        lens = np.array([len(r) for r in rows], dtype=np.int64)
        flat = np.concatenate(rows) if len(rows) and sum(lens) else np.empty(0, dtype=np.int32)
        np.savez(out / f"{name}.npz", lens=lens, flat=flat.astype(np.int32))
    for name in ("variant_vocab", "indel_vocab"):
        v = payload[name]
        with (out / f"{name}.json").open("w") as fh:
            json.dump([[list(k), i] for k, i in sorted(v.items(), key=lambda kv: kv[1])], fh)


def load_arrays(out: Path) -> dict:
    res = {"sequence": np.load(out / "sequence.npy")}
    for name in ("variant_rows", "missing_rows", "indel_rows"):
        z = np.load(out / f"{name}.npz")
        lens, flat = z["lens"], z["flat"]
        idx = np.concatenate(([0], np.cumsum(lens)))
        res[name] = [flat[idx[i]:idx[i + 1]] for i in range(len(lens))]
    for name in ("variant_vocab", "indel_vocab"):
        with (out / f"{name}.json").open() as fh:
            res[name] = {tuple(k): i for k, i in json.load(fh)}
    return res


def region_feature_mask(vocab: dict[tuple[int, int], int], region) -> np.ndarray:
    """Boolean mask over the global vocabulary for features inside a region."""
    m = np.zeros(len(vocab), dtype=bool)
    for (p, _a), j in vocab.items():
        if region.start <= p <= region.end:
            m[j] = True
    return m
