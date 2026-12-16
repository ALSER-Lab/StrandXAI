"""Step 12 entry points: ``smoke``, ``features``, ``pilot``, ``bridge``.

``smoke`` touches **training and validation examples only**. It never reads a
test prediction, so it can be run freely without consuming the benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

import strandxai.nn  # noqa: F401  -- ROCm GEMM workaround, before torch is used
import torch

from strandxai.data.synthetic_v2 import motif_masks
from strandxai.nn.dataset import load_records
from strandxai.step06a_matched_xai.scoring import topk_indices
from strandxai.step12.encoders import BRIDGE_SPEC, SPECS, FrozenEncoder, revcomp
from strandxai.step12.evaluate import (
    THRESHOLD,
    bad_gap_of,
    negative_kind,
    prediction_endpoints,
    strand_endpoints,
    trivial_baseline,
)
from strandxai.step12.ism import ism_map, tie_count_at_k
from strandxai.step12.probe import LinearProbe, OriginalHead, fit_probe

LENGTH = 150
SUBSET_SIZE = 60
WORK = Path(os.environ.get("WORK", "/work1/malser/ssalemghahfarokhi1"))
OUT_ARRAYS = WORK / "strandxai" / "outputs" / "step_12"


# ---------------------------------------------------------------- data ----


def data_dir() -> Path:
    return WORK / "strandxai" / "data" / "v2b"


def load_v2b(length: int = LENGTH):
    records = [r for r in load_records(data_dir()) if r.length == length]
    if not records:
        raise RuntimeError(f"no v2b records at {length} bp in {data_dir()}")
    return records


def split_of(records, split: str):
    return [r for r in records if r.split == split]


def subset60(records):
    """The SAME first 60 test positives by record_id as the Step 6A manifest."""
    positives = sorted(
        (r for r in records if r.split == "test" and r.label == 1),
        key=lambda r: r.record_id,
    )
    return positives[:SUBSET_SIZE]


def verify_provenance(records) -> dict:
    """Hash the data and the manifest, and verify the Step 6A subset matches."""
    path = data_dir() / "sequences.jsonl"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    ids = [r.record_id for r in subset60(records)]
    manifest_hash = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    stored_path = (
        OUT_ARRAYS.parent
        / "step_06a_matched_xai"
        / "replicate_1"
        / "B_undilated"
        / "attribution_summary.json"
    )
    stored = None
    if stored_path.exists():
        stored = json.loads(stored_path.read_text())["sampling"]["positive_subset_ids"][
            str(LENGTH)
        ]
    return {
        "sequences_jsonl_sha256": digest,
        "sequences_jsonl_expected": "aa91474395d8a66462a885c875f37a014bf12a71d6cb112b456f69d449728ccf",
        "sequences_jsonl_match": digest
        == "aa91474395d8a66462a885c875f37a014bf12a71d6cb112b456f69d449728ccf",
        "subset60_sha256": manifest_hash,
        "subset60_expected": "dfdc1a84189508b4c49bb80c4e14c70ac3e70ffaf5534439ef703317639d1add",
        "subset60_matches_step06a_manifest": (stored == ids) if stored else None,
        "subset60_first": ids[0] if ids else None,
        "subset60_last": ids[-1] if ids else None,
        "n_records_150": len(records),
        "reused_benchmark": (
            "The v2b test split was evaluated in Steps 5, 6A, 6A-FixedEpoch, "
            "6A-MatchedXAI and 6B. It is a REUSED benchmark, not a sealed holdout."
        ),
    }


def verify_masks(records) -> dict:
    """Mask size, disjointness, both orientations, and RC alignment."""
    positives = [r for r in records if r.label == 1]
    sizes, disjoint, rc_ok, text_ok = [], [], [], []
    for record in positives:
        masks = motif_masks(record)
        sizes.append(int(masks["combined"].sum()))
        disjoint.append(int((masks["motif_a"] & masks["motif_b"]).sum()) == 0)
        rc_masks = motif_masks(record, reverse=True)
        rc_ok.append(np.array_equal(rc_masks["combined"][::-1], masks["combined"]))
        a0, a1 = record.generation["a_span"]
        text_ok.append(
            revcomp(record.sequence[a0:a1])
            == record.rc_sequence[LENGTH - a1 : LENGTH - a0]
        )
    negatives = [r for r in records if r.label == 0]
    return {
        "n_positives": len(positives),
        "all_combined_size_16": all(s == 16 for s in sizes),
        "motifs_disjoint": all(disjoint),
        "rc_mask_flips_back_to_forward": all(rc_ok),
        "rc_motif_text_is_revcomp_of_forward": all(text_ok),
        "negative_masks_all_zero": all(
            int(motif_masks(r)["combined"].sum()) == 0 for r in negatives
        ),
        "all_sequences_150bp": all(len(r.sequence) == LENGTH for r in records),
        "alphabet": sorted({c for r in records[:200] for c in r.sequence}),
    }


def verify_pairing(records) -> dict:
    """Confirm positives and bad_spacing negatives really are matched pairs."""
    by_pair: dict[str, dict] = {}
    for record in records:
        by_pair.setdefault(record.pair_id, {})[record.role] = record
    matched, composition, gaps = 0, 0, []
    total_bad = 0
    for pair in by_pair.values():
        pos, neg = pair.get("positive"), pair.get("negative")
        if pos is None or neg is None:
            continue
        if negative_kind(neg) != "bad_spacing":
            continue
        total_bad += 1
        same_split = pos.split == neg.split
        a0, a1 = pos.generation["a_span"]
        a_same = pos.sequence[a0:a1] == neg.sequence[a0:a1]
        pa, pb = neg.generation["present_a_span"], neg.generation["present_b_span"]
        b0, b1 = pos.generation["b_span"]
        b_same = pos.sequence[b0:b1] == neg.sequence[pb[0] : pb[1]]
        if same_split and a_same and b_same:
            matched += 1
        if sorted(pos.sequence) == sorted(neg.sequence):
            composition += 1
        gap = bad_gap_of(neg)
        if gap is not None:
            gaps.append(gap)
    return {
        "n_bad_spacing_pairs": total_bad,
        "n_matched_background_and_motifs": matched,
        "fraction_matched": matched / total_bad if total_bad else float("nan"),
        "n_composition_preserved": composition,
        "bad_gap_min": int(min(gaps)) if gaps else None,
        "bad_gap_max": int(max(gaps)) if gaps else None,
        "valid_gap_range": [10, 30],
        "bad_gaps_all_outside_valid_range": (
            all(g < 10 or g > 30 for g in gaps) if gaps else None
        ),
    }


# ------------------------------------------------------------- smoke ------


def smoke(model_keys: list[str], out_dir: Path, device: str, batch_size: int) -> dict:
    """Bounded feasibility check on TRAIN/VAL examples only. No test reads."""
    records = load_v2b()
    train, val = split_of(records, "train"), split_of(records, "val")
    report: dict = {
        "provenance": verify_provenance(records),
        "masks": verify_masks(records),
        "pairing": verify_pairing(records),
        "device": device,
        "models": {},
    }

    # Trivial baselines and the exact scorer, on train/val only.
    labels = np.array([r.label for r in val])
    kinds = [negative_kind(r) for r in val]
    report["trivial_all_negative"] = trivial_baseline(labels, kinds, "all_negative")
    report["trivial_all_positive"] = trivial_baseline(labels, kinds, "all_positive")

    rng = np.random.default_rng(0)
    oracle_p16, random_p16 = [], []
    for record in [r for r in train if r.label == 1][:60]:
        mask = motif_masks(record)["combined"]
        oracle_p16.append(mask[topk_indices(mask.astype(float)[None, :], 16)[0]].sum() / 16)
        random_p16.append(mask[topk_indices(rng.random((1, LENGTH)), 16)[0]].sum() / 16)
    report["scorer_controls"] = {
        "oracle_p16_mean": float(np.mean(oracle_p16)),
        "random_p16_mean": float(np.mean(random_p16)),
        "random_closed_form": 16 / LENGTH,
    }

    probe_sequences = [r.sequence for r in train[:8]]
    for key in model_keys:
        spec = SPECS[key] if key in SPECS else BRIDGE_SPEC
        entry: dict = {"model_id": spec.model_id, "revision": spec.revision}
        started = time.time()
        try:
            encoder = FrozenEncoder(spec, device=device)
        except Exception as exc:  # a model that will not load is reported, not hidden
            entry["status"] = "FAILED_TO_LOAD"
            entry["error"] = f"{type(exc).__name__}: {exc}"
            report["models"][key] = entry
            continue
        entry["load_seconds"] = round(time.time() - started, 2)
        entry["n_parameters"] = encoder.n_parameters
        entry["status"] = "ok"

        try:
            seq = probe_sequences[0]
            entry["tokenization"] = encoder.token_report(seq)

            # No truncation: a 150 bp input must not lose content.
            entry["tokenization"]["no_truncation_vs_longer_input"] = (
                encoder.token_report(seq + seq)["n_content_tokens"]
                > entry["tokenization"]["n_content_tokens"]
            )

            # Determinism in eval mode.
            first = encoder.pooled(probe_sequences, "mean", batch_size)
            second = encoder.pooled(probe_sequences, "mean", batch_size)
            entry["deterministic_eval"] = bool(np.array_equal(first, second))
            entry["max_abs_determinism_delta"] = float(np.abs(first - second).max())

            # Single vs batched must agree (padding leakage check).
            singles = np.concatenate(
                [encoder.pooled([s], "mean", 1) for s in probe_sequences], axis=0
            )
            delta = float(np.abs(first - singles).max())
            entry["single_vs_batched_max_delta"] = delta
            entry["single_vs_batched_ok"] = delta < 1e-3

            # Padding leakage, measured deliberately by mixing lengths. The
            # production guard refuses this, so it is switched off just here.
            # A model that fails this is NOT disqualified: every Step 12 batch
            # is 150 bp, so padding never occurs in the real run. The number is
            # recorded because it says what WOULD go wrong if it ever did.
            _saved_guard = encoder.require_uniform_length
            encoder.require_uniform_length = False
            try:
                short = probe_sequences[0][:60]
                alone = encoder.pooled([short], "mean", 1)
                with_long = encoder.pooled([short, probe_sequences[1]], "mean", 2)[:1]
                pad_delta = float(np.abs(alone - with_long).max())
            finally:
                encoder.require_uniform_length = _saved_guard
            entry["padding_leakage_max_delta"] = pad_delta
            entry["padding_leakage_ok"] = pad_delta < 1e-3
            entry["padding_side"] = encoder.tokenizer.padding_side
            entry["uniform_length_guard_active"] = True

            entry["pad_policy"] = spec.pad_policy
            # The guard must fire on a mixed-length batch for a forbid-policy
            # model, and must NOT fire for one that legitimately allows right
            # masked padding.
            try:
                encoder.pooled([probe_sequences[0], probe_sequences[0][:60]], "mean", 2)
                entry["mixed_length_batch_refused"] = False
            except RuntimeError:
                entry["mixed_length_batch_refused"] = True
            entry["pad_policy_behaves_as_declared"] = (
                entry["mixed_length_batch_refused"] == (spec.pad_policy == "forbid")
            )

            # Does a 150 bp input always give the same token count? A k-mer or
            # single-nucleotide tokenizer does; a BPE tokenizer does NOT, which
            # decides whether padding is ever needed at all.
            counts = sorted(
                {
                    int(encoder.tokenize([r.sequence])["input_ids"].shape[1])
                    for r in train[:64]
                }
            )
            entry["token_counts_over_64_sequences"] = counts
            entry["token_count_is_constant"] = len(counts) == 1
            entry["departures"] = list(getattr(encoder, "departures", []))

            # RC twice restores the input.
            entry["rc_twice_restores_input"] = all(
                revcomp(revcomp(s)) == s for s in probe_sequences
            )

            entry["finite_outputs"] = bool(np.all(np.isfinite(first)))
            entry["constant_output"] = bool(first.std() < 1e-12)
            entry["hidden_size"] = int(first.shape[1])
            entry["cls_pooling_available"] = spec.has_cls
            if spec.has_cls:
                cls = encoder.pooled(probe_sequences, "cls", batch_size)
                entry["cls_differs_from_mean"] = bool(
                    np.abs(cls - first).max() > 1e-6
                )

            # Throughput, for the cost estimate.
            bench = [r.sequence for r in train[:128]]
            torch.cuda.synchronize() if device == "cuda" else None
            t0 = time.time()
            encoder.pooled(bench, "mean", batch_size)
            torch.cuda.synchronize() if device == "cuda" else None
            entry["seconds_per_128_sequences"] = round(time.time() - t0, 3)
            if device == "cuda":
                entry["peak_memory_mb"] = round(
                    torch.cuda.max_memory_allocated() / 1e6, 1
                )
                torch.cuda.reset_peak_memory_stats()
        except Exception as exc:
            entry["status"] = "FAILED_DURING_CHECKS"
            entry["error"] = f"{type(exc).__name__}: {exc}"

        report["models"][key] = entry
        del encoder
        if device == "cuda":
            torch.cuda.empty_cache()

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "smoke_report.json").write_text(json.dumps(report, indent=2, default=str))
    return report


# ---------------------------------------------------------- features ------


def feature_path(key: str, orientation: str, pooling: str) -> Path:
    return OUT_ARRAYS / "features" / f"{key}__{orientation}__{pooling}.npz"


def extract_features(
    key: str, out_dir: Path, device: str, batch_size: int, poolings: list[str]
) -> dict:
    """Cache pooled features once per (checkpoint, orientation, pooling).

    Only the ``(n, hidden)`` pooled matrix is stored. Full per-token arrays are
    never written: the project filesystem was near capacity, and they are not
    needed by any declared endpoint.
    """
    spec = SPECS[key] if key in SPECS else BRIDGE_SPEC
    records = load_v2b()
    encoder = FrozenEncoder(spec, device=device)
    info = {"model_id": spec.model_id, "revision": spec.revision, "written": []}
    for orientation in ("forward", "rc"):
        sequences = [
            r.sequence if orientation == "forward" else r.rc_sequence for r in records
        ]
        for pooling in poolings:
            if pooling == "cls" and not spec.has_cls:
                continue
            path = feature_path(key, orientation, pooling)
            if path.exists():
                info["written"].append(f"{path.name} (cached)")
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            started = time.time()
            features = encoder.pooled(sequences, pooling, batch_size)
            np.savez_compressed(
                path,
                features=features.astype(np.float32),
                record_id=np.array([r.record_id for r in records]),
                split=np.array([r.split for r in records]),
                label=np.array([r.label for r in records]),
                pair_id=np.array([r.pair_id for r in records]),
            )
            info["written"].append(
                f"{path.name} {features.shape} in {time.time()-started:.1f}s"
            )
    return info


def load_features(key: str, orientation: str, pooling: str):
    data = np.load(feature_path(key, orientation, pooling), allow_pickle=False)
    return {k: data[k] for k in data.files}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="strandxai.step12")
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("smoke", help="bounded feasibility check, train/val only")
    s.add_argument("--models", nargs="+", default=list(SPECS))
    s.add_argument("--out", default="results/step_12")
    s.add_argument("--device", default="cuda")
    s.add_argument("--batch-size", type=int, default=64)

    f = sub.add_parser("features", help="cache pooled features")
    f.add_argument("--models", nargs="+", default=list(SPECS))
    f.add_argument("--out", default="results/step_12")
    f.add_argument("--device", default="cuda")
    f.add_argument("--batch-size", type=int, default=64)
    f.add_argument("--poolings", nargs="+", default=["mean", "cls"])

    p = sub.add_parser("pilot", help="the 150 bp pilot: predictions + localization")
    p.add_argument("--models", nargs="+", default=list(SPECS))
    p.add_argument("--out", default="results/step_12")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--no-localization", action="store_true")
    p.add_argument("--bridge", action="store_true")

    args = parser.parse_args(argv)
    out_dir = Path(args.out)

    if args.command == "smoke":
        report = smoke(args.models, out_dir, args.device, args.batch_size)
        for key, entry in report["models"].items():
            print(f"{key:10s} {entry.get('status')}  {entry.get('error','')}")
        return 0

    if args.command == "features":
        out_dir.mkdir(parents=True, exist_ok=True)
        info = {}
        for key in args.models:
            info[key] = extract_features(
                key, out_dir, args.device, args.batch_size, args.poolings
            )
            print(key, info[key]["written"])
        (out_dir / "feature_extraction.json").write_text(json.dumps(info, indent=2))
        return 0

    if args.command == "pilot":
        from strandxai.step12.run_pilot import run, run_bridge

        records = load_v2b()
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "provenance.json").write_text(
            json.dumps(
                {
                    "data": verify_provenance(records),
                    "masks": verify_masks(records),
                    "pairing": verify_pairing(records),
                },
                indent=2,
                default=str,
            )
        )
        summary = run(
            args.models,
            out_dir,
            load_features,
            records,
            subset60(records),
            args.device,
            args.batch_size,
            do_localization=not args.no_localization,
        )
        if args.bridge:
            try:
                run_bridge(load_features, records, out_dir)
                print("bridge: ok")
            except Exception as exc:
                print(f"bridge FAILED: {type(exc).__name__}: {exc}")
        print(json.dumps(summary.get("timing", {}), indent=1))
        if summary.get("missing"):
            print("MISSING:", json.dumps(summary["missing"], indent=1))
        return 0

    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
