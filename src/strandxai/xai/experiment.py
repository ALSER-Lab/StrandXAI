"""Step 3 orchestration: attribute, localize, and compare across strands.

One pass over the 12 Step 2 checkpoints. For each model every configured
method produces a channel-level map for the forward sequence and for its
reverse complement; the RC map is pulled back into forward coordinates, and
the three experiments read off the same arrays:

A. localization against the known motif mask (positives only);
B. forward-versus-RC agreement of the explanations;
C. whether explanation disagreement tracks the model's own prediction shift.

Per-nucleotide arrays are written to ``$WORK``; only aggregates reach the repo.
"""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from strandxai.data.records import SequenceRecord, attribution_mask
from strandxai.data.synthetic_v2 import evidence_mask as v2_evidence_mask
from strandxai.nn.cnn import CNNConfig, build_model
from strandxai.nn.dataset import encode_one_hot, load_records
from strandxai.nn.experiment import REPO_ROOT
from strandxai.nn.rocm_compat import workaround_state
from strandxai.nn.train import resolve_device, set_seed
from strandxai.xai import attribution as attr
from strandxai.xai.alignment import align_nucleotide_attribution
from strandxai.xai.consistency import rc_consistency_metrics, spearman_correlation
from strandxai.xai.localization import localization_metrics, random_reference
from strandxai.xai.models import (
    CheckpointEntry,
    load_manifest,
    load_model,
    verify_checkpoint,
    weights_fingerprint,
)

__all__ = ["default_array_dir", "run_experiment", "select_positive_subset"]


def default_array_dir() -> Path:
    work = os.environ.get("WORK")
    base = Path(work) / "strandxai" / "outputs" if work else REPO_ROOT / "outputs"
    return base / "step_03" / "attributions"


def select_positive_subset(
    records: list[SequenceRecord], size: int
) -> list[SequenceRecord]:
    """Deterministic subset for the expensive methods.

    The rule is fixed in the config and recorded in the results: the first
    ``size`` positive test records by ascending ``record_id``. No randomness,
    so every method and every model sees the *same* sequences and comparisons
    stay paired.
    """
    positives = sorted(
        (r for r in records if r.label == 1), key=lambda r: r.record_id
    )
    return positives[:size]


def _method_attribution(
    model: torch.nn.Module, x: torch.Tensor, spec: dict[str, Any], batch_size: int
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Channel-level attribution for one method over a whole tensor."""
    kind = spec["kind"]
    chunks: list[torch.Tensor] = []
    extra: dict[str, Any] = {}
    gaps: list[float] = []

    for start in range(0, len(x), batch_size):
        batch = x[start : start + batch_size]
        if kind == "saliency":
            chunk = attr.saliency(model, batch)
        elif kind == "input_x_gradient":
            chunk = attr.input_x_gradient(model, batch)
        elif kind == "integrated_gradients":
            chunk = attr.integrated_gradients(
                model, batch, baseline=spec.get("baseline", "zero"),
                steps=int(spec.get("steps", 64)),
            )
            gap = attr.completeness_gap(
                model, batch, chunk, baseline=spec.get("baseline", "zero")
            )
            gaps.extend(gap.abs().detach().cpu().tolist())
        elif kind == "deeplift":
            chunk = attr.deeplift(model, batch, baseline=spec.get("baseline", "zero"))
        elif kind == "in_silico_mutagenesis":
            chunk, _ = attr.in_silico_mutagenesis(model, batch)
        else:
            raise ValueError(f"unknown method kind {kind!r}")
        chunks.append(chunk.detach().cpu())

    if gaps:
        extra["completeness_gap_mean_abs"] = float(np.mean(gaps))
        extra["completeness_gap_max_abs"] = float(np.max(gaps))
    return torch.cat(chunks), extra


def _logits_and_probs(
    model: torch.nn.Module, x: torch.Tensor, batch_size: int
) -> tuple[np.ndarray, np.ndarray]:
    outputs = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            out = model(x[start : start + batch_size])
            outputs.append(out.squeeze(-1) if out.dim() > 1 else out)
    logits = torch.cat(outputs).cpu().numpy()
    return logits, 1.0 / (1.0 + np.exp(-logits))


def _randomization_check(
    entry: CheckpointEntry,
    trained: torch.nn.Module,
    x: torch.Tensor,
    one_hot: np.ndarray,
    spec: dict[str, Any],
    config: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Adebayo-style sanity check: re-randomize the weights, re-attribute.

    If attributions barely change when the learned parameters are replaced by
    random ones, the method is describing the architecture and the input, not
    what the model learned. Reported as a correlation, not as a pass/fail.
    """
    settings = config["randomization_check"]
    n = int(settings["subset_size"])
    subset = x[:n]
    set_seed(int(settings["init_seed"]))
    random_model = build_model(CNNConfig.from_dict(trained.config.to_dict()))
    random_model.to(device).eval()
    for parameter in random_model.parameters():
        parameter.requires_grad_(False)

    batch_size = int(config.get("batch_size", 128))
    trained_attr, _ = _method_attribution(trained, subset, spec, batch_size)
    random_attr, _ = _method_attribution(random_model, subset, spec, batch_size)
    projection = spec.get("projection", attr.DEFAULT_PROJECTION[spec["kind"]])
    trained_nuc = attr.project_to_nucleotide(
        trained_attr, one_hot[:n], projection=projection
    )
    random_nuc = attr.project_to_nucleotide(
        random_attr, one_hot[:n], projection=projection
    )
    correlations = [
        spearman_correlation(trained_nuc[i], random_nuc[i]) for i in range(len(subset))
    ]
    finite = [c for c in correlations if np.isfinite(c)]
    return {
        "method": spec["name"],
        "n_sequences": int(len(subset)),
        "init_seed": int(settings["init_seed"]),
        "mean_spearman_trained_vs_random": float(np.mean(finite)) if finite else float("nan"),
        "median_spearman_trained_vs_random": float(np.median(finite)) if finite else float("nan"),
        "n_degenerate": int(len(correlations) - len(finite)),
    }


def localization_mask(record: SequenceRecord) -> np.ndarray:
    """Mask that localization is scored against.

    For V2-B the label depends on both motifs, so the evidence is the union of
    the motif A and motif B spans (16 bp). ``attribution_mask`` returns the
    record's primary span only (motif A for V2-B), which would score a map
    that finds motif B as a miss. This matches the combined mask the Step 5
    quality-control ladder already scores against. Every other benchmark has
    one motif, and its mask is ``attribution_mask`` unchanged.
    """
    if (record.generation or {}).get("benchmark") == "v2b":
        return v2_evidence_mask(record)
    return attribution_mask(record)


def localization_k(record: SequenceRecord, mask: np.ndarray, top_k: int) -> int:
    """k for precision@k: the evidence size for V2-B positives, else ``top_k``.

    Setting k to the number of evidence positions keeps precision@k equal to
    recall@k, which is how ``top_k = motif_width`` behaves on single-motif data.
    """
    if (record.generation or {}).get("benchmark") == "v2b" and int(mask.sum()) > 0:
        return int(mask.sum())
    return top_k


def _reference_width_and_k(
    records: list[SequenceRecord], motif_width: int, top_k: int
) -> tuple[int, int]:
    """Evidence width and k for the random-ranking reference.

    V2-B positives carry two 8 bp motifs, so the reference uses their 16 bp
    evidence; single-motif benchmarks keep ``motif_width`` and ``top_k``.
    """
    v2b = [r for r in records if r.label == 1
           and (r.generation or {}).get("benchmark") == "v2b"]
    if not v2b:
        return motif_width, top_k
    width = int(np.median([localization_mask(r).sum() for r in v2b]))
    return width, width


def run_experiment(
    config: dict[str, Any],
    *,
    device: str | torch.device = "auto",
    manifest_path: Path | str | None = None,
    array_dir: Path | str | None = None,
    data_dir: Path | str | None = None,
    limit_models: int | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    device = resolve_device(device) if isinstance(device, str) else device
    array_dir = Path(array_dir or default_array_dir())
    array_dir.mkdir(parents=True, exist_ok=True)

    top_k = int(config.get("top_k", 8))
    motif_width = int(config.get("motif_width", 8))
    batch_size = int(config.get("batch_size", 128))
    specs = list(config["methods"])

    records = load_records(data_dir)
    test_records = [r for r in records if r.split == "test"]
    by_length: dict[int, list[SequenceRecord]] = {}
    for record in test_records:
        by_length.setdefault(record.length, []).append(record)
    for length in by_length:
        by_length[length].sort(key=lambda r: r.record_id)

    subset_size = int(config["positive_subset"]["size"])
    subset_ids = {
        length: [r.record_id for r in select_positive_subset(rows, subset_size)]
        for length, rows in by_length.items()
    }

    entries = load_manifest(manifest_path)
    verifications = [verify_checkpoint(e) for e in entries]
    if not all(v["matches"] for v in verifications):
        failed = [v["key"] for v in verifications if not v["matches"]]
        raise RuntimeError(f"checkpoint verification failed for: {failed}")
    if limit_models:
        entries = entries[:limit_models]

    method_availability: dict[str, Any] = {}
    localization_rows: list[dict[str, Any]] = []
    consistency_rows: list[dict[str, Any]] = []
    relationship_rows: list[dict[str, Any]] = []
    randomization_rows: list[dict[str, Any]] = []
    array_manifest: list[dict[str, Any]] = []
    started = time.time()

    for entry in entries:
        rows = by_length[entry.length_bp]
        ids = [r.record_id for r in rows]
        labels = np.array([r.label for r in rows])
        in_subset = np.array([rid in set(subset_ids[entry.length_bp]) for rid in ids])

        forward_oh = encode_one_hot([r.sequence for r in rows], entry.length_bp)
        reverse_oh = encode_one_hot([r.rc_sequence for r in rows], entry.length_bp)
        masks = np.stack([attribution_mask(r) for r in rows])
        evidence = np.stack([localization_mask(r) for r in rows])

        model = load_model(entry, device)
        fingerprint_before = weights_fingerprint(model)

        x_fwd = forward_oh.to(device)
        x_rev = reverse_oh.to(device)
        logit_f, prob_f = _logits_and_probs(model, x_fwd, batch_size)
        logit_r, prob_r = _logits_and_probs(model, x_rev, batch_size)

        fwd_np = forward_oh.numpy()
        rev_np = reverse_oh.numpy()
        saved_arrays: dict[str, np.ndarray] = {}

        for spec in specs:
            name = spec["name"]
            scope = spec.get("scope", "all_test")
            if scope == "positive_subset":
                index = np.where(in_subset)[0]
            else:
                index = np.arange(len(rows))

            try:
                attr_f, extra_f = _method_attribution(
                    model, x_fwd[index], spec, batch_size
                )
                attr_r, _ = _method_attribution(model, x_rev[index], spec, batch_size)
            except ImportError as exc:
                method_availability[name] = {
                    "available": False,
                    "reason": f"{type(exc).__name__}: {exc}",
                }
                if verbose:
                    print(f"[step03] {name}: unavailable ({exc})")
                continue
            method_availability.setdefault(
                name, {"available": True, "scope": scope, **extra_f}
            )

            projection = spec.get(
                "projection", attr.DEFAULT_PROJECTION[spec["kind"]]
            )
            nuc_f = attr.project_to_nucleotide(
                attr_f, fwd_np[index], projection=projection
            )
            nuc_r = attr.project_to_nucleotide(
                attr_r, rev_np[index], projection=projection
            )
            aligned_r = align_nucleotide_attribution(nuc_r)

            saved_arrays[f"{name}__forward"] = nuc_f.astype(np.float32)
            saved_arrays[f"{name}__rc_aligned"] = aligned_r.astype(np.float32)
            saved_arrays[f"{name}__index"] = index.astype(np.int32)

            for row, idx in enumerate(index):
                record = rows[idx]
                shared = {
                    "length_bp": entry.length_bp,
                    "model": entry.model,
                    "seed": entry.seed,
                    "method": name,
                    "projection": projection,
                    "baseline": spec.get("baseline"),
                    "record_id": record.record_id,
                    "label": int(record.label),
                    "in_paired_subset": bool(in_subset[idx]),
                }

                # --- Experiment A: localization (positives only) ---
                loc_k = localization_k(record, evidence[idx], top_k)
                if record.label == 1:
                    for orientation, scores in (
                        ("forward", nuc_f[row]),
                        ("rc_aligned", aligned_r[row]),
                    ):
                        metrics = localization_metrics(
                            scores, evidence[idx], k=loc_k
                        )
                        localization_rows.append(
                            {**shared, "orientation": orientation, **metrics}
                        )

                # --- Experiment B: RC explanation consistency ---
                consistency = rc_consistency_metrics(
                    nuc_f[row], aligned_r[row], k=top_k
                )
                loc_f = localization_metrics(nuc_f[row], evidence[idx], k=loc_k)
                loc_r = localization_metrics(aligned_r[row], evidence[idx], k=loc_k)
                localization_delta = (
                    float(loc_f["precision_at_k"] - loc_r["precision_at_k"])
                    if record.label == 1
                    else float("nan")
                )
                consistency_rows.append(
                    {
                        **shared,
                        **consistency,
                        "localization_precision_forward": loc_f["precision_at_k"],
                        "localization_precision_rc": loc_r["precision_at_k"],
                        "localization_precision_difference": localization_delta,
                    }
                )

                # --- Experiment C: prediction vs explanation ---
                relationship_rows.append(
                    {
                        **shared,
                        "prob_forward": float(prob_f[idx]),
                        "prob_rc": float(prob_r[idx]),
                        "abs_prob_difference": float(abs(prob_f[idx] - prob_r[idx])),
                        "logit_forward": float(logit_f[idx]),
                        "logit_rc": float(logit_r[idx]),
                        "abs_logit_difference": float(abs(logit_f[idx] - logit_r[idx])),
                        "predicted_forward": int(prob_f[idx] >= 0.5),
                        "predicted_rc": int(prob_r[idx] >= 0.5),
                        "same_predicted_class": bool(
                            (prob_f[idx] >= 0.5) == (prob_r[idx] >= 0.5)
                        ),
                        "correct_forward": bool(
                            int(prob_f[idx] >= 0.5) == int(record.label)
                        ),
                        "spearman": consistency["spearman"],
                        "top_k_overlap": consistency["top_k_overlap"],
                        "localization_precision_difference": localization_delta,
                        "degenerate": consistency["degenerate"],
                    }
                )

            if verbose:
                print(f"[step03] {entry.key}  {name}: {len(index)} sequences")

        # Parameter-randomization sanity check, once per model.
        rand_spec = next(
            (s for s in specs if s["name"].startswith(config["randomization_check"]["method"])),
            specs[0],
        )
        randomization_rows.append(
            {
                "length_bp": entry.length_bp,
                "model": entry.model,
                "seed": entry.seed,
                **_randomization_check(
                    entry, model, x_fwd, fwd_np, rand_spec, config, device
                ),
            }
        )

        fingerprint_after = weights_fingerprint(model)
        if fingerprint_before != fingerprint_after:
            raise RuntimeError(
                f"model weights changed during attribution for {entry.key}"
            )

        array_path = array_dir / f"{entry.key}.npz"
        np.savez_compressed(
            array_path,
            record_ids=np.array(ids),
            labels=labels,
            motif_mask=masks,
            evidence_mask=evidence,
            prob_forward=prob_f,
            prob_rc=prob_r,
            **saved_arrays,
        )
        import hashlib

        array_manifest.append(
            {
                "key": entry.key,
                "path": str(array_path),
                "bytes": array_path.stat().st_size,
                "sha256": hashlib.sha256(array_path.read_bytes()).hexdigest(),
                "weights_fingerprint": fingerprint_before,
                "weights_unchanged": True,
            }
        )

    lengths = sorted(by_length)
    return {
        "config": config,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": str(device),
            "hostname": platform.node(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
            "hip_version": getattr(torch.version, "hip", None),
            "rocm_blas_workaround": workaround_state(),
            "gpu_name": (
                torch.cuda.get_device_name(0)
                if device.type == "cuda" and torch.cuda.is_available()
                else None
            ),
        },
        "checkpoint_verification": verifications,
        "method_availability": method_availability,
        "sampling": {
            "test_sequences_per_length": {
                str(k): len(v) for k, v in by_length.items()
            },
            "positive_subset_rule": config["positive_subset"]["rule"],
            "positive_subset_size": subset_size,
            "positive_subset_ids": {str(k): v for k, v in subset_ids.items()},
        },
        "random_reference": {
            str(length): random_reference(length, *_reference_width_and_k(
                by_length[length], motif_width, top_k
            ))
            for length in lengths
        },
        "localization": localization_rows,
        "consistency": consistency_rows,
        "relationship": relationship_rows,
        "randomization_check": randomization_rows,
        "array_manifest": array_manifest,
        "runtime_seconds": round(time.time() - started, 1),
    }
