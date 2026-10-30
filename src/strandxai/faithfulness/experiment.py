"""Step 4 orchestration: Experiments A–F in one pass over the 12 CNNs.

Attributions are **read from Step 3's stored arrays**, never recomputed: the
arrays are verified against their recorded SHA-256 first, so the explanations
being evaluated are provably the ones Step 3 reported.

Evaluation budget is held constant across everything being compared. For one
(model, sequence) the same step schedule, the same position-selection policy
and the same number of forward passes are used for every method, every control
and every operator, so the operator is the only variable in Experiment C.

Forward and reverse-complement runs share a **coupled** replacement table: the
RC table is the channel-complemented, position-reversed forward table, so a
biological position receives corresponding complemented replacements in both
orientations even for the stochastic operators.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from strandxai.data.records import SequenceRecord, attribution_mask
from strandxai.nn.dataset import encode_one_hot, load_records
from strandxai.nn.experiment import REPO_ROOT
from strandxai.nn.rocm_compat import workaround_state
from strandxai.nn.train import resolve_device
from strandxai.xai.alignment import (
    align_channel_attribution,
    align_nucleotide_attribution,
)
from strandxai.xai.models import load_manifest, load_model, verify_checkpoint, weights_fingerprint
from strandxai.faithfulness import curves as curve_mod
from strandxai.faithfulness import perturbations as pert
from strandxai.faithfulness import rankings as rank_mod
from strandxai.faithfulness import signal_background as sb
from strandxai.faithfulness import validity as val_mod

__all__ = ["default_array_dir", "run_experiment"]

#: Lower is better for these; the ranking helper needs to know which way is up.
LOWER_IS_BETTER = {"deletion_auc", "deletion_auc_normalised", "sufficiency"}


def default_array_dir() -> Path:
    work = os.environ.get("WORK")
    base = Path(work) / "strandxai" / "outputs" if work else REPO_ROOT / "outputs"
    return base / "step_04"


def _step03_array_dir() -> Path:
    work = os.environ.get("WORK")
    base = Path(work) / "strandxai" / "outputs" if work else REPO_ROOT / "outputs"
    return base / "step_03" / "attributions"


def _verify_step03_arrays(
    summary_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Checksum the attribution arrays an earlier step recorded.

    ``summary_path`` lets a later step point at its own attribution run; the
    default keeps Step 4 reading Step 3's, unchanged.
    """
    summary = json.loads(
        Path(
            summary_path
            or (REPO_ROOT / "results" / "step_03" / "experiment_summary.json")
        ).read_text()
    )
    checks = []
    for entry in summary["array_manifest"]:
        path = Path(entry["path"])
        actual = (
            hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
        )
        checks.append(
            {
                "key": entry["key"],
                "exists": path.exists(),
                "matches": actual == entry["sha256"],
            }
        )
    if not all(c["matches"] for c in checks):
        bad = [c["key"] for c in checks if not c["matches"]]
        raise RuntimeError(f"Step 3 attribution arrays failed verification: {bad}")
    return checks


def _control_attributions(
    length: int, motif_mask: np.ndarray, reference: np.ndarray, seed: int
) -> dict[str, np.ndarray]:
    """Random, reversed and oracle maps, one per sequence."""
    rng = np.random.default_rng(seed)
    random_map = rng.normal(size=reference.shape)
    # Reversed: positions are ranked by |attribution|, so simply negating a map
    # leaves its ranking identical. Subtracting each magnitude from the row
    # maximum genuinely inverts the order, putting the least-attributed
    # positions first -- which is what this control is for.
    magnitude = np.abs(reference)
    reversed_map = magnitude.max(axis=-1, keepdims=True) - magnitude
    # Oracle: motif positions first, in a fixed order, everything else below.
    oracle = motif_mask.astype(np.float64) * 10.0
    oracle = oracle + rng.normal(scale=1e-6, size=oracle.shape)
    return {"random": random_map, "reversed": reversed_map, "oracle_motif": oracle}


def _responses(
    model: torch.nn.Module, x: np.ndarray, device: torch.device, batch_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Logits and probabilities for a stack of one-hot inputs."""
    out = []
    with torch.no_grad():
        tensor = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        for start in range(0, len(tensor), batch_size):
            batch = tensor[start : start + batch_size].to(device)
            logits = model(batch)
            out.append((logits.squeeze(-1) if logits.dim() > 1 else logits).cpu())
    logits = torch.cat(out).numpy().astype(np.float64)
    return logits, 1.0 / (1.0 + np.exp(-logits))


def _curve_scores(
    model: torch.nn.Module,
    one_hot: np.ndarray,
    replacement: np.ndarray,
    orders: np.ndarray,
    schedule: list[int],
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deletion and insertion curves for a whole batch of sequences at once.

    Returns ``(deletion_logit, insertion_logit, deletion_prob, insertion_prob)``
    each shaped ``(n_sequences, n_steps)``.
    """
    n, _, length = one_hot.shape
    steps = len(schedule)
    deletion_inputs = np.empty((n * steps, 4, length), dtype=np.float32)
    insertion_inputs = np.empty((n * steps, 4, length), dtype=np.float32)

    for i, k in enumerate(schedule):
        selected = np.zeros((n, length), dtype=bool)
        if k:
            rows = np.arange(n)[:, None]
            selected[rows, orders[:, :k]] = True
        # Deletion: perturb the top-k of the original.
        deletion_inputs[i * n : (i + 1) * n] = pert.apply_replacement(
            one_hot, replacement, selected
        )
        # Insertion: restore the top-k into the fully perturbed sequence,
        # i.e. perturb everything *except* the top-k.
        insertion_inputs[i * n : (i + 1) * n] = pert.apply_replacement(
            one_hot, replacement, ~selected
        )

    del_logit, del_prob = _responses(model, deletion_inputs, device, batch_size)
    ins_logit, ins_prob = _responses(model, insertion_inputs, device, batch_size)
    reshape = lambda a: a.reshape(steps, n).T  # noqa: E731
    return reshape(del_logit), reshape(ins_logit), reshape(del_prob), reshape(ins_prob)


def run_experiment(
    config: dict[str, Any],
    *,
    device: str | torch.device = "auto",
    array_dir: Path | str | None = None,
    limit_models: int | None = None,
    verbose: bool = True,
    manifest_path: Path | str | None = None,
    attribution_dir: Path | str | None = None,
    attribution_summary_path: Path | str | None = None,
    data_dir: Path | str | None = None,
    extra_maps: dict[str, dict[str, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Run Experiments A-F.

    The four path arguments let a later step evaluate its *own* checkpoints and
    attribution arrays; their defaults reproduce Step 4 exactly.
    ``extra_maps`` injects additional attribution maps keyed by checkpoint, used
    by Step 5 to score synthetic explanations of known quality alongside the
    real methods on identical sequences.
    """
    device = resolve_device(device) if isinstance(device, str) else device
    array_dir = Path(array_dir or default_array_dir())
    attribution_dir = Path(attribution_dir or _step03_array_dir())
    array_dir.mkdir(parents=True, exist_ok=True)

    top_k = int(config["top_k"])
    batch_size = int(config["batch_size"])
    methods = list(config["methods"])
    controls = list(config["controls"])
    operators = list(config["curve_operators"])
    targeted = config["targeted_operator"]
    floor = float(config["normalisation_floor"])

    checkpoint_checks = [verify_checkpoint(e) for e in load_manifest(manifest_path)]
    if not all(c["matches"] for c in checkpoint_checks):
        raise RuntimeError("checkpoint verification failed")
    array_checks = _verify_step03_arrays(attribution_summary_path)

    records = load_records(data_dir)
    test_records = {r.record_id: r for r in records if r.split == "test"}
    partners: dict[str, SequenceRecord] = {}
    for record in records:
        if record.split == "test" and record.label == 0:
            partners[record.pair_id] = record

    entries = load_manifest(manifest_path)
    if limit_models:
        entries = entries[:limit_models]

    faithfulness_rows: list[dict[str, Any]] = []
    validity_rows: list[dict[str, Any]] = []
    intervention_rows: list[dict[str, Any]] = []
    signal_rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    curve_store: dict[str, np.ndarray] = {}
    started = time.time()

    for entry in entries:
        arrays = np.load(attribution_dir / f"{entry.key}.npz", allow_pickle=True)
        record_ids = [str(r) for r in arrays["record_ids"]]
        labels = arrays["labels"]
        masks = arrays["motif_mask"]

        # The paired subset: exactly Step 3's mutagenesis subset.
        subset_index = arrays["in_silico_mutagenesis__index"]
        negative_index = np.array(
            [i for i, lab in enumerate(labels) if lab == 0][
                : int(config["negatives"]["size"])
            ]
        ) if config["negatives"]["evaluate"] else np.array([], dtype=int)

        model = load_model(entry, device)
        fingerprint_before = weights_fingerprint(model)

        for population, index in (("positive", subset_index), ("negative", negative_index)):
            if index.size == 0:
                continue
            rows = [test_records[record_ids[i]] for i in index]
            one_hot = encode_one_hot([r.sequence for r in rows], entry.length_bp).numpy()
            rc_one_hot = encode_one_hot(
                [r.rc_sequence for r in rows], entry.length_bp
            ).numpy()
            mask_subset = masks[index]
            schedule = curve_mod.build_schedule(entry.length_bp)

            # Attribution maps: Step 3's, plus the three controls.
            maps: dict[str, np.ndarray] = {}
            rc_maps: dict[str, np.ndarray] = {}
            for method in methods:
                key = f"{method}__forward"
                if key not in arrays.files:
                    continue
                method_index = arrays[f"{method}__index"]
                lookup = {int(v): j for j, v in enumerate(method_index)}
                if not all(int(i) in lookup for i in index):
                    continue  # method was not evaluated on this population
                picks = [lookup[int(i)] for i in index]
                maps[method] = arrays[key][picks]
                rc_maps[method] = arrays[f"{method}__rc_aligned"][picks]
            if not maps:
                continue
            reference_map = maps[sorted(maps)[0]]
            for name, values in _control_attributions(
                entry.length_bp, mask_subset, reference_map, int(config["control_seed"])
            ).items():
                maps[name] = values
                rc_maps[name] = values  # controls are orientation-independent by design
            # Step 5 injects synthetic explanations of known localization
            # quality here, so they are scored on exactly the same sequences,
            # operators and schedule as the real methods.
            # Contract: an injected array is aligned to the checkpoint's full
            # record order, exactly like Step 3's stored arrays, so it indexes
            # with the same `index` and stays paired with the real methods.
            for name, values in (extra_maps or {}).get(entry.key, {}).items():
                if values.shape[0] != len(record_ids):
                    raise ValueError(
                        f"injected map {name!r} has {values.shape[0]} rows, "
                        f"expected {len(record_ids)} for {entry.key}"
                    )
                maps[name] = values[index]
                rc_maps[name] = values[index]

            # Coupled replacement tables, drawn once per operator per population.
            for operator in operators:
                seed = int(config["perturbation_seed"]) + hash(
                    (entry.key, population, operator)
                ) % 100000
                replacement = pert.build_replacement(operator, one_hot, seed=seed)
                rc_replacement = align_channel_attribution(replacement)

                # --- Experiment A: what did this operator do to the sequence? ---
                full = np.ones((len(rows), entry.length_bp), dtype=bool)
                fully_perturbed = pert.apply_replacement(one_hot, replacement, full)
                for i, record in enumerate(rows):
                    row = val_mod.validity_metrics(
                        one_hot[i : i + 1],
                        fully_perturbed[i : i + 1],
                        operator=operator,
                        selected=full[i : i + 1],
                    )[0]
                    validity_rows.append(
                        {
                            "length_bp": entry.length_bp,
                            "model": entry.model,
                            "seed": entry.seed,
                            "population": population,
                            "record_id": record.record_id,
                            **row,
                        }
                    )

                # --- Experiment B/C/D: curves per attribution map ---
                for method, attribution in maps.items():
                    orders = np.stack(
                        [curve_mod.deletion_order(a) for a in attribution]
                    )
                    dl, il, dp, ip = _curve_scores(
                        model, one_hot, replacement, orders, schedule, device, batch_size
                    )
                    # Step 3 stores RC maps already pulled back into forward
                    # coordinates. To rank positions of the RC *sequence* the
                    # map has to go back to RC coordinates; the alignment is an
                    # involution, so applying it again does exactly that.
                    rc_native = align_nucleotide_attribution(rc_maps[method])
                    rc_orders = np.stack(
                        [curve_mod.deletion_order(a) for a in rc_native]
                    )
                    rc_dl, rc_il, _, _ = _curve_scores(
                        model, rc_one_hot, rc_replacement, rc_orders,
                        schedule, device, batch_size,
                    )
                    curve_store[
                        f"{entry.key}__{population}__{operator}__{method}__deletion"
                    ] = dl.astype(np.float32)
                    curve_store[
                        f"{entry.key}__{population}__{operator}__{method}__insertion"
                    ] = il.astype(np.float32)

                    for i, record in enumerate(rows):
                        metrics = curve_mod.curve_metrics(
                            dl[i], il[i], schedule, entry.length_bp,
                            normalisation_floor=floor,
                        )
                        prob_metrics = curve_mod.curve_metrics(
                            dp[i], ip[i], schedule, entry.length_bp,
                            normalisation_floor=floor,
                        )
                        rc_metrics = curve_mod.curve_metrics(
                            rc_dl[i], rc_il[i], schedule, entry.length_bp,
                            normalisation_floor=floor,
                        )
                        faithfulness_rows.append(
                            {
                                "length_bp": entry.length_bp,
                                "model": entry.model,
                                "seed": entry.seed,
                                "population": population,
                                "operator": operator,
                                "method": method,
                                "record_id": record.record_id,
                                "label": int(record.label),
                                "is_control": method in controls,
                                **metrics,
                                "deletion_auc_prob": prob_metrics["deletion_auc"],
                                "insertion_auc_prob": prob_metrics["insertion_auc"],
                                "rc_deletion_auc": rc_metrics["deletion_auc"],
                                "rc_insertion_auc": rc_metrics["insertion_auc"],
                                "rc_comprehensiveness": rc_metrics["comprehensiveness"],
                                "rc_deletion_auc_normalised": rc_metrics["deletion_auc_normalised"],
                                "rc_normalisable": rc_metrics["normalisable"],
                            }
                        )

            # --- Experiment E: signal vs background (real methods only) ---
            if population == "positive":
                for method in methods:
                    if method not in maps or method in controls:
                        continue
                    for i, record in enumerate(rows):
                        stats = sb.region_statistics(
                            maps[method][i], rc_maps[method][i], mask_subset[i], k=top_k
                        )
                        signal_rows.append(
                            {
                                "length_bp": entry.length_bp,
                                "model": entry.model,
                                "seed": entry.seed,
                                "method": method,
                                "record_id": record.record_id,
                                **stats,
                            }
                        )
                        for row in sb.threshold_sensitivity(
                            maps[method][i], rc_maps[method][i],
                            quantiles=tuple(config["threshold_quantiles"]),
                        ):
                            threshold_rows.append(
                                {
                                    "length_bp": entry.length_bp,
                                    "model": entry.model,
                                    "seed": entry.seed,
                                    "method": method,
                                    "record_id": record.record_id,
                                    **row,
                                }
                            )

                # --- Experiment F: controlled motif intervention ---
                partner_one_hot = []
                usable = []
                for i, record in enumerate(rows):
                    partner = partners.get(record.pair_id)
                    if partner is None or record.motif_start is None:
                        continue
                    usable.append(i)
                    partner_one_hot.append(
                        encode_one_hot([partner.sequence], entry.length_bp).numpy()[0]
                    )
                if usable:
                    partner_stack = np.stack(partner_one_hot)
                    selected = np.zeros((len(usable), entry.length_bp), dtype=bool)
                    for j, i in enumerate(usable):
                        record = rows[i]
                        selected[j, record.motif_start : record.motif_end] = True
                    base = one_hot[usable]
                    intervened = pert.apply_replacement(base, partner_stack, selected)
                    original_logit, original_prob = _responses(
                        model, base, device, batch_size
                    )
                    counter_logit, counter_prob = _responses(
                        model, intervened, device, batch_size
                    )
                    for j, i in enumerate(usable):
                        record = rows[i]
                        motif_slice = slice(record.motif_start, record.motif_end)
                        attribution_in_motif = {
                            m: float(np.abs(maps[m][i][motif_slice]).sum())
                            / float(np.abs(maps[m][i]).sum() or np.nan)
                            for m in methods
                            if m in maps
                        }
                        intervention_rows.append(
                            {
                                "length_bp": entry.length_bp,
                                "model": entry.model,
                                "seed": entry.seed,
                                "record_id": record.record_id,
                                "logit_original": float(original_logit[j]),
                                "logit_motif_replaced": float(counter_logit[j]),
                                "logit_drop": float(original_logit[j] - counter_logit[j]),
                                "prob_original": float(original_prob[j]),
                                "prob_motif_replaced": float(counter_prob[j]),
                                "prob_drop": float(original_prob[j] - counter_prob[j]),
                                "flipped_to_negative": bool(counter_prob[j] < 0.5),
                                **{
                                    f"mass_fraction_{m}": v
                                    for m, v in attribution_in_motif.items()
                                },
                            }
                        )
                    validity_rows.extend(
                        {
                            "length_bp": entry.length_bp,
                            "model": entry.model,
                            "seed": entry.seed,
                            "population": "positive",
                            "record_id": rows[i].record_id,
                            **row,
                        }
                        for i, row in zip(
                            usable,
                            val_mod.validity_metrics(
                                base, intervened, operator=targeted, selected=selected
                            ),
                        )
                    )

        if weights_fingerprint(model) != fingerprint_before:
            raise RuntimeError(f"model weights changed during Step 4 for {entry.key}")
        if verbose:
            print(f"[step04] {entry.key}: {len(faithfulness_rows)} faithfulness rows so far")

    curve_path = array_dir / "curves.npz"
    np.savez_compressed(curve_path, **curve_store)
    curve_digest = hashlib.sha256(curve_path.read_bytes()).hexdigest()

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
            "rocm_blas_workaround": workaround_state(),
            "gpu_name": (
                torch.cuda.get_device_name(0)
                if device.type == "cuda" and torch.cuda.is_available()
                else None
            ),
        },
        "checkpoint_verification": checkpoint_checks,
        "step03_array_verification": array_checks,
        "operators": {
            name: pert.OPERATORS[name].__dict__ for name in operators + [targeted]
        },
        "schedule_by_length": {
            str(length): curve_mod.build_schedule(length) for length in (150, 300)
        },
        "faithfulness": faithfulness_rows,
        "validity": validity_rows,
        "interventions": intervention_rows,
        "signal_background": signal_rows,
        "threshold_sensitivity": threshold_rows,
        "curve_array": {
            "path": str(curve_path),
            "bytes": curve_path.stat().st_size,
            "sha256": curve_digest,
        },
        "runtime_seconds": round(time.time() - started, 1),
    }
