"""Step 6B pipeline: the Nucleotide Transformer through the StrandXAI stack.

Reuses the established primitives rather than reimplementing them — Step 4's
perturbation operators and curve metrics, Step 6A's counterfactual builder,
Step 3's localization metrics — but drives the transformer directly instead of
going through the CNN checkpoint machinery, which does not apply to it.

Two resolutions are kept strictly apart throughout: base-resolution
mutagenesis, which retokenizes every mutant, and token-resolution gradient
attribution, which is projected onto nucleotides and always reported against
:func:`token_resolution_ceiling`.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from strandxai.data.synthetic_v2 import motif_masks
from strandxai.faithfulness import curves as curve_mod
from strandxai.faithfulness import perturbations as pert
from strandxai.foundation.attribution import (
    nt_in_silico_mutagenesis,
    nt_input_x_gradient,
    nt_integrated_gradients,
    nt_saliency,
    token_attribution_to_nucleotides,
)
from strandxai.foundation.model import NTConfig, decode_one_hot, load_nt
from strandxai.foundation.tokenization import build_token_map, token_resolution_ceiling
from strandxai.nn.cnn import CNNConfig
from strandxai.nn.dataset import build_dataloaders, encode_one_hot, load_records
from strandxai.nn.experiment import REPO_ROOT
from strandxai.nn.metrics import classification_metrics, rc_consistency_metrics
from strandxai.nn.train import TrainConfig, train_model
from strandxai.step05.pipeline import data_dir_for
from strandxai.step06a.counterfactuals import CONDITIONS, build_counterfactuals, factorial_effects
from strandxai.xai.alignment import align_nucleotide_attribution
from strandxai.xai.localization import localization_metrics
from strandxai.xai.consistency import rc_consistency_metrics as attr_rc_metrics

__all__ = ["run_system", "work_dir"]


def work_dir() -> Path:
    work = os.environ.get("WORK")
    base = Path(work) / "strandxai" if work else REPO_ROOT
    return base / "outputs" / "step_06b"


def _predict(model, one_hot: np.ndarray, device, batch_size: int = 64):
    out = []
    with torch.no_grad():
        tensor = torch.from_numpy(np.ascontiguousarray(one_hot, dtype=np.float32))
        for start in range(0, len(tensor), batch_size):
            out.append(model(tensor[start : start + batch_size].to(device)).cpu())
    logits = torch.cat(out).numpy().astype(np.float64)
    return logits, 1.0 / (1.0 + np.exp(-logits))


def _train_one(system, config, length, variant, seed, device, verbose):
    mode = config["systems"][system]["mode"]
    nt_config = NTConfig(
        model_id=config["model"]["model_id"],
        revision=config["model"]["revision"],
        mode=mode,
    )
    train_config = TrainConfig.from_dict({**config["training"][mode], "seed": seed,
                                          "rc_augment": variant == "rc_augmented"})
    loaders = build_dataloaders(
        load_records(data_dir_for(config["benchmark"])),
        length,
        batch_size=train_config.batch_size,
        rc_augment=variant == "rc_augmented",
        seed=seed,
    )
    started = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    outcome = train_model(
        loaders, CNNConfig(), train_config, device, verbose=verbose,
        model_factory=lambda _: load_nt(nt_config, device),
        state_filter=lambda m: m.trainable_state_keys(),
    )
    return outcome, nt_config, round(time.time() - started, 1), (
        round(torch.cuda.max_memory_allocated() / 1e6, 1) if device.type == "cuda" else None
    )


def run_system(
    system: str,
    config: dict[str, Any],
    *,
    device: str | torch.device = "auto",
    lengths=None,
    variants=None,
    seeds=None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train and evaluate one foundation-model system across the grid."""
    from strandxai.nn.train import resolve_device

    device = resolve_device(device) if isinstance(device, str) else device
    lengths = lengths or config["lengths"]
    variants = variants or config["models"]
    seeds = seeds or config["seeds"]
    records = load_records(data_dir_for(config["benchmark"]))
    by_id = {r.record_id: r for r in records}
    motif_a = records[0].generation["motif_a"]
    motif_b = records[0].generation["motif_b"]
    gap_range = tuple(records[0].generation["gap_range"])

    out: dict[str, Any] = {
        "system": system, "mode": config["systems"][system]["mode"],
        "classification": [], "negative_subtypes": [], "counterfactuals": [],
        "localization": [], "rc_attribution": [], "faithfulness": [],
        "checkpoints": [],
    }
    directory = work_dir() / system
    directory.mkdir(parents=True, exist_ok=True)

    for length in lengths:
        test = [r for r in records if r.split == "test" and r.length == length]
        test.sort(key=lambda r: r.record_id)
        positives = [r for r in test if r.label == 1]
        xai_subset = positives[: int(config["xai"]["subset_size"])]
        cf_subset = positives[: int(config["counterfactuals"]["n_per_config"])]
        test_one_hot = encode_one_hot([r.sequence for r in test], length).numpy()
        test_rc_one_hot = encode_one_hot([r.rc_sequence for r in test], length).numpy()

        for variant in variants:
            for seed in seeds:
                tag = f"{system}_L{length}_{variant}_seed{seed}"
                if verbose:
                    print(f"[step06b] training {tag} ...", flush=True)
                outcome, nt_config, seconds, peak = _train_one(
                    system, config, length, variant, seed, device, verbose
                )
                model = load_nt(nt_config, device)
                model.load_state_dict(outcome["state_dict"], strict=False)
                model.eval()

                path = directory / f"{tag}.pt"
                torch.save(
                    {"state_dict": outcome["state_dict"], "nt_config": nt_config.to_dict(),
                     "length": length, "variant": variant, "seed": seed,
                     "architecture": "nucleotide_transformer"},
                    path,
                )
                out["checkpoints"].append(
                    {"tag": tag, "path": str(path), "bytes": path.stat().st_size,
                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                     "trainable_parameters": model.n_parameters(True),
                     "total_parameters": model.n_parameters(),
                     "training_seconds": seconds, "peak_gpu_memory_mb": peak}
                )

                # ---------------- classification + subtypes ----------------
                logit_f, prob_f = _predict(model, test_one_hot, device)
                logit_r, prob_r = _predict(model, test_rc_one_hot, device)
                labels = np.array([r.label for r in test])
                metrics = classification_metrics(labels, prob_f)
                rc = rc_consistency_metrics(labels, prob_f, prob_r)
                out["classification"].append(
                    {"system": system, "length_bp": length, "model": variant, "seed": seed,
                     "accuracy": metrics["accuracy"], "precision": metrics["precision"],
                     "recall": metrics["recall"], "macro_f1": metrics["macro_f1"],
                     "roc_auc": metrics["roc_auc"],
                     **{k: metrics["confusion_matrix"][k] for k in ("tn", "fp", "fn", "tp")},
                     "rc_agreement_rate": rc["agreement_rate"],
                     "rc_mean_abs_prob_diff": rc["mean_abs_prob_diff"],
                     "rc_max_abs_prob_diff": rc["max_abs_prob_diff"],
                     "training_seconds": seconds, "peak_gpu_memory_mb": peak}
                )
                groups: dict[str, list[tuple[int, float]]] = {}
                for record, prob in zip(test, prob_f):
                    kind = ("positive" if record.label == 1
                            else record.generation.get("negative_kind", "unknown"))
                    groups.setdefault(kind, []).append((record.label, float(prob)))
                for kind, pairs in groups.items():
                    y = np.array([p[0] for p in pairs])
                    yhat = np.array([p[1] >= 0.5 for p in pairs]).astype(int)
                    out["negative_subtypes"].append(
                        {"system": system, "length_bp": length, "model": variant,
                         "seed": seed, "negative_kind": kind, "n": len(pairs),
                         "accuracy": float((yhat == y).mean()),
                         "mean_probability": float(np.mean([p[1] for p in pairs]))}
                    )

                # ---------------- counterfactual interaction ----------------
                rng = np.random.default_rng([60606, length, seed])
                per_condition: dict[str, dict[str, float]] = {}
                for record in cf_subset:
                    built = build_counterfactuals(
                        record, motif_a=motif_a, motif_b=motif_b,
                        gap_range=gap_range, rng=rng,
                    )
                    valid = [c for c in built if c.valid]
                    if len(valid) != len(CONDITIONS):
                        continue
                    scores = model.score_sequences([c.sequence for c in valid])
                    scores = scores.detach().cpu().numpy()
                    responses = {c.condition: float(s) for c, s in zip(valid, scores)}
                    per_condition[record.record_id] = responses
                    for condition, value in responses.items():
                        out["counterfactuals"].append(
                            {"system": system, "length_bp": length, "model": variant,
                             "seed": seed, "record_id": record.record_id,
                             "condition": condition, "logit": value,
                             "probability": float(1 / (1 + np.exp(-value)))}
                        )
                for rid, responses in per_condition.items():
                    out["counterfactuals"].append(
                        {"system": system, "length_bp": length, "model": variant,
                         "seed": seed, "record_id": rid, "condition": "FACTORIAL",
                         **factorial_effects(responses)}
                    )

                # ---------------- XAI ----------------
                self_subset = xai_subset
                sequences = [r.sequence for r in self_subset]
                rc_sequences = [r.rc_sequence for r in self_subset]
                masks = np.stack([motif_masks(r)["combined"] for r in self_subset])
                mask_a = np.stack([motif_masks(r)["motif_a"] for r in self_subset])
                mask_b = np.stack([motif_masks(r)["motif_b"] for r in self_subset])
                top_k = int(config["xai"]["top_k"])

                token_methods = {
                    "saliency_signed": lambda s: nt_saliency(model, s),
                    "input_x_gradient": lambda s: nt_input_x_gradient(model, s),
                    "integrated_gradients_zero": lambda s: nt_integrated_gradients(
                        model, s, steps=int(config["xai"]["integrated_gradient_steps"])
                    ),
                }
                maps: dict[str, np.ndarray] = {}
                rc_maps: dict[str, np.ndarray] = {}
                for name, fn in token_methods.items():
                    forward_tokens = fn(sequences)
                    reverse_tokens = fn(rc_sequences)
                    maps[name] = np.stack([
                        token_attribution_to_nucleotides(model, s, t)
                        for s, t in zip(sequences, forward_tokens)
                    ])
                    rc_native = np.stack([
                        token_attribution_to_nucleotides(model, s, t)
                        for s, t in zip(rc_sequences, reverse_tokens)
                    ])
                    rc_maps[name] = align_nucleotide_attribution(rc_native)

                ism_forward, ism_reverse = [], []
                for s, rs in zip(sequences, rc_sequences):
                    attribution, _ = nt_in_silico_mutagenesis(model, s)
                    observed = encode_one_hot([s], length).numpy()[0].argmax(axis=0)
                    ism_forward.append(
                        (attribution.sum(axis=0) - attribution[observed, np.arange(length)]) / 3
                    )
                    attribution_r, _ = nt_in_silico_mutagenesis(model, rs)
                    observed_r = encode_one_hot([rs], length).numpy()[0].argmax(axis=0)
                    ism_reverse.append(
                        (attribution_r.sum(axis=0) - attribution_r[observed_r, np.arange(length)]) / 3
                    )
                maps["in_silico_mutagenesis"] = np.stack(ism_forward)
                rc_maps["in_silico_mutagenesis"] = align_nucleotide_attribution(
                    np.stack(ism_reverse)
                )

                ceilings = [
                    token_resolution_ceiling(build_token_map(model.tokenizer, s), m, top_k)
                    for s, m in zip(sequences, masks)
                ]
                for name, values in maps.items():
                    resolution = "base" if name == "in_silico_mutagenesis" else "token"
                    for i, record in enumerate(self_subset):
                        combined = localization_metrics(values[i], masks[i], k=top_k)
                        a_only = localization_metrics(values[i], mask_a[i], k=8)
                        b_only = localization_metrics(values[i], mask_b[i], k=8)
                        magnitude = np.abs(values[i])
                        total = magnitude.sum() or np.nan
                        out["localization"].append(
                            {"system": system, "length_bp": length, "model": variant,
                             "seed": seed, "method": name, "resolution": resolution,
                             "record_id": record.record_id,
                             "precision_at_k": combined["precision_at_k"],
                             "average_precision": combined["average_precision"],
                             "mass_fraction": combined["mass_fraction"],
                             "precision_motif_a": a_only["precision_at_k"],
                             "precision_motif_b": b_only["precision_at_k"],
                             "mass_motif_a": float(magnitude[mask_a[i] > 0].sum() / total),
                             "mass_motif_b": float(magnitude[mask_b[i] > 0].sum() / total),
                             "token_resolution_ceiling": ceilings[i]}
                        )
                        consistency = attr_rc_metrics(values[i], rc_maps[name][i], k=top_k)
                        out["rc_attribution"].append(
                            {"system": system, "length_bp": length, "model": variant,
                             "seed": seed, "method": name, "resolution": resolution,
                             "record_id": record.record_id, **consistency}
                        )

                # ---------------- faithfulness ----------------
                subset_one_hot = encode_one_hot(sequences, length).numpy()
                schedule = curve_mod.build_schedule(length)
                for operator in config["faithfulness"]["operators"]:
                    replacement = pert.build_replacement(
                        operator, subset_one_hot, seed=606 + seed
                    )
                    for name, values in maps.items():
                        orders = np.stack([curve_mod.deletion_order(v) for v in values])
                        deletion, insertion = [], []
                        for i, k in enumerate(schedule):
                            selected = np.zeros((len(sequences), length), dtype=bool)
                            if k:
                                rows = np.arange(len(sequences))[:, None]
                                selected[rows, orders[:, :k]] = True
                            deletion.append(
                                _predict(model, pert.apply_replacement(
                                    subset_one_hot, replacement, selected), device)[0]
                            )
                            insertion.append(
                                _predict(model, pert.apply_replacement(
                                    subset_one_hot, replacement, ~selected), device)[0]
                            )
                        deletion = np.stack(deletion, axis=1)
                        insertion = np.stack(insertion, axis=1)
                        for i, record in enumerate(self_subset):
                            metrics = curve_mod.curve_metrics(
                                deletion[i], insertion[i], schedule, length
                            )
                            out["faithfulness"].append(
                                {"system": system, "length_bp": length, "model": variant,
                                 "seed": seed, "operator": operator, "method": name,
                                 "resolution": "base" if name == "in_silico_mutagenesis" else "token",
                                 "record_id": record.record_id, **metrics}
                            )
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    return out
