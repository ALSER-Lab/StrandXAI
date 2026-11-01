"""Step 7 orchestration.

Runs the established Step 6A (dilated CNN) and Step 6B (Nucleotide
Transformer) stacks against the real-read dataset and its length-matched
synthetic control, so the only thing that differs between the two arms is the
background's realism. Adds Experiment B, native species classification, which
carries no motif ground truth and is analysed separately.
"""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from strandxai.nn.cnn import CNNConfig
from strandxai.nn.dilated import DilatedCNNConfig, build_dilated_model
from strandxai.nn.dataset import encode_one_hot
from strandxai.nn.experiment import REPO_ROOT
from strandxai.nn.metrics import classification_metrics
from strandxai.nn.train import TrainConfig, resolve_device, set_seed

__all__ = ["run_species_experiment", "species_rows"]


def _work() -> Path:
    work = os.environ.get("WORK")
    return Path(work) / "strandxai" if work else REPO_ROOT


def species_rows(path: Path | None = None) -> list[dict[str, Any]]:
    path = path or (_work() / "data" / "species101" / "reads.csv")
    with Path(path).open() as handle:
        return list(csv.DictReader(handle))


class _SpeciesCNN(torch.nn.Module):
    """Dilated feature extractor with a multi-class head.

    Same body as Step 6A's Model C so the architecture is not a new variable;
    only the output dimension changes.
    """

    def __init__(self, n_classes: int, config: DilatedCNNConfig | None = None):
        super().__init__()
        base = build_dilated_model(config)
        self.features = base.features
        self.pool = base.pool
        self.head = torch.nn.Sequential(
            torch.nn.Flatten(), torch.nn.Dropout(0.2),
            torch.nn.Linear(base.config.conv_channels[-1], 64), torch.nn.ReLU(),
            torch.nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


def run_species_experiment(
    config: dict[str, Any], *, device: str = "auto", verbose: bool = True
) -> dict[str, Any]:
    """Experiment B — species classification with a run-independent test set.

    Training and validation come from one run per species; the test set is a
    *different run from a different study* per species. Because those runs also
    differ in platform, a drop on test confounds run with platform, and the
    report says so rather than claiming clean run-independence.
    """
    device = resolve_device(device)
    rows = species_rows()
    species = sorted({r["species"] for r in rows})
    index = {name: i for i, name in enumerate(species)}
    length = int(config["species"]["read_length"])

    def _tensor(split: str):
        subset = [r for r in rows if r["split"] == split]
        if not subset:
            return None, None, []
        x = encode_one_hot([r["sequence"] for r in subset], length)
        y = torch.tensor([index[r["species"]] for r in subset])
        return x, y, subset

    splits = {s: _tensor(s) for s in ("train", "val", "test")}
    out: dict[str, Any] = {"species": species, "rows": [], "per_species": []}

    for seed in config["seeds"]:
        set_seed(seed)
        model = _SpeciesCNN(len(species)).to(device)
        optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        criterion = torch.nn.CrossEntropyLoss()
        x_tr, y_tr, _ = splits["train"]
        x_va, y_va, _ = splits["val"]
        best_state, best_acc, bad = None, -1.0, 0
        for epoch in range(1, int(config["species"].get("epochs", 25)) + 1):
            model.train()
            perm = torch.randperm(len(x_tr))
            for start in range(0, len(perm), 128):
                idx = perm[start : start + 128]
                optimiser.zero_grad(set_to_none=True)
                loss = criterion(model(x_tr[idx].to(device)), y_tr[idx].to(device))
                loss.backward(); optimiser.step()
            model.eval()
            with torch.no_grad():
                preds = []
                for start in range(0, len(x_va), 256):
                    preds.append(model(x_va[start : start + 256].to(device)).argmax(1).cpu())
                accuracy = float((torch.cat(preds) == y_va).float().mean())
            if accuracy > best_acc:
                best_acc, bad = accuracy, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= 6:
                    break
        model.load_state_dict(best_state); model.eval()

        for split in ("val", "test"):
            x, y, subset = splits[split]
            if x is None:
                continue
            with torch.no_grad():
                logits = torch.cat([
                    model(x[s : s + 256].to(device)).cpu() for s in range(0, len(x), 256)
                ])
            predicted = logits.argmax(1)
            out["rows"].append({
                "experiment": "species", "seed": seed, "split": split,
                "n": len(subset), "accuracy": float((predicted == y).float().mean()),
                "run_independent": split == "test",
            })
            for name in species:
                mask = np.array([r["species"] == name for r in subset])
                if mask.sum():
                    out["per_species"].append({
                        "seed": seed, "split": split, "species": name,
                        "n": int(mask.sum()),
                        "accuracy": float((predicted.numpy()[mask] == index[name]).mean()),
                    })
        # Strand consistency on the held-out run.
        x_te, y_te, subset_te = splits["test"]
        if x_te is not None:
            rc = encode_one_hot(
                [__import__("strandxai.real_reads.fastq", fromlist=["x"]).reverse_complement(r["sequence"])
                 for r in subset_te], length)
            with torch.no_grad():
                a = torch.cat([model(x_te[s:s+256].to(device)).cpu() for s in range(0, len(x_te), 256)]).argmax(1)
                b = torch.cat([model(rc[s:s+256].to(device)).cpu() for s in range(0, len(rc), 256)]).argmax(1)
            out["rows"].append({
                "experiment": "species_rc", "seed": seed, "split": "test",
                "n": len(subset_te), "rc_agreement_rate": float((a == b).float().mean()),
                "run_independent": True,
            })
        if verbose:
            print(f"[step07] species seed {seed}: val {best_acc:.4f}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out
