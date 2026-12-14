"""Loading the Step 2 checkpoints for attribution, without disturbing them.

Step 3 is a read-only consumer of Step 2's models. Two invariants are enforced
here rather than trusted:

- every checkpoint is verified against the SHA-256 recorded in Step 2's
  ``checkpoint_manifest.json`` before it is used, so a silently corrupted or
  re-trained file cannot enter the results;
- a fingerprint of the loaded weights is taken before and after attribution, so
  an accidental in-place modification (a stray optimiser step, an attribution
  method that writes to a parameter) is caught rather than reported as a
  finding.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import torch

from strandxai.nn.cnn import CNNConfig, build_model
from strandxai.nn.experiment import REPO_ROOT

__all__ = [
    "CheckpointEntry",
    "default_manifest_path",
    "load_manifest",
    "load_model",
    "verify_checkpoint",
    "weights_fingerprint",
]


def default_manifest_path() -> Path:
    return REPO_ROOT / "results" / "step_02" / "checkpoint_manifest.json"


@dataclass(frozen=True)
class CheckpointEntry:
    """One Step 2 model: 150/300 bp x standard/rc_augmented x seed."""

    length_bp: int
    model: str
    seed: int
    path: Path
    sha256: str
    best_epoch: int
    n_parameters: int

    @property
    def key(self) -> str:
        return f"L{self.length_bp}_{self.model}_seed{self.seed}"


def load_manifest(path: Path | str | None = None) -> list[CheckpointEntry]:
    payload = json.loads(Path(path or default_manifest_path()).read_text())
    return [
        CheckpointEntry(
            length_bp=int(e["length_bp"]),
            model=str(e["model"]),
            seed=int(e["seed"]),
            path=Path(e["path"]),
            sha256=str(e["sha256"]),
            best_epoch=int(e["best_epoch"]),
            n_parameters=int(e["n_parameters"]),
        )
        for e in payload
    ]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checkpoint(entry: CheckpointEntry) -> dict[str, Any]:
    """Confirm the file on disk is the one Step 2 recorded."""
    exists = entry.path.exists()
    actual = _sha256(entry.path) if exists else None
    return {
        "key": entry.key,
        "path": str(entry.path),
        "exists": exists,
        "expected_sha256": entry.sha256,
        "actual_sha256": actual,
        "matches": bool(exists and actual == entry.sha256),
    }


def weights_fingerprint(model: torch.nn.Module) -> str:
    """Order-independent digest of every parameter and buffer."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def load_model(
    entry: CheckpointEntry, device: torch.device, *, verify: bool = True
) -> torch.nn.Module:
    """Load one checkpoint in eval mode, with gradients disabled on weights.

    Parameters keep ``requires_grad=False``: attribution needs gradients with
    respect to the *input*, never the weights, and this makes an accidental
    weight update impossible rather than merely unlikely.
    """
    if verify:
        check = verify_checkpoint(entry)
        if not check["matches"]:
            raise RuntimeError(
                f"checkpoint {entry.key} failed verification: {check}"
            )
    payload = torch.load(entry.path, map_location=device, weights_only=False)
    # Checkpoints record which architecture produced them. Step 2/5 models
    # predate the tag and are the plain CNN; Step 6A's dilated models and their
    # undilated control carry an explicit one.
    architecture = payload.get("architecture", "cnn_step02")
    # Step 6A-FixedEpoch checkpoints are tagged with the Step 6A architecture
    # names ("B_undilated", "C_dilated") rather than the trainer labels; both
    # are the same DilatedDNACNN family (additive; earlier tags unchanged).
    if architecture in ("dilated", "undilated_control", "B_undilated", "C_dilated"):
        from strandxai.nn.dilated import DilatedCNNConfig, build_dilated_model

        model = build_dilated_model(DilatedCNNConfig.from_dict(payload["cnn_config"]))
    else:
        model = build_model(CNNConfig.from_dict(payload["cnn_config"]))
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def iter_models(
    entries: list[CheckpointEntry], device: torch.device
) -> Iterator[tuple[CheckpointEntry, torch.nn.Module]]:
    for entry in entries:
        yield entry, load_model(entry, device)
