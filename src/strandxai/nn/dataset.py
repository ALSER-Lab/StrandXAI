"""Loading the Step 1 benchmark into PyTorch tensors.

The Step 1 splits are authoritative. Nothing here reassigns, reshuffles or
regenerates them: the dataset is read from disk, its labels are re-derived from
the sequences, and the stored split column is used as-is.
"""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from strandxai.data.alphabet import ALPHABET, reverse_complement
from strandxai.data.io import JSONL_NAME, read_jsonl
from strandxai.data.motifs import label_sequence
from strandxai.data.records import SequenceRecord

_BASE_INDEX = {base: i for i, base in enumerate(ALPHABET)}


def default_data_dir(version: str = "v1") -> Path:
    """Where Step 1 wrote the benchmark."""
    work = os.environ.get("WORK")
    if work:
        return Path(work) / "strandxai" / "data" / version
    return Path(__file__).resolve().parents[3] / "data" / "generated" / version


def load_records(data_dir: Path | str | None = None) -> list[SequenceRecord]:
    """Read the Step 1 records, without modifying them."""
    directory = Path(data_dir) if data_dir else default_data_dir()
    path = directory / JSONL_NAME
    if not path.exists():
        raise FileNotFoundError(
            f"Step 1 dataset not found at {path}. Generate it with "
            "`python -m strandxai.cli generate` before training."
        )
    return read_jsonl(path)


def encode_one_hot(sequences: list[str], length: int) -> torch.Tensor:
    """Encode sequences as a ``(N, 4, L)`` float tensor for ``Conv1d``.

    Channels are in ACGT order; the channel axis comes second because
    ``nn.Conv1d`` expects ``(batch, channels, positions)``.
    """
    array = np.zeros((len(sequences), len(ALPHABET), length), dtype=np.float32)
    for row, seq in enumerate(sequences):
        if len(seq) != length:
            raise ValueError(f"expected length {length}, got {len(seq)}")
        array[row, [_BASE_INDEX[b] for b in seq], np.arange(length)] = 1.0
    return torch.from_numpy(array)


def expected_label(record: SequenceRecord) -> int:
    """Re-derive a record's label from its sequence, whichever benchmark it is.

    The rule lives with the data, not with the loader: ``v1`` and ``v2a`` are
    "contains the motif on either strand", while ``v2b`` is an *interaction* —
    both motif families present at a valid spacing. Dispatching here keeps the
    leakage check honest across benchmarks instead of assuming one rule.
    """
    generation = record.generation or {}
    if generation.get("benchmark") == "v2b":
        from strandxai.data.synthetic_v2 import label_v2b

        return label_v2b(
            record.sequence,
            generation["motif_a"],
            generation["motif_b"],
            tuple(generation["gap_range"]),
        )
    return label_sequence(record.sequence, generation["motif"])


def _expected_label_rc(record: SequenceRecord) -> int:
    """Same rule applied to the reverse complement."""
    generation = record.generation or {}
    if generation.get("benchmark") == "v2b":
        from strandxai.data.synthetic_v2 import label_v2b

        return label_v2b(
            record.rc_sequence,
            generation["motif_a"],
            generation["motif_b"],
            tuple(generation["gap_range"]),
        )
    return label_sequence(record.rc_sequence, generation["motif"])


def validate_splits(records: list[SequenceRecord]) -> dict[str, object]:
    """Re-check the dataset's leakage guarantees before training on them.

    Training is the point where a leak would silently inflate every number, so
    the guarantees are re-asserted here rather than trusted from generation.
    """
    splits_by_pair: dict[str, set[str]] = defaultdict(set)
    splits_by_sequence: dict[str, set[str]] = defaultdict(set)
    label_mismatches: list[str] = []
    rc_label_mismatches: list[str] = []

    for rec in records:
        splits_by_pair[rec.pair_id].add(rec.split)
        splits_by_sequence[rec.sequence].add(rec.split)
        if expected_label(rec) != rec.label:
            label_mismatches.append(rec.record_id)
        # A reverse complement must carry the same label, or RC augmentation
        # would be training the model on wrong targets.
        if _expected_label_rc(rec) != rec.label:
            rc_label_mismatches.append(rec.record_id)

    leaked_pairs = [p for p, s in splits_by_pair.items() if len(s) > 1]
    leaked_sequences = [q for q, s in splits_by_sequence.items() if len(s) > 1]
    duplicates = len(records) - len(splits_by_sequence)

    report = {
        "n_records": len(records),
        "n_pairs": len(splits_by_pair),
        "leaked_pairs": leaked_pairs,
        "leaked_sequences": len(leaked_sequences),
        "duplicate_sequences": duplicates,
        "label_mismatches": label_mismatches,
        "rc_label_mismatches": rc_label_mismatches,
    }
    report["passed"] = not (
        leaked_pairs
        or leaked_sequences
        or duplicates
        or label_mismatches
        or rc_label_mismatches
    )
    if not report["passed"]:
        raise ValueError(f"split guarantees violated: {report}")
    return report


@dataclass
class _Encoded:
    record_ids: list[str]
    pair_ids: list[str]
    forward: torch.Tensor
    reverse: torch.Tensor
    labels: torch.Tensor


class OneHotSequenceDataset(Dataset):
    """One-hot DNA sequences with optional reverse-complement augmentation.

    Both orientations are encoded once up front — the benchmark is small enough
    to hold in memory — so augmentation costs nothing at training time.

    ``rc_augment`` replaces a training example with its reverse complement with
    probability 0.5. It is only ever enabled on the training split: validation
    drives early stopping and must stay a fixed target, and the test split is
    evaluated in both orientations explicitly rather than randomly.
    """

    def __init__(
        self,
        records: list[SequenceRecord],
        length: int,
        *,
        rc_augment: bool = False,
        force_rc: bool = False,
        seed: int = 0,
    ) -> None:
        if rc_augment and force_rc:
            raise ValueError("rc_augment and force_rc are mutually exclusive")
        subset = [r for r in records if r.length == length]
        if not subset:
            raise ValueError(f"no records of length {length}")
        for rec in subset:
            if rec.rc_sequence != reverse_complement(rec.sequence):
                raise ValueError(f"{rec.record_id}: stored rc_sequence is wrong")

        self.length = length
        self.rc_augment = rc_augment
        self.force_rc = force_rc
        self._rng = np.random.default_rng(seed)
        self.data = _Encoded(
            record_ids=[r.record_id for r in subset],
            pair_ids=[r.pair_id for r in subset],
            forward=encode_one_hot([r.sequence for r in subset], length),
            reverse=encode_one_hot([r.rc_sequence for r in subset], length),
            labels=torch.tensor([float(r.label) for r in subset], dtype=torch.float32),
        )

    def __len__(self) -> int:
        return len(self.data.record_ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        use_reverse = self.force_rc or (
            self.rc_augment and bool(self._rng.integers(0, 2))
        )
        source = self.data.reverse if use_reverse else self.data.forward
        # The label is identical for both orientations by construction, which is
        # exactly what makes this augmentation label-safe.
        return source[index], self.data.labels[index], index

    @property
    def record_ids(self) -> list[str]:
        return list(self.data.record_ids)

    @property
    def labels(self) -> np.ndarray:
        return self.data.labels.numpy()

    def reseed(self, seed: int) -> None:
        """Reset the augmentation stream, so an epoch can be replayed exactly."""
        self._rng = np.random.default_rng(seed)


def build_dataloaders(
    records: list[SequenceRecord],
    length: int,
    *,
    batch_size: int,
    rc_augment: bool,
    seed: int,
) -> dict[str, DataLoader]:
    """Train/val/test loaders honouring the Step 1 split assignment.

    ``num_workers=0`` is deliberate: the data is already resident in memory, and
    a single process keeps the augmentation stream reproducible.
    """
    by_split: dict[str, list[SequenceRecord]] = defaultdict(list)
    for rec in records:
        by_split[rec.split].append(rec)

    # Fixed per-split offsets: ``hash()`` on strings is salted per process and
    # would make the augmentation stream irreproducible across runs.
    split_offset = {"train": 0, "val": 101, "test": 202}
    generator = torch.Generator().manual_seed(seed)
    loaders: dict[str, DataLoader] = {}
    for split in ("train", "val", "test"):
        dataset = OneHotSequenceDataset(
            by_split[split],
            length,
            rc_augment=rc_augment and split == "train",
            seed=seed + split_offset[split],
        )
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=split == "train",
            num_workers=0,
            drop_last=False,
            generator=generator if split == "train" else None,
        )
    return loaders


def split_tensors(
    records: list[SequenceRecord], length: int, split: str = "test"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    """Forward and reverse-complement tensors for a split, aligned by index.

    Returns ``(forward, reverse, labels, record_ids)`` so that a model can be
    scored on a sequence and on its reverse complement with the correspondence
    preserved exactly.
    """
    subset = [r for r in records if r.length == length and r.split == split]
    dataset = OneHotSequenceDataset(subset, length)
    return (
        dataset.data.forward,
        dataset.data.reverse,
        dataset.data.labels,
        dataset.record_ids,
    )
