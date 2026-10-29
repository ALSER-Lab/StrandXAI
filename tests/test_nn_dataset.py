"""Dataset, encoding and leakage tests for the Step 2 PyTorch layer."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from strandxai.data.alphabet import reverse_complement  # noqa: E402
from strandxai.data.motifs import label_sequence  # noqa: E402
from strandxai.nn.dataset import (  # noqa: E402
    OneHotSequenceDataset,
    build_dataloaders,
    encode_one_hot,
    split_tensors,
    validate_splits,
)


def test_one_hot_shape_and_channel_order():
    encoded = encode_one_hot(["ACGT"], 4)
    assert encoded.shape == (1, 4, 4)  # (batch, channels, positions) for Conv1d
    np.testing.assert_array_equal(encoded[0].numpy(), np.eye(4, dtype=np.float32))
    # Exactly one base is set at every position.
    assert torch.all(encoded.sum(dim=1) == 1)


def test_one_hot_rejects_wrong_length():
    with pytest.raises(ValueError, match="expected length"):
        encode_one_hot(["ACGT"], 8)


def test_split_guarantees_hold_on_the_real_dataset(step2_records):
    report = validate_splits(step2_records)
    assert report["passed"]
    assert report["n_records"] == 4000
    assert report["n_pairs"] == 2000
    assert report["leaked_pairs"] == []
    assert report["duplicate_sequences"] == 0
    assert report["label_mismatches"] == []
    assert report["rc_label_mismatches"] == []


def test_dataset_preserves_identifiers_and_labels(step2_records):
    subset = [r for r in step2_records if r.length == 150 and r.split == "test"]
    dataset = OneHotSequenceDataset(subset, 150)
    assert len(dataset) == len(subset) == 300
    assert dataset.record_ids == [r.record_id for r in subset]
    np.testing.assert_array_equal(
        dataset.labels, np.array([float(r.label) for r in subset], dtype=np.float32)
    )


def test_dataloaders_respect_the_step1_split_assignment(step2_records):
    loaders = build_dataloaders(
        step2_records, 150, batch_size=32, rc_augment=False, seed=0
    )
    sizes = {name: len(loader.dataset) for name, loader in loaders.items()}
    assert sizes == {"train": 1400, "val": 300, "test": 300}
    ids = {name: set(loader.dataset.record_ids) for name, loader in loaders.items()}
    assert not ids["train"] & ids["val"]
    assert not ids["train"] & ids["test"]
    assert not ids["val"] & ids["test"]


def test_rc_augmentation_only_applies_to_training(step2_records):
    loaders = build_dataloaders(
        step2_records, 150, batch_size=32, rc_augment=True, seed=0
    )
    assert loaders["train"].dataset.rc_augment is True
    assert loaders["val"].dataset.rc_augment is False
    assert loaders["test"].dataset.rc_augment is False


def test_rc_augmentation_returns_both_orientations_with_the_same_label(step2_records):
    subset = [r for r in step2_records if r.length == 150][:50]
    dataset = OneHotSequenceDataset(subset, 150, rc_augment=True, seed=1)
    forward_hits = reverse_hits = 0
    for _ in range(40):
        x, y, idx = dataset[0]
        # Whichever orientation is served, the target is unchanged.
        assert float(y) == float(subset[0].label)
        if torch.equal(x, dataset.data.forward[0]):
            forward_hits += 1
        elif torch.equal(x, dataset.data.reverse[0]):
            reverse_hits += 1
        else:
            pytest.fail("augmented sample matched neither orientation")
    assert forward_hits > 0 and reverse_hits > 0


def test_augmented_labels_are_genuinely_correct_for_the_rc_sequence(step2_records):
    motif = step2_records[0].generation["motif"]
    for rec in step2_records[:300]:
        assert label_sequence(rec.rc_sequence, motif) == rec.label
        assert rec.rc_sequence == reverse_complement(rec.sequence)


def test_augmentation_stream_is_reproducible(step2_records):
    subset = [r for r in step2_records if r.length == 150][:20]
    first = OneHotSequenceDataset(subset, 150, rc_augment=True, seed=7)
    second = OneHotSequenceDataset(subset, 150, rc_augment=True, seed=7)
    draws_a = [torch.equal(first[i % 20][0], first.data.reverse[i % 20]) for i in range(60)]
    draws_b = [torch.equal(second[i % 20][0], second.data.reverse[i % 20]) for i in range(60)]
    assert draws_a == draws_b


def test_test_tensors_align_forward_reverse_and_labels(step2_records):
    forward, reverse, labels, ids = split_tensors(step2_records, 300)
    assert forward.shape == reverse.shape == (300, 4, 300)
    assert len(labels) == len(ids) == 300
    lookup = {r.record_id: r for r in step2_records}
    for position in (0, 17, 299):
        record = lookup[ids[position]]
        np.testing.assert_array_equal(
            reverse[position].numpy(), encode_one_hot([record.rc_sequence], 300)[0].numpy()
        )
        assert float(labels[position]) == float(record.label)


def test_mutually_exclusive_augmentation_flags(step2_records):
    subset = [r for r in step2_records if r.length == 150][:10]
    with pytest.raises(ValueError, match="mutually exclusive"):
        OneHotSequenceDataset(subset, 150, rc_augment=True, force_rc=True)
