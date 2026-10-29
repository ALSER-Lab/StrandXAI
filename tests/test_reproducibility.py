"""Byte-level reproducibility and on-disk round trips."""

import json

from strandxai.data.io import read_jsonl, write_jsonl, write_npz
from strandxai.data.synthetic import SyntheticConfig, generate_dataset
from strandxai.data.validation import check_reproducibility, dataset_digest


def test_same_seed_reproduces_the_dataset(small_config):
    first, _ = generate_dataset(small_config)
    second, _ = generate_dataset(small_config)
    assert dataset_digest(first) == dataset_digest(second)
    assert [r.sequence for r in first] == [r.sequence for r in second]


def test_different_seed_changes_the_dataset(small_config):
    first, _ = generate_dataset(small_config)
    other = SyntheticConfig.from_dict({**small_config.to_dict(), "seed": 1234})
    second, _ = generate_dataset(other)
    assert dataset_digest(first) != dataset_digest(second)


def test_each_length_is_generated_independently():
    """Regenerating one length alone must reproduce it bit for bit."""
    both, _ = generate_dataset(SyntheticConfig(lengths=(60, 80), n_per_length=20, seed=9))
    only_80, _ = generate_dataset(SyntheticConfig(lengths=(80,), n_per_length=20, seed=9))
    subset = [r.sequence for r in both if r.length == 80]
    assert subset == [r.sequence for r in only_80]


def test_full_dataset_reproducibility_check(records, config):
    result = check_reproducibility(records, config)
    assert result["passed"], result["examples"]


def test_jsonl_round_trip(tmp_path, small_config):
    records, _ = generate_dataset(small_config)
    path = write_jsonl(records, tmp_path / "sequences.jsonl")
    restored = read_jsonl(path)
    assert restored == records
    assert dataset_digest(restored) == dataset_digest(records)


def test_npz_round_trip(tmp_path, small_config):
    import numpy as np

    records, _ = generate_dataset(small_config)
    path = write_npz(records, tmp_path / "dataset.npz")
    with np.load(path, allow_pickle=False) as data:
        assert list(data["sequence"]) == [r.sequence for r in records]
        assert list(data["label"]) == [r.label for r in records]
        # Negatives encode "no motif" as -1 rather than a bogus coordinate.
        starts = data["motif_start"]
        labels = data["label"]
        assert (starts[labels == 0] == -1).all()
        assert (starts[labels == 1] >= 0).all()


def test_config_serialization_round_trip(config):
    restored = SyntheticConfig.from_dict(json.loads(json.dumps(config.to_dict())))
    assert restored == config
