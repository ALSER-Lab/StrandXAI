"""Generator behaviour: split proportions, orientation balance, config guards."""

from collections import Counter

import pytest

from strandxai.data.alphabet import reverse_complement
from strandxai.data.splits import split_sizes
from strandxai.data.synthetic import SyntheticConfig, generate_dataset


def test_record_count_and_pairing(records, config):
    assert len(records) == len(config.lengths) * config.n_per_length
    assert Counter(r.role for r in records)["positive"] == len(records) // 2


def test_split_proportions_per_length(records, config):
    for length in config.lengths:
        subset = [r for r in records if r.length == length]
        counts = Counter(r.split for r in subset)
        expected = split_sizes(config.n_pairs_per_length, config.split_fractions)
        for name, n_pairs in expected.items():
            assert counts[name] == 2 * n_pairs
        assert counts["train"] == 1400 and counts["val"] == counts["test"] == 300


def test_both_orientations_are_represented(records):
    strands = Counter(r.motif_strand for r in records if r.label == 1)
    assert strands["+"] > 0 and strands["-"] > 0
    # Orientation is a fair coin, so neither should dominate heavily.
    total = strands["+"] + strands["-"]
    assert 0.4 < strands["+"] / total < 0.6


def test_motif_positions_span_the_sequence(records, config):
    for length in config.lengths:
        starts = [r.motif_start for r in records if r.label == 1 and r.length == length]
        assert min(starts) < length * 0.1
        assert max(starts) > length * 0.9


def test_metadata_records_the_generation_parameters(dataset, config):
    _, metadata = dataset
    assert metadata["config"]["seed"] == config.seed == 42
    assert metadata["config"]["motif"] == "ACGTTGCA"
    assert metadata["config"]["motif_reverse_complement"] == "TGCAACGT"
    assert metadata["n_records"] == len(dataset[0])
    for length in config.lengths:
        assert metadata["per_length"][str(length)]["pairs"] == config.n_pairs_per_length


def test_config_rejects_a_palindromic_motif():
    with pytest.raises(ValueError, match="own reverse complement"):
        SyntheticConfig(motif="ACGT")


def test_config_rejects_odd_counts_and_short_lengths():
    with pytest.raises(ValueError, match="even"):
        SyntheticConfig(n_per_length=999)
    with pytest.raises(ValueError, match="too short"):
        SyntheticConfig(lengths=(4,))


def test_split_sizes_sum_exactly():
    assert split_sizes(1000, (0.7, 0.15, 0.15)) == {"train": 700, "val": 150, "test": 150}
    assert sum(split_sizes(37, (0.7, 0.15, 0.15)).values()) == 37


def test_small_config_generates_valid_data(small_config):
    records, _ = generate_dataset(small_config)
    assert len(records) == 40
    assert all(len(r.sequence) == 60 for r in records)
