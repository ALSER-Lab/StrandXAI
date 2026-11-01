"""Real-read handling: parsing, provenance, orientation and leakage.

The failure modes here are quiet ones. A quality string that is complemented
but not reversed still has the right length; a duplicate read split across
train and test still trains; a motif the background already contained still
produces a confident model. Each gets an explicit test.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from strandxai.data.motifs import motif_occurrences
from strandxai.data.synthetic_v2 import MOTIF_A, MOTIF_B, interval_gap, label_v2b
from strandxai.real_reads.datasets import (
    NEGATIVE_KINDS,
    build_controlled_dataset,
    deduplicate_reads,
)
from strandxai.real_reads.fastq import (
    Read,
    iter_fastq,
    quality_statistics,
    read_passes_filters,
    reverse_complement,
    reverse_complement_read,
)

GAP = (10, 30)


def _write(tmp_path: Path, records: list[tuple[str, str, str]]) -> Path:
    path = tmp_path / "t.fastq"
    path.write_text("".join(f"@{i}\n{s}\n+\n{q}\n" for i, s, q in records))
    return path


def _read(sequence: str, quality: str | None = None, rid: str = "r1") -> Read:
    return Read(rid, sequence, quality or ("I" * len(sequence)), "ERRTEST", "Test organism")


# ------------------------------------------------------------------ parsing


def test_parses_records_and_keeps_provenance(tmp_path):
    path = _write(tmp_path, [("a", "ACGT", "IIII"), ("b", "TTTT", "####")])
    reads = list(iter_fastq(path, "ERR999", "Escherichia coli"))
    assert [r.sequence for r in reads] == ["ACGT", "TTTT"]
    assert all(r.run_accession == "ERR999" for r in reads)
    assert all(r.organism == "Escherichia coli" for r in reads)
    assert reads[0].read_id == "a"


def test_rejects_a_quality_length_mismatch(tmp_path):
    path = _write(tmp_path, [("a", "ACGT", "II")])
    with pytest.raises(ValueError, match="length mismatch"):
        list(iter_fastq(path, "ERR999"))


def test_rejects_a_malformed_record(tmp_path):
    (tmp_path / "bad.fastq").write_text("@a\nACGT\nNOTPLUS\nIIII\n")
    with pytest.raises(ValueError, match="malformed"):
        list(iter_fastq(tmp_path / "bad.fastq", "ERR999"))


def test_phred_uses_the_illumina_offset():
    assert _read("ACGT", "IIII").phred.tolist() == [40, 40, 40, 40]
    assert _read("ACGT", "!!!!").phred.tolist() == [0, 0, 0, 0]


def test_limit_stops_the_stream(tmp_path):
    path = _write(tmp_path, [(str(i), "ACGT", "IIII") for i in range(10)])
    assert len(list(iter_fastq(path, "E", limit=3))) == 3


# ------------------------------------------------- orientation (the quiet bug)


def test_reverse_complement_reverses_the_quality_string():
    """Complementing without reversing qualities mispairs every base silently."""
    read = _read("ACGTT", "12345")
    rc = reverse_complement_read(read)
    assert rc.sequence == "AACGT"
    assert rc.quality == "54321"
    assert len(rc.quality) == len(rc.sequence)


def test_reverse_complement_is_an_involution_on_reads():
    read = _read("ACGTTGCA", "ABCDEFGH")
    back = reverse_complement_read(reverse_complement_read(read))
    assert back.sequence == read.sequence
    assert back.quality == read.quality


def test_quality_travels_with_its_own_base():
    """The last base's score must end up on that base after the flip."""
    read = _read("ACGT", "I!!!")          # high score on 'A'
    rc = reverse_complement_read(read)
    assert rc.sequence[-1] == "T"          # complement of 'A', now last
    assert rc.quality[-1] == "I"


def test_reverse_complement_tolerates_ambiguous_bases():
    """Real reads contain N; the synthetic RC rejects it."""
    assert reverse_complement("ACGNT") == "ANCGT"


# ------------------------------------------------------------------ filtering


def test_filters_report_their_reason():
    assert read_passes_filters(_read("ACGT"), min_length=10, min_mean_quality=0,
                               max_ambiguous=0) == (False, "too_short")
    assert read_passes_filters(_read("ACGTN" * 4), min_length=4, min_mean_quality=0,
                               max_ambiguous=0)[1] == "ambiguous_bases"
    assert read_passes_filters(_read("ACGT", "!!!!"), min_length=4,
                               min_mean_quality=20, max_ambiguous=0)[1] == "low_mean_quality"
    assert read_passes_filters(_read("ACGT"), min_length=4, min_mean_quality=0,
                               max_ambiguous=0) == (True, "pass")


def test_quality_statistics_counts_duplicates_and_rc_pairs():
    reads = [_read("ACGTTG"), _read("ACGTTG"), _read("CAACGT")]
    stats = quality_statistics(reads)
    assert stats["n_reads"] == 3
    assert stats["duplicate_sequences"] == 1
    assert stats["exact_rc_pairs"] >= 1


# ------------------------------------------------------------------ leakage


def test_deduplication_removes_exact_and_rc_duplicates():
    reads = [_read("ACGTTGCA", rid="a"), _read("ACGTTGCA", rid="b"),
             _read("TGCAACGT", rid="c"), _read("TTTTTTTT", rid="d")]
    kept, dropped = deduplicate_reads(reads)
    assert dropped["exact_duplicate"] == 1
    assert dropped["rc_duplicate"] == 1
    assert {r.read_id for r in kept} == {"a", "d"}


# ------------------------------------------- controlled dataset on real reads


@pytest.fixture
def built():
    rng = np.random.default_rng(0)
    reads = [
        _read("".join(rng.choice(list("ACGT"), size=101)), rid=f"r{i}")
        for i in range(120)
    ]
    return build_controlled_dataset(reads, seed=3, max_pairs=60)


def test_labels_are_derived_from_the_finished_sequence(built):
    for record in built["records"]:
        assert label_v2b(record.sequence, MOTIF_A, MOTIF_B, GAP) == record.label


def test_labels_are_reverse_complement_invariant(built):
    for record in built["records"]:
        assert label_v2b(record.rc_sequence, MOTIF_A, MOTIF_B, GAP) == record.label


def test_positives_carry_exactly_one_copy_of_each_motif(built):
    for record in built["records"]:
        if record.label == 1:
            assert len(motif_occurrences(record.sequence, MOTIF_A)) == 1
            assert len(motif_occurrences(record.sequence, MOTIF_B)) == 1


def test_positive_spacing_is_inside_the_valid_window(built):
    for record in built["records"]:
        if record.label != 1:
            continue
        gap = interval_gap(tuple(record.generation["a_span"]),
                           tuple(record.generation["b_span"]))
        assert GAP[0] <= gap <= GAP[1]


def test_negative_kinds_are_balanced(built):
    kinds = [r.generation["negative_kind"] for r in built["records"] if r.label == 0]
    counts = {k: kinds.count(k) for k in NEGATIVE_KINDS}
    assert set(counts) == set(NEGATIVE_KINDS)
    assert max(counts.values()) - min(counts.values()) <= 1


def test_a_pair_never_straddles_a_split(built):
    splits: dict[str, set[str]] = {}
    for record in built["records"]:
        splits.setdefault(record.pair_id, set()).add(record.split)
    assert all(len(v) == 1 for v in splits.values())


def test_source_read_provenance_is_recorded(built):
    for record in built["records"]:
        generation = record.generation
        assert generation["source_read_id"]
        assert generation["source_run_accession"] == "ERRTEST"
        assert "computational edits" in generation["edit_note"]


def test_negatives_have_empty_evidence_masks_but_record_present_motifs(built):
    """A negative may contain a motif by design; the mask must still be empty."""
    from strandxai.data.synthetic_v2 import evidence_mask

    checked = 0
    for record in built["records"]:
        if record.label != 0:
            continue
        assert evidence_mask(record).sum() == 0
        if record.generation["negative_kind"] in ("a_only", "bad_spacing"):
            assert record.generation["present_a_span"] is not None
            checked += 1
    assert checked > 0


def test_backgrounds_already_containing_a_motif_are_rejected():
    planted = "ACGTTGCA" + "A" * 20 + "TGACCATG" + "C" * 65
    out = build_controlled_dataset([_read(planted)], seed=1)
    assert out["n_pairs"] == 0
    assert out["rejections"].get("background_already_contains_motif") == 1


def test_construction_is_reproducible():
    rng = np.random.default_rng(5)
    reads = [_read("".join(rng.choice(list("ACGT"), size=101)), rid=f"r{i}")
             for i in range(40)]
    a = build_controlled_dataset(reads, seed=9)
    b = build_controlled_dataset(reads, seed=9)
    assert [r.sequence for r in a["records"]] == [r.sequence for r in b["records"]]
