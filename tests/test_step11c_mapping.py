"""Tests for the Step 11c read-mapping certification machinery.

The load-bearing claims are (a) the fitting-alignment DP is exact, (b) the
pigeonhole filter is complete, and (c) the deterministic certificate is sound.
Each is tested against a naive reference implementation or by enumeration.
"""

import numpy as np
import pytest

from strandxai.step11c import (
    CandidateOverflow,
    ReadSim,
    SeedIndex,
    best_two_loci,
    encode,
    fitting_distance_matrix,
    phred_to_prob,
    pigeonhole_seed_length,
    poisson_binomial_tail,
    revcomp,
    search_read,
)

BASES = "ACGT"


def naive_fitting(read, text):
    """Reference implementation: edit distance of the whole read to the best
    substring of text ending at each position. O(len(read) * len(text))."""
    m, n = len(read), len(text)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        for j in range(1, n + 1):
            cost = 0 if read[i - 1] == text[j - 1] else 1
            cur[j] = min(prev[j - 1] + cost, prev[j] + 1, cur[j - 1] + 1)
        prev = cur
    return prev


def rand_seq(rng, n):
    return "".join(rng.choice(list(BASES), n))


class TestEncoding:
    def test_encode_maps_bases_to_codes(self):
        assert list(encode("ACGT")) == [0, 1, 2, 3]

    def test_encode_marks_unknown_bases(self):
        assert encode("ACNGT")[2] == 255

    def test_lowercase_is_accepted(self):
        assert list(encode("acgt")) == [0, 1, 2, 3]

    def test_revcomp_is_an_involution(self):
        rng = np.random.default_rng(0)
        s = encode(rand_seq(rng, 50))
        assert np.array_equal(revcomp(revcomp(s)), s)

    def test_revcomp_complements_correctly(self):
        assert list(revcomp(encode("AACG"))) == list(encode("CGTT"))

    def test_revcomp_preserves_unknown(self):
        assert revcomp(encode("ANA"))[1] == 255


class TestFittingAlignment:
    @pytest.mark.parametrize("seed", range(8))
    def test_matches_naive_dp(self, seed):
        rng = np.random.default_rng(seed)
        read = rand_seq(rng, rng.integers(5, 25))
        text = rand_seq(rng, rng.integers(25, 60))
        got = fitting_distance_matrix(encode(read), encode(text)[None, :])[0]
        exp = naive_fitting(read, text)
        assert list(got) == exp

    def test_exact_substring_has_distance_zero(self):
        text = "GGGGACGTACGTTTTT"
        read = "ACGTACGT"
        got = fitting_distance_matrix(encode(read), encode(text)[None, :])[0]
        assert got.min() == 0

    def test_single_substitution_costs_one(self):
        text = "TTTTACGAACGTTTTT"
        read = "ACGTACGT"
        got = fitting_distance_matrix(encode(read), encode(text)[None, :])[0]
        assert got.min() == 1

    def test_handles_several_windows_at_once(self):
        rng = np.random.default_rng(3)
        read = encode(rand_seq(rng, 12))
        wins = np.stack([encode(rand_seq(rng, 30)) for _ in range(5)])
        got = fitting_distance_matrix(read, wins)
        assert got.shape == (5, 31)
        for c in range(5):
            one = fitting_distance_matrix(read, wins[c][None, :])[0]
            assert np.array_equal(got[c], one)

    def test_padding_never_matches(self):
        read = encode("ACGT")
        win = np.full((1, 10), 255, np.uint8)
        assert fitting_distance_matrix(read, win)[0].min() == 4


class TestSeedIndex:
    def test_lookup_finds_every_exact_occurrence(self):
        rng = np.random.default_rng(1)
        ref = encode(rand_seq(rng, 3000))
        idx = SeedIndex(ref, 8)
        for _ in range(20):
            p = int(rng.integers(0, len(ref) - 8))
            hits = set(int(h) for h in idx.lookup(ref[p:p + 8]))
            assert p in hits
            for h in hits:
                assert np.array_equal(ref[h:h + 8], ref[p:p + 8])

    def test_lookup_is_exhaustive(self):
        ref = encode("ACGTACGTACGT")
        idx = SeedIndex(ref, 4)
        hits = sorted(int(h) for h in idx.lookup(encode("ACGT")))
        assert hits == [0, 4, 8]

    def test_unknown_base_yields_no_hits(self):
        ref = encode("ACGTACGT")
        idx = SeedIndex(ref, 4)
        assert len(idx.lookup(encode("ACNT"))) == 0

    def test_rejects_absurd_seed_length(self):
        with pytest.raises(ValueError):
            SeedIndex(encode("ACGTACGT"), 16)


class TestPigeonhole:
    def test_seed_length_formula(self):
        assert pigeonhole_seed_length(150, 12) == 11
        assert pigeonhole_seed_length(100, 4) == 20

    def test_segments_fit_inside_the_read(self):
        for L in (50, 100, 150, 151):
            for D in (1, 3, 7, 12):
                q = pigeonhole_seed_length(L, D)
                assert (D + 1) * q <= L

    @pytest.mark.parametrize("seed", range(6))
    def test_search_is_complete_against_brute_force(self, seed):
        """The central completeness claim, on a small reference."""
        rng = np.random.default_rng(100 + seed)
        ref = encode(rand_seq(rng, 4000))
        L, D = 60, 4
        q = pigeonhole_seed_length(L, D)
        idx = SeedIndex(ref, q)
        p = int(rng.integers(0, len(ref) - L))
        read = ref[p:p + L].copy()
        nmut = int(rng.integers(0, D + 1))
        if nmut:
            pos = rng.choice(L, nmut, replace=False)
            read[pos] = (read[pos].astype(np.int16) + rng.integers(1, 4, nmut)) % 4
        sr = search_read(read, ref, idx, D, min_separation=L // 2)
        brute = fitting_distance_matrix(read, ref[None, :])[0].min()
        brute_rc = fitting_distance_matrix(revcomp(read), ref[None, :])[0].min()
        assert sr.d1 == min(int(brute), int(brute_rc))

    def test_overflow_is_raised_not_silently_truncated(self):
        ref = encode("A" * 5000)
        idx = SeedIndex(ref, 4)
        with pytest.raises(CandidateOverflow):
            search_read(encode("A" * 40), ref, idx, 9, cap=10)


class TestDistinctLoci:
    def test_nearby_alignments_collapse_to_one_locus(self):
        d = np.array([0, 1, 5])
        loci = np.array([100, 103, 900])
        d1, l1, d2, l2 = best_two_loci(d, loci, np.zeros(3, np.int64), 75)
        assert (d1, l1) == (0, 100)
        assert (d2, l2) == (5, 900)

    def test_returns_none_when_only_one_locus(self):
        d = np.array([2, 3])
        loci = np.array([10, 12])
        d1, l1, d2, l2 = best_two_loci(d, loci, np.zeros(2, np.int64), 75)
        assert d2 is None and l2 is None

    def test_second_best_is_the_best_distinct_locus(self):
        d = np.array([0, 4, 2])
        loci = np.array([100, 500, 900])
        _, _, d2, l2 = best_two_loci(d, loci, np.zeros(3, np.int64), 75)
        assert (d2, l2) == (2, 900)


class TestCertificateSoundness:
    """d2 - d1 > 2k must imply the best locus cannot change under any <=k edits."""

    @pytest.mark.parametrize("seed", range(10))
    def test_certified_reads_never_flip_under_enumerated_single_edits(self, seed):
        rng = np.random.default_rng(500 + seed)
        ref = encode(rand_seq(rng, 2500))
        L, D, k = 40, 6, 1
        q = pigeonhole_seed_length(L, D)
        idx = SeedIndex(ref, q)
        p = int(rng.integers(0, len(ref) - L))
        read = ref[p:p + L].copy()
        sr = search_read(read, ref, idx, D, min_separation=L // 2)
        if sr.d2 - sr.d1 <= 2 * k:
            pytest.skip("read not certified at this k")
        base = sr.locus1
        for i in range(L):
            for b in range(4):
                if b == read[i]:
                    continue
                r = read.copy()
                r[i] = b
                s2 = search_read(r, ref, idx, D, min_separation=L // 2)
                assert abs(s2.locus1 - base) <= L // 2

    def test_triangle_inequality_bound_is_tight_at_the_boundary(self):
        """d2 - d1 = 2k is NOT sufficient; the bound needs strict inequality."""
        # distances move by at most 1 per edit, so k edits can close a 2k gap
        d1, d2, k = 0, 4, 2
        assert d2 - d1 == 2 * k
        assert not (d2 - d1 > 2 * k)


class TestTieHandling:
    """A tie between distinct loci means NO unique best match.

    The first version of the stability sweep used argmin, which breaks ties by
    index and therefore scored maximally ambiguous reads (exact repeats, d1 == d2)
    as stable. These tests pin the corrected behaviour.
    """

    def test_tie_between_distinct_loci_has_no_winner(self):
        from strandxai.step11c import unique_winner
        assert unique_winner(np.array([0, 0]), np.array([100, 900]), 75) is None

    def test_strict_best_locus_wins(self):
        from strandxai.step11c import unique_winner
        assert unique_winner(np.array([0, 3]), np.array([100, 900]), 75) == 100

    def test_tie_within_one_locus_is_still_that_locus(self):
        from strandxai.step11c import unique_winner
        assert unique_winner(np.array([0, 0]), np.array([100, 110]), 75) == 100

    def test_three_way_tie_has_no_winner(self):
        from strandxai.step11c import unique_winner
        assert unique_winner(np.array([2, 2, 2]), np.array([10, 900, 1800]), 75) is None

    def test_argmin_would_have_disagreed(self):
        """Documents the exact bug: argmin reports a winner where none exists."""
        from strandxai.step11c import unique_winner
        d = np.array([0, 0])
        loci = np.array([100, 900])
        assert loci[int(np.argmin(d))] == 100      # what the buggy version did
        assert unique_winner(d, loci, 75) is None  # what is actually true

    def test_empty_input_has_no_winner(self):
        from strandxai.step11c import unique_winner
        assert unique_winner(np.array([]), np.array([]), 75) is None


class TestDedupeLoci:
    def test_collapses_nearby_positions(self):
        from strandxai.step11c import dedupe_loci
        assert list(dedupe_loci(np.array([100, 110, 130, 900]), 75)) == [100, 900]

    def test_keeps_well_separated_positions(self):
        from strandxai.step11c import dedupe_loci
        assert list(dedupe_loci(np.array([0, 100, 200]), 75)) == [0, 100, 200]

    def test_handles_empty(self):
        from strandxai.step11c import dedupe_loci
        assert len(dedupe_loci(np.array([]), 75)) == 0

    def test_is_order_independent(self):
        from strandxai.step11c import dedupe_loci
        a = dedupe_loci(np.array([900, 100, 110]), 75)
        b = dedupe_loci(np.array([110, 900, 100]), 75)
        assert list(a) == list(b)


class TestPoissonBinomial:
    def test_matches_binomial_for_equal_probabilities(self):
        from math import comb
        p, n = 0.1, 20
        for m in (1, 3, 5):
            exact = sum(comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(m, n + 1))
            assert poisson_binomial_tail(np.full(n, p), m) == pytest.approx(exact, rel=1e-9)

    def test_tail_at_zero_is_one(self):
        assert poisson_binomial_tail(np.array([0.1, 0.2]), 0) == 1.0

    def test_tail_beyond_n_is_zero(self):
        assert poisson_binomial_tail(np.array([0.1, 0.2]), 3) == 0.0

    def test_is_monotone_decreasing_in_m(self):
        rng = np.random.default_rng(4)
        probs = rng.random(30) * 0.2
        vals = [poisson_binomial_tail(probs, m) for m in range(1, 10)]
        assert all(a >= b - 1e-12 for a, b in zip(vals, vals[1:]))

    def test_certain_events_give_tail_one(self):
        assert poisson_binomial_tail(np.ones(5), 5) == pytest.approx(1.0)


class TestReadSimulator:
    def test_quality_scores_are_calibrated(self):
        sim = ReadSim(ref=encode("ACGT" * 1000), read_len=100, seed=2)
        rows = sim.calibration_check(40000)
        assert len(rows) > 5
        for _, expected, observed, n in rows:
            if expected > 1e-3 and n > 2000:
                assert abs(observed - expected) / expected < 0.25

    def test_quality_declines_along_the_read(self):
        sim = ReadSim(ref=encode("ACGT" * 1000), read_len=100, seed=2)
        q = sim.quality_profile(4000).mean(axis=0)
        assert q[:10].mean() > q[-10:].mean()

    def test_substitution_errors_change_the_base(self):
        rng = np.random.default_rng(0)
        base = rng.integers(0, 4, 1000)
        shifted = (base + rng.integers(1, 4, 1000)) % 4
        assert np.all(shifted != base)

    def test_reads_come_from_the_declared_origin(self):
        ref = encode("".join(np.random.default_rng(9).choice(list(BASES), 5000)))
        sim = ReadSim(ref=ref, read_len=80, q_start=45, q_end=45,
                      q_read_sigma=0.0, q_base_sigma=0.0, q_max=45, seed=1)
        reads, qual, starts, strands, nsub, nind = sim.sample(30)
        for i in range(30):
            seg = ref[starts[i]:starts[i] + 80]
            if strands[i]:
                seg = revcomp(seg)
            assert (reads[i] != seg).sum() == nsub[i]

    def test_phred_conversion_roundtrip(self):
        q = np.array([2.0, 10.0, 20.0, 30.0, 40.0])
        assert np.allclose(phred_to_prob(q), 10.0 ** (-q / 10.0))
