"""Step 11D.2 correctness tests. Small, non-biological numeric fixtures only."""
import os, sys, gzip, math, tempfile
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from strandxai.step11d2.common import parse_id, load_matrix, CFG2CODE
from strandxai.step11d2 import reliability as R


# ------------------------------------------------ the contrast: signs & pairing
def test_contrast_sign_pattern_is_plus_minus_minus_plus():
    # Y11=10, Y10=1, Y01=100, Y00=1000 -> 10 - 1 - 100 + 1000 = 909
    assert R.contrast({'11': 10.0, '10': 1.0, '01': 100.0, '00': 1000.0}) == 909.0


def test_contrast_is_zero_under_exact_additivity():
    # additive on the given scale: Y = base + a*effA + b*effB
    base, ea, eb = 3.0, 7.0, -2.0
    y = {'11': base + ea + eb, '10': base + ea, '01': base + eb, '00': base}
    assert abs(R.contrast(y)) < 1e-12


def test_contrast_recovers_a_known_interaction_exactly():
    base, ea, eb, inter = 3.0, 7.0, -2.0, 0.75
    y = {'11': base + ea + eb + inter, '10': base + ea, '01': base + eb, '00': base}
    assert abs(R.contrast(y) - inter) < 1e-12


def test_contrast_pairing_is_not_symmetric_under_mislabelling():
    """Swapping the two single-disruption labels must leave D unchanged;
    swapping 11 with 10 must NOT. Guards against a transposed mapping."""
    y = {'11': 10.0, '10': 1.0, '01': 100.0, '00': 1000.0}
    swapped_singles = {'11': 10.0, '10': 100.0, '01': 1.0, '00': 1000.0}
    assert R.contrast(y) == R.contrast(swapped_singles)
    bad = {'11': 1.0, '10': 10.0, '01': 100.0, '00': 1000.0}
    assert R.contrast(y) != R.contrast(bad)


def test_log_scale_null_is_multiplicativity():
    """On log2, D=0 means the joint fold change equals the product of singles."""
    f0, fa, fb = 2.0, 3.0, 5.0          # fold changes on the original scale
    y = {'00': math.log2(f0), '10': math.log2(f0 * fa), '01': math.log2(f0 * fb),
         '11': math.log2(f0 * fa * fb)}
    assert abs(R.contrast(y)) < 1e-12
    y['11'] = math.log2(f0 * fa * fb * 2)        # 2x super-multiplicative
    assert abs(R.contrast(y) - 1.0) < 1e-12      # log2(2) = 1


def test_activity_is_log_ratio_with_pseudocount():
    assert abs(R.activity(7.0, 1.0, 1.0) - (math.log2(8.0) - math.log2(2.0))) < 1e-12
    assert abs(R.activity(7.0, 1.0, 1.0, scale='linear') - 4.0) < 1e-12


# ------------------------------------------------ agreement measures
def test_pearson_matches_numpy():
    rng = np.random.default_rng(0)
    x = rng.normal(size=50); y = 0.4 * x + rng.normal(size=50)
    assert abs(R.pearson(x, y) - np.corrcoef(x, y)[0, 1]) < 1e-12


def test_correlation_hides_a_systematic_shift_but_ccc_does_not():
    """The reason an absolute-agreement measure is mandatory in the plan."""
    x = np.arange(100, dtype=float)
    y = x + 50.0                      # perfect association, large constant bias
    assert abs(R.pearson(x, y) - 1.0) < 1e-12
    a = R.agreement(x, y)
    assert a['lin_ccc'] < 0.8         # CCC penalises the shift
    assert abs(a['ba_bias'] + 50.0) < 1e-9
    assert abs(a['mean_abs_diff'] - 50.0) < 1e-9


def test_ccc_equals_pearson_when_no_shift_and_equal_variance():
    rng = np.random.default_rng(1)
    x = rng.normal(size=500); y = x.copy()
    assert abs(R.lin_ccc(x, y) - 1.0) < 1e-12


def test_spearman_is_invariant_to_monotone_transform():
    x = np.array([1.0, 2, 3, 4, 5]); y = np.array([1.0, 8, 27, 64, 125])
    assert abs(R.spearman(x, y) - 1.0) < 1e-12
    assert R.pearson(x, y) < 1.0


def test_spearman_brown_known_values():
    assert abs(R.spearman_brown(0.5, 3) - 0.75) < 1e-12      # 1.5/2.0
    assert abs(R.spearman_brown(0.25, 3) - 0.5) < 1e-12      # 0.75/1.5
    assert abs(R.spearman_brown(1.0, 3) - 1.0) < 1e-12
    assert abs(R.spearman_brown(0.0, 3) - 0.0) < 1e-12


def test_spearman_brown_is_monotone_increasing():
    v = [R.spearman_brown(r, 3) for r in np.linspace(0.01, 0.99, 50)]
    assert all(b >= a for a, b in zip(v, v[1:]))


# ------------------------------------------------ multiplicity and p-values
def test_bh_is_monotone_and_bounded():
    p = np.array([0.001, 0.01, 0.02, 0.2, 0.9])
    q = R.bh(p)
    assert np.all(q >= p - 1e-12) and np.all(q <= 1.0 + 1e-12)
    order = np.argsort(p)
    assert all(q[order][i] <= q[order][i + 1] + 1e-12 for i in range(len(p) - 1))


def test_t2_pvalue_closed_form():
    assert abs(R.t2_pvalue(0.0) - 1.0) < 1e-12
    # t=4.302653 is the two-sided 5% point for 2 df
    assert abs(R.t2_pvalue(4.302653) - 0.05) < 1e-5
    assert R.t2_pvalue(100.0) < 1e-3


# ------------------------------------------------ identifiers and grouping
def test_parse_id_fields_and_config_codes():
    p = parse_id('ARID5B::KLF5+GDSD6+7+scrA_B.3')
    assert p['tf_pair'] == 'ARID5B::KLF5' and p['source_cell'] == 'GDSD6'
    assert p['instance'] == '7' and p['config'] == 'scrA_B'
    assert p['code'] == '01' and p['barcode'] == '3'
    assert parse_id('NXF5.9') is None          # control row must not parse
    assert CFG2CODE == {'A_B': '11', 'A_scrB': '10', 'scrA_B': '01', 'scrA_scrB': '00'}


def test_halves_are_disjoint_and_cover_the_input():
    rng = np.random.default_rng(3)
    idx = list(range(9))
    a, b = R._halves(idx, rng)
    assert set(a) & set(b) == set()
    assert sorted(a + b) == idx


def _tiny_matrix(path):
    """2 instances x 4 configs x 2 barcodes, 2 RNA columns + input. Non-biological."""
    hdr = ',rep1,rep2,vocab_lib'
    lines = [hdr]
    for inst in ('1', '2'):
        for cfg in ('A_B', 'A_scrB', 'scrA_B', 'scrA_scrB'):
            for bc in ('1', '2'):
                v = 100 if cfg == 'A_B' else 50
                lines.append(f'TF1::TF2+Colon+{inst}+{cfg}.{bc},{v},{v},40')
    lines.append('CTRLGENE.1,5,5,5')          # a control row
    with gzip.open(path, 'wt') as fh:
        fh.write('\n'.join(lines) + '\n')


def test_data_grouping_keeps_controls_out_and_pairs_configs():
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, 'm.csv.gz'); _tiny_matrix(p)
        samples, rows = load_matrix(p)
        assert samples == ['rep1', 'rep2', 'vocab_lib']
        assert len(rows) == 17                      # 16 DMC + 1 control
        d = R.Data(p, min_input=10)
        assert len(d.eligible) == 2                 # both instances complete
        assert all(len(d.groups[k]) == 4 for k in d.eligible)
        assert all(len(d.groups[k][c]) == 2 for k in d.eligible for c in R.CODE_ORDER)
        # control row never entered a group
        assert d.n_barcodes_kept == 16


def test_missing_cell_is_not_an_observed_zero():
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, 'm.csv.gz')
        with gzip.open(p, 'wt') as fh:
            fh.write(',a,b\nX.1,0,\n')
        _, rows = load_matrix(p)
        assert rows[0][1][0] == 0.0 and rows[0][1][1] is None


def test_D_on_tiny_matrix_matches_hand_computation():
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, 'm.csv.gz'); _tiny_matrix(p)
        d = R.Data(p, min_input=10)
        k = d.eligible[0]
        col = d.si['rep1']
        # Y11 uses counts 100+100, the other three 50+50; input 40+40 for all.
        # D = Y11 - Y10 - Y01 + Y00 = Y11 - Y10 (since Y01 == Y00 exactly)
        y11 = d.Y(k, '11', col); y10 = d.Y(k, '10', col)
        y01 = d.Y(k, '01', col); y00 = d.Y(k, '00', col)
        assert abs(y01 - y00) < 1e-12
        assert abs(d.D(k, col) - (y11 - y10)) < 1e-12
        assert d.D(k, col) > 0                      # 11 is the only elevated cell


# ------------------------------------------------ variance components
def test_variance_components_identify_a_known_decomposition():
    """Construct r_shared/r_disjoint from known variances and recover them."""
    vT, vB, vR = 0.2, 0.5, 0.3                 # sum to 1
    r_shared = vT + vB
    r_disjoint = vT
    vc = R.variance_components(r_shared, r_disjoint, k=3)
    assert abs(vc['var_true_signal'] - vT) < 1e-12
    assert abs(vc['var_shared_barcode_input'] - vB) < 1e-12
    assert abs(vc['var_replicate_specific'] - vR) < 1e-12
    # reliability of the 3-replicate mean = vT/(vT+vB+vR/3)
    assert abs(vc['reliability_of_k_replicate_mean'] - vT / (vT + vB + vR / 3)) < 1e-12
    # ceiling = vT/(vT+vB), independent of k
    assert abs(vc['ceiling_with_infinite_replicates'] - vT / (vT + vB)) < 1e-12


def test_shared_error_caps_reliability_below_naive_spearman_brown():
    """With a large shared component the naive r3 is far too optimistic."""
    vc = R.variance_components(r_shared=0.87, r_disjoint=0.07, k=3)
    assert vc['naive_spearman_brown_r3'] > 0.9          # what the naive formula claims
    assert vc['reliability_of_k_replicate_mean'] < 0.15  # what the design actually supports
    assert vc['ceiling_with_infinite_replicates'] < 0.1  # unreachable by more replicates


def test_no_shared_error_reduces_to_spearman_brown():
    """When varB = 0 the model must agree with the classical formula."""
    vc = R.variance_components(r_shared=0.4, r_disjoint=0.4, k=3)
    assert abs(vc['reliability_of_k_replicate_mean'] - R.spearman_brown(0.4, 3)) < 1e-12
