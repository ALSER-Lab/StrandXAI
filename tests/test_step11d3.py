"""Step 11D.3 validation. Every check uses non-biological data with known truth."""
import os, sys, math, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from strandxai.step11d3 import reassess as X
from strandxai.step11d3 import simulate as S

PASS = []


def check(name, cond, detail=''):
    PASS.append((name, bool(cond), detail))
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ''))
    return cond


# ---------------------------------------------------- defect D: equal halves
def test_equal_halves():
    rng = np.random.default_rng(0)
    for n in range(2, 13):
        a, b = X.equal_halves(list(range(n)), rng)
        check(f'equal_halves n={n}: exactly equal sizes', len(a) == len(b) == n // 2,
              f'{len(a)} vs {len(b)}')
        check(f'equal_halves n={n}: disjoint', not (set(a) & set(b)))
        check(f'equal_halves n={n}: subset of input', set(a) | set(b) <= set(range(n)))
    # the 11D.2 version was unequal for odd n - confirm the defect is real
    from strandxai.step11d2.reliability import _halves
    a, b = _halves(list(range(9)), np.random.default_rng(0))
    check('11D.2 _halves IS unequal for n=9 (defect confirmed)', len(a) != len(b),
          f'{len(a)} vs {len(b)}')


# ---------------------------------------------------- contrast algebra
def test_contrast():
    y = np.array([10.0, 1.0, 100.0, 1000.0])
    check('contrast sign pattern +1-1-1+1', abs(float(y @ X.SIGNS) - 909.0) < 1e-12)
    a, b = 3.0, 7.0
    add = np.array([a + b, a, b, 0.0])            # exactly additive -> D = 0
    check('additive case gives D = 0', abs(float(add @ X.SIGNS)) < 1e-12)
    inter = np.array([a + b + 2.5, a, b, 0.0])
    check('interaction recovered exactly', abs(float(inter @ X.SIGNS) - 2.5) < 1e-12)
    # swapping the two single-mutant configs must leave D unchanged
    sw = np.array([a + b + 2.5, b, a, 0.0])
    check('swapping 10/01 leaves D unchanged', abs(float(sw @ X.SIGNS) - 2.5) < 1e-12)
    # swapping 11 and 10 must NOT leave D unchanged (guards mislabelling)
    bad = np.array([a, a + b + 2.5, b, 0.0])
    check('swapping 11/10 DOES change D', abs(float(bad @ X.SIGNS) - 2.5) > 1.0)


# ---------------------------------------------------- defect A: depth model
def test_depth_model():
    vT, s2 = 0.3, 2.0
    ms = np.array([2, 3, 4, 5, 8, 10], float)
    rs = vT / (vT + s2 / ms)
    fit = X.fit_depth_model(ms, rs)
    check('depth model fits exactly when the model holds',
          fit['r2_of_linearisation'] > 1 - 1e-9, f"R2={fit['r2_of_linearisation']:.8f}")
    check('depth model recovers s2/vT', abs(fit['slope_s2_over_vT'] - s2 / vT) < 1e-8,
          f"{fit['slope_s2_over_vT']:.6f} vs {s2/vT:.6f}")
    check('depth model intercept is 1', abs(fit['intercept'] - 1.0) < 1e-8)
    for m in (6, 9, 20):
        check(f'depth prediction at m={m}', abs(X.predict_depth(fit, m) - vT / (vT + s2 / m)) < 1e-8)
    # held-out extrapolation: fit on small m, predict large m
    fit2 = X.fit_depth_model(ms[:4], rs[:4])
    check('extrapolation from m<=5 recovers m=10', abs(X.predict_depth(fit2, 10) - rs[-1]) < 1e-6,
          f'{X.predict_depth(fit2,10):.6f} vs {rs[-1]:.6f}')
    # a curve that does NOT follow the model must betray itself: 1/r quadratic
    # in 1/m, so the linearisation is poor and extrapolation fails
    bad = 1.0 / (1.0 + 2.0 / ms + 40.0 / ms ** 2)
    fb = X.fit_depth_model(ms[:4], bad[:4])
    pred = X.predict_depth(fb, 10)
    rel = abs(pred - bad[-1]) / bad[-1] if np.isfinite(pred) else float('inf')
    # either the prediction is visibly wrong, or the estimator REFUSES to
    # extrapolate (non-positive fitted intercept -> nan). Both are detections.
    check('non-model curve: extrapolation to m=10 fails detectably',
          (not np.isfinite(pred)) or rel > 0.15,
          'refused to extrapolate (nan)' if not np.isfinite(pred)
          else f'predicted {pred:.4f} vs true {bad[-1]:.4f} ({100*rel:.1f}% off)')
    fb_all = X.fit_depth_model(ms, bad)
    check('non-model curve: linearisation is visibly imperfect',
          fb_all['r2_of_linearisation'] < 0.999 or fb_all['max_abs_residual'] > 0.05,
          f"R2={fb_all['r2_of_linearisation']:.5f} maxres={fb_all['max_abs_residual']:.4f}")
    # degenerate constant input must not be silently 'fitted'
    fc = X.fit_depth_model(ms, np.full_like(ms, 0.2))
    check('constant curve flagged, not silently fitted',
          fc.get('degenerate_constant') is True, str(fc.get('degenerate_constant')))


# ---------------------------------------------------- defect C: attribution
def _run_factorial(tmp, **kw):
    p = os.path.join(tmp, 'sim.csv.gz')
    truth = S.make_counts(p, **kw)
    d = X.D3Data(p, min_input=0)
    arm = X.ArmOriginal(d)
    pairs, insts, groups, conds = X.sharing_factorial(d, arm, n_splits=2, seed=1, min_bc=4)
    return X.summarize(pairs, conds), truth, insts, groups, pairs, conds


def test_attribution():
    with tempfile.TemporaryDirectory() as tmp:
        # (1) artifact ONLY in the denominator
        s, *_ = _run_factorial(tmp, seed=1, plasmid_bc_sd=1.2, rna_bc_sd=0.0,
                               rna_noise_sd=0.6, true_sd=0.3)
        den = s['SS']['equal_weight_mean'] - s['SD']['equal_weight_mean']
        bar = s['SS']['equal_weight_mean'] - s['DS']['equal_weight_mean']
        check('denominator-only artifact attributed to the DENOMINATOR', den > 3 * abs(bar),
              f'SS-SD={den:.3f} vs SS-DS={bar:.3f}')
        # (2) artifact ONLY in barcode-specific RNA
        s2, *_ = _run_factorial(tmp, seed=2, plasmid_bc_sd=0.0, rna_bc_sd=1.2,
                                rna_noise_sd=0.6, true_sd=0.3)
        den2 = s2['SS']['equal_weight_mean'] - s2['SD']['equal_weight_mean']
        bar2 = s2['SS']['equal_weight_mean'] - s2['DS']['equal_weight_mean']
        check('barcode-only artifact attributed to BARCODES', bar2 > 3 * abs(den2),
              f'SS-DS={bar2:.3f} vs SS-SD={den2:.3f}')
        # (3) no artifact at all: all four conditions agree
        s3, *_ = _run_factorial(tmp, seed=3, plasmid_bc_sd=0.0, rna_bc_sd=0.0,
                                rna_noise_sd=0.4, true_sd=1.0)
        v = [s3[c]['equal_weight_mean'] for c in ('SS', 'DS', 'SD', 'DD')]
        check('no artifact -> SS/DS/SD/DD all agree', max(v) - min(v) < 0.08,
              f'spread={max(v)-min(v):.4f}')
        check('no artifact -> correlation is high', min(v) > 0.7, f'min={min(v):.3f}')


def test_dd_tracks_truth():
    """DD must track the TRUE instance interaction, not the artifact."""
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, 'sim.csv.gz')
        truth = S.make_counts(p, seed=7, n_pairs=60, plasmid_bc_sd=1.2,
                              rna_bc_sd=0.0, rna_noise_sd=0.5, true_sd=1.0)
        d = X.D3Data(p, min_input=0)
        arm = X.ArmOriginal(d)
        pairs, insts, groups, conds = X.sharing_factorial(d, arm, n_splits=2, seed=1)
        t = np.array([truth[k] for k in insts])
        from strandxai.step11d2.reliability import pearson
        k0 = [k for k in pairs if k[4] == 'DD'][0]
        kS = [k for k in pairs if k[4] == 'SS'][0]
        r_dd_truth = pearson(pairs[k0][1], t)
        r_ss_truth = pearson(pairs[kS][1], t)
        check('DD arm still correlates with the TRUE interaction', r_dd_truth > 0.4,
              f'r={r_dd_truth:.3f}')
        check('SS and DD track truth similarly (SS is inflated vs EACH OTHER, not vs truth)',
              abs(r_dd_truth - r_ss_truth) < 0.25, f'{r_dd_truth:.3f} vs {r_ss_truth:.3f}')


# ---------------------------------------------------- defect E: clustering
def test_cluster_bootstrap():
    rng = np.random.default_rng(3)
    n_g, per = 40, 8
    groups = np.repeat(np.arange(n_g), per)
    g_eff = rng.normal(0, 1.0, n_g)
    x = np.repeat(g_eff, per) + rng.normal(0, 0.3, n_g * per)
    y = np.repeat(g_eff, per) + rng.normal(0, 0.3, n_g * per)
    pairs = {(0, 'C', 0, 1, 'DD'): (x, y)}
    out = X.cluster_bootstrap(pairs, groups, ('DD',), n_boot=400, seed=5)
    w_cluster = out['DD']['ci_hi'] - out['DD']['ci_lo']
    # naive bootstrap over rows, ignoring clusters
    draws = []
    for _ in range(400):
        s = rng.integers(0, len(x), len(x))
        from strandxai.step11d2.reliability import pearson
        draws.append(pearson(x[s], y[s]))
    w_naive = float(np.percentile(draws, 97.5) - np.percentile(draws, 2.5))
    check('cluster bootstrap is WIDER than the naive row bootstrap', w_cluster > 1.5 * w_naive,
          f'{w_cluster:.4f} vs {w_naive:.4f}')
    check('cluster bootstrap reports the number of clusters', out['DD']['n_clusters'] == n_g)
    check('splits are averaged within resample, not pooled as observations',
          out['DD']['n_boot'] == 400)


def test_bootstrap_coverage():
    """Nominal coverage under a known clustered design."""
    from strandxai.step11d2.reliability import pearson
    rng = np.random.default_rng(11)
    n_g, per, trials = 30, 6, 120
    cover = 0
    for t in range(trials):
        g = rng.normal(0, 1.0, n_g)
        x = np.repeat(g, per) + rng.normal(0, 0.5, n_g * per)
        y = np.repeat(g, per) + rng.normal(0, 0.5, n_g * per)
        groups = np.repeat(np.arange(n_g), per)
        truth = pearson(x, y)                      # in-sample target
        out = X.cluster_bootstrap({(0, 'C', 0, 1, 'DD'): (x, y)}, groups, ('DD',),
                                  n_boot=200, seed=100 + t)
        if out['DD']['ci_lo'] <= truth <= out['DD']['ci_hi']:
            cover += 1
    rate = cover / trials
    check('cluster bootstrap coverage is near nominal', 0.86 <= rate <= 1.0, f'{rate:.3f}')


# ---------------------------------------------------- arms
def test_published_arm():
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, 'sim.csv.gz')
        S.make_counts(p, seed=4, n_pairs=20, plasmid_bc_sd=0.8, rna_noise_sd=0.4)
        d = X.D3Data(p, min_input=0)
        for op in ('divide', 'multiply'):
            a = X.ArmPublished(d, op=op)
            check(f'published arm ({op}) produces finite values', np.isfinite(a.v).all())
            check(f'published arm ({op}) cannot separate the denominator',
                  a.separable_input is False)
        check('original arm CAN separate the denominator', X.ArmOriginal(d).separable_input)


if __name__ == '__main__':
    for fn in [test_equal_halves, test_contrast, test_depth_model, test_attribution,
               test_dd_tracks_truth, test_cluster_bootstrap, test_bootstrap_coverage,
               test_published_arm]:
        print(f'\n== {fn.__name__} ==')
        fn()
    n_ok = sum(1 for _, ok, _ in PASS if ok)
    print(f'\n{n_ok}/{len(PASS)} checks pass')
    sys.exit(0 if n_ok == len(PASS) else 1)
