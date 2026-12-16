"""Step 11D.4 validation. Non-biological data with known ground truth only."""
import os, sys, math, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from strandxai.step11d3 import reassess as X
from strandxai.step11d4 import effects as F
from strandxai.step11d4 import simulate_effects as SE

P = []
def check(name, cond, detail=''):
    P.append((name, bool(cond)))
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ''))


def test_identities():
    C = F.CONTRASTS
    check('A - B == Y10 - Y01', np.allclose(C['A_marginal'] - C['B_marginal'], [0, 1, -1, 0]))
    check('A + B == Y11 - Y00', np.allclose(C['A_marginal'] + C['B_marginal'], [1, 0, 0, -1]))
    check('D == A_given_B_present - A_given_B_absent',
          np.allclose(C['A_given_B_present'] - C['A_given_B_absent'], C['D_interaction']))
    check('D == B_given_A_present - B_given_A_absent',
          np.allclose(C['B_given_A_present'] - C['B_given_A_absent'], C['D_interaction']))
    check('D orthogonal to T', abs(float(C['D_interaction'] @ C['T_total'])) < 1e-12)
    check('D orthogonal to S', abs(float(C['D_interaction'] @ C['S_signed_diff'])) < 1e-12)
    check('A orthogonal to B', abs(float(C['A_marginal'] @ C['B_marginal'])) < 1e-12)
    check('noise factor S = 2, D = 4',
          abs(float(C['S_signed_diff'] @ C['S_signed_diff']) - 2) < 1e-12
          and abs(float(C['D_interaction'] @ C['D_interaction']) - 4) < 1e-12)


def test_endpoint_recovery():
    # noiseless Y built from known a, b, d
    a, b, d = 1.7, -0.4, 0.6
    base = 2.0
    Y = np.array([[base + a + b + d, base + a, base + b, base]])
    check('A_marginal recovers a + d/2', abs(F.endpoint(Y, 'A_marginal')[0] - (a + d / 2)) < 1e-12)
    check('B_marginal recovers b + d/2', abs(F.endpoint(Y, 'B_marginal')[0] - (b + d / 2)) < 1e-12)
    check('S recovers a - b', abs(F.endpoint(Y, 'S_signed_diff')[0] - (a - b)) < 1e-12)
    check('T recovers a + b + d', abs(F.endpoint(Y, 'T_total')[0] - (a + b + d)) < 1e-12)
    check('D recovers d', abs(F.endpoint(Y, 'D_interaction')[0] - d) < 1e-12)
    check('abs_diff = |a+d/2| - |b+d/2|',
          abs(F.endpoint(Y, 'abs_diff')[0] - (abs(a + d / 2) - abs(b + d / 2))) < 1e-12)
    check('winner is A here', bool(F.endpoint(Y, 'winner_larger_abs')[0]))
    # swap so B is larger
    Y2 = np.array([[base + 0.2 - 3.0, base + 0.2, base - 3.0, base]])
    check('winner is B when |b| > |a|', not bool(F.endpoint(Y2, 'winner_larger_abs')[0]))


def test_kappa_traps():
    rng = np.random.default_rng(0)
    n = 4000
    # (1) pure noise: no true difference at all
    wi = rng.random(n) > 0.5; wj = rng.random(n) > 0.5
    s = F.kappa_stats(wi, wj)
    check('pure noise: raw agreement ~ 0.5', abs(s['raw_agreement'] - 0.5) < 0.03,
          f"{s['raw_agreement']:.3f}")
    check('pure noise: kappa ~ 0', abs(s['kappa']) < 0.05, f"{s['kappa']:.4f}")
    # (2) THE TRAP: a persistent preference for A, no instance-level discrimination
    wi = rng.random(n) > 0.03; wj = rng.random(n) > 0.03      # A wins ~97% independently
    s = F.kappa_stats(wi, wj)
    check('persistent preference: raw agreement HIGH', s['raw_agreement'] > 0.90,
          f"{s['raw_agreement']:.3f}")
    check('persistent preference: kappa ~ 0 (the trap)', abs(s['kappa']) < 0.08,
          f"kappa={s['kappa']:.4f}")
    check('persistent preference: majority baseline ~ raw agreement',
          abs(s['majority_baseline'] - 0.97) < 0.02, f"{s['majority_baseline']:.3f}")
    check('HARD RULE fires: high raw, kappa verdict is NO-GO',
          F.verdict(s['kappa']) == 'NO-GO' and s['raw_agreement'] > 0.90)
    # (3) genuine instance-level discrimination
    truth = rng.random(n) > 0.5
    flip_i = rng.random(n) < 0.05; flip_j = rng.random(n) < 0.05
    s = F.kappa_stats(truth ^ flip_i, truth ^ flip_j)
    check('genuine discrimination: kappa HIGH', s['kappa'] > 0.75, f"{s['kappa']:.3f}")
    check('genuine discrimination earns GO', F.verdict(s['kappa']) == 'GO')


def _run(tmp, a, b, **kw):
    p = os.path.join(tmp, 'sim.csv.gz')
    truth = SE.make(p, a, b, **kw)
    d = X.D3Data(p, min_input=0)
    arm = X.ArmOriginal(d)
    pairs, insts, groups = F.collect(d, arm, n_splits=2, seed=1, conds=('SS', 'DD'))
    return pairs, insts, groups, truth


def test_end_to_end():
    rng = np.random.default_rng(3)
    n = 400
    with tempfile.TemporaryDirectory() as tmp:
        # genuine instance-level variation, low noise -> should be reliable
        a = rng.normal(0, 1.2, n); b = rng.normal(0, 1.2, n)
        pairs, insts, groups, truth = _run(tmp, a, b, seed=5, rna_noise_sd=0.15)
        res = F.summarise(pairs, ['A_marginal', 'S_signed_diff', 'abs_diff',
                                  'winner_larger_abs'], ('SS', 'DD'))
        rS = res[('S_signed_diff', 'DD')]['equal_weight_mean']
        rA = res[('A_marginal', 'DD')]['equal_weight_mean']
        kw = res[('winner_larger_abs', 'DD')]['kappa']
        check('clean signal: S reliable end to end', rS > 0.8, f'r={rS:.3f}')
        check('clean signal: A_marginal reliable', rA > 0.8, f'r={rA:.3f}')
        check('clean signal: winner kappa high', kw > 0.7, f'kappa={kw:.3f}')
        # recovered winner matches the KNOWN truth
        k0 = sorted(k for k in pairs if k[4] == 'DD')[0]
        w = F.endpoint(pairs[k0][0], 'winner_larger_abs')
        tw = np.array([truth[i]['winner_A'] for i in insts])
        check('recovered winner matches known truth', (w == tw).mean() > 0.9,
              f'{(w==tw).mean():.3f}')

        # THE TRAP end to end: A always much larger than B
        a2 = np.full(n, 2.5); b2 = rng.normal(0, 0.15, n)
        pairs2, insts2, groups2, _ = _run(tmp, a2, b2, seed=6, rna_noise_sd=0.15)
        res2 = F.summarise(pairs2, ['winner_larger_abs'], ('DD',))
        st = res2[('winner_larger_abs', 'DD')]
        check('trap end to end: raw agreement near 1', st['raw_agreement'] > 0.95,
              f"{st['raw_agreement']:.3f}")
        # fully degenerate: one class absent -> kappa is UNDEFINED (0/0), not zero.
        # That is correct, and it must still never be read as a pass.
        check('trap end to end: kappa undefined or ~0',
              math.isnan(st['kappa']) or abs(st['kappa']) < 0.15,
              'undefined (one class absent)' if math.isnan(st['kappa']) else f"{st['kappa']:.4f}")
        check('trap end to end: verdict is NOT GO despite perfect raw agreement',
              F.verdict(st['kappa']) in ('UNDEFINED', 'NO-GO'), F.verdict(st['kappa']))
        check('trap end to end: majority baseline explains it',
              st['majority_baseline'] > 0.95, f"{st['majority_baseline']:.3f}")

        # noise-dominated preference: A is truly larger in 93% of instances, but the
        # measurement is too noisy to discriminate. kappa must stay near zero and raw
        # agreement must NOT beat the majority baseline.
        a3 = np.full(n, 1.0); b3 = rng.normal(0, 0.6, n)
        pairs3, _, _, _ = _run(tmp, a3, b3, seed=21, rna_noise_sd=1.2)
        st3 = F.summarise(pairs3, ['winner_larger_abs'], ('DD',))[('winner_larger_abs', 'DD')]
        check('noise-dominated: kappa finite and in the NO-GO band',
              (not math.isnan(st3['kappa'])) and st3['kappa'] < 0.25,
              f"kappa={st3['kappa']:.4f}")
        check('noise-dominated: raw agreement does NOT beat the majority baseline',
              st3['raw_agreement'] <= st3['majority_baseline'] + 0.02,
              f"raw {st3['raw_agreement']:.3f} vs majority {st3['majority_baseline']:.3f}")
        check('noise-dominated: verdict is NO-GO', F.verdict(st3['kappa']) == 'NO-GO')


def test_tie_band():
    rng = np.random.default_rng(7)
    n = 300
    with tempfile.TemporaryDirectory() as tmp:
        a = rng.normal(0, 1.0, n); b = rng.normal(0, 1.0, n)
        pairs, insts, groups, _ = _run(tmp, a, b, seed=8, rna_noise_sd=0.1)
        full = F.summarise(pairs, ['winner_larger_abs'], ('DD',), tie_band=0.0)
        band = F.summarise(pairs, ['winner_larger_abs'], ('DD',), tie_band=0.5)
        nf = full[('winner_larger_abs', 'DD')]['n']
        nb = band[('winner_larger_abs', 'DD')]['n']
        check('tie band removes instances', nb < nf, f'{nb} of {nf}')
        check('tie band keeps a usable majority', nb > 0.3 * nf, f'{nb}/{nf}')
        check('agreement is higher outside the tie band',
              band[('winner_larger_abs', 'DD')]['raw_agreement']
              >= full[('winner_larger_abs', 'DD')]['raw_agreement'] - 1e-9,
              f"{band[('winner_larger_abs','DD')]['raw_agreement']:.3f} vs "
              f"{full[('winner_larger_abs','DD')]['raw_agreement']:.3f}")


def test_bootstrap():
    rng = np.random.default_rng(9)
    n = 240
    with tempfile.TemporaryDirectory() as tmp:
        a = rng.normal(0, 1.0, n); b = rng.normal(0, 1.0, n)
        pairs, insts, groups, _ = _run(tmp, a, b, seed=10, rna_noise_sd=0.3)
        bs = F.bootstrap(pairs, groups, ['S_signed_diff', 'winner_larger_abs'], 'DD',
                         n_boot=120, seed=4)
        check('bootstrap returns a CI for the continuous endpoint',
              bs['S_signed_diff']['ci_lo'] < bs['S_signed_diff']['mean'] < bs['S_signed_diff']['ci_hi'])
        check('bootstrap returns kappa and raw separately',
              'winner_larger_abs|kappa' in bs and 'winner_larger_abs|raw' in bs)
        check('bootstrap clusters = motif pairs', bs['S_signed_diff']['n_clusters'] == n // 4,
              str(bs['S_signed_diff']['n_clusters']))


def test_verdict_bands():
    check('verdict GO at 0.50', F.verdict(0.50) == 'GO')
    check('verdict CONDITIONAL at 0.25', F.verdict(0.25) == 'CONDITIONAL GO')
    check('verdict NO-GO below 0.25', F.verdict(0.2499) == 'NO-GO')
    check('CI spanning a band takes the conservative side',
          F.verdict(0.55, lo=0.30) == 'CONDITIONAL GO')


if __name__ == '__main__':
    for fn in [test_identities, test_endpoint_recovery, test_kappa_traps,
               test_end_to_end, test_tie_band, test_bootstrap, test_verdict_bands]:
        print(f'\n== {fn.__name__} ==')
        fn()
    ok = sum(1 for _, c in P if c)
    print(f'\n{ok}/{len(P)} checks pass')
    sys.exit(0 if ok == len(P) else 1)
