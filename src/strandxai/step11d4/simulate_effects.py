"""Count-matrix simulator with KNOWN individual motif effects.

Y11 = base + a + b + d,  Y10 = base + a,  Y01 = base + b,  Y00 = base
so that  A_marginal = a + d/2,  B_marginal = b + d/2,
         T = a + b + d,  S = a - b,  D = d.
With d = 0 the marginals are exactly a and b.
"""
import numpy as np, gzip
from strandxai.step11d2.common import ASSAY, INPUT_COL

CFG = {'11': 'A_B', '10': 'A_scrB', '01': 'scrA_B', '00': 'scrA_scrB'}
ORDER = ('11', '10', '01', '00')


def make(path, a_vals, b_vals, d_vals=None, n_bc=10, seed=0,
         rna_noise_sd=0.0, plasmid_bc_sd=0.0, rna_bc_sd=0.0,
         depth=4000, plasmid_depth=4000, inst_per_pair=4):
    """a_vals/b_vals: per-instance true marginal effects (len = n instances)."""
    rng = np.random.default_rng(seed)
    n = len(a_vals)
    d_vals = np.zeros(n) if d_vals is None else np.asarray(d_vals, float)
    cols = [INPUT_COL] + [c for v in ASSAY.values() for c in v]
    lines, truth = [], {}
    for i in range(n):
        a, b, dd = float(a_vals[i]), float(b_vals[i]), float(d_vals[i])
        pair = f'TFA{i // inst_per_pair}::TFB{i // inst_per_pair}'
        idx = i % inst_per_pair
        base = rng.normal(0.0, 0.3)
        eff = {'11': base + a + b + dd, '10': base + a, '01': base + b, '00': base}
        truth[(pair, 'GDSD6', str(idx))] = {'a': a, 'b': b, 'd': dd,
                                            'winner_A': abs(a + dd / 2) > abs(b + dd / 2)}
        bc_pl = rng.normal(0.0, plasmid_bc_sd, size=(4, n_bc))
        bc_rna = rng.normal(0.0, rna_bc_sd, size=(4, n_bc))
        for ci, code in enumerate(ORDER):
            for bq in range(n_bc):
                row = [plasmid_depth * np.exp(bc_pl[ci, bq])]
                for _ in cols[1:]:
                    row.append(depth * np.exp(eff[code] + bc_rna[ci, bq]
                                              + rng.normal(0.0, rna_noise_sd)))
                lines.append(f'{pair}+GDSD6+{idx}+{CFG[code]}.{bq},'
                             + ','.join(f'{v:.5f}' for v in row))
    op = gzip.open if path.endswith('.gz') else open
    with op(path, 'wt') as fh:
        fh.write(',' + ','.join(cols) + '\n')
        fh.write('\n'.join(lines) + '\n')
    return truth
