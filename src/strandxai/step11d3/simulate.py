"""Non-biological count-matrix simulator with KNOWN ground truth.

Used to validate the 11D.3 estimators end to end: the simulated matrix is
written in exactly the GSE188403 layout and goes through the real loader,
the real arms and the real factorial, so the whole pipeline is exercised.
"""
import os, gzip
import numpy as np
from strandxai.step11d2.common import ASSAY, INPUT_COL

CFG_BY_CODE = {'11': 'A_B', '10': 'A_scrB', '01': 'scrA_B', '00': 'scrA_scrB'}
CODE_ORDER = ('11', '10', '01', '00')


def make_counts(path, n_pairs=40, inst_per_pair=4, n_bc=10, seed=0,
                true_sd=1.0, plasmid_bc_sd=0.0, rna_bc_sd=0.0,
                rna_noise_sd=0.0, depth=4000, plasmid_depth=4000):
    """Write a synthetic count matrix with a known interaction per instance.

    true_sd        spread of the TRUE instance interaction (the signal)
    plasmid_bc_sd  per-barcode plasmid abundance variation -> a DENOMINATOR
                   artifact shared by every replicate
    rna_bc_sd      per-barcode RNA multiplier, constant across replicates ->
                   a BARCODE artifact shared by every replicate
    rna_noise_sd   independent per-replicate noise

    Returns the per-instance true interaction, keyed as the loader keys it.
    """
    rng = np.random.default_rng(seed)
    cols = [INPUT_COL] + [c for v in ASSAY.values() for c in v]
    truth, lines = {}, []
    for p in range(n_pairs):
        pair = f'TFA{p}::TFB{p}'
        for i in range(inst_per_pair):
            # true interaction for this instance, split across the four configs
            tD = rng.normal(0.0, true_sd)
            base = rng.normal(0.0, 0.5, size=4)
            eff = base.copy()
            eff[0] += tD                      # put the whole contrast on '11'
            truth[(pair, 'GDSD6', str(i))] = tD
            bc_pl = rng.normal(0.0, plasmid_bc_sd, size=(4, n_bc))
            bc_rna = rng.normal(0.0, rna_bc_sd, size=(4, n_bc))
            for ci, code in enumerate(CODE_ORDER):
                for b in range(n_bc):
                    pl = plasmid_depth * np.exp(bc_pl[ci, b])
                    row = [pl]
                    for s in cols[1:]:
                        lam = depth * np.exp(eff[ci] + bc_rna[ci, b]
                                             + rng.normal(0.0, rna_noise_sd))
                        row.append(lam)
                    rid = f'{pair}+GDSD6+{i}+{CFG_BY_CODE[code]}.{b}'
                    lines.append(rid + ',' + ','.join(f'{v:.4f}' for v in row))
    op = gzip.open if path.endswith('.gz') else open
    with op(path, 'wt') as fh:
        fh.write(',' + ','.join(cols) + '\n')
        fh.write('\n'.join(lines) + '\n')
    return truth
