"""11D.3 audit: are the 11D.2 'matched' partitions actually matched?

Criticism D: _halves() uses len//2, so an odd barcode count gives unequal
halves. Quantify how often, and in which direction.
"""
import sys, os, collections, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from strandxai.step11d2 import reliability as R
from strandxai.step11d2.common import parse_id

CODE_ORDER = R.CODE_ORDER


def main(count_path, out_path):
    d = R.Data(count_path, 10)
    usable = [k for k in d.eligible if all(len(d.groups[k][c]) >= 4 for c in CODE_ORDER)]
    sizes = collections.Counter()
    odd_cfg = 0
    tot_cfg = 0
    # replicate the exact split the 11D.2 code performs
    rng = np.random.default_rng(11021)
    diff_per_instance = []
    for k in usable:
        n_a = n_b = 0
        for c in CODE_ORDER:
            idx = d.groups[k][c]
            tot_cfg += 1
            sizes[len(idx)] += 1
            if len(idx) % 2 == 1:
                odd_cfg += 1
            a, b = R._halves(idx, rng)
            n_a += len(a); n_b += len(b)
        diff_per_instance.append(n_b - n_a)
    diff = np.array(diff_per_instance)
    rep = {
        'instances_usable_for_split': len(usable),
        'config_groups_examined': tot_cfg,
        'barcode_count_distribution': {str(k): v for k, v in sorted(sizes.items())},
        'config_groups_with_odd_barcode_count': odd_cfg,
        'pct_config_groups_odd': round(100.0 * odd_cfg / tot_cfg, 3),
        'instances_with_unequal_total_halves': int((diff != 0).sum()),
        'pct_instances_unequal': round(100.0 * (diff != 0).sum() / len(diff), 3),
        'barcode_surplus_of_second_half': {
            'min': int(diff.min()), 'median': float(np.median(diff)),
            'max': int(diff.max()), 'mean': float(diff.mean())},
        'direction_note': ('_halves returns a[:n//2], a[n//2:], so the SECOND half is the '
                           'larger one when the count is odd. In 11D.2 the shared comparison '
                           'used half-1 for BOTH replicates while the disjoint comparison used '
                           'half-1 and half-2, so the disjoint arm carried >= as many barcodes '
                           'as the shared arm. The "matched for barcode count" claim is '
                           'therefore inexact, but the imbalance FAVOURS the disjoint arm and '
                           'cannot by itself explain a lower disjoint correlation.'),
    }
    with open(out_path, 'w') as fh:
        json.dump(rep, fh, indent=2, sort_keys=True)
    print(json.dumps(rep, indent=2, sort_keys=True))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
