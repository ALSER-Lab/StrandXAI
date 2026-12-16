"""Step 11D.2 part 1 - data reconciliation and sample flow.

Runs BEFORE any interaction estimate is computed or inspected. Establishes:
  * the declared design counts, against the artifacts;
  * assayed vs source cell-type identity;
  * missing measurements vs observed zeros (never conflated);
  * design completeness vs usable post-QC coverage;
  * controls kept strictly separate from DMC rows.

No D, no interaction, no effect estimate of any kind is computed here.
"""
import sys, os, json, csv, collections, statistics
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from strandxai.step11d2.common import (CFGS, ASSAY, INPUT_COL, SOURCE2ASSAY,
                                       parse_id, load_matrix)


def main(count_path, out_dir, min_input):
    os.makedirs(out_dir, exist_ok=True)
    samples, rows = load_matrix(count_path)
    si = {s: i for i, s in enumerate(samples)}
    rep = {'min_input_counts_threshold': min_input}

    dmc, ctrl = [], []
    for rid, vals in rows:
        p = parse_id(rid)
        (dmc if p else ctrl).append((rid, vals, p))

    # ---- 1. declared design vs observed ----
    tfs = {p['tf_pair'] for _, _, p in dmc}
    inst = {(p['tf_pair'], p['source_cell'], p['instance']) for _, _, p in dmc}
    by_inst = collections.defaultdict(set)
    for _, _, p in dmc:
        by_inst[(p['tf_pair'], p['source_cell'], p['instance'])].add(p['config'])
    complete = {k for k, v in by_inst.items() if set(CFGS) <= v}
    rep['declared_vs_observed'] = {
        'motif_combinations': {'declared': 239, 'observed': len(tfs), 'match': len(tfs) == 239},
        'designed_instances': {'declared': 2390, 'observed': len(inst), 'match': len(inst) == 2390},
        'instances_with_4_configs': {'declared': 2388, 'observed': len(complete), 'match': len(complete) == 2388},
        'measured_rows': {'declared': 91966, 'observed': len(rows), 'match': len(rows) == 91966},
        'dmc_rows': {'declared': 90456, 'observed': len(dmc), 'match': len(dmc) == 90456},
        'control_rows': {'observed': len(ctrl),
                         'explains_gap': len(rows) - len(dmc) == len(ctrl)},
        'row_gap_explanation': (
            '91,966 measured rows = 90,456 DMC rows + 1,510 control rows. '
            'The controls are positive/negative control oligos with no TF pair and '
            'no configuration; they are excluded from every effect analysis and '
            'retained only as assay diagnostics.'),
        'assayed_cell_types': {'declared': 6, 'observed': len(ASSAY)},
        'biological_replicates_per_cell_type': {'declared': 3,
            'observed': sorted({len(v) for v in ASSAY.values()})},
        'plasmid_input_columns': {'declared': 1,
            'observed': sum(1 for s in samples if s == INPUT_COL)},
        'total_columns': len(samples),
    }

    # ---- 2. sample identity: assayed vs source ----
    srcs = collections.Counter(p['source_cell'] for _, _, p in dmc)
    rep['cell_type_identity'] = {
        'assayed_cell_types': {k: v for k, v in ASSAY.items()},
        'source_contexts_in_identifier': dict(srcs),
        'source_to_assay_map': SOURCE2ASSAY,
        'namespaces_differ': True,
        'note': ('The identifier field names the SOURCE context an element was '
                 'taken from; the count-matrix columns name the ASSAYED cell type. '
                 'Every instance is assayed in all 6 cell types regardless of source, '
                 'so source and assay are crossed, not matched.'),
        'all_sources_mapped': sorted(srcs) == sorted(SOURCE2ASSAY),
    }

    # ---- 3. missing vs observed zero, per sample ----
    flow = []
    for s in samples:
        j = si[s]
        d = [v[j] for _, v, _ in dmc]
        miss = sum(1 for x in d if x is None)
        zero = sum(1 for x in d if x == 0.0)
        pos = sum(1 for x in d if x is not None and x > 0)
        tot = sum(x for x in d if x)
        flow.append({'sample': s,
                     'role': 'input_library' if s == INPUT_COL else 'RNA_replicate',
                     'dmc_rows': len(d), 'missing_cells': miss,
                     'observed_zero_cells': zero, 'positive_cells': pos,
                     'total_counts': int(tot),
                     'median_count_of_positive': statistics.median([x for x in d if x and x > 0]) if pos else 0})
    with open(os.path.join(out_dir, 'sample_flow.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(flow[0].keys())); w.writeheader(); w.writerows(flow)
    rep['missing_vs_zero'] = {
        'total_missing_cells': sum(f['missing_cells'] for f in flow),
        'total_observed_zero_cells': sum(f['observed_zero_cells'] for f in flow),
        'note': ('A missing cell means the oligo has no entry; an observed zero means it '
                 'was measured at zero reads. They are stored and counted separately and '
                 'are never conflated.'),
        'depth_imbalance_ratio': round(max(f['total_counts'] for f in flow) /
                                       min(f['total_counts'] for f in flow), 3),
    }

    # ---- 4. usable coverage: input library is the denominator ----
    j_in = si[INPUT_COL]
    bc_in = {}
    for rid, vals, p in dmc:
        bc_in[rid] = vals[j_in]
    usable_bc = {rid for rid, v in bc_in.items() if v is not None and v >= min_input}
    rep['input_library_coverage'] = {
        'dmc_barcodes': len(bc_in),
        'input_missing': sum(1 for v in bc_in.values() if v is None),
        'input_zero': sum(1 for v in bc_in.values() if v == 0.0),
        'input_below_threshold': sum(1 for v in bc_in.values()
                                     if v is not None and 0 < v < min_input),
        'usable_barcodes': len(usable_bc),
        'pct_usable': round(100.0 * len(usable_bc) / len(bc_in), 3),
        'note': ('Barcodes without adequate plasmid input cannot act as a denominator. '
                 'This is a design-independent QC filter applied identically to every '
                 'cell type and configuration.'),
    }

    # ---- 5. design completeness vs usable post-QC completeness ----
    cell_by_cfg = collections.defaultdict(lambda: collections.defaultdict(int))
    for rid, vals, p in dmc:
        if rid in usable_bc:
            cell_by_cfg[(p['tf_pair'], p['source_cell'], p['instance'])][p['config']] += 1
    post = {k for k, v in cell_by_cfg.items() if all(v.get(c, 0) > 0 for c in CFGS)}
    bc_counts = [sum(v.values()) for v in cell_by_cfg.values()]
    rep['completeness'] = {
        'design_complete_instances': len(complete),
        'post_qc_complete_instances': len(post),
        'lost_to_input_qc': len(complete) - len(post),
        'barcodes_per_instance_all4': {
            'min': min(bc_counts), 'median': statistics.median(bc_counts), 'max': max(bc_counts)},
        'note': ('Design completeness counts instances whose four configurations were '
                 'DESIGNED and measured. Post-QC completeness additionally requires at '
                 'least one input-covered barcode in each of the four configurations.'),
    }

    # ---- 6. controls, kept separate ----
    rep['controls'] = {
        'control_rows': len(ctrl),
        'excluded_from_effect_analysis': True,
        'role': 'assay diagnostics only; never contribute to D',
    }

    with open(os.path.join(out_dir, 'reconciliation.json'), 'w') as fh:
        json.dump(rep, fh, indent=2, sort_keys=True)
    print(json.dumps(rep, indent=2, sort_keys=True))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
