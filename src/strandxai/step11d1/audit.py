"""Step 11D.1 - metadata/provenance audit of the Donohue et al. (2022) MPRA.

Feasibility audit ONLY. Reads two public artifacts:
  * GEO GSE188403_count_matrix.csv.gz   (experimental counts)
  * Cell Genomics mmc2.xlsx, MPRA_oligos (designed oligo library + sequences)

No model, no training, no inference, no hypothesis testing. The point is to
establish, from the artifacts themselves, (a) what the experimental unit is,
(b) whether measurements link unambiguously to designed sequences, and
(c) whether motif positions are RECOVERABLE from the wild-type/scramble
contrasts, since they are not distributed as annotations.

Both inputs are untrusted downloads: paths come in as argv, nothing is executed.
"""
import sys, os, gzip, csv, json, collections, statistics

CFGS = ('A_B', 'A_scrB', 'scrA_B', 'scrA_scrB')


def parse_id(i):
    """'ARID5B::KLF5+GDSD6+1+A_B.1' -> (tf, cell, instance, config, barcode)."""
    if '::' not in i:
        return None
    body, bc = i.rsplit('.', 1)
    parts = body.split('+')
    if len(parts) != 4:
        return None
    tf, cell, idx, cfg = parts
    return tf, cell, idx, cfg, bc


def load_counts(path):
    with gzip.open(path, 'rt') as fh:
        r = csv.reader(fh)
        hdr = next(r)
        rows = [(row[0], row[1:]) for row in r]
    return hdr[1:], rows


def load_oligos(path):
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb['MPRA_oligos']
    it = ws.iter_rows(min_row=1, values_only=True)
    next(it)
    out = []
    for row in it:
        out.append((row[0], row[1], row[2], row[4], row[6]))  # Name,type,id,Sequence,Barcode
    wb.close()
    return out


def diff_positions(a, b):
    """Positions where two equal-length sequences differ."""
    if a is None or b is None or len(a) != len(b):
        return None
    return [i for i, (x, y) in enumerate(zip(a, b)) if x != y]


def span(ps):
    return (min(ps), max(ps), max(ps) - min(ps) + 1) if ps else None


def main(count_path, oligo_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rep = {}

    # ---------- 1. counts ----------
    samples, rows = load_counts(count_path)
    cnt_ids = [r[0] for r in rows]
    cnt_parsed = {i: parse_id(i) for i in cnt_ids}
    cnt_dmc = {i: p for i, p in cnt_parsed.items() if p}
    rep['counts'] = {
        'file': os.path.basename(count_path),
        'n_rows': len(cnt_ids),
        'n_samples': len(samples),
        'samples': samples,
        'n_dmc_rows': len(cnt_dmc),
        'n_control_rows': len(cnt_ids) - len(cnt_dmc),
        'n_duplicate_rownames': len(cnt_ids) - len(set(cnt_ids)),
    }

    # ---------- 2. oligo design ----------
    ol = load_oligos(oligo_path)
    ol_by_id = {}
    dup = 0
    for name, typ, oid, seq, bc in ol:
        if oid in ol_by_id:
            dup += 1
        ol_by_id[oid] = (name, typ, seq, bc)
    ol_dmc = {k: v for k, v in ol_by_id.items() if v[1] == 'DMC'}
    rep['oligos'] = {
        'file': os.path.basename(oligo_path),
        'n_rows': len(ol),
        'n_unique_ids': len(ol_by_id),
        'n_duplicate_ids': dup,
        'by_type': dict(collections.Counter(v[1] for v in ol_by_id.values())),
        'seq_lengths': dict(collections.Counter(len(v[2]) for v in ol_by_id.values() if v[2])),
    }

    # ---------- 3. linkage counts <-> design ----------
    cset, oset = set(cnt_ids), set(ol_by_id)
    rep['linkage'] = {
        'measured_ids': len(cset),
        'designed_ids': len(oset),
        'measured_with_design': len(cset & oset),
        'measured_without_design': len(cset - oset),
        'designed_never_measured': len(oset - cset),
        'pct_measured_linked': round(100.0 * len(cset & oset) / len(cset), 4),
        'pct_designed_recovered': round(100.0 * len(cset & oset) / len(oset), 4),
    }

    # ---------- 4. experimental units (measured DMC rows) ----------
    tfs = {p[0] for p in cnt_dmc.values()}
    cells = collections.Counter(p[1] for p in cnt_dmc.values())
    inst = {(p[0], p[1], p[2]) for p in cnt_dmc.values()}
    inst_cfg = {(p[0], p[1], p[2], p[3]) for p in cnt_dmc.values()}
    bc_per = collections.Counter((p[0], p[1], p[2], p[3]) for p in cnt_dmc.values())
    by_inst = collections.defaultdict(set)
    for p in cnt_dmc.values():
        by_inst[(p[0], p[1], p[2])].add(p[3])
    complete = {k for k, v in by_inst.items() if set(CFGS) <= v}
    rep['units'] = {
        'motif_combinations_DMC': len(tfs),
        'source_cell_contexts': dict(cells),
        'unique_instances': len(inst),
        'instance_x_config': len(inst_cfg),
        'configs_observed': dict(collections.Counter(p[3] for p in cnt_dmc.values())),
        'barcodes_per_instance_config': {
            'min': min(bc_per.values()), 'max': max(bc_per.values()),
            'mean': round(sum(bc_per.values()) / len(bc_per), 3),
        },
        'instances_by_n_configs': dict(collections.Counter(len(v) for v in by_inst.values())),
        'instances_with_all_4_configs': len(complete),
        'combinations_among_complete': len({k[0] for k in complete}),
        'assay_cell_types': len([s for s in samples if s != 'vocab_lib']) // 3,
        'biological_replicates_per_cell_type': 3,
        'input_library_samples': sum(1 for s in samples if s == 'vocab_lib'),
    }

    # ---------- 5. motif position recoverability ----------
    # Sequence per (instance, config): must be barcode-invariant to be usable.
    seq = {}
    inconsistent = 0
    for oid, (name, typ, s, bc) in ol_dmc.items():
        p = parse_id(oid)
        if not p:
            continue
        k = (p[0], p[1], p[2], p[3])
        if k in seq:
            if seq[k] != s:
                inconsistent += 1
        else:
            seq[k] = s

    recov = []
    stats = collections.Counter()
    for key in sorted(complete):
        tf, cell, idx = key
        g = {c: seq.get((tf, cell, idx, c)) for c in CFGS}
        if any(v is None for v in g.values()):
            stats['missing_designed_sequence'] += 1
            continue
        a1 = diff_positions(g['A_B'], g['scrA_B'])      # motif A, B-intact background
        b1 = diff_positions(g['A_B'], g['A_scrB'])      # motif B, A-intact background
        a2 = diff_positions(g['A_scrB'], g['scrA_scrB'])  # motif A, B-scrambled background
        b2 = diff_positions(g['scrA_B'], g['scrA_scrB'])  # motif B, A-scrambled background
        both = diff_positions(g['A_B'], g['scrA_scrB'])
        if a1 is None or b1 is None:
            stats['length_mismatch'] += 1
            continue
        sa, sb = span(a1), span(b1)
        consistent = (span(a2) == sa if a2 else False) and (span(b2) == sb if b2 else False)
        stats['consistent_A_span'] += int(bool(a2) and span(a2) == sa)
        stats['consistent_B_span'] += int(bool(b2) and span(b2) == sb)
        stats['both_consistent'] += int(consistent)
        overlap = bool(sa and sb and not (sa[1] < sb[0] or sb[1] < sa[0]))
        stats['overlapping_motifs'] += int(overlap)
        gap = None
        if sa and sb and not overlap:
            gap = (sb[0] - sa[1] - 1) if sa[1] < sb[0] else (sa[0] - sb[1] - 1)
        recov.append({
            'tf_pair': tf, 'source_cell': cell, 'instance': idx,
            'seq_len': len(g['A_B']),
            'A_n_changed': len(a1), 'A_start': sa[0] if sa else '', 'A_end': sa[1] if sa else '',
            'A_span': sa[2] if sa else '',
            'B_n_changed': len(b1), 'B_start': sb[0] if sb else '', 'B_end': sb[1] if sb else '',
            'B_span': sb[2] if sb else '',
            'both_n_changed': len(both) if both else '',
            'A_span_consistent': int(bool(a2) and span(a2) == sa),
            'B_span_consistent': int(bool(b2) and span(b2) == sb),
            'motifs_overlap': int(overlap),
            'edge_to_edge_gap_bp': '' if gap is None else gap,
        })

    with open(os.path.join(out_dir, 'motif_recovery.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(recov[0].keys()))
        w.writeheader()
        w.writerows(recov)

    gaps = [r['edge_to_edge_gap_bp'] for r in recov if r['edge_to_edge_gap_bp'] != '']
    rep['motif_recovery'] = {
        'instances_attempted': len(complete),
        'instances_recovered': len(recov),
        'barcode_inconsistent_sequences': inconsistent,
        'notes': dict(stats),
        'both_spans_internally_consistent': stats['both_consistent'],
        'pct_both_consistent': round(100.0 * stats['both_consistent'] / len(recov), 3) if recov else 0,
        'overlapping_motif_instances': stats['overlapping_motifs'],
        'gap_bp': {
            'n': len(gaps), 'min': min(gaps) if gaps else None, 'max': max(gaps) if gaps else None,
            'median': statistics.median(gaps) if gaps else None,
            'n_under_25bp': sum(1 for g in gaps if g < 25),
        },
        'A_span_bp': {
            'min': min(r['A_span'] for r in recov), 'max': max(r['A_span'] for r in recov),
            'median': statistics.median([r['A_span'] for r in recov]),
        } if recov else {},
    }

    # ---------- 6. what is NOT present ----------
    rep['absent_from_public_artifacts'] = {
        'genomic_coordinates': 'no chrom/start/end column in mmc2 MPRA_oligos or the count matrix',
        'motif_position_annotation': 'distributed nowhere; recoverable only by scramble differencing (this script)',
        'strand_of_motif': 'absent',
        'per_instance_activity_call': 'supplementary classification is per DMC x cell type, not per instance',
    }

    with open(os.path.join(out_dir, 'audit_report.json'), 'w') as fh:
        json.dump(rep, fh, indent=2, sort_keys=True)
    print(json.dumps(rep, indent=2, sort_keys=True))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])
