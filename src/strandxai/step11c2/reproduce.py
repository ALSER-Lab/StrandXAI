"""Step 11C.2 - independent reproduction of the 12 published CAGI5 Pearson means.

Implements the statistical definition specified in the authors' deposited script
  examples/examples_CAGI5/d_outputs_analysis/calc_correlations.py
at pinned revision e3cbd567448a0db8cef0877702594d7d8c20484b
(sha256 02e7ffa37e9be46ce5c26f584b7e1f14c05b8129f3b359e488c8075d79d0f68f).

That script is READ as a specification and re-implemented here. It is never
executed, and no pickle from the deposit is ever loaded. All .npy reads use
allow_pickle=False.

Conventions are taken from the specification as deposited and are NOT tuned to
match the published numbers:
  * gauge = 'wildtype'  (line 73): per position, subtract the wild-type base's
    value from Saliency / SQUID-GE / SQUID-Ridge. ISM is deliberately NOT
    gauge-adjusted in this branch (it is already a wild-type-referenced delta).
  * sense = np.ones(15) (line 94): the per-locus sign-flip vectors at lines
    97-99 sit behind `if 0:` and are INACTIVE in the deposited revision.
  * L = last Pos - first Pos (line 118); note: no +1.
  * window = attribution[locus_start : locus_start + L] (lines 135,137,142,147-151)
  * a position contributes only when three consecutive TSV rows share its Pos;
    otherwise it is skipped (lines 193, 255-263).
  * Pearson over the flattened (position, alt-base) vectors (lines 301-304).
"""
import os, csv, json, math
import numpy as np

LOCI = ['LDLR','ZFAND3','F9','SORT1','TERT-HEK293T','MSMB','IRF6','TERT-GBM',
        'IRF4','PKLR','HBB','HBG1','HNF4A','MYCrs6983267','GP1BB']
MODELS = [  # (model_idx order as in the specification), (dir, suite, published label)
    ('model_ResidualBind32_Exp_single','GOPHER','ResidualBind-32'),
    ('model_Basenji32_GELU_single','GOPHER','Basenji-32'),
    ('model_ENFORMER_agnostic_DNASE','ENFORMER','Enformer'),
]
VARCOLS = {'A':(1,2,3),'C':(0,2,3),'G':(0,1,3),'T':(0,1,2)}
BASE = 'ACGT'

PUBLISHED = {  # Table 1, verified verbatim against the PMC HTML in Step 11B
 ('ResidualBind-32','Saliency'):0.2846, ('ResidualBind-32','ISM'):0.3388,
 ('ResidualBind-32','SQUID-Ridge'):0.3567,('ResidualBind-32','SQUID-GE'):0.3912,
 ('Basenji-32','Saliency'):0.2727, ('Basenji-32','ISM'):0.3575,
 ('Basenji-32','SQUID-Ridge'):0.3700, ('Basenji-32','SQUID-GE'):0.4036,
 ('Enformer','Saliency'):0.2977, ('Enformer','ISM'):0.4498,
 ('Enformer','SQUID-Ridge'):0.4486, ('Enformer','SQUID-GE'):0.4801,
}

def read_tsv(path):
    """combined_<locus>.tsv -> list of (pos, ref, alt, value, confidence).
    Mirrors pd.read_csv(header=6, delimiter='\\t'): 6 '##' lines then a header row."""
    out = []
    for ln in open(path):
        if ln.startswith('#') or not ln.strip():
            continue
        f = ln.rstrip('\n').split('\t')
        out.append((int(f[1]), f[2], f[3], float(f[4]), float(f[5])))
    return out

def read_logo_csv(path):
    with open(path) as fh:
        r = csv.reader(fh); hdr = next(r)
        assert hdr[1:5] == ['A','C','G','T'], (path, hdr[:5])
        return np.array([[float(x) for x in row[1:5]] for row in r], dtype=np.float64)

def pearson(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    xm = x - x.mean(); ym = y - y.mean()
    d = math.sqrt((xm*xm).sum() * (ym*ym).sum())
    return float('nan') if d == 0 else float((xm*ym).sum()/d)

def load_positions(repo, suite):
    p = os.path.join(repo,'examples/examples_CAGI5/b_recognition_sites','CAGI5-%s_positions.csv'%suite)
    with open(p) as fh:
        return {int(r['seq_idx']): r for r in csv.DictReader(fh)}

def run(repo, archive_root, out_dir, h5_2048=None, limit=None, models=None):
    os.makedirs(out_dir, exist_ok=True)
    rows, prov = [], []
    oh = None
    if h5_2048 and os.path.exists(h5_2048):
        import h5py
        with h5py.File(h5_2048,'r') as f:
            oh = np.array(f['reference']).astype(np.float32)   # (15, 2048, 4)

    for model_idx,(mdir,suite,label) in enumerate(MODELS):
        if models and label not in models: continue
        pos = load_positions(repo, suite)
        sense = np.ones(15)                       # lines 94,101-103: flips inactive
        for idx, locus in enumerate(LOCI):
            if limit and idx >= limit: break
            cagi = read_tsv(os.path.join(repo,
                'examples/examples_CAGI5/a_model_assets/CAGI5_info/saturation_scores',
                'combined_%s.tsv'%locus))
            locus_pos = cagi[0][0]
            L = cagi[-1][0] - cagi[0][0]           # line 118: no +1
            start = int(pos[idx]['locus_start'])
            wt_str = pos[idx]['locus_wt']

            d = os.path.join(archive_root,'examples_CAGI5/c_surrogate_outputs',mdir,
                             'SQUID_CAGI5-%s_intra_mut0'%suite,'rank%d_seq%d'%(idx,idx))
            a_ism = np.load(os.path.join(d,'attributions_ISM_single.npy'),allow_pickle=False)[start:start+L].astype(np.float64)
            a_sal = np.load(os.path.join(d,'attributions_saliency.npy'),allow_pickle=False)[start:start+L].astype(np.float64)
            ge_path = os.path.join(d,'logo_additive.csv')
            ge_src = 'logo_additive.csv'
            if not os.path.exists(ge_path):
                ge_path = os.path.join(d,'mavenn_additive.csv'); ge_src='mavenn_additive.csv'
            a_ge  = read_logo_csv(ge_path)[start:start+L]*sense[idx]
            a_rdg = read_logo_csv(os.path.join(d,'ridge_additive.csv'))[start:start+L]*sense[idx]

            # ---- wild-type reference, with provenance cross-check ----
            wt_from_str = np.array([BASE.index(c) for c in wt_str[:L]])
            wt_from_h5 = None
            if suite=='GOPHER' and oh is not None:
                wt_from_h5 = np.argmax(oh[idx][start:start+L],axis=1)
            wt_argmax = wt_from_h5 if wt_from_h5 is not None else wt_from_str
            h5_vs_str = int((wt_from_h5!=wt_from_str).sum()) if wt_from_h5 is not None else None

            # ---- gauge = 'wildtype' (lines 153-164): ISM intentionally excluded ----
            rows_idx = np.arange(L)
            for arr in (a_sal, a_ge, a_rdg):
                arr -= arr[rows_idx, wt_argmax][:,None]

            # ---- walk positions (lines 190-263) ----
            flat = {'act':[], 'ISM':[], 'Saliency':[], 'SQUID-GE':[], 'SQUID-Ridge':[]}
            bp_idx = 0; skipped = 0; ref_mismatch = 0
            for bp in range(L):
                if (bp_idx+2 < len(cagi) and cagi[bp_idx][0]==locus_pos
                        and cagi[bp_idx+1][0]==locus_pos and cagi[bp_idx+2][0]==locus_pos):
                    ref = cagi[bp_idx][1]
                    if BASE.index(ref) != wt_argmax[bp]: ref_mismatch += 1
                    v = VARCOLS[ref]
                    for k in range(3): flat['act'].append(cagi[bp_idx+k][3])
                    bp_idx += 3; locus_pos += 1
                    for col,arr in (('ISM',a_ism),('Saliency',a_sal),
                                    ('SQUID-GE',a_ge),('SQUID-Ridge',a_rdg)):
                        for c in v: flat[col].append(arr[bp,c])
                else:
                    skipped += 1; locus_pos += 1
            n = len(flat['act'])
            for meth in ('Saliency','ISM','SQUID-Ridge','SQUID-GE'):
                rows.append(dict(model=label,method=meth,locus_idx=idx,locus=locus,
                                 element='TERT' if locus.startswith('TERT') else locus,
                                 n_variants=n,r=pearson(flat['act'],flat[meth])))
            prov.append(dict(model=label,locus=locus,locus_idx=idx,L=L,locus_start=start,
                             n_variants_used=n,n_rows_in_tsv=len(cagi),
                             positions_skipped=skipped,ref_vs_wt_mismatches=ref_mismatch,
                             h5_vs_locus_wt_mismatches=('' if h5_vs_str is None else h5_vs_str),
                             wt_source=('h5' if wt_from_h5 is not None else 'locus_wt'),
                             ge_file=ge_src))
            print('  %-16s %-14s L=%-4d n=%-5d skip=%-3d ref_mm=%d'%(label,locus,L,n,skipped,ref_mismatch),flush=True)

    with open(os.path.join(out_dir,'per_locus_correlations.csv'),'w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(os.path.join(out_dir,'provenance_checks.csv'),'w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(prov[0].keys())); w.writeheader(); w.writerows(prov)
    return rows, prov

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',required=True); ap.add_argument('--archive',required=True)
    ap.add_argument('--out',required=True); ap.add_argument('--h5',default=None)
    ap.add_argument('--limit',type=int,default=None)
    ap.add_argument('--models',default=None,help='comma-separated published labels')
    a=ap.parse_args()
    run(a.repo,a.archive,a.out,a.h5,a.limit,a.models.split(',') if a.models else None)
