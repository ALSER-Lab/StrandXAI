"""Step 11C.2 analysis: published vs reproduced, 12 cells. Reproduction only.

No hypothesis testing and no model-ranking analysis are performed here, by
instruction. Dispersion is reported descriptively only.
"""
import csv, json, os, statistics as st
from collections import defaultdict

PUBLISHED = {
 ('ResidualBind-32','Saliency'):0.2846, ('ResidualBind-32','ISM'):0.3388,
 ('ResidualBind-32','SQUID-Ridge'):0.3567,('ResidualBind-32','SQUID-GE'):0.3912,
 ('Basenji-32','Saliency'):0.2727, ('Basenji-32','ISM'):0.3575,
 ('Basenji-32','SQUID-Ridge'):0.3700, ('Basenji-32','SQUID-GE'):0.4036,
 ('Enformer','Saliency'):0.2977, ('Enformer','ISM'):0.4498,
 ('Enformer','SQUID-Ridge'):0.4486, ('Enformer','SQUID-GE'):0.4801,
}
MODELS=['Basenji-32','ResidualBind-32','Enformer']
METHODS=['Saliency','ISM','SQUID-Ridge','SQUID-GE']

def main(out_dir):
    rows=list(csv.DictReader(open(os.path.join(out_dir,'per_locus_correlations.csv'))))
    by=defaultdict(dict)
    for r in rows:
        by[(r['model'],r['method'])][r['locus']]=float(r['r'])

    table=[]
    for m in MODELS:
        for meth in METHODS:
            v=by[(m,meth)]
            assert len(v)==15, (m,meth,len(v))
            vals=[v[k] for k in sorted(v)]
            repro=sum(vals)/15                      # published definition: n=15
            # independence-aware variant, reported SEPARATELY (not the reproduction)
            coll={}
            for k,x in v.items():
                e='TERT' if k.startswith('TERT') else k
                coll.setdefault(e,[]).append(x)
            repro14=sum(sum(c)/len(c) for c in coll.values())/14
            pub=PUBLISHED[(m,meth)]
            table.append(dict(model=m,method=meth,published=round(pub,4),
                reproduced_n15=round(repro,4), abs_diff=round(abs(repro-pub),4),
                signed_diff=round(repro-pub,4),
                match_4dp=(round(repro,4)==round(pub,4)),
                within_0p0005=(abs(repro-pub)<0.0005),
                within_0p005=(abs(repro-pub)<0.005),
                n_observations=15, n_distinct_elements=14,
                reproduced_n14_elements=round(repro14,4),
                sd_across_loci=round(st.stdev(vals),4),
                min_locus_r=round(min(vals),4), max_locus_r=round(max(vals),4)))

    with open(os.path.join(out_dir,'reproducibility_table.csv'),'w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(table[0].keys())); w.writeheader(); w.writerows(table)

    ad=[t['abs_diff'] for t in table]
    n4=sum(t['match_4dp'] for t in table)
    summ=dict(cells=12, exact_match_4dp=n4,
              within_0p0005=sum(t['within_0p0005'] for t in table),
              within_0p005=sum(t['within_0p005'] for t in table),
              max_abs_diff=max(ad), mean_abs_diff=round(sum(ad)/len(ad),4),
              median_abs_diff=round(st.median(ad),4),
              per_model_max_abs_diff={m:max(t['abs_diff'] for t in table if t['model']==m) for m in MODELS},
              per_method_max_abs_diff={x:max(t['abs_diff'] for t in table if t['method']==x) for x in METHODS})
    json.dump(summ,open(os.path.join(out_dir,'reproduction_summary.json'),'w'),indent=2)

    print(f"{'model':17s} {'method':12s} {'published':>9s} {'reproduced':>10s} {'absdiff':>8s} {'4dp':>5s} {'SD':>7s}")
    for t in table:
        print(f"{t['model']:17s} {t['method']:12s} {t['published']:9.4f} {t['reproduced_n15']:10.4f} "
              f"{t['abs_diff']:8.4f} {str(t['match_4dp']):>5s} {t['sd_across_loci']:7.4f}")
    print('\n', json.dumps(summ, indent=2))
    return table, summ

if __name__=='__main__':
    import sys; main(sys.argv[1])
