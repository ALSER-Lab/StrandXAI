import sys, zipfile, re, itertools, json, math
import numpy as np
AA="ACDEFGHIKLMNPQRSTVWY"; idx={a:i for i,a in enumerate(AA)}
z=zipfile.ZipFile(sys.argv[1])
shared=re.findall(r'<t[^>]*>(.*?)</t>', z.read('xl/sharedStrings.xml').decode('utf8','replace'), re.S)
rows=re.findall(r'<row[^>]*>.*?</row>', z.read('xl/worksheets/sheet1.xml').decode('utf8','replace'), re.S)
def render(r):
    out=[]
    for c in re.findall(r'<c[^>]*?(?:/>|>.*?</c>)',r,re.S):
        t=re.search(r't="([^"]+)"',c); v=re.search(r'<v>(.*?)</v>',c,re.S)
        if v is None: out.append(''); continue
        val=v.group(1)
        if t and t.group(1)=='s': val=shared[int(val)]
        out.append(val)
    return out
seq=[];fit=[]
for r in rows[1:]:
    c=render(r)
    if len(c)<5 or len(c[0])!=4 or any(ch not in idx for ch in c[0]): continue
    try: fit.append(float(c[4])); seq.append(c[0])
    except: pass
S=np.array([[idx[ch] for ch in s] for s in seq]); y=np.array(fit)
WT="VDGV"; hd=(S!=np.array([idx[c] for c in WT])).sum(1)
print(f"{len(y):,} variants; HD counts: "+", ".join(f"{k}:{int((hd==k).sum()):,}" for k in range(5)))

def onehot(Sx, order):
    """orthogonal-ish design: order1 = per-site one-hot(19 dof); order2 adds all site-pair products"""
    n=len(Sx); cols=[np.ones((n,1))]
    E=[np.eye(20)[Sx[:,i]][:,1:] for i in range(4)]   # 19 dof per site
    if order>=1: cols += E
    if order>=2:
        for i,j in itertools.combinations(range(4),2):
            cols.append((E[i][:,:,None]*E[j][:,None,:]).reshape(n,-1))
    return np.hstack(cols)

rng=np.random.default_rng(0)
perm=rng.permutation(len(y)); test=perm[:20000]; pool=perm[20000:]
Xte={o:onehot(S[test],o) for o in (1,2)}; yte=y[test]
print(f"\nheld-out test set: {len(test):,} variants (random over whole landscape)")
print(f"feature counts: order<=1 {Xte[1].shape[1]}, order<=2 {Xte[2].shape[1]}")

# ANOVA variance fractions measured in the previous step
anova={1:0.1856,2:0.4293,3:0.3084,4:0.0767}
print("\nIdentifiability bound: r_max <= sqrt(sum of variance fractions a model of that order can represent)")
print(f"   order<=1 model: sqrt({anova[1]:.4f})            = {math.sqrt(anova[1]):.3f}")
print(f"   order<=2 model: sqrt({anova[1]+anova[2]:.4f})   = {math.sqrt(anova[1]+anova[2]):.3f}")

def fit_eval(tr_idx, order, lam=1.0):
    X=onehot(S[tr_idx],order); yy=y[tr_idx]
    A=X.T@X + lam*np.eye(X.shape[1]); b=X.T@yy
    w=np.linalg.solve(A,b)
    p=Xte[order]@w
    if np.std(p)<1e-12: return 0.0
    return float(np.corrcoef(p,yte)[0,1])

print("\n=== design A: SINGLE MUTANTS ONLY (the r~0.1 regime) ===")
singles=np.array([i for i in pool if hd[i]==1])
print(f"  n_train={len(singles)} (all available singles)")
for o in (1,2):
    print(f"   order<={o} model -> test r = {fit_eval(singles,o):.3f}")

print("\n=== design B: singles + a budget of random doubles ===")
doubles=np.array([i for i in pool if hd[i]==2])
for nd in (50,200,500,1000,len(doubles)):
    tr=np.concatenate([singles, rng.choice(doubles,min(nd,len(doubles)),replace=False)])
    print(f"  +{nd:>5} doubles (n_train={len(tr):>5}): order<=1 r={fit_eval(tr,1):.3f}   order<=2 r={fit_eval(tr,2):.3f}")

print("\n=== design C: random variants from the WHOLE landscape, same budgets ===")
for n in (76,276,576,1076,2167,5000,20000):
    tr=rng.choice(pool,n,replace=False)
    print(f"  n_train={n:>6}: order<=1 r={fit_eval(tr,1):.3f}   order<=2 r={fit_eval(tr,2):.3f}")
