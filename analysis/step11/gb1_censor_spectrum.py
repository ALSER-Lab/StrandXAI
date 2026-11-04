import sys, zipfile, re, itertools, json
import numpy as np
AA="ACDEFGHIKLMNPQRSTVWY"; idx={a:i for i,a in enumerate(AA)}

z=zipfile.ZipFile(sys.argv[1])
shared=re.findall(r'<t[^>]*>(.*?)</t>', z.read('xl/sharedStrings.xml').decode('utf8','replace'), re.S)
rows=re.findall(r'<row[^>]*>.*?</row>', z.read('xl/worksheets/sheet1.xml').decode('utf8','replace'), re.S)
def render(r):
    out=[]
    for c in re.findall(r'<c[^>]*?(?:/>|>.*?</c>)', r, re.S):
        t=re.search(r't="([^"]+)"',c); v=re.search(r'<v>(.*?)</v>',c,re.S)
        if v is None: out.append(''); continue
        val=v.group(1)
        if t and t.group(1)=='s': val=shared[int(val)]
        out.append(val)
    return out
seq=[];nin=[];fit=[]
for r in rows[1:]:
    c=render(r)
    if len(c)<5 or not c[0] or len(c[0])!=4: continue
    if any(ch not in idx for ch in c[0]): continue
    try: nin.append(int(c[2])); fit.append(float(c[4])); seq.append(c[0])
    except: pass
S=np.array([[idx[ch] for ch in s] for s in seq]); nin=np.array(nin,float); fit=np.array(fit,float)
print(f"loaded {len(fit):,} variants")

F=np.full((20,)*4, np.nan); N=np.full((20,)*4, np.nan)
F[tuple(S.T)]=fit; N[tuple(S.T)]=nin
miss=np.isnan(F); print(f"missing cells: {miss.sum():,} / {F.size:,} ({100*miss.mean():.1f}%)")
F[miss]=np.nanmean(F); N[miss]=np.nanmedian(N)   # identical in BOTH arms -> cannot drive a paired difference

def anova_orders(T):
    """Exact orthogonal ANOVA decomposition on the complete 20^4 tensor; returns variance by interaction order."""
    ax=[0,1,2,3]; marg={}
    for k in range(5):
        for sub in itertools.combinations(ax,k):
            drop=tuple(a for a in ax if a not in sub)
            marg[sub]=T.mean(axis=drop, keepdims=True) if drop else T
    var=np.zeros(5)
    for k in range(5):
        for sub in itertools.combinations(ax,k):
            comp=np.zeros_like(T)
            for j in range(k+1):
                for t in itertools.combinations(sub,j):
                    comp=comp+((-1)**(k-j))*marg[t]
            var[k]+=float(np.mean(comp**2))
    return var

def report(T,label):
    v=anova_orders(T); tot=v[1:].sum()
    frac=v[1:]/tot
    hi=frac[2:].sum()
    print(f"{label:<34} order1={frac[0]:.4f} order2={frac[1]:.4f} order3={frac[2]:.4f} order4={frac[3]:.4f}  >=3:{hi:.4f}")
    return hi,frac

print("\n=== ARM A: observed landscape (contains the real ~19.7% censoring) ===")
hiA,_=report(F,"observed")

# calibrate C so alpha=1 reproduces the observed 19.7% exact-zero rate
obs_zero=0.197
def zero_rate(C,alpha=1.0): return float(np.mean(np.exp(-alpha*C*F*N)))
lo,hi_=1e-8,1e3
for _ in range(80):
    mid=(lo*hi_)**0.5
    if zero_rate(mid)>obs_zero: lo=mid
    else: hi_=mid
C=(lo*hi_)**0.5
print(f"\ncalibrated C={C:.4g} -> simulated zero-rate at alpha=1: {zero_rate(C):.3f} (target {obs_zero})")

print("\n=== ARM B: SAME landscape, Poisson detection-dropout only (no value noise) ===")
print("alpha = sequencing-depth multiplier; lower alpha = more censoring\n")
res={}
for alpha in (4.0,2.0,1.0,0.5,0.25,0.1):
    his=[]
    for seed in range(5):
        rng=np.random.default_rng(seed)
        lam=alpha*C*F*N
        detected=rng.poisson(lam)>0
        Fc=np.where(detected,F,0.0)
        v=anova_orders(Fc); tot=v[1:].sum(); his.append(float(v[3:].sum()/tot))
    zr=float(np.mean(np.exp(-alpha*C*F*N)))
    m=float(np.mean(his)); sd=float(np.std(his,ddof=1))
    delta=m-hiA
    print(f"  alpha={alpha:<5} censored={zr*100:5.1f}%   order>=3 energy = {m:.4f} +/- {sd:.4f}   delta vs observed = {delta:+.4f}")
    res[alpha]={"censored_frac":zr,"order_ge3":m,"sd":sd,"delta":delta}
print(f"\nobserved-arm order>=3 energy = {hiA:.4f}")
json.dump({"observed_order_ge3":hiA,"sweep":res}, open("gb1_censor_spectrum.json","w"), indent=2)
