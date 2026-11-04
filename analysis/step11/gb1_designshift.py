import sys, zipfile, re, itertools, math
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
hd=(S!=np.array([idx[c] for c in "VDGV"])).sum(1)
def feats(Sx):
    n=len(Sx); E=[np.eye(20)[Sx[:,i]][:,1:] for i in range(4)]; cols=[np.ones((n,1))]+E
    for i,j in itertools.combinations(range(4),2):
        cols.append((E[i][:,:,None]*E[j][:,None,:]).reshape(n,-1))
    return np.hstack(cols)

rng=np.random.default_rng(0)
lowidx=np.where(hd<=2)[0]                     # design: ONLY singles+doubles
rng.shuffle(lowidx)
ncal=int(0.3*len(lowidx)); cal=lowidx[:ncal]; tr=lowidx[ncal:]
hi=np.where(hd>=3)[0]; hi=rng.choice(hi,20000,replace=False)   # shifted test: triples+quads
print(f"design (train)   : {len(tr):,} singles+doubles")
print(f"conformal calib  : {len(cal):,} singles+doubles  (SAME distribution as train)")
print(f"shifted test     : {len(hi):,} triples+quads     (DESIGN SHIFT)")

lam=1.0
Xtr=feats(S[tr]); A=Xtr.T@Xtr+lam*np.eye(Xtr.shape[1])
Ainv=np.linalg.inv(A); w=Ainv@(Xtr.T@y[tr])
def pred(ix):
    X=feats(S[ix]); return X@w, X
pc,Xc=pred(cal); ph,Xh=pred(hi)
res_c=np.abs(pc-y[cal])
q90=np.quantile(res_c,0.90)
print(f"\nconformal 90% half-width from calibration: {q90:.4f}")
cov_c=float(np.mean(np.abs(pc-y[cal])<=q90))
cov_h=float(np.mean(np.abs(ph-y[hi])<=q90))
print(f"  empirical coverage, in-design calibration set : {cov_c:.3f}   (target 0.90)")
print(f"  empirical coverage, SHIFTED test (HD>=3)      : {cov_h:.3f}   <-- conformal guarantee does not apply")

# design-based leverage (depends on design only, NOT on y)
lev_c=np.einsum('ij,jk,ik->i',Xc,Ainv,Xc)
lev_h=np.einsum('ij,jk,ik->i',Xh,Ainv,Xh)
print(f"\nleverage h(x)=x^T(X^TX+lam I)^-1 x   (a property of the DESIGN, computable with no labels)")
print(f"  median leverage in-design : {np.median(lev_c):.4g}")
print(f"  median leverage shifted   : {np.median(lev_h):.4g}   ratio {np.median(lev_h)/np.median(lev_c):.1f}x")

err_h=np.abs(ph-y[hi])
def spearman(a,b):
    ra=np.argsort(np.argsort(a)).astype(float); rb=np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra,rb)[0,1])
print(f"\nDoes each signal rank the shifted-test errors?  (Spearman vs |error|, n={len(hi):,})")
print(f"  design leverage h(x)        : rho = {spearman(lev_h,err_h):+.4f}")
print(f"  |prediction| (model output) : rho = {spearman(np.abs(ph),err_h):+.4f}")
print(f"  conformal residual (const)  : rho =  0.0000  (constant width by construction)")
