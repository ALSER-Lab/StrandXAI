import sys, zipfile, re, itertools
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
F=np.full((20,)*4,np.nan); F[tuple(S.T)]=y
miss=np.isnan(F); F[miss]=np.nanmean(F)
print("missing cells mean-imputed: %d (%.1f%%)" % (miss.sum(),100*miss.mean()))

ax=[0,1,2,3]; marg={}
for k in range(5):
    for sub in itertools.combinations(ax,k):
        drop=tuple(a for a in ax if a not in sub)
        marg[sub]=F.mean(axis=drop,keepdims=True) if drop else F
comp={}
for k in range(5):
    for sub in itertools.combinations(ax,k):
        c=np.zeros_like(F)
        for j in range(k+1):
            for t in itertools.combinations(sub,j):
                c=c+((-1)**(k-j))*marg[t]
        comp[sub]=c

def conc(a):
    """fraction of coefficients holding 90% of energy, and participation ratio"""
    e=np.sort((a.ravel()**2))[::-1]; tot=e.sum()
    if tot<=0: return float('nan'),float('nan')
    cs=np.cumsum(e)/tot
    f90=(np.searchsorted(cs,0.90)+1)/len(e)
    pr=(e.sum()**2)/ (np.sum(e**2)) / len(e)
    return f90,pr

print("\nSPECTRAL CONCENTRATION BY INTERACTION ORDER")
print("  (dense == needs a large fraction of its coefficients to carry 90% of its energy)")
print("  %-7s %-10s %-12s %-14s %s" % ("order","var frac","n_dof","frac coeffs","PR/n"))
tot=sum(float(np.mean(comp[s]**2)) for k in range(1,5) for s in itertools.combinations(ax,k))
dof={1:19,2:361,3:6859,4:130321}
for k in range(1,5):
    subs=list(itertools.combinations(ax,k))
    v=sum(float(np.mean(comp[s]**2)) for s in subs)
    # unique coefficients of each component: collapse to its own axes
    f90s=[];prs=[]
    for s in subs:
        drop=tuple(a for a in ax if a not in s)
        red=comp[s].mean(axis=drop) if drop else comp[s]
        a,b=conc(red); f90s.append(a); prs.append(b)
    print("  %-7d %-10.4f %-12d %-14.3f %.3f" % (k, v/tot, dof[k]*len(subs), np.mean(f90s), np.mean(prs)))

print("\nLOW-RANK STRUCTURE OF ORDER-2 COMPONENTS (20x20 each, max rank 19)")
for s in itertools.combinations(ax,2):
    drop=tuple(a for a in ax if a not in s)
    M=comp[s].mean(axis=drop)
    sv=np.linalg.svd(M,compute_uv=False); e=sv**2/ (sv**2).sum()
    r90=int(np.searchsorted(np.cumsum(e),0.90))+1
    print("  sites %s: rank for 90%% energy = %2d / 19   top-1 sv share = %.3f" % (str(s),r90,e[0]))

print("\nLOW-RANK STRUCTURE OF ORDER-3 COMPONENTS (unfold 20 x 400)")
for s in itertools.combinations(ax,3):
    drop=tuple(a for a in ax if a not in s)
    T=comp[s].mean(axis=drop)
    M=T.reshape(20,400)
    sv=np.linalg.svd(M,compute_uv=False); e=sv**2/(sv**2).sum()
    r90=int(np.searchsorted(np.cumsum(e),0.90))+1
    print("  sites %s: rank for 90%% energy = %2d / 20   top-1 sv share = %.3f" % (str(s),r90,e[0]))
