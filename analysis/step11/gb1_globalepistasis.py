"""Discriminating test: is GB1's low-rank interaction structure merely global epistasis?

If f = g(additive) for a monotone g, then interaction components are low-rank BY CONSTRUCTION.
Fit g by isotonic regression on the additive score, subtract, and re-measure the ranks.
If residual components become high-rank -> low-rank == global epistasis -> NOT a new mechanism.
If they stay low-rank -> structure survives beyond global epistasis.
"""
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
F=np.full((20,)*4,np.nan); F[tuple(S.T)]=y; miss=np.isnan(F); F[miss]=np.nanmean(F)
ax=[0,1,2,3]

def anova(T):
    marg={}
    for k in range(5):
        for sub in itertools.combinations(ax,k):
            drop=tuple(a for a in ax if a not in sub)
            marg[sub]=T.mean(axis=drop,keepdims=True) if drop else T
    comp={}
    for k in range(5):
        for sub in itertools.combinations(ax,k):
            c=np.zeros_like(T)
            for j in range(k+1):
                for t in itertools.combinations(sub,j):
                    c=c+((-1)**(k-j))*marg[t]
            comp[sub]=c
    return comp

def ranks(comp,k):
    out=[]
    for s in itertools.combinations(ax,k):
        drop=tuple(a for a in ax if a not in s)
        M=(comp[s].mean(axis=drop) if drop else comp[s])
        M=M.reshape(20,-1)
        sv=np.linalg.svd(M,compute_uv=False); e=sv**2/(sv**2).sum()
        out.append((int(np.searchsorted(np.cumsum(e),0.90))+1, float(e[0])))
    return out

def orders(comp):
    v={}
    for k in range(1,5):
        v[k]=sum(float(np.mean(comp[s]**2)) for s in itertools.combinations(ax,k))
    t=sum(v.values()); return {k:v[k]/t for k in v}

def isotonic(x,w):
    """pool-adjacent-violators, returns fitted monotone values aligned to sorted x"""
    o=np.argsort(x); yy=w[o].astype(float).copy(); n=len(yy)
    lvl=yy.copy(); cnt=np.ones(n)
    i=0; stack=[]
    for j in range(n):
        v=lvl[j]; c=1.0
        while stack and stack[-1][0]>v:
            pv,pc=stack.pop(); v=(v*c+pv*pc)/(c+pc); c=c+pc
        stack.append((v,c))
    out=np.empty(n); p=0
    for v,c in stack:
        out[p:p+int(round(c))]=v; p+=int(round(c))
    res=np.empty(n); res[o]=out
    return res

print("=== BASELINE: observed landscape ===")
c0=anova(F); o0=orders(c0)
print("  variance by order: " + "  ".join("k=%d:%.4f"%(k,o0[k]) for k in range(1,5)))
print("  order-2 (rank@90%, top-sv): " + "  ".join("(%d,%.2f)"%r for r in ranks(c0,2)))
print("  order-3 (rank@90%, top-sv): " + "  ".join("(%d,%.2f)"%r for r in ranks(c0,3)))

# additive trait from order-1 ANOVA components
add=np.zeros_like(F)
for s in itertools.combinations(ax,1): add=add+c0[s]
add=add+c0[()]
print("\n=== FIT GLOBAL EPISTASIS: monotone g(additive score) via isotonic regression ===")
a=add.ravel(); f=F.ravel()
g=isotonic(a,f)
ss_res=float(np.mean((f-g)**2)); ss_tot=float(np.var(f))
print("  variance of fitness explained by g(additive): %.4f" % (1-ss_res/ss_tot))
print("  (an additive-only linear model explains %.4f)" % o0[1])

R=(f-g).reshape((20,)*4)
print("\n=== RESIDUAL after removing global epistasis ===")
c1=anova(R); o1=orders(c1)
print("  variance by order: " + "  ".join("k=%d:%.4f"%(k,o1[k]) for k in range(1,5)))
r2=ranks(c1,2); r3=ranks(c1,3)
print("  order-2 (rank@90%, top-sv): " + "  ".join("(%d,%.2f)"%r for r in r2))
print("  order-3 (rank@90%, top-sv): " + "  ".join("(%d,%.2f)"%r for r in r3))

print("\n=== VERDICT ===")
b2=np.mean([r[0] for r in ranks(c0,2)]); a2=np.mean([r[0] for r in r2])
b3=np.mean([r[0] for r in ranks(c0,3)]); a3=np.mean([r[0] for r in r3])
print("  mean order-2 rank@90%%: before %.1f -> after %.1f  (of 19)" % (b2,a2))
print("  mean order-3 rank@90%%: before %.1f -> after %.1f  (of 20)" % (b3,a3))
print("  residual epistatic variance remaining: %.4f of original total" % (float(np.var(f-g))/float(np.var(f))))
