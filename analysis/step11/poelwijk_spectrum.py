"""Poelwijk 2019 complete 2^13 landscape: exact Walsh-Hadamard spectrum by interaction order.

Tests two Step-11 claims at L=13 (vs GB1's L=4):
  (a) is a substantial share of variance at order >= 3?
  (b) is the spectrum SPARSE (the compressed-sensing assumption)?
It canNOT test the low-rank claim: with q=2 each component is a scalar, so rank is undefined.
"""
import sys, zipfile, re, itertools
import numpy as np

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
gt=[]; bright=[]
for r in rows[2:]:
    c=render(r)
    if len(c)<8: continue
    g=c[0].strip().strip("'")
    if len(g)!=13 or any(ch not in '01' for ch in g): continue
    try: b=float(c[7])
    except: continue
    gt.append([int(ch) for ch in g]); bright.append(b)
G=np.array(gt); y=np.array(bright)
print("variants parsed: %d  (complete 2^13 = %d)" % (len(y), 2**13))
assert len(y)==8192, "expected the complete landscape"

# order into the canonical 2^13 lattice, then exact fast WHT
lin=(G*(2**np.arange(12,-1,-1))).sum(1)
F=np.empty(8192); F[lin]=y
T=F.reshape([2]*13).astype(float)
for ax in range(13):
    T=np.moveaxis(T,ax,0)
    a,b=T[0].copy(),T[1].copy()
    T[0]=(a+b)/2.0; T[1]=(a-b)/2.0
    T=np.moveaxis(T,0,ax)
W=T.reshape(-1)
popc=np.array([bin(i).count('1') for i in range(8192)])
# map lattice index to subset size: axis k of the reshaped tensor is bit (12-k) -> popcount is order
energy=W**2; energy[0]=0.0   # drop the mean
tot=energy.sum()

print("\nVARIANCE BY INTERACTION ORDER (exact Walsh-Hadamard, L=13, complete landscape)")
print("  %-7s %-12s %-12s %s" % ("order","n_coeffs","var frac","cumulative"))
cum=0.0
for k in range(1,14):
    m=popc==k
    f=float(energy[m].sum()/tot); cum+=f
    if f>1e-6 or k<=6:
        print("  %-7d %-12d %-12.4f %.4f" % (k, int(m.sum()), f, cum))
print("  order >=3 total: %.4f" % float(energy[popc>=3].sum()/tot))

print("\nIS THE SPECTRUM SPARSE?  fraction of coefficients holding 90%% of energy")
e=np.sort(energy)[::-1]; cs=np.cumsum(e)/tot
f90=(np.searchsorted(cs,0.90)+1)/len(e)
print("  whole spectrum: %.4f of 8191 coefficients (%d coefficients)" % (f90, np.searchsorted(cs,0.90)+1))
for k in (2,3,4):
    ek=np.sort(energy[popc==k])[::-1]
    if ek.sum()<=0: continue
    ck=np.cumsum(ek)/ek.sum()
    print("  order %d: %.4f of its %d coefficients" % (k,(np.searchsorted(ck,0.90)+1)/len(ek),len(ek)))
