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
hd=(S!=np.array([idx[c] for c in "VDGV"])).sum(1)
def feats(Sx):
    n=len(Sx); E=[np.eye(20)[Sx[:,i]][:,1:] for i in range(4)]; cols=[np.ones((n,1))]+E
    for i,j in itertools.combinations(range(4),2):
        cols.append((E[i][:,:,None]*E[j][:,None,:]).reshape(n,-1))
    return np.hstack(cols)
def spearman(a,b):
    ra=np.argsort(np.argsort(a)).astype(float); rb=np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra,rb)[0,1])

rng=np.random.default_rng(0)
low=np.where(hd<=2)[0]; rng.shuffle(low); tr=low[650:]
Xtr=feats(S[tr]); A=Xtr.T@Xtr+np.eye(Xtr.shape[1]); Ainv=np.linalg.inv(A); w=Ainv@(Xtr.T@y[tr])
hi=rng.choice(np.where(hd>=3)[0],5000,replace=False)
Xh=feats(S[hi]); ph=Xh@w; err=np.abs(ph-y[hi])
lev=np.sum((Xh@Ainv)*Xh,axis=1)

print("FAIRER COMPARISONS ON THE SHIFTED TEST SET (HD>=3, n=5,000)\n")
print("(a) all shifted test points, |error| -- confounded by the 77% dead mass")
print("    leverage      rho=%+.4f" % spearman(lev,err))
print("    |prediction|  rho=%+.4f" % spearman(np.abs(ph),err))

alive=y[hi]>0.01
print("\n(b) ALIVE subset only (fitness>0.01), n=%d -- scale effect largely removed" % int(alive.sum()))
print("    leverage      rho=%+.4f" % spearman(lev[alive],err[alive]))
print("    |prediction|  rho=%+.4f" % spearman(np.abs(ph[alive]),err[alive]))

print("\n(c) PARTIAL: does leverage rank error AFTER removing what |prediction| explains?")
def resid(a,b):
    b=np.c_[np.ones(len(b)),b]; return a-b@np.linalg.lstsq(b,a,rcond=None)[0]
for name,mask in (("all",np.ones(len(hi),bool)),("alive",alive)):
    rp=np.argsort(np.argsort(np.abs(ph[mask]))).astype(float)
    re_=np.argsort(np.argsort(err[mask])).astype(float)
    rl=np.argsort(np.argsort(lev[mask])).astype(float)
    print("    %-6s partial rho(leverage, error | prediction) = %+.4f" % (name, np.corrcoef(resid(rl,rp),resid(re_,rp))[0,1]))

print("\n(d) coverage by leverage quartile (constant-width conformal band)")
q=np.quantile(np.abs(feats(S[low[:650]])@w - y[low[:650]]),0.90)
for lo,hiq in ((0,.25),(.25,.5),(.5,.75),(.75,1.0)):
    a,b=np.quantile(lev,[lo,hiq]); m=(lev>=a)&(lev<=b)
    print("    leverage quartile [%.2f,%.2f]: coverage=%.3f  (target 0.90)" % (lo,hiq,np.mean(err[m]<=q)))
