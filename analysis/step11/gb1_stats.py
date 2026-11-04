import sys, zipfile, re, collections, math
z = zipfile.ZipFile(sys.argv[1])
shared = re.findall(r'<t[^>]*>(.*?)</t>', z.read('xl/sharedStrings.xml').decode('utf8','replace'), re.S)
sh = z.read('xl/worksheets/sheet1.xml').decode('utf8','replace')
rows = re.findall(r'<row[^>]*>.*?</row>', sh, re.S)
def render(r):
    out=[]
    for c in re.findall(r'<c[^>]*?(?:/>|>.*?</c>)', r, re.S):
        t=re.search(r't="([^"]+)"', c); v=re.search(r'<v>(.*?)</v>', c, re.S)
        if v is None: out.append(''); continue
        val=v.group(1)
        if t and t.group(1)=='s': val=shared[int(val)]
        out.append(val)
    return out
data=[]
for r in rows[1:]:
    c=render(r)
    if len(c)<5 or not c[0]: continue
    try: data.append((c[0], int(c[1]), int(c[2]), int(c[3]), float(c[4])))
    except: pass
print("n_variants:", len(data))
hd=collections.Counter(d[1] for d in data)
print("Hamming distance distribution (observed / combinatorially possible):")
poss={0:1,1:4*19,2:math.comb(4,2)*19**2,3:math.comb(4,3)*19**3,4:19**4}
for k in sorted(hd):
    print(f"  HD={k}: {hd[k]:>7,} / {poss[k]:>7,}  ({100*hd[k]/poss[k]:5.1f}% coverage)")
print("  complete space 20^4 =", 20**4)
# read-count reliability
low=[d for d in data if d[2] < 10]
print(f"\nvariants with input count <10 reads: {len(low):,} ({100*len(low)/len(data):.1f}%)")
for thr in (0,5,10,50,100):
    sub=[d for d in data if d[2]>=thr]
    print(f"  input>= {thr:>3}: n={len(sub):>7,}")
import statistics
f=[d[4] for d in data]
print(f"\nfitness: min={min(f):.4g} max={max(f):.4g} median={statistics.median(f):.4g} mean={statistics.mean(f):.4g}")
print("fraction fitness < 0.01 (dead):", f"{sum(1 for x in f if x<0.01)/len(f):.3f}")
print("fraction fitness > 1.0 (> WT):", f"{sum(1 for x in f if x>1.0)/len(f):.3f}")
# sites
print("\nWT = VDGV (sites V39 D40 G41 V54 per Wu 2016)")
