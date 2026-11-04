import sys, zipfile, re, collections, statistics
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
D=[]
for r in rows[1:]:
    c=render(r)
    if len(c)<5 or not c[0]: continue
    try: D.append((c[0], int(c[1]), int(c[2]), int(c[3]), float(c[4])))
    except: pass

sel0=[d for d in D if d[3]==0]
print(f"total variants              : {len(D):,}")
print(f"count_selected == 0 exactly : {len(sel0):,}  ({100*len(sel0)/len(D):.1f}%)")
print(f"fitness == 0 exactly        : {sum(1 for d in D if d[4]==0.0):,}")
print(f"fitness <  0.01             : {sum(1 for d in D if d[4]<0.01):,}  ({100*sum(1 for d in D if d[4]<0.01)/len(D):.1f}%)")

print("\n--- Is 'dead' a read-depth floor? smallest NONZERO fitness attainable scales as 1/input ---")
nz=[d for d in D if d[3]>0]
print(f"nonzero-selected variants: {len(nz):,}")
bins=[(10,25),(25,50),(50,100),(100,300),(300,1000),(1000,10**9)]
print(f"{'input reads':>16} {'n':>8} {'frac selected==0':>17} {'min nonzero fitness':>20}")
for lo,hi in bins:
    sub=[d for d in D if lo<=d[2]<hi]
    if not sub: continue
    z0=sum(1 for d in sub if d[3]==0)
    mnz=min((d[4] for d in sub if d[3]>0), default=float('nan'))
    print(f"{str(lo)+'-'+str(hi):>16} {len(sub):>8,} {100*z0/len(sub):>16.1f}% {mnz:>20.3g}")

print("\n--- interpretation check: if 'dead' were biology, frac(selected==0) would NOT depend on input depth")
print("--- if it is a detection floor, deeper-sequenced variants rescue nonzero values")

print("\n--- single mutants (the r~0.1 training set) ---")
s=[d for d in D if d[1]==1]
print(f"n singles = {len(s)}  (4 sites x 19 substitutions)")
print(f"  dead (fit<0.01): {sum(1 for d in s if d[4]<0.01)}   median fitness {statistics.median([d[4] for d in s]):.4g}")
print(f"\n--- doubles ---")
dd=[d for d in D if d[1]==2]
print(f"n doubles = {len(dd):,}  dead frac {sum(1 for d in dd if d[4]<0.01)/len(dd):.3f}")
q=[d for d in D if d[1]==4]
print(f"n quads   = {len(q):,}  dead frac {sum(1 for d in q if d[4]<0.01)/len(q):.3f}")
