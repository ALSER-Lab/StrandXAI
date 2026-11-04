import sys, zipfile, re
p = sys.argv[1]
z = zipfile.ZipFile(p)
names = z.namelist()
shared = []
if 'xl/sharedStrings.xml' in names:
    s = z.read('xl/sharedStrings.xml').decode('utf8', 'replace')
    shared = re.findall(r'<t[^>]*>(.*?)</t>', s, re.S)
print("sheets:", [n for n in names if n.startswith('xl/worksheets/')])
print("n_shared_strings:", len(shared))
print("first 40 strings:", shared[:40])
sh = z.read('xl/worksheets/sheet1.xml').decode('utf8','replace')
rows = re.findall(r'<row[^>]*>.*?</row>', sh, re.S)
print("n_rows_sheet1:", len(rows))
def render(r):
    out=[]
    for c in re.findall(r'<c[^>]*?(?:/>|>.*?</c>)', r, re.S):
        t = re.search(r't="([^"]+)"', c)
        v = re.search(r'<v>(.*?)</v>', c, re.S)
        if v is None: out.append(''); continue
        val = v.group(1)
        if t and t.group(1)=='s': val = shared[int(val)]
        out.append(val)
    return out
for r in rows[:6]:
    print(render(r))
