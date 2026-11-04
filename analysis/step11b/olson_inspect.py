"""Inspect the Olson 2014 raw workbook: sheet names, dimensions, headers, first rows."""
import sys, zipfile, re
import xml.etree.ElementTree as ET

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"

path = sys.argv[1]
z = zipfile.ZipFile(path)

wb = ET.fromstring(z.read("xl/workbook.xml"))
rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
relmap = {r.get("Id"): r.get("Target") for r in rels}
sheets = []
for sh in wb.iter(NS + "sheet"):
    rid = sh.get(REL + "id")
    tgt = relmap.get(rid, "")
    if not tgt.startswith("xl/"):
        tgt = "xl/" + tgt.lstrip("/")
    sheets.append((sh.get("name"), tgt))
print("sheets:")
for n, t in sheets:
    try:
        sz = z.getinfo(t).file_size
    except KeyError:
        sz = -1
    print("   %-40s %-32s uncompressed=%s" % (n, t, f"{sz:,}"))

# shared strings, streamed
shared = []
if "xl/sharedStrings.xml" in z.namelist():
    for ev, el in ET.iterparse(z.open("xl/sharedStrings.xml"), events=("end",)):
        if el.tag == NS + "si":
            shared.append("".join(t.text or "" for t in el.iter(NS + "t")))
            el.clear()
print("\nshared strings: %s" % f"{len(shared):,}")


def rows(target, limit=None):
    cur = None
    out = []
    for ev, el in ET.iterparse(z.open(target), events=("end",)):
        if el.tag == NS + "row":
            vals = []
            for c in el.iter(NS + "c"):
                t = c.get("t")
                v = c.find(NS + "v")
                if v is None or v.text is None:
                    if t == "inlineStr":
                        isn = c.find(NS + "is")
                        vals.append("".join(x.text or "" for x in isn.iter(NS + "t")) if isn is not None else "")
                    else:
                        vals.append("")
                    continue
                s = v.text
                if t == "s":
                    s = shared[int(s)]
                vals.append(s)
            out.append(vals)
            el.clear()
            if limit and len(out) >= limit:
                break
    return out


for name, tgt in sheets:
    print("\n=== sheet %r (%s) : first 5 rows ===" % (name, tgt))
    try:
        for r in rows(tgt, limit=5):
            print("   ", r[:12])
    except Exception as e:
        print("    ERROR:", e)
