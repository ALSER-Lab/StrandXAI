"""Parse the Olson 2014 GB1 workbook into numpy arrays and cache as .npz.

Sheets: wild_type (counts), single_mutants, double_mutants.
Fitness is the enrichment ratio normalised to wild type, exactly as Olson define it:
    W = (sel/inp) / (sel_WT/inp_WT)

Usage:  olson_load.py <gb1_raw.xlsx> <out.npz>
"""
import sys, zipfile
import numpy as np
import xml.etree.ElementTree as ET

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
AA = "ACDEFGHIKLMNPQRSTVWY"
AAI = {a: i for i, a in enumerate(AA)}


def sheet_targets(z):
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    relmap = {r.get("Id"): r.get("Target") for r in rels}
    out = {}
    for sh in wb.iter(NS + "sheet"):
        t = relmap.get(sh.get(REL + "id"), "")
        out[sh.get("name")] = t if t.startswith("xl/") else "xl/" + t.lstrip("/")
    return out


def load_shared(z):
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for ev, el in ET.iterparse(z.open("xl/sharedStrings.xml"), events=("end",)):
            if el.tag == NS + "si":
                shared.append("".join(t.text or "" for t in el.iter(NS + "t")))
                el.clear()
    return shared


def iter_rows(z, target, shared):
    for ev, el in ET.iterparse(z.open(target), events=("end",)):
        if el.tag != NS + "row":
            continue
        vals = []
        for c in el.iter(NS + "c"):
            t = c.get("t")
            v = c.find(NS + "v")
            if v is None or v.text is None:
                vals.append("")
                continue
            s = v.text
            if t == "s":
                s = shared[int(s)]
            vals.append(s)
        yield vals
        el.clear()


def main():
    src, out = sys.argv[1], sys.argv[2]
    z = zipfile.ZipFile(src)
    tg = sheet_targets(z)
    shared = load_shared(z)

    # --- wild type ---
    wt = list(iter_rows(z, tg["wild_type"], shared))
    wt_inp, wt_sel = float(wt[1][0]), float(wt[1][1])
    print("wild type: input=%d selection=%d  ratio=%.6f" % (wt_inp, wt_sel, wt_sel / wt_inp))

    # --- singles ---
    s_pos, s_aa, s_wt, s_inp, s_sel = [], [], [], [], []
    for i, r in enumerate(iter_rows(z, tg["single_mutants"], shared)):
        if i == 0:
            continue
        if len(r) < 5 or not r[1]:
            continue
        s_wt.append(r[0]); s_pos.append(int(r[1])); s_aa.append(r[2])
        s_inp.append(float(r[3])); s_sel.append(float(r[4]))
    print("single mutant rows: %s" % f"{len(s_pos):,}")

    # --- doubles ---
    d1p, d1a, d2p, d2a, dinp, dsel, df1, df2 = [], [], [], [], [], [], [], []
    for i, r in enumerate(iter_rows(z, tg["double_mutants"], shared)):
        if i == 0:
            continue
        if len(r) < 8 or not r[1] or not r[4]:
            continue
        d1p.append(int(r[1])); d1a.append(r[2])
        d2p.append(int(r[4])); d2a.append(r[5])
        dinp.append(float(r[6])); dsel.append(float(r[7]))
        df1.append(float(r[8]) if len(r) > 8 and r[8] else np.nan)
        df2.append(float(r[9]) if len(r) > 9 and r[9] else np.nan)
        if (i % 100000) == 0:
            print("   doubles parsed: %s" % f"{i:,}", flush=True)
    print("double mutant rows: %s" % f"{len(d1p):,}")

    def enc(seq):
        return np.array([AAI.get(a, -1) for a in seq], dtype=np.int8)

    np.savez_compressed(
        out,
        wt_inp=wt_inp, wt_sel=wt_sel,
        s_pos=np.array(s_pos, np.int16), s_aa=enc(s_aa), s_wtaa=enc(s_wt),
        s_inp=np.array(s_inp), s_sel=np.array(s_sel),
        d1p=np.array(d1p, np.int16), d1a=enc(d1a),
        d2p=np.array(d2p, np.int16), d2a=enc(d2a),
        d_inp=np.array(dinp), d_sel=np.array(dsel),
        d_f1=np.array(df1), d_f2=np.array(df2),
    )
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
