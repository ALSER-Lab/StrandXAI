"""Item 1 - verify the Olson 2014 dataset before any analysis.

Checks: wild-type sequence and counts, the 55 positions, substitutions per position,
read-count distributions, measured vs missing double mutants, and cross-validation of
our computed single-mutant fitness against the fitness columns Olson ship in the
double-mutant sheet.
"""
import sys, json
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
d = np.load(sys.argv[1])
out = {}

wt_inp, wt_sel = float(d["wt_inp"]), float(d["wt_sel"])
wt_ratio = wt_sel / wt_inp
print("WILD TYPE: input=%d selection=%d ratio=%.6f" % (wt_inp, wt_sel, wt_ratio))
out["wt"] = {"input_count": wt_inp, "selection_count": wt_sel, "ratio": wt_ratio}

s_pos, s_aa, s_wtaa = d["s_pos"], d["s_aa"], d["s_wtaa"]
s_inp, s_sel = d["s_inp"], d["s_sel"]
positions = np.unique(s_pos)
print("\nPOSITIONS: n=%d  range %d..%d  contiguous=%s"
      % (len(positions), positions.min(), positions.max(),
         bool(np.all(np.diff(positions) == 1))))
out["positions"] = {"n": int(len(positions)), "min": int(positions.min()),
                    "max": int(positions.max()),
                    "contiguous": bool(np.all(np.diff(positions) == 1))}

# wild-type sequence from the per-row WT amino acid, checked for self-consistency
wt_seq = {}
consistent = True
for p, w in zip(s_pos, s_wtaa):
    p = int(p)
    if p in wt_seq and wt_seq[p] != w:
        consistent = False
    wt_seq[p] = w
seq = "".join(AA[wt_seq[p]] for p in sorted(wt_seq))
print("WT SEQUENCE (pos %d..%d, len %d): %s" % (min(wt_seq), max(wt_seq), len(seq), seq))
print("   per-row WT amino acid self-consistent: %s" % consistent)
out["wt_sequence"] = {"sequence": seq, "length": len(seq), "self_consistent": consistent,
                      "first_position": int(min(wt_seq)), "last_position": int(max(wt_seq))}

# substitutions per position
subs = {}
for p, a in zip(s_pos, s_aa):
    subs.setdefault(int(p), set()).add(int(a))
npp = np.array([len(v) for v in subs.values()])
wt_included = sum(1 for p, v in subs.items() if wt_seq[p] in v)
print("\nSUBSTITUTIONS PER POSITION: min=%d max=%d  (positions whose own WT residue appears as a 'mutation': %d)"
      % (npp.min(), npp.max(), wt_included))
print("   total single-mutant rows: %s" % f"{len(s_pos):,}")
out["singles"] = {"rows": int(len(s_pos)), "subs_per_position_min": int(npp.min()),
                  "subs_per_position_max": int(npp.max()),
                  "positions_listing_own_wt_residue": int(wt_included)}

d1p, d1a, d2p, d2a = d["d1p"], d["d1a"], d["d2p"], d["d2a"]
d_inp, d_sel = d["d_inp"], d["d_sel"]
print("\nDOUBLE MUTANTS: rows=%s" % f"{len(d1p):,}")
npairs = len(np.unique(d1p.astype(np.int32) * 1000 + d2p.astype(np.int32)))
print("   distinct position pairs present: %d   (C(55,2) = %d)" % (npairs, 55 * 54 // 2))
print("   always ordered pos1 < pos2: %s" % bool(np.all(d1p < d2p)))
expected = (55 * 54 // 2) * 19 * 19
print("   measured %s of %s possible non-WT double mutants (%.1f%%); missing %s"
      % (f"{len(d1p):,}", f"{expected:,}", 100 * len(d1p) / expected, f"{expected - len(d1p):,}"))
out["doubles"] = {"rows": int(len(d1p)), "distinct_pairs": int(npairs),
                  "expected_pairs": 55 * 54 // 2,
                  "ordered_pos1_lt_pos2": bool(np.all(d1p < d2p)),
                  "possible_non_wt_doubles": int(expected),
                  "coverage_fraction": float(len(d1p) / expected)}

print("\nREAD COUNTS")
for nm, arr in (("single input", s_inp), ("single selection", s_sel),
                ("double input", d_inp), ("double selection", d_sel)):
    q = np.percentile(arr, [0, 1, 25, 50, 75, 99, 100])
    print("   %-18s min=%-8.0f p1=%-7.0f p25=%-8.0f median=%-8.0f p75=%-9.0f p99=%-10.0f max=%.0f"
          % (nm, q[0], q[1], q[2], q[3], q[4], q[5], q[6]))
    out.setdefault("read_counts", {})[nm.replace(" ", "_")] = {
        "min": float(q[0]), "p1": float(q[1]), "p25": float(q[2]), "median": float(q[3]),
        "p75": float(q[4]), "p99": float(q[5]), "max": float(q[6])}

print("\n   doubles with selection_count == 0 : %s (%.1f%%)"
      % (f"{int((d_sel == 0).sum()):,}", 100 * (d_sel == 0).mean()))
print("   doubles with input_count < 10     : %s (%.1f%%)"
      % (f"{int((d_inp < 10).sum()):,}", 100 * (d_inp < 10).mean()))
print("   singles with selection_count == 0 : %d" % int((s_sel == 0).sum()))
out["zero_and_low"] = {
    "doubles_selection_zero": int((d_sel == 0).sum()),
    "doubles_selection_zero_frac": float((d_sel == 0).mean()),
    "doubles_input_lt10": int((d_inp < 10).sum()),
    "doubles_input_lt10_frac": float((d_inp < 10).mean()),
    "singles_selection_zero": int((s_sel == 0).sum())}

# cross-check: our computed single fitness vs the values Olson ship in the doubles sheet
fit_s = (s_sel / s_inp) / wt_ratio
key = {(int(p), int(a)): f for p, a, f in zip(s_pos, s_aa, fit_s)}
d_f1 = d["d_f1"]
ours = np.array([key.get((int(p), int(a)), np.nan) for p, a in zip(d1p[:50000], d1a[:50000])])
theirs = d_f1[:50000]
m = np.isfinite(ours) & np.isfinite(theirs)
diff = np.abs(ours[m] - theirs[m])
print("\nCROSS-CHECK of our single-mutant fitness against Olson's shipped 'Mut1 Fitness' (first 50k doubles)")
print("   n=%s  max|diff|=%.4g  median|diff|=%.4g  corr=%.6f"
      % (f"{int(m.sum()):,}", diff.max(), np.median(diff), np.corrcoef(ours[m], theirs[m])[0, 1]))
out["single_fitness_crosscheck"] = {
    "n": int(m.sum()), "max_abs_diff": float(diff.max()),
    "median_abs_diff": float(np.median(diff)),
    "correlation": float(np.corrcoef(ours[m], theirs[m])[0, 1])}

print("\nFITNESS (enrichment relative to WT)")
q = np.percentile(fit_s, [0, 25, 50, 75, 100])
print("   singles: min=%.4g p25=%.4g median=%.4g p75=%.4g max=%.4g" % tuple(q))
fit_d = (d_sel / d_inp) / wt_ratio
q = np.percentile(fit_d, [0, 25, 50, 75, 100])
print("   doubles: min=%.4g p25=%.4g median=%.4g p75=%.4g max=%.4g" % tuple(q))
print("   doubles with fitness exactly 0: %.1f%%" % (100 * (fit_d == 0).mean()))
out["fitness"] = {
    "singles_median": float(np.median(fit_s)), "singles_max": float(fit_s.max()),
    "doubles_median": float(np.median(fit_d)), "doubles_max": float(fit_d.max()),
    "doubles_exact_zero_frac": float((fit_d == 0).mean())}

json.dump(out, open(sys.argv[2], "w"), indent=2)
print("\nwrote %s" % sys.argv[2])
