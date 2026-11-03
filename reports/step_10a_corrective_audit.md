# Step 10A — Corrective Audit

**Date:** 2026-11-02 · **Audits:** commit `2514d7d` (Step 10A Phase A)
**Trigger:** four implementation defects identified in scientific review, plus a required re-audit of the headline leakage numbers.
**Scope:** correction and re-computation only. **No model trained**, no StrandGuard code, no test-set predictions evaluated.
**History:** the original outputs are preserved verbatim in [`results/step_10a_superseded/`](../results/step_10a_superseded/) with a README stating why they are superseded. Nothing was silently overwritten.

---

## 0. Verdict on each finding

| # | Finding | Verdict | Severity |
|---|---|---|---|
| 1 | Exact-search pruning bound is unsafe | **Confirmed — the reviewer is correct** | **High** — the search could miss genuinely close pairs |
| 2 | `comparable_positions` misinterpreted as genomic information | **Confirmed** | **High** — the validity rule was invalid in both directions |
| 3 | Indel information discarded by the loader | **Confirmed** | **Medium–High** — rpoB RRDR indels exist and were invisible |
| 4 | Genome-wide feature frequency fitted across the full cohort | **Confirmed** | **Medium** — feature leakage for predictive use |
| 5 | Headline leakage numbers need re-audit | **Done** — see §5 | — |

All four defects were real. Two of them (1 and 3) produced **incorrect published numbers** in the Step 10A report, not merely suboptimal design.

---

## 1. Finding 1 — the pruning bound was unsafe

### 1.1 The claim, and why it was wrong

Commit `2514d7d` pruned pairs using

```
d(a,b)  ≥  |A xor B| − |skip_a| − |skip_b|          (A, B are (position, allele) code sets)
```

and justified it with: *"a multi-allelic position can only merge two symmetric-difference entries into one, so the right-hand side can never exceed the true distance."* **That reasoning is backwards.** If a position contributes two entries to `A xor B` but only one to the distance, then `|A xor B|` **over**-counts, so the right-hand side can exceed `d` — exactly the direction that makes pruning unsafe.

### 1.2 Reproduced

The reviewer's counterexample, run against the committed code:

| | |
|---|---|
| A has allele `a` at position 100; B has allele `c` at position 100 | |
| `\|A xor B\|` | 2 |
| claimed bound | **2** |
| true distance | **1** |
| bound ≤ true? | **No** |

And the defect bites at the decision boundary. A constructed pair with 19 clean differences plus one multi-allelic position has true distance 20, but scored 21 under the old bound:

```
search(threshold=20)  →  0 pairs found   (early_exit = 1)
```

A genuinely close pair was **discarded**. This is the one failure direction a leakage audit must never have.

### 1.3 The fix, with proof

The bound is now defined over **positions**, not codes:

```
d(a,b)  ≥  |pos(A) xor pos(B)| − |skip_a| − |skip_b|
```

**Proof.** Every position in `pos(A) xor pos(B)` carries a variant in exactly one isolate and the reference allele in the other, so the two isolates differ there by construction. Masking (uncallable or heteroresistant) can remove at most `|skip_a| + |skip_b|` of those positions from the comparison. Positions present in **both** isolates with different alternate alleles contribute *additional* differences, so they can only increase `d` and cannot invalidate the inequality. ∎

The multi-allelic case that broke the old bound is now neutral: such positions are absent from the position-level symmetric difference, so they lower the bound rather than raising it. On the reviewer's counterexample the new bound is 0 ≤ 1 ✓, and the previously missed d=20 pair is found.

### 1.4 Adversarial tests added

`tests/test_step10a_corrective_audit.py`:

- the reviewer's exact counterexample
- the previously-missed threshold-boundary pair
- 4,000 randomised pairs drawn from a **59-position space** so multi-allelic collisions are dense, with masking and heteroresistance — zero bound violations
- `search` vs brute force under the same multi-allelic pressure, over 3 seeds
- a guard asserting the bound is computed on `positions`, not `codes` (a pair with 3 multi-allelic positions has code-xor 6, position-xor 0)
- masking and heteroresistance still only remove differences

---

## 2. Finding 2 — "comparable positions" was not a measure of genomic information

### 2.1 The defect

`comparable_positions()` counted the union of **observed variant positions** that were not masked. The Step 10A run then used a floor of 100 of these as a validity criterion. That is invalid in both directions:

- **False exclusion.** Two genuinely identical genomes have a *tiny* union — possibly a handful of positions — and would be scored as uninformative precisely when the evidence of clonality is strongest.
- **False inclusion.** A pair with a large union but poor sequencing depth passes, despite the calls being untrustworthy.

Zero variant positions is **not** zero genomic information, and the original report's framing of the 41,341 zero-overlap pairs conflated the two.

### 2.2 The fix

Validity is now judged **per isolate, at genome level**, from the release's own independently-computed quality metrics in `GENOMES.parquet`:

```
callable(isolate)  ⟺  TB_COVERAGE ≥ 95.0%   and   TB_DEPTH ≥ 15×
```

A pair counts as evidence only if **both** genomes are callable. This is independent of the pair's variant content, so it cannot penalise identity.

Applied to the cohort: **536 of 28,824 isolates (1.86%) fail** — 379 on depth, 237 on coverage (some both). Cohort quality overall: coverage p01 95.39%, median 99.31%; depth p01 13.0×, median 94.7×.

`comparable_positions` is retained in the outputs as a **descriptive** statistic, explicitly labelled as not a validity criterion.

---

## 3. Finding 3 — the 235 isolates with no variant rows are missing data, not reference-identical

The original run treated isolates absent from `VARIANTS.parquet` as `IsolateCalls()` — i.e. **identical to the reference at every position** — which made them a mutually-identical clique at distance 0. Three independent lines of evidence refute that:

| Evidence | Result |
|---|---|
| Genome quality | TB_COVERAGE min **97.63%**, median 99.33%; TB_DEPTH min 7.2×, median **77.8×** — these are not failed samples |
| Lineage | 34 are lineage 2, 39 lineage 3, 12 lineage 1. A lineage-2 genome **cannot** differ from the lineage-4 H37Rv reference by zero SNPs; the expected difference is >1,000 SNPs |
| Cross-table | 235 isolates lack `VARIANTS` rows but only **115** lack `EFFECTS` rows — so **120 of them have variant-derived annotations elsewhere**, proving the variant data exists and is missing from this table |

They are now **excluded from the relatedness search** and reported as `isolates_excluded_no_variant_data`. The search covers 28,589 isolates rather than 28,824. They remain in the cohort for every other purpose; they simply support no relatedness judgement.

---

## 4. Finding 4 — indel information was discarded

### 4.1 The defect

`load_calls` kept only `n_indel`, a counter. Coordinates and alleles were thrown away. Two consequences:

1. The Step 10A report stated indels are *"carried as separate variant features"*. **They were not** — the data structure could not represent them.
2. `representation_validation.json` reported `indel_calls_inside_region: 0` and `positions_masked_indel_span: 0`. Both were artifacts of the discard, not measurements.

### 4.2 rpoB indels exist, and some are in the RRDR

A full scan of `VARIANTS.parquet` finds **7,180,145 indel records overall** and, in rpoB, **278 records across 75 distinct variants**:

| Variant | Count | Inside RRDR? |
|---|---|---|
| `762352_ins_cgagga` | 72 | no |
| `761102_ins_ttc` | 32 | **yes** |
| `761115_del_aac` | 17 | **yes** |
| `761101_del_aattcatgg` | 13 | **yes** |
| `761134_ins_gac` | 10 | **yes** |
| `761083_del_gcacca` | 7 | **yes** |
| `759837_ins_ctagtc` | 5 | no |
| `761115_minorindel` | 5 | **yes** |

The RRDR spans genomic **761,082–761,162** (codons 426–452), so five of the eight commonest rpoB indels fall inside the region that determines rifampicin resistance. Reporting zero of them was a material error.

### 4.3 The fix

- `IsolateCalls.indels` now stores `{position: VARIANT}`; `n_indel` is a derived property.
- `indel_span()` parses the affected reference length from the variant string (`_del_acgt` → 4, `_del_5` → 5, insertions and minor indels → 1 anchor base).
- `reconstruct_region()` **masks the affected span as `N`**. An indel cannot be applied in a coordinate-anchored sequence without shifting every downstream base, which would destroy the reverse-complement alignment the project depends on — so the span is masked and the indel is carried as an explicit feature instead.
- `region_indel_features()` exposes rpoB indels as named features, so the variant representation genuinely carries what the report claimed.

---

## 5. Finding 5 — feature-selection leakage

The genome-wide baseline used a 1% frequency threshold computed **across the whole cohort**, including the sequestered test countries. No label is read, but the *feature space* is then a function of test genomes — the model's input vocabulary is chosen using data it must not see.

`genome_wide_feature_space()` now takes `fit_on`, and Phase A reports both counts so the gap is visible. The binding rule for Phase B:

> Frequency-based feature selection must be refitted **on the training split within each fold**, and the feature set frozen before calibration and before the test partition is touched.

---

## 6. Re-computation: what the corrected audit found

SLURM job `494853`, `mi2101x`, 11h08m. The exact search ran over **28,589** isolates (28,824 minus the 235 with no variant data), covering **408,651,166** pairs.

### 6.1 Which samples entered the audit

The two exclusion sets are almost disjoint — they are different failure modes, not one relabelled:

| Set | Count |
|---|---|
| A — no `VARIANTS` rows (missing variant data) | 235 |
| B — fails genome callability (`TB_COVERAGE` < 95% or `TB_DEPTH` < 15×) | 536 |
| **A ∩ B** | **5** |
| A only — missing data despite a good genome | 230 |
| B only — has variants, untrustworthy genome | 531 |
| **A ∪ B** — cannot contribute relatedness evidence | **766 (2.66%)** |
| **Clean isolates contributing evidence** | **28,058** |

The excluded union is 647 development / 119 test and contains 140 resistant isolates (18.3%), **below** the cohort's 31.7% — so exclusion is not resistance-enriched. The low-callability set is genuinely poor: minimum coverage 59.79%, median depth 12.6×.

### 6.2 Corrected counts, against the superseded run

| Quantity | Superseded (`2514d7d`) | **Corrected** | Change |
|---|---|---|---|
| Isolates searched | 28,824 | **28,589** | −235 (missing variant data) |
| Raw pairs ≤20 SNPs | 149,451 | **104,331** | −45,120 |
| Pairs rejected as invalid | 49,541 (bad criterion) | **4,776** (low callability) | — |
| **Valid pairs ≤20** | 99,910 | **99,555** | −355 |
| Valid pairs ≤12 | 40,724 | **40,854** | **+130** |
| Valid pairs ≤5 | 10,638 | **10,873** | **+235** |
| Cross-partition valid pairs ≤12 | 2,053 | **2,179** | **+126** |
| **Test isolates with a development clone ≤12** | 474 | **483** | **+9** |
| **Development isolates removed** | 912 | **926** | **+14** |
| Cohort after correction | 27,912 | **27,898** | −14 |

The large drop in *raw* pairs (−45,120) is almost entirely the degenerate clique: the 235 isolates with no variant data were previously treated as mutually identical, generating C(235,2) = 27,495 spurious distance-0 pairs plus further spurious pairs against low-variant isolates.

**The leakage numbers moved slightly upward, not downward.** That is the expected direction: the unsafe bound could only ever *discard* close pairs, so removing it recovers some. The superseded run **under-reported** leakage by 9 test isolates.

### 6.3 One superseded headline was itself inflated

The Step 10A report stated that sublineage blocking *"would have missed 55,561 of 149,451 close pairs — 37.2%"*. Recomputed without the degenerate clique, the figure is **13.0%** (13,556 of 104,331). The conclusion is unchanged — blocking by a hierarchical label is still unsafe and still rejected — but **the magnitude was overstated roughly threefold** and is corrected here.

### 6.4 rpoB indels, now measured instead of assumed

With indel records retained, rpoB indels are reported for the first time:

| Measure | Value |
|---|---|
| Indel records retained for cohort isolates | 3,197,221 |
| Isolates with at least one indel | 28,566 |
| **Indels inside rpoB (cohort, after quality filters)** | **103** |
| **Cohort isolates carrying an rpoB indel** | **103** |
| Raw rpoB indel records across the whole release (unfiltered) | 278 across 75 distinct variants |

Five of the eight commonest raw rpoB indels fall inside the RRDR (genomic 761,082–761,162). They are masked by span in the coordinate-anchored sequence and exposed as explicit variant features, so the Step 10A claim is now true of the implementation and not only of the prose. The superseded report's `indels_inside_rpoB: 0` is withdrawn.

---

## 7. Corrected split, and verification that it holds

Recommended correction, unchanged in form: **drop every development isolate within 12 SNPs of any test isolate**, judged on valid pairs only, phenotype never consulted.

| Partition | Before | After correction |
|---|---|---|
| All | 28,824 (prev 0.3173) | **27,898** (prev 0.3089) |
| Development | 20,773 (prev 0.2883) | **19,847** (prev 0.2753) |
| Test | 8,051 (prev 0.3920) | **8,051 (prev 0.3920) — unchanged** |

**Verified directly:**

| Check | Result |
|---|---|
| Residual valid cross-partition pairs ≤5 after correction | **0** |
| Residual valid cross-partition pairs ≤12 after correction | **0** ✓ |
| Residual valid cross-partition pairs ≤20 after correction | 1,692 (expected: correction was applied at 12) |
| Test partition unchanged | **True** |

**A residual risk that must be stated.** **580 cross-partition pairs at ≤12 SNPs survive only because one of the two genomes fails callability.** For those we can neither confirm nor exclude clonal relatedness: the sequencing is too poor to judge. They are not removed, because removing pairs on unmeasurable evidence would be arbitrary. Phase B should report performance with those 580 pairs' development members additionally excluded, as a prespecified sensitivity analysis.

Distribution shift persists and is reported, not corrected away: development is Lineage-4 dominant (55.7%) at prevalence 0.2753; test is Lineage-2 dominant (41.4%) at prevalence 0.3920.

---

## 8. Do the conclusions change?

| Step 10A conclusion | Status after correction |
|---|---|
| Cohort reproduces Step 9A exactly (28,824 / 16 sites / 15 countries) | **Unchanged** |
| Sublineage blocking is unsafe and must not be used | **Unchanged**, but the magnitude is corrected from 37.2% to **13.0%** |
| Cross-partition clonal leakage exists | **Unchanged** — and slightly larger: 483 test isolates, not 474 |
| A pair-level, phenotype-blind correction preserves the test set | **Unchanged** — 926 removals, test intact, 0 residual close pairs |
| rpoB coordinates validated (D435/H445/S450) | **Unchanged** |
| No non-circular explanation ground truth exists | **Unchanged** |
| `indels_inside_rpoB = 0` | **WRONG — withdrawn.** rpoB indels exist, several inside the RRDR |
| Indels are "carried as separate variant features" | **Was false when written; now true** |
| The 100-comparable-position validity floor | **Withdrawn** — replaced by genome-level callability |
| Search finds every pair within the threshold | **Was false** — the unsafe bound discarded close pairs; now true and proved |

**No scientific conclusion is reversed.** Two reported numbers were wrong (`indels_inside_rpoB`, the 37.2% blocking figure), one methodological claim was unsupported by the implementation (indel features), and the leakage estimate was slightly too low. The direction of every finding survives.

---

## 9. Revised Phase B readiness decision

## CONDITIONAL GO for Phase B (prediction training) — unchanged verdict, strengthened conditions

The defects were in the audit machinery, not in the data or the partition design. With them fixed, leakage is slightly larger than reported and is fully corrected, and the test partition is untouched. The reasons to proceed are unchanged; the conditions gain three items.

**Binding conditions (1–7 carried forward from Step 10A, 8–10 new):**

1. Apply the pair-level correction at ≤12 SNPs: train on the **19,847** corrected development isolates.
2. Do not touch the test partition until every modelling and calibration decision is frozen.
3. Report with and without the 293 non-*M. tuberculosis* isolates.
4. Report per-partition lineage composition and prevalence beside every performance number; AUROC *and* AUPRC with calibration.
5. Never use WHO grades or `EFFECTS` catalogue predictions as training labels.
6. Do not claim explanation correctness; report agreement beside its NOT_EVALUABLE denominator.
7. Keep the two representations distinct for the strand claim.
8. **New — feature selection must be refitted per fold** on that fold's training split, and frozen before calibration and testing. Fitting across the cohort lets test genomes choose the feature vocabulary.
9. **New — treat the 766 excluded isolates explicitly.** They remain in the cohort but contribute no relatedness evidence; report whether model performance differs on them.
10. **New — run the 580-pair callability sensitivity analysis** described in §7.

---

## 10. Reproducibility

| Artifact | Path |
|---|---|
| This report | `reports/step_10a_corrective_audit.md` |
| Corrected results | `results/step_10a/` |
| Superseded results, preserved | `results/step_10a_superseded/` (with README) |
| Regression tests | `tests/test_step10a_corrective_audit.py` |
| Corrected search | `src/strandxai/step10a/exact_search.py` (`lower_bound`) |

SLURM job `494853`, `mi2101x`, 11:08:37, 408,651,166 pairs. The job's own final pytest step failed on two assertions that encoded superseded expectations (the 37.2% figure, and a key written only by `finalize`); both were corrected afterwards and the full suite passes. GPU energy reporting shows 100% "utilisation" at 61 W and 0.02% memory — an artifact of the monitor polling an idle device; this is a CPU-only workload and no GPU computation was performed.

Rerun: `sbatch scripts/step10a_clonality.sbatch`, then
`python -m strandxai.step10a.cli finalize --out-dir results/step_10a --work-dir "$WORK/strandxai/outputs/step_10a"`.
