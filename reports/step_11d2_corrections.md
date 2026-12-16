# Step 11D.2 — corrections

**Date:** 2026-12-16 · **Raised by:** independent review of Step 11D.2
**Corrected in:** Step 11D.3, branch `step11d3-mpra-independent-reassessment`
**Status of 11D.2:** commit `3d1e16c` stands unchanged on the record, defects and all.
This file is the correction notice, not a rewrite of it.

Six problems were raised. **All six are confirmed.** One is a factual error about
the source publication; five are statistical. Their effect on the 11D.2 verdict is
assessed in `step_11d3_independent_reassessment.md` — this file establishes what
was wrong, not what follows from it.

---

## C1 — FACTUAL ERROR: "Donohue et al. publish no MPRA normalization"

**What 11D.2 said** (§ Missing information): *"no published MPRA QC at all (Table S2
covers RNA/ATAC/HiChIP only), and — decisively — no replicate-specific plasmid
input."* The surrounding text, and the sentence the review quotes, asserted that no
MPRA normalization was published.

**This is wrong.** The STAR Methods document the normalization explicitly:

> "RNA counts were normalized to plasmid fractions as done previously.²⁰ Briefly,
> MPRA counts were multiplied by the plasmid fractions, converted to fractions, then
> multiplied by the total count across the MPRA library for the sample. These
> processed counts were then run through the regularized log transformation (rlog)
> from DESeq2¹¹³ to get a normalized MPRA signal for each barcode in each cell type.
> Normalized counts were used in further downstream analysis and visualization."

*(Donohue et al., Cell Genomics 2022, STAR Methods, "MPRA analysis — RNA/DNA read
analysis"; retrieved from PMC9894309.)*

A documented normalization procedure therefore exists, and 11D.2 should have
reconstructed and tested it instead of substituting its own without comment.

**What remains correct.** The *QC* half of the claim stands. `mmc3` (Table S2)
contains sheets for RNA-seq, ATAC-seq and HiChIP only; it carries no MPRA QC sheet.
The absence of a **replicate-specific plasmid input** also stands: the library was
sequenced once, giving the single `vocab_lib` column.

**What is genuinely ambiguous**, and must not be silently resolved:

| Detail | Status |
|---|---|
| "counts were **multiplied** by the plasmid fractions" | Ambiguous. Division is the conventional normalization; the text says multiplied. 11D.3 carries **both** readings. |
| rlog fitted per cell type or across all samples | Not stated |
| rlog `blind=TRUE` or a design formula | Not stated |
| barcodes collapsed before or after the transform | Not stated |
| rlog expects integer counts; the processed values are not integers | Not addressed in the text |
| Reference 20 ("as done previously") | Cited for the plasmid-fraction step; the step is restated in-text but not formally specified |

**Why exact replication is impossible.** The authors' normalized matrix
`count_matrix_df_normlog.csv` is read in their own notebook
(`17_vocab_classes.ipynb`) from `../../miseq/mpraanalyze_results/dk_norm/` — a path
**outside the public repository**. That file is not in GEO, not in the Zenodo deposit
(which 11D.1 established is code-only), and not in the supplementary tables. **No
public artifact lets a reconstruction be checked against the authors' own output.**
Any reconstruction is therefore unverifiable in principle, not merely unattempted.

**Correct labelling, used throughout 11D.3:**

- **Published** — the procedure as described in the STAR Methods.
- **Reconstructed** — our implementation of it, unverifiable against the authors' output.
- **Alternative** — the `log2(cpm_RNA + 1) − log2(cpm_input + 1)` processing that
  11D.2 used. This was our own choice and 11D.2 did not label it as such.

---

## C2 — Unequal barcode partitions (the "matched" comparison was not matched)

**What 11D.2 said:** the disjoint-barcode check compared partitions "matched for
barcode count".

**Verified defect.** `_halves()` returns `a[:n//2], a[n//2:]`, so an odd barcode
count yields a larger *second* half. Measured on the actual analysed set:

- **31.6%** of configuration groups (2,664 of 8,424) have an odd barcode count
- **70.9%** of instances (1,493 of 2,106) had unequal halves
- mean surplus **+1.26 barcodes**, max +4

The shared arm used half-1 for both replicates; the disjoint arm used half-1 and
half-2. The surplus therefore went to the **disjoint** arm.

**Direction matters.** The imbalance *favoured* the disjoint arm, so it cannot by
itself have produced the lower disjoint correlation. The defect is real and the claim
of matching was inexact, but it does not point the other way. 11D.3 uses exactly
equal sets (`equal_halves`, one barcode dropped at random when odd) and re-measures.

---

## C3 — A half-depth quantity was reported as a full-depth one

**What 11D.2 said:** "reliability of the three-replicate mean 0.08", and
"ceiling 0.086 even with infinite replicates".

**Verified defect, and the most material of the five.** That number was computed from
**split-barcode** measurements, in which each arm carries only about half the
barcodes. A real analysis uses *all* barcodes. Measurement error falls with barcode
count, so a half-depth estimate understates full-depth reliability. 11D.2 neither
stated the depth of its estimand nor corrected for it.

11D.3 fixes this by **measuring** rather than assuming: it computes the disjoint
correlation at m = 2, 3, 4, 5 barcodes per configuration and fits the classical
measurement-error model r(m) = v_T/(v_T + σ²/m), whose linearization 1/r = 1 + (σ²/v_T)/m
has an **intercept of exactly 1** — a falsifiable check performed before any
extrapolation is used, and extrapolation only to the real full depth, never to infinity.

---

## C4 — The reduction was attributed to one cause the design could not isolate

**What 11D.2 said:** the collapse was "almost entirely attributable to the plasmid
input library and barcode set shared by all replicates", and then the paper-safe
sentence named the shared denominator specifically.

**Verified defect.** Swapping to disjoint barcodes changes **two** things at once:
which barcodes supply the RNA numerator, and which supply the plasmid denominator.
A single shared-vs-disjoint contrast cannot say how much each contributed. 11D.2 named
both in one breath and then wrote as though the denominator were established as the cause.

11D.3 replaces it with a **2×2 sharing factorial** at identical depth:

| | denominator shared | denominator disjoint |
|---|---|---|
| **RNA barcodes shared** | SS | SD |
| **RNA barcodes disjoint** | DS | DD |

SS−SD isolates the denominator; SS−DS isolates barcode-specific RNA effects. The
estimator is validated on simulated data with a known single cause: a
denominator-only artifact gives SS−SD = 0.564 against SS−DS = 0.001, and a
barcode-only artifact gives the mirror image (SS−DS = 0.530, SS−SD = 0.000).

---

## C5 — The inflation interval was not a sampling interval

**What 11D.2 said:** "Inflation 0.795, 95% CI [0.676, 0.890]".

**Verified defect.** Those percentiles were taken across **360 rows** = 20 random
splits × 6 cell types × 3 replicate pairs. Those rows are not independent draws from
a population: the same instances recur in every row, the splits are repeated
measurements of the same data, and the replicate pairs share replicates. The interval
describes the **spread of a repeated measurement**, not the uncertainty of the
estimate over motif combinations. It was labelled "95% CI" and is not one.

11D.3 uses a **cluster bootstrap over the 239 motif-pair groups**, with splits
averaged *within* each resample so they never act as observations. Validated: the
cluster interval is 2.4× wider than a naive row bootstrap on clustered simulated
data, and attains nominal coverage.

---

## C6 — Model-dependent quantities presented alongside empirical ones

**What 11D.2 said:** the 7.5 / 79.5 / 13.1 % variance decomposition, the
three-replicate reliability, and the "ceiling with infinite replicates", all stated
in the same register as the measured correlations.

**Verified defect.** Only the correlations are empirical. The decomposition requires
an additive model with mutually independent signal, shared error and replicate-specific
error — identified *given* that model, not verifiable from these observations. The
"ceiling" is additionally **depth-specific**: it is not a universal property of the
dataset, and quoting it without a depth was an overclaim.

11D.3 labels every quantity **EMPIRICAL** or **MODEL-DEPENDENT**, reports no ceiling
without a stated depth, and states the assumptions each model-dependent number rests on.

---

## Summary

| # | Claim in 11D.2 | Verdict |
|---|---|---|
| C1 | "no published MPRA normalization" | **FALSE** — a normalization is documented; the QC half is correct |
| C2 | disjoint arms "matched for barcode count" | **INEXACT** — 70.9% unequal, but favouring the disjoint arm |
| C3 | "reliability of the three-replicate mean 0.08" | **WRONG ESTIMAND** — half-depth reported as full-depth |
| C4 | collapse attributable to the shared denominator | **UNIDENTIFIED** by that design |
| C5 | "inflation 0.795, 95% CI [0.676, 0.890]" | **NOT A CONFIDENCE INTERVAL** |
| C6 | variance split and infinite-replicate ceiling | **MODEL-DEPENDENT**, and the ceiling is depth-specific |

What reproduced exactly: all nine target numbers of 11D.2 regenerate bit-identically
from the unchanged code (`results/step_11d3/original_reproduction.csv`). The defects
are in the design and the reporting, not in the arithmetic.
