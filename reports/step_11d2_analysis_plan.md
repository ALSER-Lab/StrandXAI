# Step 11D.2 — Analysis Plan (pre-registered)

**Dated 2026-12-15.** Committed **before any interaction estimate was computed or inspected.**
Machine-readable form: [`configs/step11d2.json`](../configs/step11d2.json). Base commit `89378ba` (Step 11D.1).

## Question

Can a future model be evaluated against a **reproducible difference between the joint response and the response expected from the two individual effects**?

A reproducible overall reporter signal is **not** sufficient. The endpoint is functional interaction on a declared scale. This experiment cannot, by itself, establish spacing sensitivity, strand consistency, biological causality or XAI validity.

## Prior access (declared)

Step 11D.1 established the design (239 DMCs; 2,390 instances; 2,388 with four configurations; 100 % id linkage; motif footprints recovered by scramble differencing, 54 instances with weak scrambles; native gaps 0–107 bp; no published MPRA QC).

**No activity value, normalized signal, replicate correlation or interaction estimate was computed in 11D.1.** Reconciliation and coverage statistics for 11D.2 are computed before this plan by design; they contain no effect estimate.

## Estimand

With `11` = both intact, `10` = only A intact, `01` = only B intact, `00` = neither:

> **D = Y11 − Y10 − Y01 + Y00**

per **instance × assayed cell type × biological replicate**.

**Primary scale.** `Y = log2(cpm_RNA + α) − log2(cpm_input + α)`, α = 1 cpm, counts summed over the barcodes of an (instance, configuration) before the ratio. On this scale **D = 0 is multiplicativity** of the two single-feature fold changes. **Alternative scale checked:** linear fold change, where D = 0 is additivity.

**Never used as interaction evidence:** `Y11 − Y00` (an overall contrast), and the Table S5 consensus labels (derived from these same counts).

**No published processing is reproduced.** Donohue et al. publish no MPRA normalization and no MPRA QC, so every processing choice above is ours and is labelled as a departure.

## Exclusions (design-independent, fixed in advance)

1. Control rows (1,510) excluded from all effect analysis; kept as diagnostics.
2. A barcode needs plasmid input ≥ **10 counts** to serve as a denominator.
3. An instance × cell type enters the primary population only if **all four** configurations keep ≥ 1 input-covered barcode.

No exclusion may depend on an observed activity, effect size, significance or agreement.

## Primary population and weighting

All eligible instances in **each** assayed cell type. **Cell types are given equal weight** in every prespecified summary (unweighted mean of per-cell-type statistics); the number of contributing cell types is always reported. **No cell type or subset may be selected by observed performance.**

## Uncertainty

- **Primary:** nonparametric bootstrap resampling **whole motif-pair groups** (TF pairs), carrying all their instances and cell types together — preserving barcode-within-construct nesting, repeated measurement of instances, pair clustering and shared factors. 2,000 replicates, seed 11020, percentile 95 %.
- **Separately reported:** variation across only **3** biological replicates. Never merged with the group bootstrap; 3 is too few to characterize a distribution.
- **Effective sample size is not asserted.** The design is nested and crossed and no identifiable single number exists. Precision is reported directly instead.

## Reliability

Agreement of **D** across the 3 within-cell-type replicate pairs, with paired counts, scatterplots and uncertainty. Reported with **both** association and absolute-agreement measures — Pearson, Spearman, **Lin's CCC**, mean absolute difference, RMSE, Bland–Altman bias — because correlation alone hides systematic shifts. **Raw activity agreement is reported separately from interaction agreement** and the two are never pooled.

Reliability of the 3-replicate mean via Spearman–Brown, `r3 = 3r/(1+2r)`; the attainable ceiling for a later model is `sqrt(r3)`. **Any ceiling is conditional** on independent replicate errors, homoscedasticity, no shared-denominator correlation, and exchangeability — the third of which is tested directly below.

## Shared input library

All RNA replicates divide by the **same** plasmid counts and use the same barcodes, so a noisy denominator is shared and can inflate apparent agreement. Where coverage allows, the comparison is repeated with **disjoint barcode partitions** across replicates, each partition normalized by **its own** input counts, against **shared** partitions **matched for barcode count** so sharing is the only difference. 20 seeded splits (base seed 11021), minimum 4 barcodes per configuration, **losses reported**. Splits are sensitivity analyses, **never new biological replicates**. If coverage forbids this, the inflation is bounded or the verdict stays conditional.

## Per-instance detection

With 3 replicates a parametric per-instance test is weakly identified, so it is **calibrated against a numeric null** that permutes configuration labels within an instance, preserving barcode and input structure so shared noise is retained. Multiplicity controlled by Benjamini–Hochberg over the declared family (all eligible instance × cell type units). If unsupported, counts are labelled **UNIDENTIFIABLE** and precision summaries are reported instead.

- A non-significant result is **never** read as absence of interaction.
- A later evaluation set is **never** defined by selecting significant effects from these same measurements.

## Sensitivity analyses

Alternative scale (linear); α = 0.5 and 5; per-barcode mean of log-ratios instead of summed counts; exclusion of the **54 weakly-changed instances** from 11D.1 (reported, but **never** used to select the primary cohort); leave-one-TF-out for recurrent TFs (SP1 in 27 pairs, KLF5 in 24); leave-one-group-out influence; stricter input threshold (≥ 30).

## Minimum useful precision, and the decision rule

A later model-vs-measurement comparison is worth running only if measurement error does not dominate it. An observed correlation is attenuated by `sqrt(r3)`: at r3 = 0.5 a true 0.4 attenuates to ≈ 0.28; at r3 = 0.25, to ≈ 0.20. Below **r3 = 0.25** the measurement dominates the variance and a null result would be uninterpretable. A single threshold cannot be justified from these data alone, so a **range** is declared and the verdict stays conditional inside it.

| Verdict | Criterion (on **D**, not on Y) |
|---|---|
| **GO** | r3 ≥ 0.5 in a majority of cell types, disjoint-barcode check does not overturn it, usable instance count |
| **CONDITIONAL GO** | 0.25 ≤ r3 < 0.5, **or** r3 ≥ 0.5 only before the disjoint-barcode correction, **or** adequate reliability in only some cell types |
| **NO-GO** | r3 < 0.25 in most cell types, **or** the disjoint check shows agreement is substantially a shared-denominator artifact |

## Out of scope

Model training, inference, attribution; spacing sensitivity; strand consistency; biological causality; XAI validity; manuscript changes; any later step.
