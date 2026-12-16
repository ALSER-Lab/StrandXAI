# Step 11D.2 — Is the measured joint effect reproducible?

**Question.** Can a future model be evaluated against a reproducible difference between the joint response and the response expected from the two individual effects? A reproducible *overall* reporter signal is explicitly insufficient; the endpoint is **functional interaction on a declared scale**.

**Data.** Donohue et al., *Cell Genomics* 2:100191 (2022), GEO **GSE188403**. Cached from Step 11D.1 (`89378ba`); nothing re-downloaded.
**Pre-registration.** [`reports/step_11d2_analysis_plan.md`](step_11d2_analysis_plan.md) + [`configs/step11d2.json`](../configs/step11d2.json), committed in **`00d17ad`** *before any interaction estimate was computed or inspected*.
**Code.** `src/strandxai/step11d2/{common,reconcile,reliability,figures}.py`; 22 tests in `tests/test_step11d2.py`, all passing inside the job.
**Compute.** Slurm `614683` (devel, 3 s), `614913`/`614916`/`614922` (mi2101x, ≤ 2 m 44 s), `614926`/`614928` (figures). 11 jobs, **466 s total node time ≈ 0.013 billing node-hours** at 0.1×. No GPU. Account at 80.6 / 1150 node-hours.
**Results.** [`results/step_11d2/`](../results/step_11d2/). Full per-instance table (1.5 MB) and raw data kept in `$WORK`, not in git.

---

## 0. Verdict

> # NO-GO
> **for a later model evaluation against the per-instance interaction endpoint in this dataset.**

Both pre-registered NO-GO triggers fired. Reliability of the three-replicate mean interaction is **0.082**, far below the declared 0.25 floor, in **all six** cell types (0.053–0.099); and the disjoint-barcode check shows the apparent agreement is **substantially an artifact of the shared plasmid denominator**.

The naive analysis would have said the opposite. Computed the standard way, replicate agreement on the interaction looks excellent (r₁ = 0.857, r₃ = **0.946**, bootstrap CI [0.941, 0.950]). That number is **wrong for this purpose**, and the pre-registered shared-input check is what exposed it.

**This is exactly the case the brief anticipated: the overall reporter signal is reproducible and the interaction is not.**

| Endpoint | r, shared barcodes | r, **disjoint** barcodes | Reliability of 3-replicate mean |
|---|---|---|---|
| Overall activity **Y** | 0.954 | **0.706** | **0.728** |
| Interaction **D** | 0.869 | **0.075** | **0.082** |

---

## 1. Reconciliation — every declared count verified

Done **before** any effect was estimated ([`reconciliation.json`](../results/step_11d2/reconciliation.json), [`sample_flow.csv`](../results/step_11d2/sample_flow.csv)).

| Declared | Observed | |
|---|---|---|
| 239 motif combinations | 239 | ✓ |
| 2,390 designed instances | 2,390 | ✓ |
| 2,388 with four configurations | 2,388 | ✓ |
| 91,966 measured rows | 91,966 | ✓ |
| 90,456 DMC rows | 90,456 | ✓ |
| 6 assayed cell types, 3 biological replicates, 1 plasmid input | 6 / 3 / 1 | ✓ |

**The 91,966 vs 90,456 gap is fully explained:** 91,966 = 90,456 DMC rows **+ 1,510 control rows** (890 negative, 720 positive). Controls have no TF pair and no configuration; they are excluded from every effect analysis and kept only as diagnostics.

**Source ≠ assayed cell type.** The identifier's cell field names the *source* context an element was taken from (`GDSD6`, `Colon`, `MM`, `SCC`, `GM12878`, `Melanocytes`); the matrix columns name the *assayed* cell type (`KCD6`, `Colon`, `COLO`, `A431`, `GM`, `MC`). These are different namespaces that happen to correspond. **Every instance is assayed in all six cell types regardless of source**, so source and assay are crossed, not matched — a trap for anyone pairing them by name.

**Missing vs observed zero, kept strictly apart.** The matrix is dense: **0 missing cells**, **227,260 observed zeros** (13.2 % of DMC cells). A zero is a measurement, not an absence, and the two are never conflated.

**Depth imbalance is large:** 14.0× between the deepest (COLO_1, 24.5 M) and shallowest (GM_3, 1.9 M) RNA sample. Median count among *positive* cells is only **8–72 reads per barcode**, so per-barcode counting noise is substantial by construction.

**Design completeness ≠ usable coverage.** 2,020 barcodes have **zero** plasmid input and 9,410 fall below the pre-registered threshold of 10, leaving **79,026 / 90,456 (87.4 %)** usable. Requiring ≥ 1 input-covered barcode in each of the four configurations takes the population from **2,388 design-complete to 2,293 post-QC-complete** instances (95 lost).

---

## 2. Endpoint and scale

With `11` both intact, `10` only A, `01` only B, `00` neither:

> **D = Y11 − Y10 − Y01 + Y00**, where `Y = log2(cpm_RNA + 1) − log2(cpm_input + 1)`, counts summed over barcodes.

On this scale **D = 0 is multiplicativity** of the two single-feature fold changes. The alternative linear scale (null = additivity) was checked. Nothing was reproduced from the authors' pipeline because **Donohue et al. publish no MPRA normalization and no MPRA QC** — Table S2 covers RNA-seq, ATAC-seq and HiChIP only. Every processing choice is ours and is labelled as a departure.

Neither `Y11 − Y00` nor the Table S5 consensus labels were used as interaction evidence at any point.

**Primary population:** 2,293 instances × 6 cell types = **13,758 instance × cell-type units**, in 239 motif-pair groups. Eligibility depends only on plasmid input coverage, which is shared across cell types, so the population is identical in all six — no cell type was ever selected on performance.

---

## 3. The decisive result — the shared plasmid denominator

Every RNA replicate is divided by the **same** plasmid counts and uses the **same** barcodes. Because `D` is a difference of differences, the input term enters as a **per-instance constant that is identical in all three replicates**. Any variance it carries is reproduced perfectly between replicates *without any biology being involved*.

The pre-registered test: give each replicate a **disjoint** half of the barcodes, each normalized by **its own** input counts, and compare against **shared** halves **matched for barcode count** so that sharing is the only difference. 20 seeded splits, ≥ 4 barcodes per configuration; **2,106 of 2,293 instances usable, 187 lost** to that minimum.

| | shared barcodes | disjoint barcodes |
|---|---|---|
| Interaction **D** | r = **0.869** | r = **0.075** |
| Activity **Y** | r = 0.954 | r = **0.706** |

**Inflation on D = 0.795, 95 % CI [0.676, 0.890].** Break the shared denominator and the interaction's replicate agreement collapses to approximately zero. The same operation leaves overall activity largely intact — so this is a property of the *interaction contrast*, not a general artifact of the split.

### Variance components

The two correlations identify a three-way decomposition (`D = T + B + R`; T true instance signal, B barcode/plasmid error **shared by all replicates**, R replicate-specific):

| Component | Interaction **D** | Activity **Y** |
|---|---|---|
| True instance signal | **7.5 %** | 70.6 % |
| **Shared** barcode/plasmid error | **79.5 %** | 24.8 % |
| Replicate-specific error | 13.1 % | 4.6 % |

**This is why more replicates cannot rescue it.** Averaging shrinks only `R`. `B` is identical in every replicate and never averages away:

| | Interaction **D** |
|---|---|
| Naive Spearman–Brown r₃ | 0.952 |
| **Actual reliability of the 3-replicate mean** | **0.082** |
| **Ceiling with *infinitely many* replicates** | **0.086** |

Per cell type the actual reliability is 0.053 (GM12878) to 0.099 (Melanoma) — **all six below 0.25**.

---

## 4. Per-instance precision

Median SE of the three-replicate mean D is 0.139 log₂ units (IQR 0.075–0.249) against an across-instance SD of 1.052, so SE/SD ≈ 0.13 — which *looks* precise. **It is not trustworthy:** this SE is computed from the three replicates and therefore captures only the 13 % replicate-specific component, **excluding the 79 % shared error entirely**. It understates the true uncertainty by roughly the same factor that inflates r₃.

A t-test on 2 degrees of freedom with Benjamini–Hochberg over the declared family of 13,758 units returns 4,745 units at q < 0.05. **That count is reported only to be discounted**: it inherits the same shared-error inflation and rests on 2 df. The pre-registered fallback applies — **counts are UNIDENTIFIABLE** and the precision summary is primary. A configuration-permutation calibration gives 3.5 % of units at p < 0.05, but its null is *exchangeability of the four configurations*, which main effects alone violate, so it is a reference and not a test of D = 0.

**A non-significant unit is not evidence of no interaction, and no later evaluation set may be defined by selecting significant units from these measurements.**

---

## 5. Sensitivity — robust to everything except the thing that mattered

Naive r₃ for D under each pre-registered variation: linear scale 0.964; α = 0.5 → 0.939; α = 5 → 0.961; input threshold ≥ 30 → 0.953 (2,134 instances); excluding the 38 weakly-changed instances found in the population → 0.945; leave-one-TF-out (SP1, KLF5, THAP1, RORA, NFE2L1) → 0.945–0.948.

Every variation lands within ±0.02 of 0.946. **The naive estimate is stable under all of them because none addresses the shared denominator** — which is precisely why a sensitivity sweep is not a substitute for the right control. The group bootstrap over 239 motif-pair clusters (2,000 draws) gives a tight CI [0.941, 0.950] around the *inflated* value; a narrow interval around a biased estimate is still biased. Variation across the three biological replicates is reported separately (pairwise r 0.683–0.981) and never merged with the group bootstrap.

---

## 6. Strongest contrary evidence

In fairness to the data and to the original authors:

1. **The signal is real, just small relative to noise at the instance level.** The disjoint correlation is 0.075 — low, but **positive and consistent in sign across all six cell types**. There is genuine reproducible interaction; it is simply swamped per instance.
2. **At DMC level the picture is far better.** Averaging the ~9.6 instances per combination (errors independent across instances, which use different barcodes and different plasmid molecules) projects to a DMC-level reliability of **≈ 0.46** (Spearman–Brown), with an attainable model-correlation ceiling of ≈ 0.68. **The authors' own conclusions are drawn at DMC level and are not impugned by this audit.** Our NO-GO is about *per-instance* evaluation, which is what a sequence model would need.
3. **The disjoint estimate uses half the barcodes**, so it is pessimistic for a full-barcode measurement. But the ceiling calculation already accounts for replication, and no barcode count available here (max 10 per configuration) closes a gap this wide.
4. **Overall activity is genuinely reproducible** (0.728). A model comparison against *activity* would be well-founded — it just is not the interaction endpoint this step was asked about.

---

## 7. Missing information

- **No published MPRA QC.** Table S2 omits MPRA entirely — no read depth, no replicate correlation, no barcode-collapse procedure. Everything here had to be derived.
- **No replicate-specific plasmid input.** The library was sequenced once (`vocab_lib`). With a single input column there is **no way within these data** to give each RNA replicate an independent denominator at full barcode depth. This is a design limitation, not an analysis choice.
- **No published normalization**, so our scale is ours; a different choice would change the numbers but not the shared-denominator structure, which is scale-independent.
- **Barcode-to-oligo mapping** is implicit in the identifier only; no independent barcode QC is distributed.

---

## 8. Exact denominators

| Quantity | n |
|---|---|
| Measured rows / DMC rows / control rows | 91,966 / 90,456 / 1,510 |
| Designed instances / four-configuration / **post-QC eligible** | 2,390 / 2,388 / **2,293** |
| Barcodes usable after input QC | 79,026 of 90,456 (87.4 %) |
| Motif-pair groups | 239 |
| Instance × cell-type units | 13,758 |
| Instances usable for the disjoint split | 2,106 (187 lost) |
| Split × cell type × replicate-pair rows | 360 |
| Biological replicates per cell type | 3 |

**Effective sample size is deliberately not asserted.** The design is nested (barcodes in constructs, instances in DMCs) and crossed (instances × cell types), with 123 TFs recurring across the 239 pairs. No identifiable single number exists; precision is reported directly instead.

---

## 9. One sentence safe to put in the paper

> In a published lentiviral MPRA of 239 cis-regulatory motif combinations (Donohue et al., 2022), overall reporter activity was reproducible across biological replicates (reliability of the three-replicate mean 0.73), whereas the per-instance motif–motif interaction contrast was not (0.08), because the apparent replicate agreement of the interaction (r = 0.87) was almost entirely attributable to the plasmid input library and barcode set shared by all replicates — with disjoint barcodes normalized by their own input, agreement fell to r = 0.07.

---

## 10. Is a later evaluation feasible?

**Not against the per-instance interaction endpoint in this dataset.** The measurement cannot resolve per-instance interaction well enough for a model comparison to mean anything: a true model–biology correlation of 0.4 would attenuate to ≈ 0.11, and a null result would be uninterpretable.

Three narrower options remain open, none of which this step endorses:

1. **DMC-level evaluation** (n = 239 clustered units, projected reliability ≈ 0.46). Statistically the least unreasonable, but it averages over different sequence contexts, weakening the link to a sequence model, and 239 clustered units raises the same power problem that made Step 11C.3 inconclusive.
2. **Activity-level evaluation** (reliability 0.73) — well-founded, but it is *not* the joint-relationship endpoint and must never be presented as one.
3. **A different dataset** whose design measures plasmid input per replicate, or carries enough barcodes per construct to break the shared denominator at full depth.

### What this does **not** establish

This step says nothing about spacing sensitivity, strand consistency, biological causality or XAI validity, and **nothing here validates StrandXAI**. It does not show there is no biological interaction in these elements — only that the per-instance measurement cannot resolve one. The Step 11D.1 verdict of CONDITIONAL GO is now **superseded for the interaction endpoint**: 11D.1 made 11D.2 conditional on exactly this question, and the answer is negative.

---

*This work was supported in part by Advanced Micro Devices, Inc. under the AMD University Program's AI & HPC Cluster.*
