# Step 11B — Statistical reproducibility assessment of Seitz et al. (2024)

**Date:** 2026-12-15 · **Branch:** `step11b-reproducibility-assessment` (from `step11a-biological-concordance-audit`)
**Scope:** published aggregate statistics only. **No model training or inference, no biological sequence analysis, no new experimental predictions, no clinical data.** No manuscript file was modified (`docs/paper_claims.md` and `docs/manuscript_outline.md` were not touched); the only edit outside this report is the index row in `reports/README.md`, as for every prior step.

**Reference assessed.** Seitz, E. E., McCandlish, D. M., Kinney, J. B. & Koo, P. K. "Interpreting cis-regulatory mechanisms from genomic deep neural networks using surrogate models." *Nature Machine Intelligence* **6**, 701–713 (2024). DOI `10.1038/s42256-024-00851-5`. Verified via Crossref on 2026-12-15.

---

## 0. Recommendation

## PARTIAL

The paper supports **one** defensible external-validity statement and cannot support the one our manuscript most needs.

**What it can support.** Computed here from the paper's own published means: the rank order of two established attribution methods — ISM and SQUID (Ridge) — **inverts across the three deep neural networks**, and in the case where it inverts the margin is **0.0012 Pearson r**, reported to four decimals with no dispersion. **The significance of that inversion is undetermined** — the authors' code computes this exact paired test, but its result is neither published nor saved to disk.

**What it cannot support.** Whether rankings change **across evaluation metrics** — the claim our manuscript actually makes — is **not assessable from published material**. The paper's second comparison metric ("attribution variation") appears only in box and swarm plots. The supplementary contains **one** table, which holds transcription-factor metadata and **no performance numbers at all**; the extracted supplementary text contains **zero** decimal performance values.

**A premise in the request needs correcting before anything is cited.** This is **not a benchmark paper**. It is a method paper introducing SQUID, and its cross-method comparisons are framed as validation of the authors' own method. Citing it as an independent benchmark of explanation methods would misdescribe it, and a reviewer who knows the paper would catch that.

Conditions in §7.

---

## 1. What was retrieved, and what was not

| Artifact | Status | Note |
|---|---|---|
| Crossref record | **retrieved** | Title, authors, journal, 6:701–713, 2024-06-21 all confirmed |
| Version of Record | **not retrieved** | Paywalled. Unpaywall `oa_status: green` — no OA copy of the published version exists |
| PMC accepted manuscript `PMC11823438` | **retrieved** | NIHMS 2052960. Europe PMC reports `isOpenAccess: N`, `inEPMC: Y`, `hasSuppl: Y`, **`license: None`** |
| Main-text Table 1 | **retrieved and verified** | All 12 values and the caption confirmed verbatim against the PMC HTML (§2) |
| PMC supplementary PDF | **blocked** | Returns a proof-of-work bot challenge (`cloudpmc-viewer-pow`), 1,817 bytes of HTML instead of the PDF. **Not circumvented** |
| bioRxiv supplementary PDF | **retrieved** | 4.64 MB, 10 pages, preprint `10.1101/2023.11.14.567120` v1 (2023-11-16), **CC-BY-NC-ND** |
| **Published supplementary (author's site)** | **retrieved (added 2026-12-15)** | `https://www.evanseitz.com/uploads/squid_suppl.pdf` — 1.53 MB, **5 pages**, PDF 1.6. The **published** supplementary: Suppl. Table 1 + Suppl. Figures 1-3. This report originally called the supplementary reachable only via the preprint; **that was incomplete** |
| Zenodo `10.5281/zenodo.10047748` | **located, not downloaded** | "SQUID manuscript workflow with outputs", MIT, 8 archives, **≈30.3 GB** |
| Zenodo `10.5281/zenodo.11060672` | **located** | `squid-nn` v1.0.1 source, 1.99 MB, CC-BY-4.0 |
| Zenodo `10.5281/zenodo.10047747` / `11060671` | **resolve correctly** | **Corrected 2026-12-15.** These are *concept* DOIs; `10047747` -> `records/10266248`, `11060671` -> `records/11060672`. The original claim was a **method error** (querying a concept DOI as a record ID), not a defect in the deposit |

One retrieval fact is itself a reproducibility finding: the PMC supplementary is gated behind a bot challenge. It is, however, **openly available from the corresponding author's website** (row above), so the supplementary is *not* restricted to the preprint version.

> **Correction (2026-12-15, Step 11C.1).** This report originally stated that two cited Zenodo DOIs "do not resolve". **That was wrong — all four resolve.** A failed API lookup does not establish a broken DOI, and the claim should not have been made from a single failed retrieval method.

---

## 2. The only numeric cross-method comparison in the paper

**Table 1**, verified verbatim. Caption: *"Attribution method performance on a zero-shot variant-effect prediction task… Numbers indicate the average correlation observed across the 15 genomic loci assayed by MPRA in ref. 47. Bold text indicates the best-performing method for each DNN. P-values report results from a paired one-sided Wilcoxon signed-rank test on the 15 locus-specific correlation values: \*, 0.01 ≤ p < 0.05; \*\*, 0.001 ≤ p < 0.01; \*\*\*, p < 0.001."*

| DNN / task | Saliency | ISM | SQUID (Ridge) | SQUID (GE) | GE vs Sal | GE vs ISM | GE vs Ridge |
|---|---|---|---|---|---|---|---|
| Enformer / DNASE | 0.2977 | 0.4498 | 0.4486 | **0.4801** | \*\*\* | \*\* | \*\* |
| Basenji-32 / ATAC-seq | 0.2727 | 0.3575 | 0.3700 | **0.4036** | \*\*\* | \*\*\* | \*\* |
| ResBind-32 / ATAC-seq | 0.2846 | 0.3388 | 0.3567 | **0.3912** | \*\* | \*\*\* | \* |

Every entry is a **mean over n = 15 CAGI5 loci**. No standard deviation, standard error or confidence interval is given for any cell. The per-locus values are not printed anywhere.

### 2.1 Rank order inverts across models

Computed from the table above:

| DNN | Rank order (best → worst) | ISM − Ridge |
|---|---|---|
| Enformer | GE > **ISM > Ridge** > Saliency | **+0.0012** |
| Basenji-32 | GE > **Ridge > ISM** > Saliency | −0.0125 |
| ResBind-32 | GE > **Ridge > ISM** > Saliency | −0.0179 |

SQUID (GE) is first and Saliency last in all three rows. **The middle two places swap.** On Enformer, ISM beats the surrogate by 0.0012; on the other two the surrogate beats ISM by 0.0125 and 0.0179.

**No test is reported for the ISM vs Ridge pair in any row.** The nine reported tests are all GE vs something.

> **Correction (2026-12-15, Step 11C.1).** This report originally implied the ISM-vs-Ridge comparison was never made. **It was made.** The authors' public analysis code (`examples/examples_CAGI5/d_outputs_analysis/calc_correlations.py`, line 524) runs `stats.wilcoxon(ADD_diff_ISM_L, alternative='greater')` — exactly the Ridge-vs-ISM paired test — and line 525 runs Ridge vs Saliency. **Five paired tests are computed per model; three are published.** The accurate statement is therefore not "untested" but **"computed and not reported"**, which is a finding about what is reported, not about analytical omission. **I can observe that two computed tests do not appear in the paper; I cannot observe why, and make no claim about intent.** The p-values are `print()`ed and never written to disk, so the unreported two cannot be recovered from the deposit without re-running the code. See `reports/step_11c_archive_feasibility.md`.

### 2.2 The significance of the 0.0012 margin is UNKNOWN, not null

The smallest difference the paper itself resolves at only p < 0.05 is **ResBind GE − Ridge = 0.0345**, over the same 15 loci. The Enformer ISM − Ridge gap of 0.0012 is **29× smaller**.

Significance depends on the dispersion of paired differences, not on the mean gap alone, so that ratio is a heuristic rather than a proof. **The table supplies direct evidence for the caveat:** Enformer GE − ISM = **+0.0303** earns \*\*, while ResBind GE − Ridge = **+0.0345** earns only \*. A *larger* mean difference carries *weaker* evidence. Mean gaps in this table are therefore **not rank-ordered by evidential strength**, which is precisely why the absent per-locus dispersion matters.

**Correction (2026-12-15, Step 11C.1).** This section originally carried the heading "The 0.0012 margin cannot be distinguished from zero". **That was an overclaim and is withdrawn.** Without the 15 paired per-locus differences, the significance of the 0.0012 gap is **unknown**. It is not established as significant, and it is equally not established as null. The 29x heuristic above bounds nothing: the +0.0303/** vs +0.0345/* inversion in the very same table shows that mean gap and evidential strength are not monotonically related, so no inference in either direction is licensed.

Conclusion, stated conservatively: **the rank inversion is a true description of the published means; its statistical significance is undetermined and must be reported as undetermined — neither significant nor null.**

---

## 3. Are the published results a statistically valid comparison?

**Partially — valid in design, under-reported in execution.**

| Aspect | Assessment |
|---|---|
| **Pairing** | **Correct.** The same 15 loci are scored by every method, and a paired Wilcoxon signed-rank test is the right choice |
| **Sample size** | **n = 15 loci.** Small, and the binding constraint on every conclusion |
| **Dispersion** | **Absent.** No SD, SE or CI for any of the 12 means |
| **One-sided tests** | All tests are one-sided, in the direction favouring the authors' method. Defensible if directional expectation was fixed in advance, but no pre-registration is stated, and one-sided halves the p-value relative to two-sided |
| **Multiplicity** | **9 tests across 3 rows on the same 15 loci; no correction mentioned.** The rows share the evaluation set, so the tests are not independent |
| **Coverage of pairs** | **Computed but not reported.** The code computes 5 paired tests per model (GE vs ISM / Sal / Ridge, **Ridge vs ISM**, **Ridge vs Sal**); 3 appear in Table 1. The pair that inverts is computed but not reported — which is not the same as untested. **No claim is made about why**; intent is not observable from the code |
| **Main-figure comparisons** | **Stars only.** Figs. 2b, 2e, 3a, 3b, 4b, 5b and Ext. Data Figs. 1 and 5 report no numeric effect size, no dispersion and no exact p-value |
| **Test choice in figures** | Figure comparisons use an **unpaired** one-sided Mann-Whitney U test, although the same sequence sets are scored by each method. If the designs are in fact paired, an unpaired test is conservative for significance but discards the pairing |
| **Replicates / seeds** | Not reported for Table 1. Reported only for SQUID-internal robustness checks (Ext. Data Tables 1–2, SD over 10 runs) |

The two Extended Data tables that *do* carry standard deviations (computation time; GE robustness to hidden-node count) are **SQUID-internal**, not cross-method. The paper reports dispersion where it compares SQUID against itself, and omits it where it compares SQUID against competitors.

---

## 4. Do rankings change across evaluation metrics?

**Not assessable.** This is the single most important negative finding for our purposes.

The paper uses at least two comparison metrics:

| Metric | Where reported | Numeric values published? |
|---|---|---|
| Average Pearson r (variant-effect prediction) | Table 1 | **Yes** — 12 means, no dispersion |
| "Attribution variation" (Euclidean distance to the mean map) | Figs. 2b, 3a, 3b, Ext. Data Figs. 1, 5 | **No** — box/swarm plots with significance stars |
| R² (surrogate vs DNN agreement) | Fig. 2d/2e, Ext. Data Table 2 | Only for SQUID-internal settings |

A cross-metric ranking comparison requires method-level values under **both** metrics. The second metric's values exist only as plot geometry. **Reading rankings off a box plot is not a published aggregate statistic**, and this assessment will not do it.

**Per-locus values, likewise, exist only as a plot.** Supplementary Figure **1** in the published supplementary (= Supplementary Figure **5** in the preprint) is captioned verbatim: *"Performance of attribution methods at predicting variant effects at individual loci. Pearson correlation scores for each of the 15 disease-associated loci assayed in CAGI5, computed for the attribution methods and DNNs listed in Table 1."* That is exactly the n = 15 breakdown needed to compute dispersion, a paired re-analysis, or a cross-metric ranking — and it is a figure.

Confirming this mechanically: the extracted supplementary text contains **one** table (Supplementary Table 1: TF consensus sequence, DNN, task, PWM ID — metadata only) and **zero** values of the form `0.xxx`.

---

## 5. Limitations, confounders and missing information

**Statistical**
1. **n = 15 observations, but only 14 distinct regulatory elements.** Verified 2026-12-15 from the authors' own data files: the locus list contains both `TERT-HEK293T` and `TERT-GBM`. Their CAGI5 variant tables have an **identical 771-variant key set** (same chrom/pos/ref/alt), the same 257 positions and the same 258 bp evaluation window; only the measured effects differ, and those two measured vectors **correlate at r = 0.763**. The paired Wilcoxon over n = 15 therefore treats one strongly dependent pair as two independent observations. **Effective n <= 14.** This caps every variant-effect conclusion. (Noted for internal consistency: Step 11A found the TB biological axis capped at ≈15 codons. The coincidence of scale is worth no more than a remark.)
2. **No dispersion on any cross-method mean**, so no independent re-analysis, meta-analysis or effect-size comparison is possible from published material.
3. **9 uncorrected, non-independent, one-sided tests.**
4. **Half the pairwise comparisons are untested**, including the one that inverts.
5. **Unpaired test applied to what appears to be paired data** in the figure comparisons.

**Confounders**
6. **Method-paper framing.** Comparisons validate the authors' own method. This is normal practice and not misconduct, but it is not an independent evaluation, and the paper's self-correction — that an earlier K-Lasso comparison had given K-Lasso *"an unfair advantage"*, fixed in one Extended Data figure only — shows comparison setup materially affects outcomes here.
7. **Models differ in task and training data** (Enformer/DNASE vs Basenji-32 and ResBind-32/ATAC-seq), so the cross-model rank inversion in §2.1 confounds architecture with assay. It cannot be attributed to architecture alone.
8. **ISM is an upper-bound-ish reference**, computed directly from DNN predictions; comparing it to surrogate fits is not a comparison of like with like.

**Reproducibility and versioning**
9. **Green OA only.** The Version of Record is paywalled; Europe PMC records `license: None` for the accepted manuscript. The accepted manuscript may differ from the VOR.
10. **Supplementary numbering differs between versions.** The accepted manuscript cites "Supplementary Fig. 1" for the Table 1 per-locus results; in the preprint supplementary that content is **Supplementary Figure 5**. Any citation to a supplementary item must name the version.
11. **PMC supplementary is bot-gated**, so the only reachable supplementary is the preprint's, under **CC-BY-NC-ND** — the ND term restricts redistribution of adapted figures.
12. ~~Two of four cited Zenodo DOIs do not resolve.~~ **Withdrawn 2026-12-15** — all four resolve; the original claim was my retrieval error (concept DOI queried as a record ID).
13. **The ~30 GB deposit is the only route to the underlying numbers**, and `examples_CAGI5.zip` (503 MB) plausibly contains the per-locus values. Retrieving it is outside this assessment's scope and would need its own decision.

---

## 6. Can this strengthen the external-validity section?

**Partially, and only if described accurately.**

| Claim in our manuscript | Does Seitz et al. support it? |
|---|---|
| Attribution-method **rank order is unstable across evaluation conditions** | **Yes, descriptively.** ISM vs SQUID (Ridge) inverts across three DNNs (§2.1) — but across *models*, not across *metrics*; margin 0.0012, significance **undetermined** (test computed, result unpublished) |
| **Metric choice inverts method ranking** (Steps 3–4, 6A-XAI: P@8 → P@16) | **No.** The cross-metric numbers are not published (§4). This is our distinct contribution and Seitz et al. neither corroborates nor contradicts it |
| Genomic XAI comparisons are **reported without adequate uncertainty** | **Yes.** A *Nature Machine Intelligence* paper reports its headline cross-method table as 12 bare means over n = 15 with no dispersion, and its other comparisons as stars on plots. This is good evidence about field-wide reporting practice |
| **Localization does not track relational learning** (Step 6A-XAI) | **No.** The paper does not address this |

**The defensible sentence** is roughly: *an independent method paper in the same domain reports its principal cross-method comparison as means over 15 loci without dispersion, and the rank order of two established attribution methods changes across the three networks evaluated* — cited as evidence about reporting practice and ranking fragility, **not** as an independent benchmark, and **not** as corroboration of metric-driven inversion.

**Three things would be misrepresentation and must not be written:** calling it a benchmark; calling the 0.0012 inversion a significant result; or implying it corroborates our metric-inversion finding.

---

## 7. Decision and conditions

| Component | Decision |
|---|---|
| Cite as evidence of **reporting practice** (no dispersion, stars-only figures) | **GO** |
| Cite the **cross-model rank inversion** descriptively, with the 0.0012 margin stated | **GO**, with §7 wording conditions |
| Cite as an **independent benchmark** of explanation methods | **NO-GO** — it is a method paper |
| Cite as corroborating **metric-driven ranking inversion** | **NO-GO** — not assessable from published material |
| Quantitative re-analysis / meta-analysis of the published numbers | **NO-GO** without the per-locus values |
| Retrieve Zenodo `10047748` to recover per-locus values | **CONDITIONAL** — separate decision; ≈503 MB for CAGI5 alone, ≈30 GB for all |

**Conditions**

1. Describe it as a **method paper introducing SQUID**, never as a benchmark.
2. State **n = 15 loci** wherever a Table 1 number is quoted.
3. If the rank inversion is cited, give the **0.0012** margin and state that its significance is **undetermined**: the paired test for that pair *is* computed in the authors' public code, but its result is unpublished and unsaved. Never call it significant — and equally, never call it null.
4. Do not quote or infer any value that appears only in a plot, including per-locus and attribution-variation values.
5. Cite the **version** used (accepted manuscript PMC11823438, or preprint v1) and the matching supplementary numbering; the two differ.
6. Do not reproduce preprint supplementary figures — **CC-BY-NC-ND**.
7. Keep our metric-inversion claim sourced to our own Steps 3–4 and 6A-XAI. Seitz et al. is adjacent evidence about ranking fragility, not support for it.
8. If the per-locus values are later recovered from Zenodo, this assessment can be upgraded toward GO; a paired re-analysis with dispersion would then be possible and would likely be publishable as a reproducibility note.

---

## 8. Completed checks vs unresolved questions

**Completed**
- DOI, title, authorship, journal and pagination verified via Crossref.
- OA status established: green; VOR paywalled; accepted manuscript `license: None`.
- Table 1 verified verbatim — all 12 values plus caption — against the PMC HTML.
- Rank-order analysis and gap arithmetic computed from those verified means (§2.1, §2.2).
- Internal evidence located showing mean gap and significance level are not monotonically related (+0.0303 → \*\* vs +0.0345 → \*).
- Supplementary inventory from the preprint: 1 metadata table, 8 figures, **zero** decimal performance values in text.
- Supplementary Figure 5 identified as the per-locus source, and confirmed to be a figure.
- Zenodo deposits enumerated; two cited DOIs confirmed non-resolving.

**Unresolved**
- Whether the **published VOR supplementary** differs from the preprint supplementary. PMC's copy is bot-gated and the VOR is paywalled.
- Whether `examples_CAGI5.zip` actually contains the per-locus correlations. Inferred from its name and size; **not verified**, and not assumed anywhere in this report.
- Whether the figure comparisons are genuinely paired. The captions specify Mann-Whitney (unpaired); the designs appear paired. Not resolvable from published text.
- Exact p-values anywhere in the paper. Only star bands are published.
- Whether directional (one-sided) hypotheses were fixed in advance. No pre-registration statement was found.

---

This work was supported in part by Advanced Micro Devices, Inc. under the AMD University Program's AI & HPC Cluster.
