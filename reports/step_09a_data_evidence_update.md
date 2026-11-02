# Step 9A — Data and Biological Evidence Reconciliation

**Date:** 2026-11-01
**Status:** complete. Verdict **CONDITIONAL GO** (verdict unchanged from Step 9; the binding conditions have changed materially).
**Scope:** re-verification of the data and evidence base assumed by Step 9. No model training, no Step 10, no StrandGuard implementation.
**Does not supersede:** Step 9 findings remain on file in `reports/step_09_application_feasibility.md` and `results/step_09/`. This report corrects two of them and withdraws one assumption; it does not overwrite them.

---

## 0. Summary of what changed

| # | Step 9 position | Step 9A finding | Effect |
|---|---|---|---|
| 1 | CRyPTIC Release 1 (June 2022), 10,310 usable RIF isolates, 11 sites | Release 3 v3.4.1 verified: 48,081 usable RIF isolates, of which **29,816 carry a genuine site label** across **21 real sites** | Switch to R3 |
| 2 | WHO catalogue = 2023 2nd edition | **3rd edition published 30 Oct 2026**; 2nd edition is *not* the latest | Version pin required |
| 3 | WHO grades usable as reference annotation | 3rd-edition **Graded Mutation List is unavailable** (annex DOIs 404) | Freeze on 2nd edition |
| 4 | WHO grading treated as independent biological evidence | **CRyPTIC data are embedded in the WHO catalogue lineage** | Independence claim **withdrawn** |
| 5 | 11 sites listed, site 17 absent from the table | Site 17 **exists** (n=70, prev 0.871); Step 9 silently truncated a top-10 table | Corrected |
| 6 | Test sites chosen so prevalence resembled the overall cohort | That is a selection bias; replaced with a **prevalence-blind, seeded, country-grouped** design | Design replaced |
| 7 | R3 licence "open, cite compendium" | Verified **CC-BY-4.0** | Corrected |

---

## 1. Task 1 — Which CRyPTIC release?

**Recommendation: CRyPTIC Release 3 v3.4.1** (Zenodo DOI `10.5281/zenodo.22128395`, published 2026-09-12, **CC-BY-4.0**, 22 files, ~4.5 GB).

The recommendation rests on diversity, not size.

### 1.1 Metadata-scale verification before downloading

Only the small tables were downloaded (`DST_MEASUREMENTS`, `GENOMES`, `WGS_SAMPLES`, `UKMYC_PHENOTYPES`, `SITES`, `COUNTRIES_LOOKUP`; ~16 MB total). The three large files (`VCF_FILES.tar.gz` 1.58 GB, `VARIANTS.parquet` 1.29 GB, `MUTATIONS.parquet` 1.06 GB) were **not** downloaded. Every count below comes from the metadata tables.

### 1.2 The "~53,000 records" figure does not mean 53,000 usable labels

Counted directly from `DST_MEASUREMENTS.parquet` (660,961 rows):

| Stage | Count |
|---|---|
| Genomes in `GENOMES.parquet` | 54,057 |
| Rifampicin DST rows | 70,175 |
| RIF phenotype S / R / U / I / null | 45,849 / 21,951 / 2,023 / 29 / 323 |
| RIF quality MEDIUM / HIGH / LOW | 50,779 / 17,844 / 1,552 |
| Isolates with ≥1 HIGH/MEDIUM R-or-S RIF result | 58,866 |
| …minus 430 isolates with discordant repeat measurements | 58,436 |
| …**and** a genome present → **usable** | **48,081** (prevalence **0.3084**) |
| …of which pooled `ENA` label ("published reads from the ENA") | 16,696 |
| …of which `site.00` ("Not CRyPTIC") | 1,569 |
| **…with a genuine CRyPTIC site label** | **29,816** |
| …after one-isolate-per-subject deduplication | **29,223** |

The headline record count overstates the **site-holdout-capable** cohort by a factor of ~1.8. `ENA` and `site.00` isolates have no site identity and cannot support a site-held-out evaluation, which is the primary design requirement inherited from Step 9.

### 1.3 Does R3 actually improve diversity?

Yes, and this is the real argument for switching:

| | R1 (2022) | R3 v3.4.1 |
|---|---|---|
| Usable RIF isolates | 10,310 | 48,081 |
| With genuine site label | 10,310 | 29,816 |
| Real sites | 11 | 21 |
| Countries | 9 | 17 |
| RIF prevalence | 0.4119 | 0.3084 |

R3 adds substantial sites absent from R1, including Public Health England (n=6,795, prevalence 0.029), Public Health Ontario (1,043), Valencia (644), Wadsworth NY (603), SwissTPH (401), Monash (282) and Dublin (201). Crucially these are **low-prevalence, high-income-setting** sites, which R1 almost entirely lacked. That widens the prevalence range the model must survive, rather than merely adding more of the same.

### 1.4 Identifier continuity (verified, not assumed)

R3 uses the **identical** `site.NN.subj.X.lab.Y.iso.N` schema as R1.

- **10,217 of the 10,310** Step 9 candidates (99.1%) are present verbatim in `R3 GENOMES`.
- **0 of the 2,922** excluded samples appear in R3 — they were not rehabilitated.

So Step 9 remains traceable inside R3, and the switch does not orphan prior work.

### 1.5 Version differences that matter

- **Phenotype processing changed.** R3 reads UKMYC plates with **TMAS** (machine learning), superseding **AMyGDA**. Phenotype calls for the same isolate are therefore not guaranteed identical between releases. **Any Step 9 phenotype-derived number must be recomputed, not carried over.**
- **Variant calling.** R3 ships `VARIANTS`/`MUTATIONS`/`EFFECTS` parquet in addition to VCFs.
- **Licence.** Verified **CC-BY-4.0**. Step 9 recorded only "open, cite compendium", which understated the position.

### 1.6 Study heterogeneity — a second confound alongside site

R3 spans 11 `SOURCE` studies with a **28× spread** in RIF prevalence:

| SOURCE | n | RIF prev | | SOURCE | n | RIF prev |
|---|---|---|---|---|---|---|
| CRyPTIC | 13,409 | 0.399 | | WHO2019 | 1,853 | 0.227 |
| NEJM2018 | 9,920 | 0.276 | | CLIRES2023 | 1,518 | 0.565 |
| KMVALIDATION2025 | 7,497 | 0.343 | | MUMBAI2018 | 1,422 | 0.521 |
| SEQTREAT2020 | 5,790 | 0.397 | | KMMYKROBE2025 | 152 | 0.862 |
| CLIRES2020 | 5,102 | 0.390 | | PHE2019 | 4,116 | **0.031** |
| LID2015 | 3,340 | 0.120 | | | | |

**6,037 isolates (12.6%) appear under more than one SOURCE**, so `SOURCE` is *not* a clean grouping variable and must not be used as the partition key. Site/country is the usable grouping.

### 1.7 Storage and compute

4.5 GB total in `$WORK`, well within budget. Cohort construction is CPU-only and needs no GPU allocation.

---

## 2. Task 2 — Which WHO catalogue version?

### 2.1 The latest catalogue is the 3rd edition (2026), not the 2023 2nd edition

**"Catalogue of mutations in *Mycobacterium tuberculosis* complex and their association with drug resistance, third edition"**, WHO, **30 October 2026**, ISBN 978-92-4-012465-3, 86 pages, CC BY-NC-SA 3.0 IGO.

Verified from the PDF itself: built on **>71,000 MTBC isolates from >75 countries**, data cutoff **5 July 2025**, expert consultation 15–16 December 2025. Variant inclusion rule: allele frequency ≥75% and quality score ≥1000 in at least one isolate with a valid pDST result.

> Any statement identifying the 2023 edition as the latest WHO catalogue is incorrect and is corrected here.

### 2.2 But the graded mutation list is not obtainable

The IRIS record (`4dacebe5-ff7a-4ea9-85d3-7814a4725134`) contains **only the narrative report PDF** plus a thumbnail, licence file and extracted text. The mutation tables live in web annexes:

| Annex | Content | DOI | Status 2026-11-01 |
|---|---|---|---|
| A | Methods, **data contributors**, conflict of interest | `10.2471/B09959` | **HTTP 404** |
| B | **Graded Mutation List** + catalogue data/resources | `10.2471/B09960` | **HTTP 404** |
| C | Simplified Graded Mutation List | `10.2471/B09961` | **HTTP 404** |

All three DOIs are printed in the published report but are not yet registered. **No machine-readable 3rd-edition graded mutation list exists that we can retrieve.**

### 2.3 rpoB grading differences vs 2023 — not determinable

The narrative PDF contains no rpoB-specific grade counts; those are in Annex B. The **141 "Assoc w R" / 825 "Uncertain significance"** rpoB figures used in Step 9 are **2nd-edition values**. They remain valid *as a 2nd-edition baseline* and must be labelled as such. They cannot be recalculated for the 3rd edition today.

### 2.4 TB-Profiler has not incorporated the 3rd edition

`tbdb`'s last substantive commit is **2026-03-11** ("critical database update to fix codon_initiator_variant and rpoB RRDR disrup") — seven months *before* the 3rd edition. Its branches are `who_v2`, `who_v2+`, `who`, `who+`: explicitly version-2. No v3 branch exists.

### 2.5 Recommendation

Use the **WHO 2nd edition as a frozen, version-pinned operational baseline** (via the cached tbdb WHO v2 export at `$WORK/strandxai/step09/who/tbdb_mutations.csv`). Record the 3rd edition as the known-newer reference and re-run the mapping when Annex B resolves. **Do not cite the 3rd edition for specific mutation grades** — we cannot read them.

---

## 3. Task 3 — Are WHO grades independent of CRyPTIC?

**Verdict: NO, not at the level of study population or underlying observations.**

| Sense of "independent" | Answer |
|---|---|
| Independent **source / document** | **Yes.** The WHO catalogue is a separate publication with its own expert review. |
| Independent **study population** | **No.** CRyPTIC isolates are inside the WHO evidence base. |
| Independent **functional biological evidence** | **Partial and unquantified.** The catalogue incorporates some functional/literature evidence, but its statistical grades are driven by the pooled genotype–pDST data, which includes CRyPTIC. |

### 3.1 Direct evidence, quoted from the WHO 2nd-edition text

> "This category consisted primarily of **a very large genotypic and pDST data set from the CRyPTIC Consortium**, which used novel BMD plates manufactured by Thermo Fisher for pDST." *(pDST Category 3)*

> `CRyPTIC_MIC` — "MICs from custom BMD Thermo Fisher plates that were converted into categorical results using **CRyPTIC CCs** (not WHO-endorsed)" *(dataset code table)*

> "the algorithms for identifying variants 'associated with' and 'not associated with' resistant phenotypes was **adapted from approaches developed by the CRyPTIC Consortium**" *(methods)*

So both the **data** and the **grading algorithm** carry CRyPTIC provenance.

### 3.2 First edition

The WHO 1st edition (2021) was produced *by* the CRyPTIC Consortium together with the Seq&Treat project, with CRyPTIC phenotypes making up **>20% of first-edition isolates**. The 2nd and 3rd editions are cumulative extensions of that base.

### 3.3 Third edition

In the 3rd-edition PDF, "CRyPTIC" appears **only as bibliographic citations** (refs 30, 33, 64). The contributor breakdown is in the unavailable Web Annex A, so the exact 3rd-edition CRyPTIC share is **unverified**. Given the cumulative design and the 2nd-edition precedent, **overlap must be assumed** until Annex A is published.

### 3.4 Consequences — binding

1. **StrandGuard must not claim that WHO grading independently validates explanations on CRyPTIC isolates.** The observations overlap. Any such wording inherited from Step 9 must be rewritten.
2. WHO grades may still be used as a **reference annotation**, described explicitly as a **partially circular reference**, not independent ground truth.
3. An "explanation error" defined against WHO grades measures **agreement with a catalogue partly built from the same data**, not biological correctness.
4. **Unknown and Uncertain grades are NOT EVALUABLE.** Mutations absent from the catalogue, or graded "Uncertain significance", must be reported in their own denominator and **never counted automatically as explanation errors**. For rpoB in the 2nd edition this category is large: 825 Uncertain against 141 Assoc-w-R.

---

## 4. Task 4 — Cohort reconciliation

### 4.1 The 2,922 excluded vs the 10,310 candidates

**A schema trap had to be cleared first.** `reuse.csv` uses `site.NN.subj.X.lab.Y.iso.N`; `excluded.tsv` uses `site.NN.iso.N.subject.X.lab_id.Y.seq_reps.N` — different field order *and* different key names. A naive string join returns zero overlap **by construction**, which is not evidence of disjointness. After parsing both schemas (and handling 100 multi-replicate IDs of the form `seq_reps.1_2_3_4`):

| Join key | Overlap |
|---|---|
| site + subject + lab | **0** |
| `ENA_SAMPLE` | **0** |
| site + subject | 3 |
| lab_id alone | 1 |

**Conclusion:** the two sets are effectively disjoint. The 3 subject-level and 1 lab-level collisions (<0.04%) are consistent with identifier-namespace coincidence across different sites, not sample reuse. Separately, `excluded.tsv` carries **no phenotype columns at all** (only UNIQUEID, ENA_SAMPLE, VCF paths), so these samples could not have entered a supervised cohort regardless. And **0 of 2,922 appear in R3**.

### 4.2 The 11 sites, reconciled — including site 17

Step 9 printed a top-10-by-n table and **silently truncated site 17**. Corrected full table (R1 cohort, n=10,310):

| Site | Institution | Country | n | n_R | prev | subjects | excluded at site |
|---|---|---|---|---|---|---|---|
| 02 | China CDC | China | 990 | 241 | 0.2434 | 990 | 14 |
| 03 | Inst. Microbiology & Lab Medicine | Germany | 841 | 367 | 0.4364 | 841 | 22 |
| 04 | Hinduja Hospital / FMR | India | 1,318 | 724 | 0.5493 | 1,318 | **2,527** |
| 05 | Univ. Peruana Cayetano Heredia | Peru | 2,297 | 786 | 0.3422 | 2,297 | 48 |
| 06 | San Raffaele | Italy | 1,518 | 910 | 0.5995 | 1,495 | 14 |
| 08 | OUCRU | Vietnam | 1,070 | 187 | 0.1748 | 850 | 0 |
| 10 | NICD | South Africa | 1,318 | 541 | 0.4105 | 1,318 | 4 |
| 11 | Public Health Sweden | Sweden | 354 | 331 | 0.9350 | 354 | 72 |
| 14 | — | Brazil | 275 | 74 | 0.2691 | 275 | 2 |
| **17** | **African Health Research Institute** | **South Africa** | **70** | **61** | **0.8714** | **65** | **1** |
| 20 | University of Cape Town | South Africa | 259 | 25 | 0.0965 | 259 | 0 |
| 13 | Taiwan CDC | Taiwan | 0 | — | — | 0 | 211 |
| 21 | Scottish Mycobacteria Ref. Lab | UK | 0 | — | — | 0 | 7 |
| **Total** | | | **10,310** | **4,247** | **0.4119** | **10,062** | **2,922** |

Two further observations:

- **Sites 13 and 21 appear only among the excluded** (218 samples). The reuse+excluded union spans 13 sites, not 11.
- **Exclusion is overwhelmingly site-dependent: 2,527 of 2,922 exclusions (86.5%) come from site 04 alone**, against 1,318 retained candidates at the same site. Exclusion is therefore itself a potential confound, not a neutral filter.
- Three sites (10, 17, 20) are all **South Africa**, so site-level holdout does not guarantee geographic independence.

### 4.3 Clone and subject relatedness

| | R1 cohort | R3 genuine-site cohort |
|---|---|---|
| Isolates | 10,310 | 29,816 |
| Distinct subjects | 10,062 | 29,223 |
| Repeat-subject isolates | 248 | 593 |

Repeat subjects concentrate at sites 08 (1.26 isolates/subject), 17 (1.08) and 06 (1.02). Deduplication to one isolate per (site, subject) is applied in the recommended cohort.

**SNP-distance matrix: NOT AVAILABLE.** CRyPTIC Release 3 ships no precomputed pairwise SNP-distance matrix and no phylogenetic tree (verified against the full 22-file manifest). Distances are *computable* from `VARIANTS.parquet` (1.29 GB), but that work has **not** been done. Until it is, **clonal clustering beyond the subject level is unmeasured**, and transmission clusters spanning different subjects within a site remain a live leakage risk. This is a prerequisite, not an optional extra.

### 4.4 Lineage confounding

Lineage coverage of the R1 cohort is **100%**.

| Lineage | n | RIF prev |
|---|---|---|
| Lineage 2 | 3,785 | **0.5149** |
| Lineage 3 | 887 | 0.5039 |
| Mixed | 166 | 0.3735 |
| Lineage 4 | 4,866 | 0.3440 |
| Lineage 1 | 578 | **0.1972** |

A **2.6× spread**. And site composition is strongly entangled with lineage: site 14 is 95.3% Lineage 4, site 08 is 67.2% Lineage 2, site 05 is 85.7% Lineage 4. **Holding out a site necessarily shifts lineage composition**, so site holdout does not isolate site effects from lineage effects, and neither can be cleanly attributed. Lineage composition must be reported per partition alongside every performance number.

### 4.5 Phenotype-quality filtering

Applied rule: `PHENOTYPE ∈ {R,S}` **and** `QUALITY ∈ {HIGH,MEDIUM}` **and** all measurements for the isolate concordant **and** a genome present. This drops 1,552 LOW-quality rows, 430 discordant isolates and 2,375 U/I/null rows.

HIGH-only would cut the cohort to roughly a third (17,844 of 70,175 RIF rows). That is **not** recommended as the primary rule, but is a sensible prespecified sensitivity analysis.

### 4.6 External cohort availability

**No genuinely external cohort was verified.** The 11 `SOURCE` studies are internal to R3, and 12.6% of isolates appear under more than one SOURCE. Any "external validation" claim would require a cohort outside the CRyPTIC compendium and is **not currently supported**.

---

## 5. Task 5 — Decision

### 5.1 Recommended release and cohort

**CRyPTIC Release 3 v3.4.1.** Cohort definition:

> Isolates with a usable rifampicin label (HIGH/MEDIUM, R or S, all repeat measurements concordant), a genome present, and a **genuine CRyPTIC site label** (pooled `ENA` and `site.00` excluded), deduplicated to **one isolate per (site, subject)**.

**n = 29,223.** Applying a site-size floor of n ≥ 250 leaves **28,824 isolates across 16 sites in 15 countries**.

### 5.2 Recommended WHO version and evidence-mapping procedure

**WHO 2nd edition as a frozen, version-pinned baseline**; 3rd edition recorded as known-newer and pending Annex B.

1. Pin catalogue version **and** tbdb commit hash in every result file.
2. Map attributed variants to grades by **exact genomic coordinate and alternate allele**, never by gene name.
3. Partition attributed variants into three reported buckets: **GRADED-ASSOCIATED**, **GRADED-NOT-ASSOCIATED**, **NOT EVALUABLE** (absent or Uncertain).
4. Report the NOT-EVALUABLE denominator explicitly. Never fold it into the error count.
5. Label every resulting number as agreement with a **partially circular** reference (§3).

### 5.3 Is the explanation-error target measurable independently of StrandGuard's own features?

**Partially, and only under stated conditions.**

- **Independent of the model**: yes — WHO grades are fixed externally and were not derived from StrandGuard.
- **Independent of the data**: **no** — grades were built in part from CRyPTIC observations, so agreement is partly self-agreement.
- **Independent of the feature space**: **no** — if StrandGuard can only attribute to variants it represents, variants outside its representation can never be scored, so the error rate is conditioned on StrandGuard's own feature set.

**Mitigation:** compute the metric over a **fixed, model-independent candidate variant set defined before modelling** (all variants passing the R3 quality rule in the rpoB region plus a prespecified control region), so the denominator does not move with the model.

**Conclusion: usable as a descriptive agreement metric with an explicit denominator; NOT usable as an independent measure of biological correctness.**

### 5.4 Leakage-safe, prespecified evaluation strategy

**Principle: no site and no country may appear in more than one partition. Selection used SIZE ONLY. Resistance prevalence was never consulted at any step.**

1. **Eligibility** — site n ≥ 250 after one-isolate-per-subject deduplication. Phenotype-blind.
2. **Grouping** — by **country**, so the three South African sites (10/17/20) and the two UK sites (07/21) cannot straddle partitions. 15 eligible country-groups.
3. **Sequestration** — shuffle the country-groups with fixed seed **20260901**, then take groups in that order until the test set reaches ≥25% of eligible isolates.

> **Rule revision, disclosed.** An initial variant drew 25% of country-*groups* and put 47% of isolates in test. The rule was revised to a 25%-of-*isolates* stopping condition for statistical efficiency. Prevalence was not consulted before or after either draw; the revision was made on sample-size grounds alone.

**Result:**

| Partition | Countries | n | % | R | S | prev |
|---|---|---|---|---|---|---|
| **Sequestered test** | China, India, Italy, Vietnam | 8,051 | 27.9% | 3,156 | 4,895 | **0.392** |
| **Development** | Australia, Brazil, Canada, Germany, Peru, South Africa, Spain, Sweden, Switzerland, UK, USA | 20,773 | 72.1% | 5,989 | 14,784 | **0.288** |

Development folds (each held out once in leave-one-country-out CV):

| Country | n | prev | | Country | n | prev |
|---|---|---|---|---|---|---|
| UK | 6,637 | 0.0276 | | Spain | 644 | 0.0233 |
| Germany | 3,712 | 0.6032 | | USA | 592 | 0.0507 |
| Peru | 3,555 | 0.4377 | | Sweden | 443 | 0.9458 |
| South Africa | 3,175 | 0.3257 | | Switzerland | 397 | 0.9496 |
| Canada | 1,020 | 0.0431 | | Brazil | 316 | 0.2532 |
| | | | | Australia | 282 | 0.0426 |

4. **Primary evaluation** — leave-one-country-out CV over the 11 development groups. Report the **distribution** of per-fold performance, not a single pooled number.
5. **Final evaluation** — the 4 sequestered test countries are touched **exactly once**, after all modelling and calibration decisions are frozen.
6. **Calibration** — drawn from development countries only, by a further seeded split of whole countries. Test countries are never used for calibration or threshold selection.

**Reportable shifts (not to be corrected away):**

- **Prevalence**: test 0.392 vs development 0.288. The test set's resemblance to the overall cohort is **incidental, not a selection criterion**. Because prevalence differs between partitions, report AUROC *and* AUPRC together with calibration, and interpret PPV at each partition's own prevalence.
- **Lineage**: test is Lineage-2 dominant (41.4% L2 / 26.6% L4); development is Lineage-4 dominant (55.9% L4 / 22.9% L2). A genuine distribution shift, to be reported.

**Residual risk:** clonal clusters spanning different subjects within a country are not excluded, because no SNP-distance matrix exists yet.

### 5.5 Updated verdict

## CONDITIONAL GO

The verdict is unchanged from Step 9, but the conditions have changed materially — one Step 9 assumption is withdrawn outright and one new blocking condition is added.

**Conditions before Step 10:**

- **BLOCKING** — do not describe WHO grading as independent validation on CRyPTIC. Rewrite any such wording inherited from Step 9.
- **BLOCKING** — the WHO 3rd-edition Graded Mutation List is unavailable (annex DOIs 404). Either freeze on the 2nd edition with an explicit version pin, or wait for Annex B. Do not cite the 3rd edition for specific mutation grades.
- **REQUIRED** — score catalogue-absent and Uncertain-significance mutations as NOT EVALUABLE with their own denominator; never as explanation errors.
- **REQUIRED** — compute a SNP-distance matrix from `VARIANTS.parquet` and verify no clonal cluster straddles the development/test boundary.
- **REQUIRED** — report lineage composition per partition alongside every performance number.
- **REQUIRED** — recompute, do not carry over, any Step 9 phenotype-derived number (TMAS supersedes AMyGDA).
- **RECOMMENDED** — report HIGH-quality-only as a sensitivity analysis.

---

## 6. Deliverables

| Path | Content |
|---|---|
| `reports/step_09a_data_evidence_update.md` | this report |
| `results/step_09a/source_comparison.csv` | release/catalogue comparison, 5 sources × 19 verified attributes |
| `results/step_09a/revised_feasibility.json` | machine-readable decision, all five tasks |
| `tests/test_step09a_reconciliation.py` | regression tests recomputing the headline counts from cached source data |

Cached source data (not in git): `$WORK/strandxai/step09a/r3/` (R3 metadata tables), `$WORK/strandxai/step09a/who/` (WHO 2nd/3rd edition text), `$WORK/strandxai/step09/cryptic/` (R1 tables).

## 7. Limitations of this step

1. The 3rd-edition contributor list (Annex A) and graded list (Annex B) are unavailable, so the 3rd-edition CRyPTIC share is **inferred from the 1st/2nd-edition precedent, not measured**.
2. No SNP-distance matrix was computed; clonal relatedness beyond the subject level is unmeasured.
3. R3 variant-level files were deliberately not downloaded, so no variant-level verification was performed.
4. No external (non-CRyPTIC) validation cohort was identified.
5. Cohort counts derive from R3 metadata tables; they have not been cross-checked against the R3 VCFs.
