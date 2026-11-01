# Step 9 — Biomedical Application Feasibility

**Status.** Complete. **Feasibility decision: CONDITIONAL GO.**
**Scope.** Data and scientific feasibility only. No model was trained and StrandGuard was not implemented.
**Results.** [`results/step_09/`](../results/step_09/)

Every URL in this report was probed live. Nothing is reported as available
because a paper says so; where a resource could not be verified, that is stated.

---

## 1. Task 1 — Datasets verified

### Primary candidate: the CRyPTIC data compendium

| Property | Verified value |
|---|---|
| Source | EMBL-EBI FTP, `ftp.ebi.ac.uk/pub/databases/cryptic/release_june2022/` (**HTTP 200**) |
| Reuse table | `CRyPTIC_reuse_table_20240917.csv`, 5,393,811 bytes, downloaded, SHA-256 recorded |
| Isolates | **12,287** |
| Identifiers | `ENA_RUN`, `ENA_SAMPLE`, and `UNIQUEID` of the form `site.NN.subj.NNNN.lab.NNN.iso.N` |
| Rifampicin labels | `RIF_BINARY_PHENOTYPE` (R/S/NA), `RIF_MIC` (14 levels), `RIF_PHENOTYPE_QUALITY` |
| Phenotype method | UKMYC 96-well broth microdilution MIC plate; binary call by CRyPTIC ECOFF methodology |
| Variant calls | Per-isolate masked VCFv4.2, **~24 KB each** (spot-checked, HTTP 206), with `DP`, `FRS`, `GT_CONF`, `GT_CONF_PERCENTILE` |
| Lineage | `MYKROBE_LINEAGE.csv.gz`, downloaded, **100 % join coverage** on the usable cohort |
| Licensing | Open access; citation of the compendium required (doi:10.1101/2021.09.14.460274) |
| Access restrictions | None observed — anonymous HTTPS |

**Rifampicin label distribution, computed from the file:**

| | Count |
|---|---|
| Total isolates | 12,287 |
| `RIF_BINARY_PHENOTYPE` | S 7,414 / R 4,683 / NA 188 / blank 2 |
| `RIF_PHENOTYPE_QUALITY` | HIGH 8,955 / MEDIUM 1,355 / LOW 1,789 / NA 188 |
| **Usable (HIGH or MEDIUM, R or S)** | **10,310 → S 6,063, R 4,247 (41.2 % resistant)** |
| HIGH quality only | 8,955 → S 5,507, R 3,448 |

A 41.2 % positive rate is unusually favourable; class imbalance is **not** a
limiting factor here.

### Supporting resources verified

| Resource | Size | Status |
|---|---|---|
| `GPI_SNP_DISTANCES_VALUES.npy` (pairwise SNP distances) | 442 MB | Exists; **not downloaded**; high value for clonality control |
| `GPI_SNP_DISTANCES_LABELS.npy` | 3.5 MB | Exists |
| `MUTATIONS.csv.gz` | 1.4 GB | Exists; not needed — VCFs are smaller and sufficient |
| `CRyPTIC_excluded_samples_20220607.tsv` | 2,922 rows | Downloaded; **must be screened out** |

**Download budget:** ~258 MB for all usable VCFs, ~0.71 GB including SNP
distances. Only 11 MB was downloaded in this step.

Full inventory of seven candidates:
[`dataset_inventory.csv`](../results/step_09/dataset_inventory.csv);
provenance and checksums:
[`data_provenance.json`](../results/step_09/data_provenance.json).

---

## 2. Task 2 — Biological ground truth

**WHO catalogue of mutations, 2nd edition (2023)** — IRIS record
`https://iris.who.int/handle/10665/374061` returned **HTTP 200**, licence
**CC BY-NC-SA 3.0 IGO** (verified on the record page, non-commercial and
share-alike, consistent with this cluster's academic terms). The PDF is
retrievable; a direct machine-readable Excel annex URL **could not be resolved
by probing**, which is stated rather than worked around.

**Machine-readable route used:** TB-Profiler's `tbdb` catalogue
(LGPL-3.0, last updated 2026-10-25), 49,330 entries. Counted directly:

| Scope | Entries |
|---|---|
| Rifampicin, all genes | 7,403 |
| **rpoB × rifampicin** | **1,599** |

rpoB confidence grading:

| Grade | Count |
|---|---|
| Assoc w R | **26** |
| Assoc w R — Interim | **115** |
| Not assoc w R | 15 |
| Not assoc w R — Interim | 544 |
| **Uncertain significance** | **825 (51.6 %)** |
| ungraded | 74 |

**The limitation this creates is central to the study design.** Only **141**
rpoB variants are graded as associated with resistance, while **more than half
are of uncertain significance**. A model highlighting an ungraded variant is
therefore **not** demonstrably wrong — the catalogue is silent, not negative.
Any explanation-error metric built on catalogue overlap must treat
"Uncertain significance" as *unknown*, never as *incorrect*.

### Circularity control

Three things are kept strictly separate:

1. **Phenotype** — laboratory MIC measurement. The only training label.
2. **WHO grading** — independent, literature- and statistics-derived variant
   annotation. **Never** a training label, never used to define the phenotype.
3. **Model attribution** — what a trained model actually highlights.

WHO grades enter only at explanation-assessment time. The phenotype never
informs the grading and the grading never informs the phenotype.

### Three claims that must not be conflated

| Claim | What would support it |
|---|---|
| *Association* | Variant co-occurs with resistant phenotype above chance — the catalogue's own standard |
| *Causality* | Allelic exchange / isogenic mutant experiments — **outside this project's scope** |
| *Model used it* | Attribution plus a counterfactual: editing the variant changes the model's output |

Step 9 can support the first and, in Step 10–12, the third. It can **never**
support the second from observational data.

---

## 3. Task 3 — The proposed application

| Element | Definition |
|---|---|
| **Input** | Validated per-isolate variant representation from masked CRyPTIC VCFs, mapped to H37Rv coordinates, with strand and coordinate conventions explicit |
| **Prediction target** | Experimentally measured rifampicin resistance (binary R/S from the MIC assay) |
| **XAI target** | Genomic evidence a trained model highlights for its own prediction |
| **StrandGuard objective** | Flag explanations that are *unsupported*, *unstable*, or *inconsistent* under biologically meaningful transformations |

### What counts as an explanation error

Deliberately narrow, because the available evidence is imperfect:

| Error type | Operational definition | Independent evidence |
|---|---|---|
| **Unsupported** | Model's top evidence falls outside any rpoB variant graded "Assoc w R" **while** the isolate carries such a variant | WHO grading (independent of phenotype) |
| **Unstable** | Attribution changes materially under reverse complementation after coordinate alignment | The model itself; validated by Step 8's falsification controls |
| **Inconsistent** | Attribution ranking reorders under in-distribution perturbation operators | Step 4–8 operator framework |
| **Counterfactually inert** | Highlighted position, when edited, does not change the prediction | Direct intervention on the model |

The last is the strongest because it needs no external catalogue; the first is
the weakest and is reported with the "Uncertain significance" caveat attached.

---

## 4. Task 4 — Leakage and confounding audit

All figures computed from the downloaded tables.

### Site confounding — the dominant risk

| Site | n | Resistance rate |
|---|---|---|
| 11 | 354 | **0.935** |
| 06 | 1,518 | 0.599 |
| 04 | 1,318 | 0.549 |
| 03 | 841 | 0.436 |
| 10 | 1,318 | 0.410 |
| 05 | 2,297 | 0.342 |
| 14 | 275 | 0.269 |
| 02 | 990 | 0.243 |
| 08 | 1,070 | 0.175 |
| 20 | 259 | **0.097** |

**A 9.7-fold spread across 11 sites.** A model that learns site signature
rather than resistance biology would still score well under a random split.
This is the TB analogue of the locus leakage corrected in Step 8, and it is the
single strongest argument against naive splitting.

### Lineage confounding

| Lineage | n | Resistance rate |
|---|---|---|
| Lineage 2 | 3,785 | 0.515 |
| Lineage 3 | 887 | 0.504 |
| Lineage 4 | 4,866 | 0.344 |
| Lineage 1 | 578 | 0.197 |
| Mixed | 166 | 0.373 |

2.6-fold spread. Milder than site, but not removable by site-holdout.

### Repeated and related isolates

- 10,062 distinct subjects among 10,310 isolates.
- **165 subjects contribute more than one isolate** (413 isolates, max 5).
- **20 of those subjects are phenotype-discordant** across their own isolates —
  a real signal about within-host heterogeneity, and a reason to group by
  subject rather than drop duplicates.
- 166 isolates are mixed-lineage, consistent with mixed infection.
- **Clonality beyond subject is not yet audited.** The published pairwise SNP
  distance matrix makes this directly checkable in Step 10, and it is listed as
  a condition rather than assumed benign.

### Proposed split — site-held-out, subject-grouped

| Split | Sites | n | Resistance rate |
|---|---|---|---|
| train | 04, 05, 06, 08, 11, 17, 20 | 6,886 (66.8 %) | 0.439 |
| val | 02, 14 | 1,265 (12.3 %) | 0.249 |
| **test** | **03, 10** | **2,159 (20.9 %)** | **0.421** |

Test sites were chosen for a resistance rate (0.421) close to the overall
0.412, so the held-out set is neither trivially easy nor adversarially hard.

**Residual confounding after site-holdout, reported rather than hidden:**
test is 46 % L2 / 45 % L4 against train's 31 % / 48 %. Lineage composition
still shifts, so per-lineage sensitivity and specificity must be reported.

### External cohort

**Not established.** No second, independent TB cohort was verified in this
step. Site-holdout provides *within-study* independence only. A genuinely
external cohort remains an open requirement and is recorded as a limitation,
not a solved problem.

---

## 5. Task 5 — Feasibility decision: **CONDITIONAL GO**

Full record: [`feasibility_decision.json`](../results/step_09/feasibility_decision.json).

**Why GO:** data, phenotypes and independent biological evidence are all
verified to exist and be retrievable; 10,310 usable isolates at 41.2 %
resistant is a strong cohort; isolate-, subject- and site-level identifiers
make leakage-aware splitting constructible rather than aspirational; compute is
modest (~0.26 GB download, minutes of training on the cheapest partition).

**Why CONDITIONAL — five conditions before Step 10:**

1. **Hold out entire sites.** The 9.7-fold resistance spread makes random
   splitting indefensible.
2. **Report lineage-stratified performance.** Site-holdout does not remove the
   2.6-fold lineage effect.
3. **Audit clonality with the SNP-distance matrix.** Do not assume near-identical
   isolates are absent; Step 8 showed that assumption fails.
4. **Do not use WHO catalogue overlap alone as the explanation-error target.**
   52 % of rpoB entries are of uncertain significance; silence is not negative
   evidence.
5. **Pre-specify the phenotype-quality filter.** HIGH-only costs 1,355 isolates.

**Baselines available:** a transparent rule (presence of a WHO "Assoc w R"
rpoB variant, directly implementable from `tbdb`), a regularised linear or
boosted model on variant presence/absence, and a neural sequence model.

**No alternative application is needed** — CRyPTIC clears the data bar. Had it
not, the fallback with stronger *independent* ground truth would be a bacterial
promoter or TF-binding task with orthogonal experimental evidence (ChIP-seq,
MPRA), where evidence positions are *measured* rather than catalogued.

---

## 6. Remaining risks

1. **Site-holdout is not external validation.** One study, one sequencing
   programme.
2. **Explanation ground truth is incomplete** — the central scientific risk,
   since StrandGuard's value depends on measuring explanation error.
3. **Clonal relatedness unquantified** until the SNP matrix is used.
4. **Binary R/S hides borderline MIC uncertainty.**
5. **Heteroresistance** is visible in VCF `FRS` but uncharacterised.
6. **A well-known shortcut exists:** rifampicin resistance is dominated by a
   few rpoB codons, so a model may be nearly as good as a two-rule lookup.
   That makes the *prediction* task easy and the *explanation* question
   sharper — but any claim of predictive novelty must be weighed against the
   transparent rule baseline.

---

## 7. Reproduction

```bash
# All verification is metadata-scale; no large download is required.
curl -sSI https://ftp.ebi.ac.uk/pub/databases/cryptic/release_june2022/reuse/CRyPTIC_reuse_table_20240917.csv
python -m pytest tests/test_step09_feasibility.py -q
```

Downloaded tables and checksums are under `$WORK/strandxai/step09/`; the
manifest is in [`data_provenance.json`](../results/step_09/data_provenance.json).

**Stopping here.** No model training, no StrandGuard implementation, no Step 10.

---

*Sources verified in this step:*
*[CRyPTIC FTP](https://ftp.ebi.ac.uk/pub/databases/cryptic/release_june2022/) ·
[CRyPTIC compendium (PLOS Biology)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9363010) ·
[WHO catalogue 2nd ed. (IRIS)](https://iris.who.int/handle/10665/374061) ·
[WHO publication record](https://www.who.int/publications/i/item/9789240082410) ·
[TB-Profiler tbdb](https://github.com/jodyphelan/tbdb)*
