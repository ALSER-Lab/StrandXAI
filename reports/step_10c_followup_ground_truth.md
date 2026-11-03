# Step 10C follow-up — what the experimental data actually contains

**Date:** 2026-11-03 · **Builds on:** `d7fafc3` (Step 10C feasibility)
**Scope:** data verification only. **Step 10D is not implemented, Step 11 is not started, and no model was trained or retrained.**
**Method:** every claim was checked by retrieving the artifact. Where retrieval failed, that is reported as the finding.

---

## 0. What changed

The first Step 10C pass judged availability from metadata. This pass opened the files. Three verdicts move:

| Resource | Step 10C verdict | **Follow-up verdict** | Why |
|---|---|---|---|
| rpoB DMS (Choudhury 2023) | CONDITIONAL GO | **NO-GO for rifampicin** · CONDITIONAL for mutation-effect | Source data contains **no rifampicin measurement**; Dryad blocks programmatic access |
| Mycobacterial assays | NO-GO (nothing exists) | **NO-GO (exists, not obtainable)** | Zhao 2024 did the right experiment; it is paywalled with no deposited data |
| Reg-Seq | GO (via footprints) | **GO (via binding windows, not footprints)** | Footprints are too sparse to threshold; the annotated windows are the usable label |

---

## 1. Choudhury 2023 rpoB DMS — the rifampicin condition does not exist in the released data

### 1.1 What is actually downloadable

Dryad now requires a bearer token: `/api/v2/files/{id}/download` returns **401**, and `/downloads/file_stream/{id}` returns **403** even with a browser-like client. The dataset is nominally **CC0-1.0 but is not machine-retrievable from this cluster.**

The publisher's **Source Data** is retrievable (Springer static content, 499 KB, `MOESM4_ESM.xlsx`, 17 per-figure sheets).

### 1.2 The measured quantities

| Sheet column | Quantity |
|---|---|
| `Y (left: Glucose Fitness)` | growth fitness in glucose |
| `Y (Right: Stringent Fitness)`, `Y (Stringent Enrichment)` | stringent-response (relA/spoT) fitness and enrichment |
| `Y (CBR703 Enrichment)` | enrichment under **CBR703**, a different RNAP inhibitor |
| `Y (ConSurf Score)`, `Y (Conservation-…)` | sequence conservation |
| `X (Distance rpoC)`, `X (Distance DNA)` | structural distances |

**No sheet mentions rifampicin.** Searching all 17 sheets for `rif` returns zero matches. The deposited per-condition CSVs on Dryad are likewise Glucose, Galactose, Glycerol, Butanol, `keio_ΔtolC`, `relA/spoT` and CBR703.

The methods do define an enrichment score using "counts obtained after selection on rifampicin", but **no per-variant rifampicin quantity is reported in any retrievable file**. The released enrichments are labelled Stringent and CBR703.

### 1.3 Coverage is excellent — of the wrong phenotype

Position coverage from the source data: **1,067 distinct *E. coli* residues, range 301–1367**, and **all 27 RRDR positions (E. coli 507–533) are covered**. Using the coordinate chain verified in Step 10C (genome codon *c* = UniProt *c*+6; UniProt→*E. coli* by alignment), that is exactly the window our model's features concentrate in.

So the dataset is well-targeted and useless for our purpose at the same time: it measures **growth fitness and inhibitor enrichment, not rifampicin resistance**.

> **Growth fitness is not resistance.** A variant can be rifampicin-resistant and unfit, or fit and susceptible. Substituting one for the other would be a category error, and the brief explicitly forbids it.

### 1.4 Verdict

**NO-GO as a rifampicin-resistance ground truth.** **CONDITIONAL GO** as a source of *measured mutation effects* (the "biological relevance" target of §4), with three conditions: the effect measured is fitness in *E. coli*, not resistance in *M. tuberculosis*; the mapping is protein-level and many-to-one onto our nucleotide features; and bulk access requires a route around the Dryad block.

---

## 2. Zhao et al. 2024 — the right experiment, unobtainable

**"High-throughput mutagenesis and screening approach for the identification of drug-resistant mutations in the rifampicin resistance-determining region of mycobacteria"**, *Int J Antimicrob Agents* 2024, PMID **38537722**, DOI `10.1016/j.ijantimicag.2024.107158`.

### 2.1 What it did

From the abstract: an L5-swap / I-SceI mass allelic-exchange method in mycobacteria, used to build a mutant library containing **all single-amino-acid mutations in the RRDR**, screened by a **fitness-related gain-of-function** assay in ***M. smegmatis***. It names positions Q513, D516, S522, H525, R529, S531 — in *E. coli* numbering, all of which fall inside our RRDR window.

This is precisely the mycobacterial RRDR experiment that Step 10C concluded did not exist. **That conclusion was too strong and is corrected here.**

### 2.2 Why it still cannot be used

| Check | Result |
|---|---|
| Europe PMC `isOpenAccess` | **N** |
| `inEPMC` / `inPMC` | **N / N** |
| `hasSuppl` | **N** |
| Full-text URLs listed | one, marked **"Subscription required"** |
| Accession in abstract (PRJ/GSE/SRP/ERP/Dryad/Zenodo) | none |
| ENA study-title search | no hits |

A correction to my own earlier note: **Unpaywall reported `is_oa: true`, `oa_status: hybrid`** with the best location being the DOI itself. That is misleading — the DOI resolves to a paywalled publisher page. Europe PMC is authoritative here and says the article is not open access and has no indexed supplementary material.

### 2.3 And it measures fitness, not resistance

The abstract describes a "fitness-related gain-of-function screen" reporting "growth phenotypes of RRDR mutants". Even if the per-mutation table were obtainable, it would be a **growth** readout, subject to the same category error as §1.3. It also validates itself against already-known resistance positions, so it is not fully independent of the catalogue literature.

### 2.4 Verdict

**NO-GO.** The sharper finding is that the obstacle is **publication practice, not scientific absence**: the experiment has been done, at the right locus, in the right genus, and the per-mutation results are not deposited anywhere retrievable.

---

## 3. Reg-Seq — measured, inferred, and what can actually be held out

### 3.1 The distinction the brief asks for

| Artifact | Count | Measured or inferred? |
|---|---|---|
| Raw sequencing (mutation → expression counts) | — | **Measured.** Not in the repository: `data/sequencing_data/raw_sequencing/` contains only a README. Lives in SRA `PRJNA599253`. |
| Barcode keys (barcode → sequence) | **1** (ykgE only) | measured, **one worked example** |
| `inference_results` | **1** (ykgE only) | **inferred** — MCMC-fitted energy matrix, one worked example |
| **Energy matrices** | **1,277** | **inferred** (MCMC), shipped in bulk, 160 × 4 values |
| **Information footprints** | **1,249** | **inferred** (bias-corrected mutual information), shipped in bulk, 160 × 1 values |

So: **the repository ships inferred quantities in bulk and raw measurements for exactly one promoter.** Reconstructing per-mutation expression for all promoters requires downloading SRA `PRJNA599253` and re-running the repository's pipeline — feasible, but a processing project, not a download.

**Consequence for held-out validation:** held-out *measurement*-level validation is **not available off the shelf**. What is available off the shelf is held-out validation against **inferred** labels. That is a weaker guarantee and must be stated as such.

### 3.2 Information footprints are too sparse to threshold — a negative pilot result

Mutual information cannot be negative, so negative entries in a bias-corrected footprint estimate the noise. Over 40 randomly sampled footprints (6,400 positions):

| Quantity | Value |
|---|---|
| Positions with a **negative** value | **2,914 / 6,400 = 45.5%** |
| Noise floor (95th pct of \|negatives\|) | 5.83 × 10⁻⁴ |
| Positions above 1× noise | 256 (4.0%) |
| Positions above 2× noise | **117 (1.8%)** |
| Positions above 3× noise | 70 (1.1%) |
| **Median evaluable positions per 160-bp profile (2× noise)** | **2** |
| Profiles with ≥10 evaluable positions | **1 / 40** |
| Profiles with **zero** evaluable positions | **14 / 40** |

A benchmark built by thresholding footprints would have a median of **two labelled bases per sequence** and a NOT-EVALUABLE fraction above 98%. **That is not a viable evaluation target**, and the first Step 10C pass proposed exactly that. It is withdrawn.

*Caveat:* using the 95th percentile of the negative tail as a two-sided noise proxy is defensible but approximate; a proper treatment would use the estimator's own bootstrap.

### 3.3 The annotated binding windows are the usable label

Every energy-matrix filename encodes the window the authors identified as a binding site (`WaaA-coaD_Anaero_71_83_energymatrix` → positions 71–83). All 1,277 parse, and all fall inside the 160-bp profile.

| Quantity | Value |
|---|---|
| Annotated binding windows | **1,277** |
| Distinct promoter × condition samples | **662** |
| Windows per sample (median / max) | 2 / 6 |
| Window width (median / mean) | **15 bp** / 19.5 bp |
| **Positions labelled as binding site** | **24,949** |
| Total positions (662 × 160) | 105,920 |
| **Positive label density** | **23.6%** |

This is a well-posed per-base binary target with a sensible class balance, defined by the authors' own published calls rather than by a threshold we chose.

### 3.4 Reverse complement — unchanged and still critical

RC invariance remains **biologically invalid** for Reg-Seq: transcription is directional, and the reverse complement of a promoter is a different regulatory object. RC-based reliability signals are therefore **not applicable** on this substrate and must be reported as N/A, never as a number.

---

## 4. Two separate evaluation targets

The brief's distinction, made concrete. These must never be merged into one score.

### Target A — biological relevance

> Do the model's attributions fall on positions where **mutations have measurable effects**?

- **Label source:** experimentally measured mutation effects.
- **Available substrates:** rpoB DMS (fitness, *E. coli*) — conditional; Zhao 2024 (fitness, *M. smegmatis*) — unobtainable.
- **Status:** **weak.** No measured *rifampicin-resistance* effect dataset is obtainable. Any Target-A claim must say which phenotype was measured and in which organism, and must not call fitness "resistance".

### Target B — model faithfulness

> Do the model's attributions identify the features the **trained model actually relies on**, as established by **held-out interventions**?

- **Label source:** the model's own response to interventions it was not scored on — not biology at all.
- **Substrate:** any task, including our TB model; Reg-Seq provides an additional one with independent biological annotation.
- **Status:** **strong**, because the label is generated by construction and does not depend on any catalogue.

**These answer different questions.** A model can rely on a position that has no biological effect (Target A fails, Target B passes) or ignore a position that matters biologically (Target A fails for a different reason). Conflating them is how "explanation evaluation" quietly becomes "agreement with a catalogue" — the Step 10A failure mode.

---

## 5. Keeping StrandGuard from grading its own homework

StrandGuard's planned reliability features are RC consistency, counterfactual/occlusion response, and operator variance. The **occlusion response is itself an intervention**, which creates a direct circularity risk for Target B: if the faithfulness label is "the model's response to occluding position *p*" and the reliability feature is also "the model's response to occluding position *p*", the benchmark is self-referential.

Three separations are required, and all three are structural rather than procedural:

1. **Mutation-level split.** Within each sequence, partition positions into a **scoring set** (positions whose interventions may feed reliability features) and a **label set** (positions whose interventions define the held-out faithfulness label). The two are disjoint by construction, assigned by a fixed seed before any model is run.
2. **Promoter-level split.** Assign whole promoters to train / calibration / test. No promoter contributes to more than one split, so calibration cannot borrow a promoter's idiosyncrasies from training. Reg-Seq's 662 promoter×condition samples group naturally by promoter.
3. **Feature-definition ban.** No reliability feature may be computed from the label set, and no label may be computed from the scoring set. This is checkable statically and is enforced by test rather than by discipline.

For Target A the circularity risk is different and simpler: the labels are experimental and precede the model entirely, so the only requirement is that the **candidate position set is fixed before modelling** — the model-independent denominator rule inherited from Step 10A.

---

## 6. Pilot feasibility

Based on the Reg-Seq binding-window target (§3.3), which is the only substrate that survives.

| Quantity | Value |
|---|---|
| Evaluable samples (promoter × condition) | **662** |
| Distinct promoters | ~100 |
| Positions per sample | 160 |
| Total labelled positions | **105,920** |
| Positive positions (binding site) | **24,949 (23.6%)** |
| Independent error labels | binding-window membership, from the authors' published calls |
| Experimental uncertainty | footprint noise floor 5.8 × 10⁻⁴; **45.5% of footprint positions are indistinguishable from noise** |
| Coverage after a 2× noise filter on footprints | **1.8% of positions** — which is why the window labels are used instead |
| Baseline difficulty | random attribution achieves precision ≈ **0.236** at any coverage; a method must beat that *and* beat an informed footprint-magnitude baseline |
| Split structure | ~100 promoters → train / calibration / test by promoter; positions split into scoring vs label sets within each |

**Statistical power.** 662 samples with ~25k positive positions is adequate for a risk–coverage curve with a cluster bootstrap over ~100 promoters. It is **not** adequate for fine-grained per-condition claims: the median sample has 2 windows, and condition labels parse cleanly for only a subset.

**The binding-site target is a proxy for Target B, not Target B itself.** Binding-site membership is a biological annotation; whether the *model* relies on those positions is a separate question answered by held-out interventions. Reg-Seq supports Target A directly and Target B only in combination with intervention experiments on a model trained on Reg-Seq sequences.

---

## 7. Updated Step 10D decision

## CONDITIONAL GO — narrowed

Step 10D remains feasible, but on a narrower basis than the first Step 10C pass proposed:

**What changed:**
- The **footprint-threshold error label is withdrawn** (§3.2) and replaced by **binding-window membership** (§3.3).
- The **rifampicin ground-truth axis is withdrawn** (§1, §2). No obtainable dataset measures rifampicin resistance per variant outside CRyPTIC/WHO.
- Target A is therefore **weak and must be reported as fitness, not resistance**; Target B carries the contribution.

**Binding conditions:**

1. Use binding-window membership as the error label; do **not** threshold information footprints.
2. Report the footprint noise analysis (§3.2) as a stated limitation of the substrate.
3. **Never** compute or report RC-based reliability on Reg-Seq (§3.4).
4. Enforce the mutation-level and promoter-level splits of §5 **by test**, not by convention.
5. Keep Target A and Target B as separate reported quantities. Never average them.
6. If raw per-mutation measurements are wanted, budget for reprocessing SRA `PRJNA599253`; they are not a download.
7. Do not reuse the Step 10B sealed test partition for any explanation evaluation.
8. Any Target-A statement must name the phenotype (fitness) and organism (*E. coli* / *M. smegmatis*) in the same sentence.

**NO-GO** stands for both rifampicin functional substrates, for different reasons: the DMS released the wrong phenotype, and Zhao 2024 released no data at all.

---

## 8. Provenance

| Artifact | Identifier | Checked |
|---|---|---|
| DMS Source Data | `41467_2023_41882_MOESM4_ESM.xlsx`, 499,431 bytes, Springer static | 2026-11-03 |
| DMS Dryad | `10.5061/dryad.n8pk0p30n` | **401 / 403** — token required |
| Zhao 2024 | PMID 38537722 | Europe PMC: not OA, no supplement |
| Reg-Seq repo | `RPGroup-PBoC/RegSeq`, 2,688 files | 2026-11-03 |
| Footprint pilot | 40 sampled files, 6,400 positions | `results/step_10c/pilot_feasibility.json` |
| Binding windows | 1,277 parsed from filenames | `results/step_10c/pilot_feasibility.json` |
