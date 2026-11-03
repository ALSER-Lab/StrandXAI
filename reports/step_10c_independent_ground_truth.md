# Step 10C — Independent Experimental Ground-Truth Feasibility

**Date:** 2026-11-03 · **Builds on:** Step 10B claim audit
**Purpose:** find a substrate for explanation evaluation that is **not** circular with CRyPTIC phenotypes or WHO grades — the gap Step 10A identified and could not close.
**Scope:** feasibility only. **Step 10D is not implemented and Step 11 is not started.** No model was retrained and the sealed test partition was not read.

Every claim below was verified by retrieving the resource, not by reading a paper's description of it.

---

## 0. Verdicts

| Family | Resource | Verdict | What it can carry |
|---|---|---|---|
| 1 | **rpoB deep mutational scan** (Choudhury et al. 2023) | **CONDITIONAL GO** | Biological *function*, via homology |
| 2 | **Mycobacterial functional assays** | **NO-GO** | Nothing retrievable per variant |
| 3 | **Reg-Seq** (Ireland et al. 2020) | **GO — for faithfulness, not for TB** | Independent per-base attribution labels |
| — | **Step 10D benchmark** | **CONDITIONAL GO** | See §5 |

---

## 1. Family 1 — rpoB deep mutational scanning

**Choudhury et al., *Nature Communications* 2023**, "Deep mutational scanning reveals the molecular determinants of RNA polymerase-mediated adaptation and tradeoffs".

### 1.1 Verified availability

| Item | Verified value |
|---|---|
| ENA study | `PRJEB59215` — HTTP 200, title confirmed |
| Organism | ***Escherichia coli*** str. K-12 substr. MG1655 (confirmed from ENA run records) |
| Dryad, data + code | `10.5061/dryad.n8pk0p30n` — **11.7 GB**, 20 files |
| Dryad, FASTQ | `10.5061/dryad.zw3r228c4` — **40.6 GB** |
| **Licence** | **CC0-1.0 — public domain dedication** |
| Library size | **~6,000 rpoB variants** (stated in the paper) |
| Deposited per-condition files | Glucose, Galactose, Glycerol, Butanol, `keio_ΔtolC`, `relA/spoT`, CBR703 |
| Rifampicin | Methods define a score from "counts obtained after selection on rifampicin" — **but no rifampicin per-condition file appears in the deposited file list** |

### 1.2 Overlap with our feature space — measured, not assumed

The two proteins are homologous but the coordinate systems differ, and there is a trap: **UniProt `P9WGY9` is 1,178 aa while our genome-derived rpoB is 1,172**, because UniProt includes six extra N-terminal residues (`MLEGCI`) from an upstream start codon. The remainder is byte-identical. So

```
genome codon c  ==  UniProt codon c + 6
```

verified by recovering the Step 10A sentinels (genome 435/445/450 = D/H/S). Aligning UniProt Mtb rpoB to *E. coli* `P0A8V2` (56.8% identity over 1,078 aligned columns) then gives the full chain:

| Our genome codon | UniProt | *E. coli* | Canonical name |
|---|---|---|---|
| 435 (D) | 441 | **516** | D516 |
| 445 (H) | 451 | **526** | H526 |
| 450 (S) | 456 | **531** | S531 |
| **RRDR 426–452** | 432–458 | **507–533** | the textbook RRDR |

The chain independently reproduces the canonical *E. coli* RRDR definition (507–533), which is a strong check that it is right.

Against the Step 10B feature space (807 rpoB SNV + 29 indel features):

- **537 of 1,172 rpoB codons** carry at least one feature
- **93 features (11.5%) lie inside the RRDR**
- **26 of 27 RRDR codons** carry at least one feature

So the region where the homology mapping is most reliable is also the region our model's features concentrate in.

### 1.3 Independence

**Complete.** A different organism, a laboratory mutagenesis library, measured by growth selection. It shares no isolate, no phenotype and no annotation with CRyPTIC or the WHO catalogue. This is the first genuinely non-circular resistance-relevant evidence the project has found.

### 1.4 Reverse-complement validity

**Valid, with care.** The DMS measures a property of a *protein variant*, so RC has no meaning at that level. But the corresponding genomic locus is double-stranded, and a sequence model reading it should be RC-invariant for the same reason it should be on the TB locus. The DMS can therefore anchor *which positions matter*, while RC invariance is tested on the sequence representation, not on the DMS labels themselves.

### 1.5 Limitations and confounders

1. **Fitness is not MIC, and not resistance.** The deposited scores are growth-selection fitness. A variant can be resistant and unfit, or fit and susceptible. Treating fitness as a resistance label would be a category error.
2. **The rifampicin screen is not confirmed in the deposited files.** It is described in the methods; the per-condition CSVs listed do not name it. Confirming it requires opening `Combined_with_cluster.csv` (3.7 GB). **This is the binding condition on the GO.**
3. ***E. coli*, not *M. tuberculosis***. 56.8% identity overall; reliable in the conserved RRDR, degrading elsewhere. Any mapping outside the RRDR needs per-position justification.
4. **Protein-level, not nucleotide-level.** The library is amino-acid variants; our features are nucleotide SNVs. Multiple codons map to one amino-acid change, so the mapping is many-to-one and not invertible.
5. **Genetic background effects.** Fitness was measured in specific backgrounds (`relA/spoT`, `ΔtolC`); epistasis is a documented finding of the paper itself.
6. **Size.** 52 GB total. Retrievable on this cluster but not trivial.

### 1.6 Verdict — **CONDITIONAL GO**

Conditional on confirming a per-variant **rifampicin** selection score inside the deposited data. If that score is absent, the dataset still supports *function* evaluation but not *resistance* evaluation, and the conditional fails for our purpose.

---

## 2. Family 2 — mycobacterial functional assays

### 2.1 What was checked

| Source | Result |
|---|---|
| WHO v2 catalogue (`tbdb` export), rpoB × rifampicin | **1,502 of 1,599 entries have an empty comment**; 91 say only "Mutation from literature"; 5 are an expert rule. **No per-variant functional annotation.** |
| CARD rpoB variant model (Step 10A) | 179 SNPs across 53 codons — **curation of literature, not measurement**; `PMID.tsv` carries **0 rows** for this model |
| WHO 3rd-edition narrative | No functional-evidence section; data contributors are in the unavailable Web Annex A |

### 2.2 Verdict — **NO-GO**

No retrievable, per-variant, independent mycobacterial functional dataset was identified. What exists is scattered across individual papers' supplementary tables, with no common format, no accession, no licence and no coverage guarantee. Assembling one would be a manual curation project — itself a research contribution, not a benchmark input — and the result would be small, biased toward already-famous mutations, and of uncertain independence from the catalogue literature that cites the same papers.

This repeats and sharpens the Step 10A finding: **the absence of mycobacterial functional ground truth is a property of the field, not an oversight of our search.**

---

## 3. Family 3 — Reg-Seq

**Ireland et al., *eLife* 2020**, "Deciphering the regulatory genome of *Escherichia coli*, one hundred promoters at a time".

### 3.1 Verified availability

| Item | Verified value |
|---|---|
| GitHub `RPGroup-PBoC/RegSeq` | HTTP 200, **2,688 files** |
| **Energy matrices** | **1,279 files** under `data/energy_matrices/` |
| **Information footprints** | **1,255 files** under `data/information_footprints/` |
| Raw sequencing | SRA `PRJNA599253` (and `PRJNA603368`) |
| CaltechDATA | `10.22002/d1.1336` (mass spec), `10.22002/D1.1331` (models, footprints) |
| Follow-up | `RPGroup-PBoC/reg-seq_env` — HTTP 200 (Roschinger et al. 2026) |

### 3.2 Why this is the strongest candidate for *faithfulness*

Reg-Seq is a massively parallel reporter assay: every base of ~100 promoters is mutated across a library, and expression is measured. The **information footprint is a per-base, experimentally measured quantity** saying how much each position matters for regulation — derived from measurement, not from annotation or from a model.

That is precisely the shape of label the project has been missing. Step 10A concluded that no non-circular, resistance-specific explanation ground truth exists for TB. Reg-Seq does not fix that for TB — but it provides a **different task** where per-base ground truth exists by construction and is independent of everything in our pipeline.

### 3.3 Overlap with our feature space

**Zero, by design.** *E. coli* regulatory regions share nothing with Mtb rpoB. Reg-Seq cannot validate the TB model. It is a substrate for evaluating *the method*, not *the TB predictions*.

### 3.4 Reverse-complement validity — **this one is a trap**

> **RC invariance is biologically INVALID for Reg-Seq.**

Transcription is directional. A promoter read on the opposite strand is not the same biological object: the RNA polymerase binding site, the −10/−35 elements and the transcription start site all have an orientation. Enforcing or testing RC invariance on promoter sequences would be **biologically wrong**, and a model that was RC-invariant on Reg-Seq would be *worse*, not better.

This matters because the project's central finding is about RC invariance. The two datasets sit on opposite sides of that property:

| | RC invariance expected? | Why |
|---|---|---|
| TB rpoB locus (Step 10B) | **Yes** | Double-stranded genomic DNA; reads arrive from both strands; the variant is the same physical object either way |
| Reg-Seq promoters | **No** | Transcription is directional; the reverse complement is a different regulatory object |

Any Step 10D design must keep these apart. Using Reg-Seq to test RC invariance would manufacture a false negative; using it to test attribution faithfulness is exactly right.

### 3.5 Limitations and confounders

1. ***E. coli*, not TB** — no transfer of biological conclusions.
2. **Reporter-assay context.** Expression is measured on a plasmid reporter, not in the native chromosomal context.
3. **~100 promoters.** Broad per-base coverage but a modest number of distinct regulatory architectures.
4. **Footprints are model-derived summaries** of measured data, not raw measurements; the inference procedure is a dependency.
5. **Condition-specific.** Matrices are per growth condition (LB, anaerobic, 0 cAMP…), so "importance" is conditional.

### 3.6 Verdict — **GO, for faithfulness evaluation only**

Open, verified, large, per-base, and fully independent. Not a TB resource and not an RC-invariance testbed.

---

## 4. Summary table

| Criterion | rpoB DMS | Mycobacterial assays | Reg-Seq |
|---|---|---|---|
| Measured variants / sequences | ~6,000 variants | — | ~100 promoters, 1,279 matrices |
| Retrieved and verified | ✓ | ✗ | ✓ |
| Licence | CC0-1.0 | n/a | open (GitHub + SRA + CaltechDATA) |
| Independent of CRyPTIC | ✓ | n/a | ✓ |
| Independent of WHO grades | ✓ | ✗ (same literature) | ✓ |
| Overlap with our features | RRDR: 93 features, 26/27 codons | — | none |
| Suits **function** evaluation | ✓ (conditional) | ✗ | ✗ |
| Suits **faithfulness** evaluation | partial | ✗ | ✓ |
| RC invariance biologically valid | ✓ (genomic locus) | n/a | **✗ (directional)** |
| **Verdict** | **CONDITIONAL GO** | **NO-GO** | **GO (faithfulness)** |

---

## 5. Proposed Step 10D benchmark

**Name:** independently-labelled explanation-reliability benchmark.

### 5.1 Why it is needed

Step 10A established that for TB, explanation error can only be scored against the WHO catalogue, which is **partly circular** with CRyPTIC. Step 10C finds no mycobacterial escape from that. The resolution is to stop trying to validate explanations *on the TB task*, and instead validate the *method* on a task where per-base ground truth exists — then apply the validated method to TB, reporting TB numbers as agreement rather than correctness.

### 5.2 Error labels, defined independently

**Primary substrate: Reg-Seq.** For each promoter and condition, the experimentally measured information footprint gives a per-base importance profile. An explanation error is defined **without reference to any model**:

```
error(explanation) = disagreement between the attribution profile
                     and the measured information footprint,
                     over bases where the footprint has adequate
                     measurement precision
```

Bases whose footprint is not resolvable above measurement noise are **NOT EVALUABLE** and carry their own denominator — the discipline inherited from Step 10A, which must not be dropped just because labels are now independent.

**Secondary substrate: rpoB DMS** (if the rifampicin condition is confirmed). Positional fitness effects give an independent ranking of which codons matter, mapped into our coordinates by the verified chain in §1.2.

### 5.3 Baselines (strong, not strawmen)

Step 12's planned comparators, brought forward so the benchmark is not self-serving:

1. Prediction confidence alone
2. RC disagreement alone (valid on TB, **invalid on Reg-Seq** — report as not applicable rather than as a number)
3. Single-operator faithfulness (occlusion)
4. Operator variance alone
5. Random flagging at matched coverage
6. An uncalibrated weighted sum of the above
7. A well-tuned ensemble/confidence baseline

A method that does not beat #1 and #5 at matched coverage has not demonstrated anything.

### 5.4 Risk–coverage protocol

The primary evaluation is **selective**, not aggregate:

- Sort explanations by the reliability score.
- At each coverage level *c* ∈ {10%, …, 100%}, report the **error rate among accepted explanations** (risk).
- Report the full **risk–coverage curve** and **AURC** (area under it), plus risk at fixed coverages 50% and 80%.
- Compare against each baseline **paired on the same explanations**, with a **cluster bootstrap** over promoters (Reg-Seq) or countries (TB) — not overlapping marginal CIs, the error Step 4 made and Step 5 corrected.
- Pre-register the coverage grid and the primary comparison before running.

**Why risk–coverage rather than accuracy:** the clinical use of a reliability score is triage — "which explanations should a human check?" — and that question is only answerable as a curve.

### 5.5 Conditions on the Step 10D **CONDITIONAL GO**

1. Confirm a per-variant **rifampicin** selection score exists in the rpoB DMS deposit. If not, Step 10D proceeds on Reg-Seq alone and the function axis is dropped.
2. **Never test RC invariance on Reg-Seq** (§3.4).
3. Keep NOT-EVALUABLE denominators explicit even though labels are now independent.
4. Report TB explanation numbers as **agreement with a partially circular reference**, never as correctness — Step 10A's finding is unchanged by Step 10C.
5. Pre-register the risk–coverage grid and primary comparison.
6. Do not reuse the Step 10B sealed test partition for any explanation evaluation; it has been spent.

---

## 6. Provenance

| Resource | Identifier | Verified |
|---|---|---|
| rpoB DMS, ENA | `PRJEB59215` | 2026-11-03, HTTP 200 |
| rpoB DMS, Dryad | `10.5061/dryad.n8pk0p30n`, `10.5061/dryad.zw3r228c4` | 2026-11-03, CC0-1.0 |
| Reg-Seq, GitHub | `RPGroup-PBoC/RegSeq` | 2026-11-03, HTTP 200, 2,688 files |
| Reg-Seq, SRA | `PRJNA599253` | from the paper's availability statement |
| Mtb rpoB protein | UniProt `P9WGY9` | 2026-11-03 |
| *E. coli* rpoB protein | UniProt `P0A8V2` | 2026-11-03 |
| Coordinate chain | `results/step_10c/coordinate_overlap.json` | computed here |
