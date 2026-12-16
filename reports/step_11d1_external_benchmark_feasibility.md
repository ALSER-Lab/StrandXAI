# Step 11D.1 — External Biological Benchmark Feasibility Audit

**Dataset.** Donohue et al., *A cis-regulatory lexicon of DNA motif combinations mediating cell-type-specific gene regulation*, **Cell Genomics 2:100191 (Nov 2022)**, DOI `10.1016/j.xgen.2022.100191`, PMC9894309, PMID 36742369, CC BY-NC-ND. Verified against Crossref.
**Artifacts audited.** GEO **GSE188403** (MPRA SubSeries of SuperSeries GSE188405), Cell Genomics supplement mmc1–mmc7, Zenodo `10.5281/zenodo.6981951`, GitHub `mguo123/pan_omics`.
**Scope.** Metadata and provenance only. No training, no inference, no attribution, no hypothesis testing, no sequence design, no manuscript change.
**Compute.** SLURM `614484`, `mi2101x`, 9 s, 0.1×. No GPU. (`devel` was held by an unrelated job under the 1-job-per-user limit.)
**Outputs.** [`results/step_11d1/`](../results/step_11d1/) — `dataset_inventory.csv`, `feasibility_matrix.csv`, `provenance.json`, `motif_recovery.csv`, `audit_report.json`.
**Downloads.** 72 MB under `$WORK/strandxai/step11d1/`, **not committed**. `$WORK` was at 95 % (353 GB free); the 130 MB `GSE188403_RAW.tar` was deliberately not fetched.

---

## 0. Verdict

> # CONDITIONAL GO

**All three essential requirements are satisfied for the same 2,388 genomic instances** — but one of them (motif positions) is satisfied only because this audit *reconstructed* it, and the dataset cannot test the specific claim our synthetic benchmark tests.

The dataset is real, public, checksummed, and far better matched to our question than CAGI5 was. The 2×2 factorial is exactly the joint-feature ground truth we lack. What stops this being a GO is not a defect in the data but three recoverable gaps and one irreducible mismatch:

| | |
|---|---|
| Recoverable | genomic coordinates absent; motif annotations absent (positions derived here); MPRA QC unpublished |
| **Irreducible** | **spacing is never manipulated**, so this cannot test a spacing rule — only functional interaction |

Nothing essential is *irrecoverable*, which is why this is not a NO-GO. But adopting it means testing a **neighbouring** scientific question, and that must be stated in the manuscript rather than glossed.

---

## 1. Our own claims, checked first

The brief asked that the motivating statements be verified against the repository before being used. All three hold; one needs its wording tightened.

| Statement | Verdict | Evidence in `reports/step_06a_matched_xai.md` |
|---|---|---|
| Localization can stay strong despite poor grasp of the rule | **Confirmed** | Model B rejects only **19 %** of incorrectly spaced negatives yet puts **50–88 %** of top-16 attribution on A ∪ B (random 5–11 %); under ISM **85 %** of B's positives have ≥ half of each motif in the top 16 |
| A large spacing gain produces only a modest localization gain | **Confirmed, but understated** | C's **+70 pp** spacing gain yields mean **+4.0 pp [+1.2, +6.4]** (replicate 1); replicate 2 is **+3.6 pp [−1.8, +7.7]**, which **includes zero**; the sign is method-dependent (IG-uniform favours B by −12 pp) |
| Localization alone is insufficient | **Confirmed, and strengthened** | A model-free motif scanner that knows nothing about spacing scores **P@16 = 1.000** |

**Correction to carry forward:** the second statement should read "**no consistent** localization gain", not "a modest improvement". One replicate's interval covers zero and two of six methods point the other way. Writing it as a small positive effect overstates what Step 6A found.

---

## 2. What this dataset actually is

A **lentiviral MPRA** on 135 bp native human sequences. For each DMC (DNA motif combination) the authors took ~10 native genomic instances and built a **complete 2 × 2 factorial** per instance:

| Configuration | Motif A | Motif B |
|---|---|---|
| `A_B` | intact | intact |
| `A_scrB` | intact | scrambled |
| `scrA_B` | scrambled | intact |
| `scrA_scrB` | scrambled | scrambled |

Each cell carries ~10 barcodes. The library was assayed in **6 cell types × 3 biological replicates**, plus one plasmid input library — 19 GEO samples.

**All three claimed design numbers verify exactly** against the artifacts, not against the prose:

| Claim | Observed | Status |
|---|---|---|
| 239 motif combinations | **239** distinct TF pairs; Table S5 has exactly 239 rows | **VERIFIED** |
| Multiple instances per combination | **2,390** instances, 9–10 per combination (median 10) | **VERIFIED** |
| Four experimental configurations | **4**, forming a complete 2×2 | **VERIFIED** |

---

## 3. The three essential requirements, for the *same* instances

This was the brief's most important question.

### A. Authentic genomic context — **PARTIAL**

- **Native sequences: PASS.** All 95,600 DMC oligos carry a 135 bp sequence in Table S1 (`mmc2.xlsx`, sheet `MPRA_oligos`). STAR Methods state extraction from hg19 via the UCSC API.
- **Unambiguous identifiers: PASS.** Row ids parse as `TFpair+sourcecell+instance+config.barcode`. **91,966 of 91,966 measured ids (100 %) match a designed oligo** — zero orphans, zero duplicates on either side. 5,244 designed oligos (5.4 %) were never measured, which is assay dropout, not an identifier defect.
- **Documented motif locations: PARTIAL.** Distributed **nowhere**. But they are *derivable*: differencing the wild-type oligo against its scrambled counterparts localises both motifs. This audit recovered **2,388/2,388** instances, and the recovery passes a non-trivial internal consistency test — the motif-A footprint computed in the B-intact background equals the one computed in the B-scrambled background in **2,388/2,388 cases (100 %)**, and likewise for B. Median spans 20 bp (A) and 19 bp (B); motifs **never overlap** (0/2,388).
- **Traceable provenance: PARTIAL.** No coordinates, no strand, no PWM identity, no pinned motif-scan version. hg19 provenance is asserted in prose and is not machine-checkable.

> **Caveat on the derivation.** The recovered footprint is a **lower bound**: a scramble can leave a base unchanged by chance. In **54 instances (2.3 %)** a scramble altered fewer than 6 positions. Strand and PWM identity are not recoverable at all.

### B. Independent experimental measurements — **PARTIAL**

- **Measured activity: PASS.** Raw MPRA RNA counts, 91,966 × 19.
- **Independence from model/XAI: PASS**, unconditionally. Measured in 2021; no model of any kind is involved in producing them. This is the property CAGI5 also had and the property our synthetic benchmark lacks.
- **Replicate-level information: PASS.** Three biological replicates per cell type as separate GEO samples, plus the input library — so dispersion is estimable and activity can be normalised against the plasmid pool.
- **Reliability metadata: PARTIAL → the weakest link.** Table S2 publishes QC for RNA-seq, ATAC-seq and HiChIP and has **no MPRA sheet at all**. No MPRA read depth, no replicate correlation, no barcode-collapse QC. Computable from the count matrix, but **not published**.

### C. Functional relationship ground truth — **PASS**

The complete 2×2 is present for **2,388 of 2,390 instances** (2 have three configurations). Per instance this yields both features present, each singly disrupted, and both disrupted — so the interaction contrast
`(A_B − A_scrB) − (scrA_B − scrA_scrB)`
separates the joint relationship from the two individual contributions. This is the requirement our synthetic benchmark was built to supply, and here it is experimental.

### Satisfied together?

**Yes — 2,388 instances satisfy A, B and C simultaneously**, with A in the derived sense above. That is the audit's central positive finding.

---

## 4. Availability and provenance

Full inventory with URLs, sizes, SHA-256 and failures: [`dataset_inventory.csv`](../results/step_11d1/dataset_inventory.csv).

**Present and verified**

| Artifact | Size | Granularity |
|---|---|---|
| `GSE188403_count_matrix.csv.gz` | 2,685,693 B | oligo × sample |
| `mmc2.xlsx` Table S1 `MPRA_oligos` | 7,326,315 B | 97,210 oligos **with sequences** |
| `mmc6.xlsx` Table S5 MPRA DMC classes | 18,112 B | **239 rows — one per DMC** |
| Zenodo `pan_omics-publish.zip` | 54,957,353 B | md5 `bc441aef…` **verified** |

**Absent — and this is the recurring pattern**

- The three notebook-referenced files (`count_matrix_df_normlog.csv`, `normlog_vocab_df_coop.csv`, `results_df_piv_match_count.csv`) exist in **none** of GitHub, Zenodo, GEO or the supplement. All three are *derived products* of the public count matrix, so none is blocking.
- **The Zenodo deposit contains no data.** 335 files, 2 CSVs, both external annotations. It is a code snapshot, despite being cited as the data deposit.
- `vocab_instances20_alltissue_df_wseq_rsfilt.csv` and `motif_scan_…on_target_config_cases_df.csv` — written by the authors' own notebooks and carrying coordinates and motif positions respectively — are absent.

**Instance-level or aggregated?** The brief asked this directly. **Aggregated.** Table S5 has **exactly one row per DMC** (239 rows, 239 unique DMCs), giving `consensus_class` and `functional_category` per combination — not per instance. The article text describes Table S5 as including "instances and sequences chosen"; the delivered table contains **neither**. The per-instance information exists only in the raw counts plus the oligo table, which is why the linkage reconstructed here matters. Classes: OR/Redundancy 77, AND/Synergy 53, **other/NA 87**, LEADING/Single-Driver 20, XOR/Buffer 2 — **36 % are unclassified**.

**Retrieval failures, recorded and not circumvented.** PMC's direct supplementary URLs returned HTTP 200 with a 1,816-byte HTML bot-challenge page instead of the files; the NCBI OA service returned 404. The files were obtained from the **documented Europe PMC open-access endpoint** (500 on the first call, 200 on retry — 12,449,616 B, 7 files). No access restriction was bypassed.

---

## 5. Critical statistical audit

### The experimental unit is not the row

| Level | Count | Independent? |
|---|---|---|
| Count-matrix rows | 90,456 DMC rows | **No** |
| Barcodes per instance × configuration | ~10 (mean 9.46, max 10) | **No — technical** |
| Instance × configuration cells | 9,558 | No |
| **Genomic instances** | **2,390 (2,388 complete)** | Clustered |
| **Motif combinations (DMCs)** | **239** | Clustered |
| Distinct TFs within those pairs | **123** | — |
| Assay cell types | 6 | Repeated measures |
| Biological replicates per cell type | 3 | **Yes** |
| Plasmid input library | 1 | — |

**Effective sample size is NOT established, and no number is asserted here.** The upper bound for a combination-level claim is **239**, and the true figure is lower:

- **Pseudoreplication.** 90,456 rows are not 90,456 samples. Barcodes are technical replicates.
- **Dependence between combinations.** The 239 pairs draw on only **123 distinct TFs**, and **71 recur** — SP1 appears in 27 pairs, KLF5 in 24. The 239 are not 239 independent draws.
- **Nesting.** Each DMC maps to **exactly one** source cell type (239/239), so combination and source context are perfectly confounded.
- **Repeated regions.** Each instance is assayed in all 6 cell types; cross-cell-type comparisons are repeated measures on the same DNA.
- **Shared controls.** 890 negative and 720 positive control oligos are shared across every instance and cell type.
- **Missing configurations.** 2 of 2,390 instances.
- **Measurement noise: UNKNOWN.** No MPRA QC is published. **Whether any instance's interaction exceeds noise is undetermined** — the single question a follow-up must answer first.

### Three threats that would invalidate naive use

1. **Circularity.** `consensus_class` and `functional_category` in Table S5 were derived **from these same MPRA counts**. They cannot serve as independent ground truth in a concordance analysis against the same counts. Only the raw interaction contrast is admissible; the class is a derived label.
2. **Selection bias.** The 239 DMCs were curated from 838 extracted DMCs, themselves selected by prior ATAC/HiChIP **co-enrichment** — i.e. selected *for* co-occurrence. Not a random sample of regulatory elements, and the 838 → 239 curation is not fully documented.
3. **Train/evaluation overlap.** These are native human loci in common cell types. Any pretrained genomic DNN (Enformer, Basenji, ResidualBind) saw them during training. This **cannot be ruled out** for a pretrained model; it is avoidable only by training our own model with **DMC-level** splits — instance-level splits would leak, since instances within a DMC share the TF pair.

---

## 6. Scientific compatibility with StrandXAI

| Quantity | Feasible? | Why |
|---|---|---|
| Predictive performance | Yes, once a model exists | 135 bp input, real measured target |
| Attribution localization | **Yes** | Derived footprints in a fixed window; A and B never overlap |
| Experimental functional concordance | **Yes** | Per-instance interaction contrast |
| Joint-feature relationship | **Yes** | This is exactly what the 2×2 measures |
| **Spacing-rule understanding** | **No** | See below |
| Model faithfulness | Orthogonal | Experimental agreement ≠ faithful explanation |
| Causal biological interpretation | No | Episomal lentiviral reporters are not native chromatin |

### The spacing problem — the decisive limitation

The brief warned that interaction feasibility does not imply spacing feasibility. That warning is **exactly right here**.

Native edge-to-edge gaps between the two motifs span **0–107 bp (median 5; 445 instances at 0 bp; 1,785/2,388 under 25 bp)** — a real and well-spread distribution, and it reproduces the paper's own observation about activity below 25 bp.

**But spacing is never manipulated.** The four configurations vary motif *presence*, never motif *position*. No two configurations of an instance differ only in spacing. Any spacing analysis is therefore **observational across instances**, confounded with motif identity, flanking sequence and source cell type.

Our V2-B benchmark does the opposite: it holds motifs fixed and **varies the spacing**, so "correct spacing" is a manipulable causal rule. Donohue et al. cannot reproduce that design. **The dataset tests whether a model captures a joint functional relationship; it does not test whether a model learned a spacing rule.**

### Model assets

**None exist.** Donohue et al. trained no sequence model, and no predictions or attribution maps are deposited. A Step 11D.2 that went as far as modelling would require **model development** — out of scope here, and noted so that it is not discovered later.

---

## 7. Adversarial review

*Reviewing as a skeptic from Genome Biology or a top ML venue.*

**Could this address the reviewer's concern about synthetic XAI validation?** **Partially, and only if described precisely.** The concern is that our ground truth is synthetic and our labels artificial even on real backgrounds. This dataset answers that squarely: native human sequence, real measured activity, labels from a wet-lab perturbation rather than from us. That is a genuine answer. But it answers it **for a different claim** — interaction, not spacing. A reviewer will accept it as external validation of "localization ≠ relational understanding" only if we stop calling it validation of the spacing result.

**Would the evidence support our main contribution?** A reframed version of it. "A model can localize both motifs while failing to capture their joint functional relationship" is testable here. "…while failing to learn the spacing rule" is not.

**What alternative explanations could invalidate it?** (i) MPRA measurement noise swamping interaction — unquantified, since no QC is published; (ii) episomal context, so an interaction absent in the reporter may exist natively and vice versa; (iii) scramble artifacts — a scramble can create a new motif or alter GC content, so `scrA_B` is not a clean knockout; (iv) selection of DMCs for prior co-enrichment, which inflates apparent interaction; (v) train/evaluation overlap for any pretrained model.

**Are the annotations sufficiently independent?** The **measurements** are fully independent of us and of any model. The **classifications** are not independent of the measurements — same data. And the **motif annotations** are not independent of the *design*: we recover them from the scrambles, so we learn where the authors believed the motifs were, not where they independently are. For evaluating attribution localization that is the right target; for a biological claim it is not.

**Would it evaluate the same claim as our synthetic benchmark?** **No.** Same family, different member. Saying otherwise would be the "silent change of question" the brief forbids.

**What stays unvalidated even after success?** Spacing-rule understanding; faithfulness of explanations to the model; causal behaviour in native chromatin; anything about strand symmetry — the MPRA measures one orientation per oligo, so our central strand-equivariance finding gets **no** external check here.

**Could this become another 11C.3?** **A real risk, but materially lower.** 11C.3 failed on n = 15 with one locus controlling the result. Here the design is **within-instance** — each instance is its own control — with ~10 barcodes × 3 replicates behind every cell, and 2,388 instances in 239 clusters. That is a far stronger footing. The genuine risks are different ones: clustering shrinking effective n, 36 % of DMCs unclassified, and interactions possibly sitting below noise. **The honest position is that we do not yet know, and the cheap way to find out is a reliability assessment before any modelling.**

---

## 8. Decision matrix

Machine-readable: [`feasibility_matrix.csv`](../results/step_11d1/feasibility_matrix.csv). **7 PASS / 6 PARTIAL / 2 FAIL.** Every PASS cites an artifact.

| Requirement | Evidence | Availability | Limitation | Verdict |
|---|---|---|---|---|
| Native genomic sequences | 135 bp for all 95,600 DMC oligos (mmc2); hg19 per STAR Methods | Public | No coordinate ties the sequence to the genome | **PASS** |
| Both motif annotations | Recovered by scramble differencing, 2,388/2,388, **100 % internally consistent** | Derivable, not published | Lower bound; 2.3 % weak scrambles; no strand or PWM | **PARTIAL** |
| Experimental activity measurements | 91,966 × 19 raw counts, 6 cell types + input library | Public | Raw only; normalisation must be reimplemented | **PASS** |
| Matched configurations | Complete 2×2 for 2,388/2,390 | Public | 2 instances incomplete | **PASS** |
| Instance-level identifiers | **100 %** linkage, 0 orphans, 0 duplicates | Public | 5.4 % designed oligos never measured (dropout) | **PASS** |
| Biological replicates | 3 per cell type + input library; ~10 barcodes | Public | Barcodes technical, not biological | **PASS** |
| Independent evaluation units | 2,388 instances in 239 DMCs over 123 TFs, 71 reused | Public | Effective n far below 239; no defensible number yet | **PARTIAL** |
| Experimental reliability | Replicate counts permit dispersion estimates | Computable, not published | **Table S2 has no MPRA sheet** | **PARTIAL** |
| Attribution localization compatibility | Footprints in a fixed 135 bp window; 0 overlaps | Derivable | Targets derived, not authoritative | **PASS** |
| Functional relationship evaluation | Per-instance interaction contrast on 2,388 | Public | Interaction vs noise undetermined; 87/239 unclassified | **PASS** |
| **Spacing-rule evaluation** | Native gaps 0–107 bp, median 5 | **Observational only** | **Spacing never manipulated; fully confounded** | **FAIL** |
| Public reproducibility | Counts, sequences, classes all public and checksummed | Public | 3 referenced files absent everywhere (all derived) | **PARTIAL** |
| Statistical feasibility | Within-instance factorial, far stronger than 11C.3 | Public | Clustering, selection, 36 % unclassified | **PARTIAL** |
| Relevance to StrandXAI's primary claim | Real joint-feature ground truth on native sequence | Public | Tests interaction, **not spacing** | **PARTIAL** |
| **Compatible model / published predictions** | **None — no model, no predictions, no maps** | **Absent** | Modelling would be required; pretrained models carry overlap | **FAIL** |

---

## 9. Final recommendation

> # CONDITIONAL GO

**Why not GO.** Four things are missing or unverifiable: genomic coordinates; motif annotations (positions derived, strand and PWM unavailable); MPRA reliability metadata; and any compatible model or published prediction. And one limitation is not recoverable at all — spacing cannot be tested causally.

**Why not NO-GO.** All three essential requirements hold for the **same 2,388 instances**; linkage is **perfect**; the 2×2 factorial is precisely the joint-relationship ground truth our synthetic benchmark was built to approximate; and **nothing essential is irrecoverable**.

### Exact missing artifacts, and whether contacting the authors would resolve them

| Missing | Authors hold it? | Contact resolves? | Resolvable **without** contact? |
|---|---|---|---|
| Genomic coordinates per instance (hg19) | Yes — `vocab_instances20_alltissue_df_wseq_rsfilt.csv` | **Yes** | **Yes** — re-align the 2,388 public wild-type sequences to hg19 |
| Motif positions / strand / PWM | Yes — `motif_scan_…on_target_config_cases_df.csv` | **Yes** | Positions **yes** (done, 100 % consistent); strand and PWM **no** |
| MPRA sequencing QC | Presumably | Yes | **Yes** — compute from the published replicates |
| The three notebook-referenced CSVs | Yes | Yes | **Yes** — all derived from the public count matrix; not blocking |

Contacting the authors is **worthwhile but not blocking**. The one thing contact uniquely buys is **motif strand and PWM identity**, which differencing cannot recover.

### Is Step 11D.2 justified?

**Yes — but strictly as an experimental reliability assessment, before any modelling.** That matches the brief's own definition of what a GO must support. It should answer, using only the public count matrix:

1. What is MPRA measurement reliability here — replicate correlation, barcode dispersion, input-library normalisation? (Unpublished; computable.)
2. For how many of the 2,388 instances is the **interaction contrast distinguishable from noise**? This is the gating question. If the answer is "few", the direction closes cheaply, exactly as GB1 and read-mapping did.
3. What is the effective sample size under the real variance components, with DMC and TF clustering?

**Do not** begin model development, attribution, or any concordance analysis until (2) returns a usable number. And **do not** reuse `consensus_class` as ground truth against the same counts — that is circular.

### Standing conditions on any use of this dataset

- Describe it as testing **functional interaction**, never spacing sensitivity.
- Never cite the Table S5 classes as independent validation of a model trained or evaluated on the same counts.
- Report the recovered motif positions as **derived with a stated 2.3 % weak-scramble caveat**, not as published annotations.
- State that the 239 DMCs were **selected for prior co-enrichment** and are not a random sample.
- If any pretrained genomic DNN is used, state that **train/evaluation overlap cannot be excluded**.
- Nothing here provides any external check on our **strand-equivariance** finding.

---

*This work was supported in part by Advanced Micro Devices, Inc. under the AMD University Program's AI & HPC Cluster.*
