# Step 10A — Genomic Data Preparation and Leakage Validation

**Date:** 2026-11-01 · **Phase:** A of Step 10 · **Status:** complete
**Compute:** SLURM job `493254`, partition `mi2101x` (1× MI210, 0.1× charge), CPU-only, QOS `alloc_malser_04012026_03312027`
**Scope:** data preparation, clonality audit, representation construction and evidence framing. **No model was trained**, no StrandGuard code was written, and the sequestered test partition's labels were never used for any decision.

---

## 0. What this step settles, and what it does not

| | |
|---|---|
| **Settles** | The cohort reproduces Step 9A exactly (28,824 / 16 sites / 15 countries) from Release 3 phenotypes. rpoB coordinates are validated against the reference by translation. Clonality is measured, not assumed. The WHO 2nd edition is frozen and version-pinned. |
| **Does not settle** | Whether a model can predict resistance without lineage/site shortcuts (Phase B). Whether explanations are biologically correct — no non-circular, resistance-specific ground truth exists (§5). |

---

## 1. Task 1 — Release 3 cohort

Release 3 v3.4.1 files were downloaded to `$WORK`, never to the repository, and recorded with SHA-256 in `results/step_10a/cohort_summary.json`.

| File | Bytes |
|---|---|
| `VARIANTS.parquet` | 1,290,915,338 |
| `EFFECTS.parquet` | 5,871,434 |
| `NC_000962.3.fasta` | 4,474,618 |
| `GENOMES.parquet`, `DST_MEASUREMENTS.parquet`, `SITES.csv.gz` | (Step 9A cache, re-hashed) |

### 1.1 The cohort reproduces exactly

Rebuilt from **Release 3 phenotype definitions only**; Release 1 labels are not read anywhere in the code.

| | Step 9A target | Step 10A rebuild |
|---|---|---|
| Isolates | 28,824 | **28,824** |
| Sites | 16 | **16** |
| Countries | 15 | **15** |
| Resistant / susceptible | — | 9,145 / 19,679 |
| Prevalence | — | 0.3173 |
| Test partition | 8,051 (prev 0.392) | **8,051** (3,156 R, prev 0.392) |
| Development partition | 20,773 (prev 0.288) | **20,773** (5,989 R, prev 0.2883) |

Every excluded isolate is accounted for:

| Stage | Dropped |
|---|---|
| RIF DST rows scanned | 70,175 |
| Isolates with any RIF DST | 60,235 |
| → with a usable (R/S, HIGH/MEDIUM) measurement | 58,866 |
| discordant repeat measurements | −430 |
| no genome record | −10,355 |
| pooled `ENA` label / `site.00` "Not CRyPTIC" | −16,696 / −1,569 |
| second isolate from the same subject | −593 |
| site below the 250-isolate floor | −399 |
| **Eligible cohort** | **28,824** |

### 1.2 Phenotype and genome identifiers are consistent

- All 54,057 `GENOMES` and 65,816 `DST_MEASUREMENTS` identifiers parse under the single Release 3 schema `site.NN.subj.X.lab.Y.iso.N`.
- The cohort is a strict subset of **both** tables.
- 11,921 DST identifiers have no genome record and 162 genomes have no DST measurement; neither group can enter a supervised cohort, and both are excluded by rule rather than by accident.
- 7,119 cohort isolates carry repeat RIF measurements (6,692 with two, 427 with three). All are concordant: discordant isolates were dropped earlier.

### 1.3 Genome quality

Median TB coverage 99.31% (p05 97.99%, minimum 59.79%); median depth 94.7× (p05 30.5×, minimum 2.2×). The low-depth tail is handled at the *position* level rather than by discarding isolates: any base with coverage < 10 is treated as uncallable.

### 1.4 Missing genotypes, uncertain calls and heteroresistance

Across the 43,814,354 variant rows belonging to cohort isolates:

| Row class | Count | Share | Handling |
|---|---|---|---|
| Clean homozygous SNP | 32,597,296 | 74.4% | used |
| Heteroresistant (`IS_MINOR`, `pos ref>z`) | 4,719,215 | 10.8% | **excluded**, position marked uncallable |
| Uncallable (`IS_NULL`, `pos ref>x`) | 3,218,343 | 7.3% | **excluded**, never read as reference |
| Indel | 3,279,458 | 7.5% | excluded from SNP distance, carried as features |
| Dropped: coverage < 10 | 716,028 | | position marked uncallable |
| Dropped: PE/PPE repeat family | 3,746,833 | | excluded from the callable core |
| Unclassified | 42 | 0.0001% | reported, not silently absorbed |

235 of the 28,824 isolates have no variant rows at all and are treated as reference across every listed position.

### 1.5 A composition issue Phase B must handle

The cohort contains **293 isolates (1.02%) that are not *M. tuberculosis*** but other MTBC members, including **80 *M. bovis* BCG vaccine strains**:

| Species | n | RIF prevalence |
|---|---|---|
| *M. tuberculosis* | 28,531 | 0.3204 |
| *M. bovis* | 115 | 0.0087 |
| *M. bovis* subsp. BCG | 80 | 0.0125 |
| *M. africanum* | 44 | 0.0455 |
| *M. orygis* | 43 | 0.0000 |
| *M. caprae* / *microti* / *canettii* | 11 | 0.0000 |

Species is near-deterministic of susceptibility in this subgroup (4 resistant of 293, 1.4%, against 32.0% in *M. tuberculosis*) and is genomically obvious. A model can score on these isolates by recognising the species — true, but trivial. They are **not** removed here, because the cohort was prespecified at Step 9A and changing it post hoc is exactly the discretion this project avoids. Instead, Phase B must report performance **with and without** the 293 as a prespecified sensitivity analysis, and must not report an aggregate number alone.

---

## 2. Task 2 — Genomic clonality audit

### 2.1 A blocking assumption that had to be abandoned

The audit was first built on **sublineage blocking**: compare isolates only within a sublineage, on the reasoning that different sublineages differ by far more than any clonal threshold. The validation written to test that assumption **refuted it**, and the job failed on its own test rather than reporting a comfortable number.

Sublineage labels are **hierarchical**. An isolate called at a parent level (`lineage2.2`) and a near-identical one called at a child level (`lineage2.2.7`) land in different blocks:

- **8,661 isolates (30.05%)** carry a parent-level label; a further 333 carry ambiguous slash labels such as `lineage2.2.10/lineage4.10`.
- On a 3,000-isolate subsample, pairs within 5 SNPs that **crossed** blocks (649) *outnumbered* those within blocks (172), and the minimum cross-block distance was **0** — identical genomes with different labels.
- Measured against the final exact search: blocking would have missed **55,561 of 149,451 close pairs — 37.2%**.

Blocking was therefore *under-counting* clonality, the one direction a leakage audit must never err in. Rather than substitute another heuristic, blocking was removed entirely.

### 2.2 The search is exact, not approximate

Every one of the **415,397,076** pairs was compared. The dense matrix is never materialised: pairs are streamed and only close ones retained, so the memory objection to all-pairs does not apply. Affordability comes from an early exit that is a **provable bound**, not a heuristic:

```
d(a,b)  ≥  |A xor B| − |skip_a| − |skip_b|
```

Masking can only remove differences, and a multi-allelic position can only merge two symmetric-difference entries into one, so the right-hand side can never exceed the true distance. A pair failing it cannot be within the threshold, so **nothing close is ever discarded**. The implementation is verified against brute force on synthetic data (identical pair sets) and the bound is property-tested.

- 342,403,405 pairs (82.4%) discarded by the bound; 72,993,671 fully evaluated
- Runtime 589 min single-core on `mi2101x`, ≈1 node-hour at 0.1× charge

### 2.3 Distance definition

Core-genome SNP differences over positions callable in **both** isolates. Coverage < 10 → uncallable. `IS_NULL` → uncallable, **never read as a reference allele**. `IS_MINOR` (heteroresistance) → excluded, neither reference nor alternate. Indels excluded and counted. PE/PPE repeat families excluded. Multi-allelic positions count once. Absence of a row is a called reference base — justified because the release emits a row for every non-reference *and* every uncallable position, which the run-time audit confirms (42 unclassified rows of 43.8M).

### 2.4 A validity floor, because "identical" and "no data" are not the same

Of the 149,451 raw close pairs, **41,341 had zero comparable positions** and 49,541 fewer than 100, arising from **495 isolates with almost no usable variant calls**. For those the search cannot distinguish an identical genome from absent data, and counting them would have **invented** leakage. A prespecified floor of **100 comparable positions** is applied; 99,910 pairs (66.9%) are retained.

### 2.5 Clonality, after validity filtering

| Threshold | Valid pairs | Clusters | Largest | Median | Spanning sites | Spanning countries | **Spanning partitions** | Isolates affected |
|---|---|---|---|---|---|---|---|---|
| ≤5 SNPs | 10,638 | 1,370 | 372 | 2 | — | — | **244** | 967 |
| **≤12 (primary)** | **40,724** | **2,164** | **2,284** | **2** | 398 | 389 | **300** | **3,085** |
| ≤20 SNPs | 99,910 | 2,513 | 4,693 | 2 | 549 | 525 | **370** | 6,101 |

Every multi-isolate cluster spans **subjects** — expected, since the cohort is already deduplicated to one isolate per subject. Clusters spanning **sites** and **countries** are numerous (398 and 389 at the primary threshold), so geographic separation does not imply genomic independence.

> **Single-linkage chaining caveat.** The median cluster holds 2 isolates, but the largest at ≤12 SNPs holds **2,284 spanning 14 countries**, and at ≤20 SNPs **4,693**. A clonal outbreak does not span 14 countries: these are chained components (A–B and B–C merge even when A and C are distant), not clonal groups. They are reported as such and are the reason the recommended correction below operates on **pairs**, not clusters.

### 2.6 Cross-partition leakage exists

At the primary threshold, **474 test isolates (5.9% of the sequestered test set) have at least one development isolate within 12 SNPs**, across 2,053 valid cross-partition pairs. Country-level separation did **not** prevent clonal leakage — which is exactly why this audit was a prerequisite and not a formality.

### 2.7 Proposed correction — deterministic and phenotype-blind

**Rule:** drop every *development* isolate that lies within the threshold of any *test* isolate, judged on valid pairs only. The sequestered test countries are preserved in full. The rule reads only cluster-free pair distances and partition labels; **the resistance phenotype is never consulted**.

| Threshold | Pair-level drop (recommended) | Cluster-level alternative | Test preserved |
|---|---|---|---|
| ≤5 | 359 (1.24%) | 673 | ✓ |
| **≤12** | **912 (3.16%)** | 2,180 | ✓ |
| ≤20 | 1,596 (5.54%) | 4,417 | ✓ |

Pair-level is preferred because the cluster-level rule inherits the chaining artifact: the single 2,284-isolate component alone drives ~80% of its removals.

**Cohort after the recommended correction at ≤12 SNPs:**

| Partition | Before | After |
|---|---|---|
| All | 28,824 (prev 0.3173) | **27,912** (prev 0.3090) |
| Development | 20,773 (prev 0.2883) | **19,861** (prev 0.2754) |
| Test | 8,051 (prev 0.3920) | **8,051 (prev 0.3920) — unchanged** |

No test predictions were inspected and no test label influenced any decision in this step.

---

---

## 3. Task 3 — Input representations

### 3.1 Coordinate validation (the part that could have been silently wrong)

rpoB is taken from RefSeq `GCF_000195955.2_ASM19595v2` as **`Rv0667`, `NC_000962.3`:759,807–763,325, forward strand**, and then *checked against the reference sequence itself*:

| Check | Result |
|---|---|
| Length a whole number of codons | 3,519 bp = 1,173 codons ✓ |
| Start codon | `TTG` (valid MTBC start) ✓ |
| Stop codon | `TAA` ✓ |
| Internal stop codons | 0 ✓ |
| Codon 435 | **D** (aspartate) ✓ |
| Codon 445 | **H** (histidine) ✓ |
| Codon 450 | **S** (serine) ✓ |

The three sentinel codons are the ones the WHO catalogue names most often for rifampicin (D435V, H445Y, S450L). Their identities matching ties the annotation, the reference and the catalogue's codon numbering together, so an off-by-one or a frame error cannot pass unnoticed. Codon 450 maps to genomic 761,154–761,156, and the catalogue's independent nucleotide notation `c.1349C>T` maps to 761,155 — inside that codon. Two notations, one answer.

### 3.2 Prespecified control regions

Chosen by a deterministic, phenotype-blind rule: forward-strand CDS, length within ±20% of rpoB, **absent from the WHO v2 catalogue for every drug**, not PE/PPE, a valid ORF — then the candidate closest in GC content to rpoB (0.6434).

| Role | Gene | Locus | Span | Length | GC |
|---|---|---|---|---|---|
| target | rpoB | Rv0667 | 759,807–763,325 | 3,519 | 0.6434 |
| control (primary) | dnaE1 | Rv1547 | 1,747,694–1,751,248 | 3,555 | 0.6416 |
| control (secondary) | narG | Rv1161 | 1,287,328–1,291,026 | 3,699 | 0.6456 |

A second control is declared up front so the negative-control result does not rest on one region.

### 3.3 A. Variant representation

Three-state encoding, **missingness explicit**: `0` reference, `1` alternate, `2` missing. Collapsing missing into reference would manufacture confident reference calls out of absent data — the specific error Task 2 forbids — so it is a distinct state the model must see.

Feature blocks: rpoB, `dnaE1`, `narG`, and a genome-wide baseline of variants at ≥1% cohort frequency. The baseline is defined by **frequency, never by phenotype**, so the feature space cannot encode the label.

### 3.4 B. Sequence representation

Each isolate's rpoB sequence is rebuilt from the verified reference plus its own calls, in forward and reverse-complement orientation. Substitutions are applied in place; uncallable and heteroresistant positions become `N`.

The reconstruction is **coordinate-anchored**: the region stays 3,519 bp, so position *i* always means the same genomic base. That is what makes reverse-complement attribution alignment well defined — the property Steps 3–8 depend on. The cost, stated plainly: indels are not represented as length changes and are carried as separate variant features instead. An indel-aware representation would break the fixed coordinate mapping, and that trade was made deliberately.

Reverse-complement checks: double-RC is the identity, length is preserved, and the index map `i ↦ L−1−i` is an involution.

### 3.5 The strand caveat, stated before anyone can misread it

> Reverse-complement agreement is a meaningful test for the **sequence** model, where the input genuinely changes under the transformation. It is close to **vacuous** for an orientation-normalised **variant matrix**, whose features are defined on the forward reference regardless of which strand a read came from — an "RC transformation" of that matrix is the identity unless the encoding is itself strand-aware.

The two representations are therefore not interchangeable for the strand question. Phase B must not report an RC-agreement number from the variant model as though it were comparable to the sequence model's, and the project's headline strand finding can only be tested on the latter.

---

## 4. Task 4 — Biological evidence and explanation evaluation

Full plan: [`results/step_10a/explanation_evidence_plan.md`](../results/step_10a/explanation_evidence_plan.md). Summary of what was established:

**Frozen annotation.** `WHO-UCN-GTB-PCI-2023.5`, catalogue version **2.0** (2nd edition). Independently confirmed: `EFFECTS.parquet` in Release 3 ships exactly this catalogue name and version, so the release's own annotations and our frozen copy agree. The 3rd edition remains uncitable for specific grades — Web Annex B still 404s.

**rpoB × rifampicin, mapped to genomic coordinates:**

| Bucket | Entries |
|---|---|
| `GRADED_ASSOCIATED` | 141 |
| `GRADED_NOT_ASSOCIATED` | 559 |
| `NOT_EVALUABLE` (825 Uncertain + 74 ungraded) | **899 — 56.2%** |

1,485 of 1,599 entries map to coordinates; 114 complex `delins` forms are reported unmapped rather than forced.

**Independent evidence — what actually exists.** Three axes, kept separate:

| Axis | Independent population? | Functional? | Retrieved |
|---|---|---|---|
| WHO v2 | **No** (CRyPTIC embedded) | No | 1,599 entries |
| CARD rpoB model | Partly; overlap unquantified | No | 179 SNPs / 53 codons |
| PDB **5UHB** rifampicin contacts | **Yes** (crystallography) | **Yes** | 20 residues @ 4.5 Å |

**The axes disagree, and that is the result.** Only **8 of 26** WHO-associated codons are rifampicin contacts. **S450 lies 7.49 Å from the drug and H445 11.70 Å** — the two commonest resistance codons are not contacts, while D435 is (3.32 Å). CARD is a strict *superset* of the WHO-associated codons (26/26), so it is broader curation, not independent confirmation.

> **Therefore structural contact cannot be the explanation-error target.** Using it would score a model attributing resistance to S450 or H445 — the most important explanation it could give — as *wrong*. The structural axis is independent context and a region definition, not a resistance ground truth.

**Conclusion: no non-circular, resistance-specific explanation ground truth is available.** Category 3 (causality) is reported as **NOT MEASURABLE** rather than approximated. The feasible design reports *agreement with a partially circular reference*, always beside its `NOT_EVALUABLE` denominator, plus the independent control-region and counterfactual axes.

**The four categories** — association, model reliance, causality, explanation reliability — are kept separate, with the named failure mode for each collapse documented in the plan.

---

## 5. Task 5 — Readiness decision

### 5.1 Final counts

| | Isolates | Resistant | Susceptible | Prevalence |
|---|---|---|---|---|
| Eligible cohort (Step 9A rule) | 28,824 | 9,145 | 19,679 | 0.3173 |
| → development | 20,773 | 5,989 | 14,784 | 0.2883 |
| → test (sequestered) | 8,051 | 3,156 | 4,895 | 0.3920 |
| **After leakage correction (≤12 SNPs)** | **27,912** | 8,626 | 19,286 | **0.3090** |
| → development, corrected | **19,861** | 5,470 | 14,391 | **0.2754** |
| → test, **untouched** | **8,051** | 3,156 | 4,895 | **0.3920** |

*Note:* the corrected development prevalence (0.2754) is lower than before (0.2883) because the dropped isolates are enriched for resistance — clonal clusters are frequently outbreak-related. That shift is a consequence of a phenotype-blind rule, not a phenotype-driven one, and it must be reported rather than adjusted away.

### 5.2 Summary of findings

| Item | Result |
|---|---|
| Cohort reconstruction | Reproduces Step 9A exactly: 28,824 / 16 sites / 15 countries |
| Phenotype source | Release 3 only; R1 labels never read |
| Identifier consistency | All 54,057 genome and 65,816 DST IDs parse under one schema; cohort ⊂ both |
| Genomic clonality | Exact over all 415,397,076 pairs; 99,910 valid pairs ≤20 SNPs |
| Cross-partition leakage | **Yes** — 474 test isolates (5.9%) have a development clone ≤12 SNPs |
| Proposed correction | Pair-level, deterministic, phenotype-blind; drops 912 dev isolates; test preserved |
| Sequence reconstruction | Validated: 3,519 bp, sentinel codons D435/H445/S450, RC involution holds |
| Non-circular explanation evidence | **Not available.** Structural contact excludes S450/H445; CARD ⊃ WHO; causality NOT MEASURABLE |

### 5.3 Remaining limitations

1. **No non-circular, resistance-specific explanation ground truth exists.** This bounds what Step 11 can claim, and it is the most consequential limitation in the project.
2. **Single-linkage chaining** inflates cluster sizes (2,284 isolates spanning 14 countries at ≤12 SNPs). Mitigated by using a pair-level correction; a diameter-constrained clustering would be a better descriptive tool.
3. **495 isolates have too little callable data** to support any relatedness judgement. They remain in the cohort but contribute no clonality evidence either way.
4. **293 non-*M. tuberculosis* MTBC isolates** (incl. 80 BCG vaccine strains) are near-deterministically susceptible and genomically obvious.
5. **Indels are not represented as length changes** in the sequence model, by deliberate trade for coordinate anchoring.
6. **Leakage is corrected, not eliminated.** The correction removes clonal *neighbours* at a chosen threshold; relatedness below the detection floor and population structure short of clonality remain.
7. **Lineage and prevalence shift between partitions** (test Lineage-2 dominant at prev 0.392, development Lineage-4 dominant at 0.275 after correction). Real distribution shift, to be reported, not corrected away.

### 5.4 Decision

## CONDITIONAL GO for Phase B (prediction training)

The data are prepared, the cohort is reproducible from a pinned release, leakage has been **measured exactly rather than assumed**, and a defensible correction exists that preserves the sequestered test set. That is enough to train prediction models.

The conditions are about what may be *claimed*, and about two shortcuts that would otherwise flatter the result.

**Binding conditions:**

1. **Apply the pair-level correction at ≤12 SNPs before training.** Train on the 19,861 corrected development isolates. Report ≤5 and ≤20 as prespecified sensitivity analyses.
2. **Do not touch the test partition** until every modelling and calibration decision is frozen. It is used exactly once.
3. **Report with and without the 293 non-*M. tuberculosis* isolates.** An aggregate number alone conceals a species shortcut.
4. **Report per-partition lineage composition and prevalence** beside every performance number; use AUROC *and* AUPRC with calibration, since prevalence differs between partitions.
5. **Never use WHO grades, or `EFFECTS.parquet` catalogue predictions, as training labels.** They are reference annotation, and `EFFECTS` is a catalogue-derived prediction — using it would be direct label leakage.
6. **Do not claim explanation correctness.** Report agreement with a partially circular reference, always beside its NOT_EVALUABLE denominator (56.2% for rpoB).
7. **Keep the two representations distinct for the strand claim.** RC agreement is only meaningful on the sequence model.

**Not a blocker for Phase B, but blocking for Step 11:** the absence of non-circular explanation evidence. Phase B may proceed because prediction quality is measurable independently; the explanation-reliability claim is what remains gated.

---

## 6. Reproducibility

| Artifact | Path |
|---|---|
| Report | `reports/step_10a_genomic_preparation.md` |
| Cohort summary + SHA-256 manifest | `results/step_10a/cohort_summary.json` |
| Clonality audit | `results/step_10a/clonality_audit.json` |
| Representation validation | `results/step_10a/representation_validation.json` |
| Evidence plan | `results/step_10a/explanation_evidence_plan.md` |
| Code | `src/strandxai/step10a/` |
| Tests | `tests/test_step10a_genomic_preparation.py` |
| Job script | `scripts/step10a_clonality.sbatch` |

Large files stay under `$WORK` and are never committed: `$WORK/strandxai/step10a/r3/` (Release 3, 1.3 GB `VARIANTS.parquet`), `.../structure/` (PDB 5UHB), `.../card_raw/` (CARD), `.../annotation/` (RefSeq GFF), `$WORK/strandxai/outputs/step_10a/` (cohort TSV, 149,451 clonal pairs, job logs).

Rerun: `mkdir -p "$WORK/strandxai/outputs/step_10a/logs" && sbatch scripts/step10a_clonality.sbatch`, then `python -m strandxai.step10a.cli finalize --out-dir results/step_10a --work-dir "$WORK/strandxai/outputs/step_10a"`.

SLURM job `493322`, `mi2101x`, 09:55:34 elapsed, exit 0. GPU utilisation 0% throughout — the work is CPU-only and no GPU was used despite being allocated.
