# Step 10A — Biological evidence and explanation-evaluation plan

**Date:** 2026-11-01 · **Phase:** A (preparation only; no model trained)
**Frozen reference annotation:** `WHO-UCN-GTB-PCI-2023.5`, catalogue version **2.0**
(WHO *Catalogue of mutations in MTBC*, 2nd edition, 14 Nov 2023), taken from the
tbdb WHO v2 export and pinned by name and version in every output file.

> **This is a reference annotation, not independent validation.** Step 9A
> established that CRyPTIC observations are embedded in the WHO evidence base:
> the 2nd edition's pDST Category 3 "consisted primarily of a very large
> genotypic and pDST data set from the CRyPTIC Consortium", it carries a
> `CRyPTIC_MIC` dataset code, and its association algorithm was "adapted from
> approaches developed by the CRyPTIC Consortium". Agreement between a
> CRyPTIC-trained model's explanations and WHO grades is therefore **partly
> self-agreement**. No result in Phase B may be described as WHO grading
> independently validating explanations on CRyPTIC.

**Why the 2nd edition and not the 3rd.** The WHO 3rd edition (30 Oct 2026) is the
latest catalogue, but its Graded Mutation List lives in Web Annex B
(DOI `10.2471/B09960`), which returned HTTP 404 at Step 9A, as did Annexes A and
C. TB-Profiler's `tbdb` has not incorporated it either. The 3rd edition is
recorded here as known-newer and pending; it is not cited for any specific
mutation grade.

---

## 1. The frozen catalogue, as it applies to rpoB × rifampicin

Mapped from HGVS to `NC_000962.3` coordinates using the validated rpoB span
(759,807–763,325, forward strand). The mapping is cross-checked two ways: the
protein form `p.Ser450Leu` maps to codon 450 at 761,154–761,156 and the
independent nucleotide form `c.1349C>T` maps to 761,155, which falls inside it.

| Bucket | Entries | WHO v2 confidence strings |
|---|---|---|
| `GRADED_ASSOCIATED` | **141** | Assoc w R (26), Assoc w R – Interim (115) |
| `GRADED_NOT_ASSOCIATED` | **559** | Not assoc w R (15), Not assoc w R – Interim (544) |
| `NOT_EVALUABLE` | **899** | Uncertain significance (825), ungraded (74) |
| **Total** | **1,599** | |

1,485 of 1,599 entries map to genomic coordinates; 114 do not (complex
insertion/deletion and `delins` forms) and are reported as unmapped rather than
forced to a position.

**The NOT_EVALUABLE bucket is 56.2% of all rpoB entries.** It is reported as its
own denominator and is never counted as explanation error. A model attributing
to an Uncertain-significance variant has not made a mistake; the catalogue
simply does not say.

---

## 2. Independent evidence: what exists, and what it can carry

Three axes, deliberately kept separate. The question for each is not "is it
useful" but "does it share observations with the data we train on".

| Axis | Independent document | Independent study population | Functional / experimental | Retrieved and verified |
|---|---|---|---|---|
| **WHO v2 catalogue** | yes | **no** — CRyPTIC embedded | no (statistical association) | 1,599 rpoB×RIF entries |
| **CARD** rpoB variant model | yes | partly; overlap with the WHO literature is **unquantified** | no (curated association) | 179 SNPs across 53 codons |
| **PDB 5UHB** rifampicin contacts | yes | **yes** — crystallography, no cohort | **yes** — a physical measurement | 20 residues at 4.5 Å |

`5UHB` is the *M. tuberculosis* transcription initiation complex bound to
rifampicin (ligand `RFP`). Chain C is confirmed as the RNA polymerase β subunit
(RpoB). Contact residues are those with a heavy atom within a cutoff of any
rifampicin heavy atom: 17 at 4.0 Å, **20 at 4.5 Å**, 22 at 5.0 Å.

### 2.1 The three axes do not agree, and that is the finding

| Comparison | Shared codons | Jaccard |
|---|---|---|
| WHO-associated ∩ CARD | 26 of 26 | 0.491 |
| WHO-associated ∩ structural contact | **8 of 26** | 0.211 |
| CARD ∩ structural contact | 10 | 0.159 |

- **CARD is a strict superset of the WHO-associated codon set** (all 26 are in
  CARD's 53). It is broader, older curation — a second opinion, *not* an
  independent confirmation, and its literature overlap with WHO is unknown.
- **18 of the 26 WHO-associated codons are not rifampicin contacts**, including
  **S450 (7.49 Å) and H445 (11.70 Å)** — the two most frequently reported
  rifampicin-resistance codons. D435 *is* a contact at 3.32 Å.
- Conversely, 12 structural contacts carry no WHO association grade.

**Consequence, stated plainly.** If structural contact were used as explanation
ground truth, a model attributing resistance to S450 or H445 — the single most
important and most common explanation it could give — would be scored as
**wrong**. Structural contact measures where the drug physically sits, not which
substitutions break drug binding, which can act through fork-loop ordering and
other indirect routes. The structural axis is therefore valuable as independent
context and as a region definition, and is **not** a resistance ground truth.

### 2.2 What is not available

No retrievable per-variant functional dataset (allelic exchange or equivalent)
covering the rpoB variants in this cohort was identified. Category 3 below is
therefore **not measurable in this project**, and will be reported as such
rather than approximated by one of the other axes.

---

## 3. Model-independent candidate variant set

The denominator of any explanation metric is fixed **before modelling** and does
not depend on what a model attends to:

- **Region-defined.** All variants observed inside prespecified regions: rpoB
  (`Rv0667`, 759,807–763,325), the primary control `dnaE1` (`Rv1547`), and the
  declared secondary control `narG` (`Rv1161`).
- **Quality-defined.** Variants passing the Release 3 rule already used for the
  cohort: not null, not heteroresistant, not indel, coverage ≥ 10, outside
  PE/PPE repeat families.
- **Frequency-defined, never phenotype-defined.** The genome-wide baseline keeps
  variants at ≥ 1% cohort frequency. Resistance phenotype is not consulted in
  constructing the candidate set.

Because the set is fixed by region, quality and frequency, the denominator
cannot move with the model — which was the specific failure mode Step 9A
flagged when it found the explanation-error target was conditioned on
StrandGuard's own feature space.

---

## 4. The four categories, kept separate

| # | Question | Evidence used | Independent of CRyPTIC? | Measurable now | Reported as |
|---|---|---|---|---|---|
| **1** | Is the mutation **associated** with resistance? | WHO v2 grade; CARD as second opinion | **No** | Yes | 3 buckets + explicit NOT_EVALUABLE denominator |
| **2** | Does the model **use** the mutation? | attribution magnitude; revert-to-reference counterfactual | Yes (property of the model) | Yes | per-variant attribution and Δprediction |
| **3** | Does the mutation **cause** resistance? | functional experiments | Yes | **No** | **NOT MEASURABLE** — stated, not approximated |
| **4** | Is the explanation **reliable**? | RC agreement, operator variability, repeat stability | Yes | Yes | StrandXAI measures from Steps 3–8 |

Collapsing any two of these produces a specific, named error:

- 1 + 2 collapsed → "the model agrees with the catalogue" is read as "the model
  is right". It is partly self-agreement (§0).
- 1 + 3 collapsed → association is read as causality.
- 2 + 4 collapsed → a confident attribution is read as a reliable one. Steps 3–8
  showed these dissociate.
- Any of them + NOT_EVALUABLE collapsed → catalogue silence becomes model error,
  which would mis-score 56.2% of rpoB entries.

---

## 5. Feasible evaluation strategy for Phase B

**Primary reportable quantity — agreement, not error.**
For each isolate's explanation, over the fixed candidate set, report:

```
agreement_rate = GRADED_ASSOCIATED attributed / (GRADED_ASSOCIATED + GRADED_NOT_ASSOCIATED attributed)
not_evaluable_fraction = NOT_EVALUABLE attributed / all attributed
```

Both numbers are always reported together. The second is not a nuisance term:
if a model's attributions fall mostly in the NOT_EVALUABLE bucket, the first
number is computed on a small and possibly unrepresentative subset, and that
must be visible.

**Stated as agreement with a partially circular reference**, never as accuracy.

**Secondary, independent axes** (reported alongside, never merged into one score):

1. *Structural distance.* Mean minimum distance from attributed codons to
   rifampicin in 5UHB, with the explicit caveat that low distance is not
   expected for S450/H445. Useful as a descriptive contrast, not a target.
2. *Control-region leakage.* Attribution mass falling in `dnaE1` / `narG`, which
   carry no catalogued rifampicin association at all. This is the cleanest
   available negative control: attribution concentrating there is evidence of a
   shortcut regardless of catalogue circularity.
3. *Model reliance.* Revert-to-reference counterfactual Δprediction per
   attributed variant, which needs no external annotation at all.

**Statistical treatment.** Comparisons across methods are paired on shared
isolates with a bootstrap of the paired difference, not overlapping marginal
CIs — the error Step 4 made and Step 5 corrected. Bootstrap resampling is
clustered by **country**, matching the partition unit, so that a few large
countries cannot dominate the interval.

**What Phase B must not claim.**

- That WHO grading independently validates explanations on CRyPTIC.
- That catalogue-absent or Uncertain variants are explanation errors.
- That structural contact is a resistance ground truth.
- That agreement with the catalogue demonstrates biological causality.
- That RC agreement measured on an orientation-normalised variant matrix is
  comparable to RC agreement measured on sequence input.

---

## 6. Provenance

| Artifact | Version / identifier | Retrieved |
|---|---|---|
| WHO catalogue | `WHO-UCN-GTB-PCI-2023.5` v2.0 (2nd ed, 2023-11-14) | tbdb WHO v2 export |
| tbdb export | last substantive commit 2026-03-11, branches `who_v2`/`who_v2+` | Step 9 cache |
| CARD | `card.json`, model 1237 (`protein variant model`) | 2026-11-01 |
| Structure | PDB **5UHB**, ligand `RFP`, chain C = RpoB | RCSB, 2026-11-01 |
| Reference genome | `NC_000962.3`, 4,411,532 bp | CRyPTIC R3 v3.4.1 |
| Annotation | RefSeq `GCF_000195955.2_ASM19595v2` | NCBI, 2026-11-01 |
