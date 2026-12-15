# Step 11A — Feasibility audit: retrospective biological concordance

**Date:** 2026-12-14 · **Branch:** `step11a-biological-concordance-audit` (from `step06a-matched-xai`)
**Scope:** audit only. **No model was trained, no GPU job was submitted, and no new sequence-level analysis was run.** This review was stopped early by instruction and is limited to five areas: Reg-Seq documentation, availability of previously computed attributions, independence and evaluation bias, published-annotation limitations, and whether the available evidence answers the co-author's concern.
**Sources read:** `step_10c_followup_ground_truth.md`, `step_10d_design.md`, `step_10d_audit.md`, `step_10d_protocol.md`, `step_06a_matched_xai.md`, `results/step_10a/explanation_evidence_plan.md`, `results/step_10c/*.json`, `results/step_10d/*.json`, the Reg-Seq cache under `$WORK/strandxai/step10c/regseq/`, the public Reg-Seq file tree, and the Step 10B artifact directory.

---

## 0. Recommendation

### NO-GO for the audit as scoped — a *retrospective* concordance evaluation from *previously computed* attribution scores
### CONDITIONAL GO for a prospective, descriptive Step 11B that computes attributions first

The scoping assumption in the request does not hold. **No stored per-position attribution output exists for any non-synthetic substrate.** Attribution arrays exist only for the synthetic V2-B benchmark (Steps 5, 6A, 6A-FE, 6A-XAI, 7, 8). For the TB task there are no saved Step 10B model checkpoints and no saved attribution arrays — only aggregate JSON summaries from the exploratory Step 10D pilots. For Reg-Seq there is no model at all, so there is nothing to attribute.

A retrospective analysis therefore has no input. The work is still feasible, but it is **prospective**: it requires training or reloading a model and computing attributions, which is explicitly outside this audit's remit and would need its own GO decision.

The conditions are in §7.

---

## 1. What exists (data availability summary)

### 1.1 Reg-Seq

| Artifact | Where | Count | Measured or inferred |
|---|---|---|---|
| Sequencing counts (barcode → expression) | SRA `PRJNA599253`, **not downloaded** | — | **measured** |
| Barcode key | repo | 1 promoter (ykgE) | measured, one worked example |
| MCMC inference result | repo | 1 promoter (ykgE) | inferred |
| Energy matrices | repo | 1,277 | **inferred** (MCMC) |
| Information footprints | repo | 1,249 | **inferred** (mutual information) |
| **Binding windows** (parsed from matrix filenames) | `$WORK/.../step10c/regseq/binding_windows.json` | **1,277** windows over **662** promoter × condition samples, **24,949** labelled positions, **23.6 %** density, median width 15 bp | **inferred** |
| Local footprint cache | `$WORK/.../step10c/regseq/` | **40 of 1,249** files, 168 KB total | inferred |
| Wild-type and designed sequences | repo (`data/wild_type/sequencev3.fasta`, `data/prior_designs/`) | present, **not downloaded** | design inputs |

**Completed checks (Step 10C follow-up, verified there, not re-run here):** all 1,277 window coordinates parse and fall inside the 160-bp profile; the footprint noise pilot over 40 files (6,400 positions) found 45.5 % of positions negative, a 5.8 × 10⁻⁴ noise floor and a **median of 2 evaluable positions per profile** at 2× noise, which is why footprint thresholding was withdrawn.

**Unresolved:** the local cache holds 3 % of the footprints and none of the sequences. Nothing on this cluster currently pairs a Reg-Seq *sequence* with its label, so even the input side of a concordance evaluation is not assembled.

### 1.2 Previously computed attribution results

| Substrate | Model checkpoints | Per-position attributions | Usable retrospectively? |
|---|---|---|---|
| Synthetic V2-B (Steps 2, 5, 6A, 6A-FE, 6A-XAI) | 336 `.pt` files | yes, `.npz` per checkpoint | yes — **but this is the synthetic evidence the concern is about** |
| Real reads / matched (Steps 7, 8) | 36 `.pt` | yes | synthetic rule on real backgrounds; not a biological annotation task |
| **TB rpoB (Step 10B)** | **none saved** | **none saved** | **no** |
| **Step 10D pilots** | not retained | **aggregate JSON only** (AURC, correlations, counts) | **no** — no per-position scores |
| **Reg-Seq** | **no model was ever trained** | **none** | **no** |

This is the finding that decides the recommendation. The Step 10B artifacts under `$WORK/strandxai/step10b/` are inputs and out-of-fold *predictions* (`oof_predictions.npz`), not explanations.

### 1.3 Independent biological annotations already retrieved

| Annotation | Retrieved | Size | Nature |
|---|---|---|---|
| Bolourchi PNAS 2025 S1 (lab-generated subset) | yes, `$WORK/.../step10c/pnas/suppl/` | 759 lab rows; 44 RRDR substitutions over **15 genome codons** | experimental, binary presence, no effect size |
| WHO v2 catalogue (rpoB × RIF) | yes | 1,599 entries; 141 associated, 899 NOT_EVALUABLE (56.2 %) | statistical association, **not independent** |
| CARD rpoB | yes | 179 SNPs, 53 codons | curated association; superset of WHO codons |
| PDB 5UHB rifampicin contacts | yes | 20 residues at 4.5 Å | physical measurement |
| rpoB DMS (Choudhury 2023) | partially | no rifampicin condition in released data | **NO-GO**, wrong phenotype |
| Zhao 2024 mycobacterial RRDR screen | no | paywalled, nothing deposited | **NO-GO**, unobtainable |

**One quantitative check was completed before the stop** and is reported for completeness: against the Step 10B variant vocabulary, all **15** PNAS lab-evidence codons carry at least one observed variant in the cohort, 537 of 1,173 rpoB codons carry a variant, and the 15 codons are **1.28 %** of rpoB codons and **2.79 %** of variant-bearing codons. Restricted to the RRDR, 15 of 26 variant-bearing RRDR codons are PNAS-supported, so a trivial "attribute uniformly inside the RRDR" baseline would already score **0.56 precision**. That baseline must be reported alongside any concordance number.

---

## 2. Are the published annotations independent of model evaluation?

Three different answers, which must not be merged.

| Annotation | Independent of CRyPTIC training data? | Independent of WHO? | Verdict |
|---|---|---|---|
| PNAS lab-generated (Mtb: Ramaswamy 1998, Billington 1999, Morlock 2000, Campbell 2001) | **Yes, by date** — all predate CRyPTIC (2017+) by ≥16 years and are site-directed or allelic-exchange | **Not established.** No citation was found in the WHO v2 export or narrative, but **absence of a citation is not independence**; the expert review draws on the same literature | usable against a CRyPTIC-trained model; **not** a clean external check on WHO agreement |
| WHO v2 | **No** — CRyPTIC data are embedded in the evidence base, and the association algorithm was adapted from CRyPTIC methods | n/a | agreement is partly self-agreement; never "independent validation" |
| CARD | partly; literature overlap with WHO unquantified | strict superset of WHO-associated codons | second opinion, not confirmation |
| 5UHB contacts | **Yes** — crystallography, no cohort | yes | independent, but **not a resistance ground truth**: S450 (7.49 Å) and H445 (11.70 Å), the two commonest resistance codons, are not contacts |
| Reg-Seq | **Yes** — *E. coli* promoters, unrelated organism and task | yes | independent of TB entirely, but the labels are **inferred**, not measured |

---

## 3. Leakage and circularity risks

| # | Risk | Status |
|---|---|---|
| 1 | **Catalogue self-agreement.** A CRyPTIC-trained model scored against WHO grades grades its own homework | **Known and controlled** — Step 10A forbids describing WHO agreement as validation |
| 2 | **Annotation-choice circularity.** Even with independent primary studies, which codons were *studied* overlaps with which are clinically famous (S450L, H445Y, D435V) | **Unresolved by design.** Not fixable; must be stated |
| 3 | **Model-dependent denominator.** The candidate position set moving with what the model attends to | **Controlled** — the region/quality/frequency denominator rule is fixed before modelling |
| 4 | **Trivial predictability.** The RRDR is 27 codons and holds nearly all the signal, so a near-constant "it's in the RRDR" explanation scores well (0.56 precision, §1.3) | **Live risk.** Requires the uniform-RRDR baseline and the model-free prior as mandatory comparators |
| 5 | **Self-referential faithfulness oracle.** Scoring and label both being occlusion responses | **Resolved structurally** in Step 10D by position disjointness; but ρ(S, L) = 0.94 makes the oracle nearly determined by a free baseline |
| 6 | **Multiple looks at development data.** All 11 development countries have been used in exploratory work; the Step 10B test partition is spent, and Ireland (201 isolates, 1 cluster) is the only unused country | **Unresolved.** Any Step 11B result on TB is exploratory and cannot be confirmatory |
| 7 | **Reg-Seq label is one inferential step from the measurement** — windows were chosen during MCMC fitting | **Known.** Concordance with it is agreement with a published analysis, not with an experiment |

---

## 4. Defensible evaluation populations

| Population | Unit | Effective n | Defensible for |
|---|---|---|---|
| PNAS lab-evidence codons | codon (labels shared across all isolates) | **≈ 15** | a descriptive statement about whether attribution mass concentrates on experimentally validated codons |
| Reg-Seq binding windows | promoter | ~100 promoters / 662 samples | descriptive concordance with a published analysis, **requires a model trained on Reg-Seq** |
| WHO-graded rpoB entries | variant | 141 associated, 899 NOT_EVALUABLE | context only; not validation |
| 5UHB contacts | residue | 20 | region definition and context only |
| TB isolates | country | ≤ 11, all used | **not defensible** for any confirmatory claim |

**Not defensible:** quoting the isolate count (~8,000) as the sample size for a biological concordance claim. The labels are shared across isolates, so the units are codons, and there are 15.

---

## 5. Statistical limitations

1. **Effective n ≈ 15 codons.** No comparison between attribution methods differing by a few points can be resolved. Only a large, descriptive effect is reportable.
2. **Binary labels, no effect sizes.** The PNAS compilation records presence, not MIC, so concordance can only be "on/off a validated codon", not dose–response.
3. **A strong trivial baseline.** 0.56 precision from uniform-in-RRDR attribution (§1.3), and 0.0128 from a uniform-over-rpoB prior. The gap between these two numbers, not the raw concordance, is the quantity of interest.
4. **Reg-Seq labels are inferred and dense** (23.6 %), so random attribution scores 0.236 by construction, and the footprint alternative is unusable (median 2 evaluable positions).
5. **No confirmatory TB data remain.** One unused country, one cluster.
6. **Multiplicity.** Six attribution methods × two annotation axes × threshold choices. Step 6A-XAI showed per-method effects that flip sign; a result at one setting that inverts at another is not a result.
7. **Reverse complement is not available as a reliability signal on Reg-Seq.** Promoter activity is directional, so the reverse complement of a promoter is a different regulatory object. RC-based measures must be reported as N/A, never as a number. (On TB rpoB the RC collapse remains a prediction-level finding, separate from attribution.)

---

## 6. Does this address Murray's concern?

**Partially, and less than the framing suggests.** The concern is over-reliance on synthetic XAI validation. The three things that could answer it differ sharply in what they would deliver:

| | What it would show | Strength |
|---|---|---|
| **Reg-Seq concordance** | attributions from a model trained on real MPRA data agree with where the original authors placed binding sites | **Moderate.** Real data, independent organism, but inferred labels and no model yet exists |
| **TB PNAS-codon concordance** | attributions from the real clinical model concentrate on 15 experimentally validated codons | **Weak.** n ≈ 15, strong trivial baseline, requires re-deriving attributions |
| **Already-complete work** | Step 6A-XAI showed localization does not track relational learning, and a spacing-blind motif scan scores 1.0 | **This is synthetic**, and is precisely what the concern targets |

**What would be scientifically justified**, if Step 11B runs: a descriptive statement that attributions do or do not concentrate on independently validated positions, reported against the uniform-RRDR and random baselines, with n stated as codons and promoters.

**What would not be justified:** calling any of it biological validation of the explanations, calling Reg-Seq window agreement ground truth, or treating concordance as evidence the model has learned a mechanism. The last point is reinforced by this project's own Step 6A-XAI result, where a model that had **not** learned the relational rule still localized the motifs, and a rule-blind scanner scored perfectly.

**The honest framing:** the strongest answer to the concern is not a new concordance number. It is that the project has already shown, with a working positive control, that localization-style evaluation does not certify mechanism — on synthetic data where ground truth is knowable, and in Steps 10A/10C/10D that the biological ground truth needed to do better does not exist in retrievable form. A small Reg-Seq or PNAS concordance analysis strengthens that argument descriptively; it does not convert it into biological validation.

### Three things kept distinct, as required

| | Definition | Status |
|---|---|---|
| **Biological concordance** | attribution agrees with a published annotation of where regulatory or resistance evidence lies | available, weakly, via PNAS codons and Reg-Seq windows |
| **Model faithfulness** | attribution identifies what the trained model relies on | measurable, model-internal, **not biology**; headroom above prediction confidence ≈ 0.0011 AURC |
| **Experimentally established biological effect** | a measured per-variant phenotype | **NOT MEASURABLE.** No obtainable dataset measures per-variant rifampicin resistance outside CRyPTIC/WHO |

---

## 7. Decision and conditions

| Component | Decision |
|---|---|
| Retrospective concordance from previously computed attribution scores | **NO-GO** — the artifacts do not exist |
| Reg-Seq concordance (requires training a Reg-Seq model) | **CONDITIONAL GO**, prospective, descriptive only |
| TB PNAS-codon concordance (requires re-deriving a Step 10B model and attributions) | **CONDITIONAL GO**, exploratory only, n ≈ 15 |
| Any claim of biological validation of explanations | **NO-GO** (unchanged since Step 10A) |
| rpoB DMS / Zhao 2024 rifampicin labels | **remain NO-GO** |

**Conditions on the conditional GOs**

1. State the sample size as **codons (≈15)** or **promoters (~100)**, never as isolates.
2. Report the **uniform-in-RRDR baseline (0.56)** and the **uniform-over-rpoB prior (0.0128)** beside every TB concordance number. If the attribution does not beat the RRDR baseline, say so.
3. Call Reg-Seq agreement **concordance with a published analysis**, never ground truth.
4. **Never compute an RC-based measure on Reg-Seq**; report N/A.
5. Keep biological concordance, model faithfulness and experimental effect as three separately reported quantities; never average them.
6. Report any TB result as **exploratory**: the development countries are used and the Step 10B test partition is spent and must not be reused.
7. Report results at every threshold or method setting examined; a finding that inverts across settings is not a finding.
8. Budget explicitly: Reg-Seq needs the sequences and labels assembled (the local cache has 3 % of the footprints and no sequences), and the TB axis needs a model re-trained, since no Step 10B checkpoint was saved.
9. Carry the NOT_EVALUABLE denominator through (56.2 % of WHO rpoB entries); catalogue silence is not model error.

---

## 8. Completed checks vs unresolved questions

**Completed in this audit**
- Inventoried every saved checkpoint and attribution array across the project, and established that none exist for TB or Reg-Seq.
- Confirmed the Reg-Seq local cache contents (40 footprints, the parsed window index, no sequences) and the public repository's structure.
- Confirmed the PNAS, WHO, CARD and 5UHB artifacts are retrieved and on disk.
- Established the three-way independence status and the seven circularity risks.
- Computed the PNAS codon coverage and trivial-baseline numbers in §1.3 (before the stop).

**Unresolved**
- Independence of the PNAS primary studies from the WHO catalogue: **not established**, and likely not establishable, since Web Annex A is unavailable.
- Whether a Reg-Seq-trained model is worth building at all; the cost was not estimated here.
- Whether any Reg-Seq measured-level (SRA `PRJNA599253`) reprocessing is justified; it is a processing project, not a download.
- Effect-size expectations for either concordance axis: no power analysis was run, and with n ≈ 15 one would mostly restate the limitation.

---

This work was supported in part by Advanced Micro Devices, Inc. under the AMD University Program's AI & HPC Cluster.
