# Step 10B — Real Rifampicin Resistance Prediction

**Date:** 2026-11-03 · **Builds on:** Step 10A corrective audit (`d28d5fd`)
**Scope:** prediction only. **StrandGuard is not implemented and Step 11 is not started.**
**Test discipline:** the sealed country-held-out test partition was scored **exactly once**, after the protocol was frozen from development data alone.

> ## ⚠ Correction notice (2026-11-03)
>
> A claim audit of this report ([`step_10b_claim_audit.md`](step_10b_claim_audit.md))
> **withdrew the "below chance" framing of reverse-complement agreement**. Agreement
> was compared against a universal 0.5 baseline, which is only valid when both
> orientations have balanced marginals. Cohen's kappa is **exactly 0.000** in every
> seed: the observed agreement equals the marginal expectation, so the statistic
> carried no information beyond the degenerate reverse-orientation marginal.
>
> **The underlying finding survives and is sharper.** Measured as
> **reverse-orientation AUROC** — threshold- and marginal-free — the unaugmented CNN
> falls from **0.9845 forward to 0.4834 reverse** (chance), while the RC-augmented
> CNN holds **0.9853**. Sections 3.4, 4 and 5 below should be read with the audit's
> §1–§2 in hand: the phenomenon is real, the agreement number was the wrong way to
> report it.


---

## 1. Cohort

Derived deterministically from the Step 10A corrective audit. Every exclusion is counted.

| Stage | n |
|---|---|
| Eligible cohort (Step 9A rule, Release 3 phenotypes) | 28,824 |
| − leakage purge: development isolates within **12 SNPs** of any test isolate | −926 |
| − missing variant data (no rows in `VARIANTS.parquet`) | −235 (133 dev / 102 test) |
| **Primary analysis cohort** | **27,663** |

| Partition | n | Resistant | Prevalence | Countries |
|---|---|---|---|---|
| **Development** | **19,714** | 5,460 | **0.2770** | 11 |
| **Test (sealed)** | **7,949** | 3,132 | **0.3940** | 4 — China, India, Italy, Vietnam |

**The 766 unassessable isolates are handled explicitly**, and the two groups are treated differently because they fail differently:

- **235 with missing variant data** — cannot be featurised at all, so they are **excluded from the primary analysis** (Step 10A established these are missing data, not reference-identical genomes).
- **531 failing genome-level callability** — are **retained**, because excluding real data on a quality criterion that is not itself an outcome would bias the cohort. Results are reported **stratified** by this flag (514 development, 17 test).

**Sensitivity scenario.** 62 development isolates sit on the unjudgeable side of a cross-partition pair at ≤12 SNPs where one genome fails callability (the "580-pair" scenario of Step 10A). They are additionally removed in a prespecified sensitivity run.

### 1.1 Input representations

Both were built and validated in Step 10A and are rebuilt here from the pinned Release 3 files:

- **Sequence:** reconstructed rpoB, 27,663 × 3,519 bp, coordinate-anchored. 33,308 substitutions applied; 4,706 positions masked as uncallable, 887 as heteroresistant, and **279 positions masked across 103 rpoB indel calls** — the indels that the superseded Step 10A implementation had silently discarded.
- **Variant:** 830,917 distinct genome-wide SNVs plus **29 rpoB indel features**, with missingness carried as an explicit third state rather than folded into "reference".

---

## 2. Protocol

### 2.1 Folds, and why country holdout alone is not enough

Model selection used **leave-one-country-out** cross-validation over the 11 development countries. Holding out a country does not by itself prevent genomic leakage: a training isolate can be a clonal neighbour of a validation isolate across a national border. Each fold therefore **purges training isolates within 12 SNPs of any validation isolate**, by the same rule and threshold used for the development/test boundary. **448 training isolates were purged across the 11 folds.**

| Country | n train | n val | purged | val prevalence |
|---|---|---|---|---|
| Australia | 19,675 | 39 | 0 | 0.1026 |
| Brazil | 19,401 | 310 | 3 | 0.2516 |
| Canada | 18,674 | 1,017 | 23 | 0.0423 |
| Germany | 16,058 | 3,549 | 107 | 0.5895 |
| Peru | 16,472 | 3,233 | 9 | 0.3993 |
| South Africa | 16,504 | 3,143 | 67 | 0.3245 |
| Spain | 19,104 | 586 | 24 | 0.0239 |
| Sweden | 19,332 | 370 | 12 | 0.9405 |
| Switzerland | 19,255 | 392 | 67 | 0.9515 |
| United Kingdom | 13,154 | 6,488 | 72 | 0.0257 |
| United States | 19,063 | 587 | 64 | 0.0511 |

Validation prevalence spans **0.0239 to 0.9515** — a 40-fold range. Any single pooled number across these folds would be close to meaningless, so per-fold distributions are reported throughout.

### 2.2 Feature fitting is fold-local

Feature selection and preprocessing are refitted **inside every training fold**. Nothing outside the fold's training indices is read — not the validation country, and never the test partition. A frequency threshold fitted across the whole cohort would let held-out genomes decide which features exist, which is leakage even though no label is touched; that defect was found and fixed in the Step 10A corrective audit and is enforced here by construction and by test.

### 2.3 Sealing the test partition

`cv` asserts, before any model is fitted, that no test row appears in any training or validation fold. `test` refuses to run unless `frozen_protocol.json` exists. The protocol — model per family, calibration method, decision threshold — was selected on development CV results alone and written to that file before the test partition was read.

### 2.4 Model families

1. **Transparent rules.** Two, deliberately:
   - **RRDR rule** (catalogue-free): resistant iff the isolate carries any SNV in rpoB codons 426–452 (genomic 761,082–761,162). No external annotation, so no circularity.
   - **WHO-catalogue rule**: resistant iff the isolate carries a variant at a position graded "associated with resistance" in WHO v2. This is the clinically standard predictor and belongs in the comparison, **but it is not an independent test**: WHO grades were derived in part from CRyPTIC observations (Step 9A), so scoring it against CRyPTIC phenotypes is partly circular. It is reported as a reference point, never as a ground-truth benchmark.
2. **Variant models.** L2 logistic regression and histogram gradient boosting over three feature specifications (rpoB; rpoB + control region `dnaE1`; rpoB + genome-wide ≥1% baseline). Logistic regression with liblinear is deterministic here, so seeds would duplicate fits; gradient boosting uses **3 seeds**.
3. **Sequence CNN.** Dilated 1-D CNN over the 3,519 bp rpoB sequence (5 channels including `N`), trained **with and without reverse-complement augmentation**, **3 seeds** each.

### 2.5 Reverse-complement consistency is only meaningful for one family

RC agreement is measured **only for the sequence CNN**, where reverse-complementing genuinely changes the input. For the rule and variant families the representation is **orientation-normalised** — features are defined on the forward reference regardless of which strand a read came from — so an RC transformation of that input is the identity. Reporting an RC agreement number for them would be vacuous, and the outputs record that explicitly rather than printing a misleading 1.0.

---

## 3. Development results (leave-one-country-out)

Means ± standard deviation across the 11 country folds. Selection used **mean AUPRC**; the full table is in `results/step_10b/cv_summary.json`.

| Model | AUROC | AUPRC | Balanced acc. | Sens. | Spec. |
|---|---|---|---|---|---|
| **cnn** (no RC aug.), seed 1 | 0.9216 ± 0.1296 | **0.9347** | 0.6040 | 0.6639 | 0.5441 |
| **cnn_rc** (RC aug.), seed 1 | **0.9253** ± 0.1266 | 0.9302 | **0.8507** | 0.8848 | 0.8165 |
| **logreg : rpoB** | 0.9128 ± 0.1586 | 0.9216 | **0.9003** | 0.9052 | 0.8953 |
| gbm : rpoB+control, seed 1 | 0.8995 ± 0.1404 | 0.9134 | 0.8941 | 0.8947 | 0.8935 |
| gbm : rpoB, seed 1 | 0.8918 ± 0.1476 | 0.9111 | 0.8940 | 0.8950 | 0.8931 |
| gbm : rpoB+genome, seed 1 | 0.8906 ± 0.1667 | 0.9010 | 0.8911 | 0.8851 | 0.8971 |
| logreg : rpoB+genome | 0.8861 ± 0.1632 | 0.8568 | 0.8737 | 0.8618 | 0.8856 |
| **rule_who_catalogue** | 0.8768 ± 0.1412 | 0.8388 | 0.8768 | 0.8666 | 0.8870 |
| **rule_rrdr** (catalogue-free) | 0.8746 ± 0.1332 | 0.8454 | 0.8746 | 0.8596 | 0.8895 |

### 3.1 The WHO catalogue adds almost nothing over "any RRDR mutation"

The catalogue-based rule scores **AUROC 0.8768** against the catalogue-free RRDR rule's **0.8746** — a difference of 0.0022, far inside the fold-to-fold standard deviation of ±0.13. On AUPRC the catalogue rule is actually *worse* (0.8388 vs 0.8454).

This matters beyond the baseline comparison. The WHO rule is the clinically standard predictor and encodes 141 graded rpoB entries; the RRDR rule encodes one fact — that codons 426–452 matter. On this cohort the elaborate annotation buys essentially nothing over the crude positional rule. And the comparison **flatters** the catalogue, because WHO grades were derived in part from CRyPTIC observations, so it is being scored partly on its own training data.

### 3.2 Adding features beyond rpoB does not help

Genome-wide features at ≥1% frequency made both model types **worse** (logreg AUPRC 0.9216 → 0.8568; gbm 0.9111 → 0.9010). The control region `dnaE1` changed gradient boosting negligibly (0.9111 → 0.9134). Rifampicin resistance is an rpoB phenomenon and the data say so: extra genomic context adds variance, not signal. This is also a useful negative control — a model that gained a lot from `dnaE1` would have been learning population structure rather than mechanism.

### 3.3 Enormous between-country heterogeneity

Per-fold AUROC for `logreg:rpoB` ranges from **0.4856 (Sweden)** to **0.9985 (United States)**. Two folds are pathological and should not be read as model failures:

| Fold | n | Prevalence | logreg AUROC | Why |
|---|---|---|---|---|
| Sweden | 370 | **0.941** | 0.4856 | 94% resistant — almost no negatives to rank against |
| Spain | 586 | **0.024** | 0.7461 | 2.4% resistant — 14 positives in total |

Every model, including both rules, collapses on Sweden (rule_rrdr AUROC 0.5052). This is a property of the fold, not of the models: ranking metrics are unstable when one class nearly vanishes. **A single pooled development number would have hidden this entirely**, which is why per-fold distributions are reported.

### 3.4 Reverse-complement consistency: the StrandXAI finding replicates on a real clinical task

Measured **only on the sequence CNN**, where reverse-complementing genuinely changes the input.

| | RC agreement (mean ± sd over folds) | AUROC |
|---|---|---|
| **Unaugmented CNN**, 3 seeds | **0.4574** | 0.9216 / 0.9189 / 0.9110 |
| **RC-augmented CNN**, 3 seeds | **0.8963** | 0.9253 / 0.9232 / 0.9191 |

Per seed, unaugmented: 0.5024, 0.4325, 0.4374. Augmented: 0.8410, 0.9301, 0.9178.

**A CNN trained on authentic rpoB sequences from clinical isolates agrees with itself on a sequence and its reverse complement at chance (0.457), while classifying rifampicin resistance at AUROC 0.92.** This is the Steps 2–8 result — previously shown on synthetic benchmarks and real read backgrounds with synthetic labels — now reproduced on a real biomedical task with real clinical labels.

**It is not free.** AUROC barely moves (0.9216 → 0.9253), so discrimination hides the problem entirely. Balanced accuracy does not: **0.6040 → 0.8507**, and across seeds 0.60/0.73/0.69 unaugmented against 0.85/0.82/0.83 augmented. The unaugmented models are not less able to rank isolates; they are unusable at a fixed decision threshold. Anyone reporting AUROC alone would conclude augmentation does not matter.

---

## 4. Sealed test evaluation

The protocol was frozen from development results alone and written to `results/step_10b/frozen_protocol.json`. The test partition (**7,949 isolates**, 4 countries, prevalence 0.3940) was then scored **once**.

| Model | AUROC | AUPRC | Balanced acc. | Sens. | Spec. | ECE | Brier |
|---|---|---|---|---|---|---|---|
| **cnn** (no RC aug.) | **0.9739** | 0.9502 | 0.9489 | 0.9250 | 0.9728 | 0.0333 | 0.0392 |
| **cnn_rc** (RC aug.) | 0.9733 | **0.9512** | 0.9434 | 0.9138 | 0.9730 | 0.0362 | 0.0420 |
| **logreg : rpoB** | 0.9689 | 0.9462 | **0.9540** | 0.9403 | 0.9676 | 0.0252 | 0.0382 |
| gbm : rpoB+control | 0.9596 | 0.9483 | 0.9497 | 0.9342 | 0.9651 | **0.0189** | 0.0433 |
| **rule_rrdr** (catalogue-free) | 0.9324 | 0.9141 | 0.9324 | 0.9017 | 0.9630 | 0.0611 | 0.0611 |

### 4.1 Test scores are higher than cross-validation, and that is not progress

Test AUROC (0.93–0.97) exceeds development CV AUROC (0.87–0.93). This is **not** evidence that the models generalise unusually well. The CV figures are means over 11 country folds that include Sweden (94% resistant) and Spain (2.4% resistant), where ranking metrics are near-degenerate for every model. The test partition pools four countries at a moderate prevalence (0.249–0.551) and contains no such fold. **The two numbers are not comparable**, and the honest reading is that the development CV is the harder and more informative evaluation.

### 4.2 The gap between models is small; the gap to a one-line rule is not large either

A logistic regression on rpoB variants reaches AUROC 0.9689 and the best balanced accuracy (0.9540). The sequence CNN reaches 0.9739. The catalogue-free RRDR rule — "any SNV in codons 426–452" — reaches **0.9324 with 90.2% sensitivity and 96.3% specificity**, with no training at all.

The practical distance between a transparent one-line rule and a 164k-parameter CNN on this task is about **4 AUROC points**. That is a real difference but a modest one, and it should temper any claim that deep models are necessary for rifampicin resistance prediction. Rifampicin is close to the easiest case in TB resistance: the mechanism is concentrated in one short, well-characterised region.

### 4.3 Per-country and per-lineage

`rule_rrdr`, per test country:

| Country | n | Prevalence | AUROC | Sens. | Spec. |
|---|---|---|---|---|---|
| China | 1,026 | 0.249 | 0.9452 | 0.9059 | 0.9844 |
| India | 3,325 | 0.494 | 0.9325 | 0.9233 | 0.9417 |
| Italy | 1,834 | 0.551 | 0.9146 | 0.8754 | 0.9538 |
| Vietnam | 1,764 | 0.126 | 0.9185 | 0.8565 | 0.9805 |

`cnn_rc`, per lineage:

| Lineage | n | Prevalence | AUROC | Balanced acc. |
|---|---|---|---|---|
| lineage1 | 861 | 0.145 | **0.9101** | **0.8385** |
| lineage2 | 3,305 | 0.520 | 0.9765 | 0.9600 |
| lineage3 | 1,543 | 0.358 | 0.9634 | 0.8992 |
| lineage4 | 2,089 | 0.331 | 0.9783 | 0.9498 |
| mixed | 120 | 0.358 | 0.9446 | 0.8732 |

**Lineage 1 is consistently the weakest** (AUROC 0.9101, balanced accuracy 0.8385, against 0.978 / 0.950 for lineage 4). Lineage 1 is also the least prevalent in development (7.0%). Performance is not uniform across the phylogeny, and a single aggregate number conceals a ~0.07 AUROC and ~0.11 balanced-accuracy deficit for an entire lineage.

### 4.4 Calibration transfers poorly, and isotonic regression made one model worse

Raw probabilities are reasonably calibrated out of the box (ECE 0.019–0.036 for the trained models; 0.061 for the rule, which emits only 0 and 1).

**Isotonic calibration, fitted on out-of-fold development predictions, failed to transfer**: for the unaugmented CNN it moved ECE from **0.0333 to 0.2573** and Brier from **0.0392 to 0.1721** — several times worse. For the other models it was roughly neutral to slightly harmful (logreg 0.0252 → 0.0261; gbm 0.0189 → 0.0327).

This is reported rather than quietly dropped. The mapping learned on 11 development countries at prevalence 0.277 does not hold on four different countries at prevalence 0.394. **Recalibration on development data is not safe to assume for a new country**, which is a practical finding for any deployment claim and an argument against reporting only post-calibration numbers.

### 4.5 Sensitivity analyses

Both prespecified scenarios leave the conclusions unchanged (logistic regression on rpoB, scored on the same sealed test set):

| Scenario | n train | AUROC | AUPRC | Balanced acc. |
|---|---|---|---|---|
| Primary | 19,714 | 0.9689 | 0.9462 | 0.9540 |
| **580-pair scenario** — also drop the 62 development isolates on the unjudgeable side of a cross-partition pair | 19,652 | 0.9693 | 0.9464 | 0.9541 |
| **High-callability training only** — drop all 514 low-callability development isolates | 19,200 | 0.9704 | — | 0.9532 |

ΔAUROC for the 580-pair scenario is **+0.00035**. The residual leakage risk flagged in Step 10A does not materially affect performance.

**Quality stratification:** the test partition contains only **17** low-callability isolates, so stratified test AUROC is indistinguishable from the primary figure for every model (e.g. 0.9739 vs 0.9739 for the CNN). The stratification is reported for completeness; the test partition simply does not contain enough low-quality genomes for it to bite.

---

## 5. Why unaugmented RC agreement falls below 0.5 *(superseded framing — see the claim audit)*

Agreement of 0.3809 on test and 0.4574 in development is below 0.5. **The 0.5 baseline is invalid here** (claim audit §1): with a degenerate reverse marginal the correct chance level is the marginal expectation, and Cohen's kappa is exactly 0.000. The mechanism described below is correct and is what matters; the comparison to 0.5 is not. That needed explaining rather than reporting, so a diagnostic was run **on development data only** (3,000 held-out development isolates; the test partition was not read a second time):

| | Forward AUROC | Forward positive rate | **RC positive rate** | Mean P(forward) | **Mean P(RC)** | Agreement |
|---|---|---|---|---|---|---|
| **Unaugmented** | 0.9859 | 0.2437 | **1.0000** | 0.1875 | **0.9999** | **0.2437** |
| **RC-augmented** | 0.9849 | 0.2930 | 0.2843 | 0.3725 | 0.2921 | 0.9913 |

**The unaugmented CNN assigns probability ≈ 0.9999 to *every* reverse-complemented sequence.** It does not disagree with itself at random; it collapses to a single confident class. Agreement therefore equals the forward positive rate — 0.2437 against a measured 0.2437 — and that is why it lands below chance rather than at it.

The same arithmetic explains the test figure: forward sensitivity 0.9250 and specificity 0.9728 at prevalence 0.3940 imply a forward positive rate of 0.381, and the observed RC agreement was 0.3809.

This is a sharper statement than "strand-inconsistent". A reverse-complemented rpoB sequence is, to an unaugmented model, so far out of distribution that the model answers "resistant" with near-total confidence regardless of input — while remaining an excellent classifier (AUROC 0.986) in the forward orientation. RC augmentation removes the effect entirely (RC positive rate 0.2843 against a forward 0.2930) at no discrimination cost (0.9849 vs 0.9859).

---

## 6. Scientific findings

**F1 — The strand-equivariance failure replicates on a real clinical task.**
*(Restated after the claim audit.)* A CNN that ranks clinical isolates at **AUROC 0.9845 in the forward orientation ranks them at 0.4834 — chance — on the reverse complement of the same DNA**. Reverse-orientation AUROC is threshold- and marginal-free, so it needs no chance baseline; the earlier agreement-vs-0.5 framing is withdrawn. This is the project's central result, previously demonstrated only on synthetic benchmarks (Steps 2–6) and on real read backgrounds carrying synthetic labels (Step 7). It now holds with real genomes and real clinical labels. RC augmentation fixes it at no measurable cost to discrimination.

**F2 — Discrimination metrics hide the failure completely.**
Unaugmented and augmented CNNs differ by 0.0006 AUROC on test. On RC agreement they differ by more than 0.59. Any evaluation reporting AUROC alone would conclude that augmentation is unnecessary. This is a concrete, real-data instance of the Step 3–8 theme that different evaluation axes disagree.

**F3 — The WHO catalogue adds essentially nothing over a positional rule here.**
Catalogue rule AUROC 0.8768 vs catalogue-free RRDR rule 0.8746 in development — a 0.0022 gap inside a ±0.13 fold spread, and the catalogue rule is *worse* on AUPRC. Since WHO grades were derived partly from CRyPTIC observations, this comparison already favours the catalogue. For rifampicin, the information is overwhelmingly "is there a mutation in the RRDR".

**F4 — A transparent rule is a strong baseline.**
"Any SNV in rpoB codons 426–452", with no training, reaches test AUROC 0.9324, sensitivity 0.9017, specificity 0.9630. The best learned model gains about 4 AUROC points. Deep sequence models are not *necessary* for this task.

**F5 — Extra genomic context hurts.**
Genome-wide features at ≥1% frequency reduced development AUPRC from 0.9216 to 0.8568 (logistic regression). The `dnaE1` control region changed results negligibly — a clean negative control indicating the models are using rpoB mechanism rather than population structure.

**F6 — Performance is not uniform across the phylogeny.**
Lineage 1 test AUROC 0.9101 and balanced accuracy 0.8385, against 0.9783 / 0.9498 for lineage 4. Aggregate numbers conceal a substantial deficit for an entire lineage.

**F7 — Calibration does not transfer across countries.**
Isotonic calibration fitted on development out-of-fold predictions made the unaugmented CNN's expected calibration error roughly eight times worse on the test countries (0.0333 → 0.2573). Raw probabilities were better calibrated than recalibrated ones.

**F8 — The leakage correction was not load-bearing for accuracy.**
Removing the 62 isolates of the 580-pair scenario changed test AUROC by +0.00035. The Step 10A audit was still necessary — it is what allows the claim that performance is not inflated by clonal leakage — but the correction itself did not move the numbers.

---

## 7. Limitations

1. **Rifampicin is the easy case.** Resistance is concentrated in one short, well-characterised region. Nothing here should be extrapolated to drugs with diffuse or poorly-characterised mechanisms; a 93% AUROC from a one-line rule is a property of this phenotype.
2. **Test performance exceeds CV performance** because the test countries contain no near-degenerate fold. The development CV is the harder evaluation and the more honest estimate of between-country generalisation.
3. **Two development folds are near-degenerate** (Sweden 94% resistant, Spain 2.4%), and ranking metrics there are unstable for every model, including the rules.
4. **Four test countries only.** China, India, Italy and Vietnam are not a global sample, and the sealed design means this cannot be enlarged without a new sequestration.
5. **The WHO-rule comparison is not independent.** WHO grades were derived in part from CRyPTIC observations, so that baseline is partly scored on its own evidence base. It is reported as a reference point, never as ground truth.
6. **The CNN sees only rpoB.** It cannot discover resistance mechanisms outside the region it is given, so its ceiling is set by the region choice, not by the architecture.
7. **Indels are features, not sequence edits.** The coordinate-anchored representation masks indel spans and carries them as separate features, so the sequence model cannot use indel *context*. 103 rpoB indel calls are affected.
8. **No external cohort.** Every isolate comes from the CRyPTIC compendium. Country holdout is within-study independence, not external validation.
9. **One architecture, one region, 12 epochs.** No architecture search was performed; the CNN configuration was fixed in advance and not tuned.
10. **The 293 non-*M. tuberculosis* MTBC isolates** remain in the cohort. They were flagged in Step 10A as a potential species shortcut; with only 1% of the cohort the effect is small, but it is not zero and was not separately ablated here.

---

## 8. What Step 10B does not claim

- No clinical deployment or patient-benefit claim. This is retrospective research on a curated compendium.
- No claim that the models' *explanations* are correct — explanation evaluation is Step 11 and remains gated by Step 10A's finding that no non-circular, resistance-specific explanation ground truth exists.
- No claim that RC agreement measured on the variant models means anything: their representation is orientation-normalised, and the outputs record that explicitly instead of printing a vacuous 1.0.
- No claim that calibrated probabilities are trustworthy on an unseen country — §4.4 shows the opposite.

---

## 9. Reproducibility

| Artifact | Path |
|---|---|
| This report | `reports/step_10b_amr_prediction.md` |
| Preparation summary | `results/step_10b/preparation.json` |
| Per-fold CV results | `results/step_10b/cv_folds.json` |
| CV summary | `results/step_10b/cv_summary.json` |
| **Frozen protocol** | `results/step_10b/frozen_protocol.json` |
| Sealed test results | `results/step_10b/test_results.json` |
| Sensitivity analyses | `results/step_10b/sensitivity_analyses.json` |
| RC diagnosis | `results/step_10b/rc_diagnosis.json` |
| Code | `src/strandxai/step10b/` |
| Tests | `tests/test_step10b_prediction.py` |
| Job scripts | `scripts/step10b_{prepare,cv,test}.sbatch` |

Large arrays stay under `$WORK/strandxai/step10b/` (sequences 97 MB, variant records 109 MB) and are never committed.

**SLURM jobs:** `496036` prepare (devel, 2m52s), `496131` cross-validation (mi2101x, 49m41s), `496200` sealed test (mi2101x, 1m08s), `496208`/`496209` sensitivity and diagnosis (devel). All CPU except the CNN, which used one MI210.

**A note on the first CV attempt.** Job `496047` failed after 42 minutes when the CNN hit `hipErrorFileNotFound` at the final Linear layer — the known hipBLASLt gfx90a defect on this cluster's `pytorch/2.10.0`. Convolutions are unaffected because MIOpen does not route through hipBLASLt, which is why the failure surfaced only at the GEMM. The fix is the documented two-part workaround in `src/strandxai/nn/rocm_compat.py` (`DISABLE_ADDMM_CUDA_LT=1` **and** `preferred_blas_library("hipblas")`); neither switch suffices alone. Checkpointing after every model was added at the same time, so a late failure can no longer discard completed work.

Rerun:

```
sbatch scripts/step10b_prepare.sbatch
sbatch scripts/step10b_cv.sbatch
python -m strandxai.step10b.cli freeze --out-dir results/step_10b
sbatch scripts/step10b_test.sbatch        # once, after freezing
```
