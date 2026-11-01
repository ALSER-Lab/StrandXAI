# StrandXAI — Research Roadmap

**Central question.** Can commonly used XAI evaluation methods produce
misleading or inconsistent assessments of genomic explanation faithfulness under
biologically meaningful and artificial DNA sequence transformations?

| Step | Scope | Status |
|---|---|---|
| 1 | Synthetic DNA benchmark with known motif positions | **Complete** |
| 2 | CNN baselines (standard vs. RC-augmented) + RC prediction consistency | **Complete** |
| 3 | XAI attribution methods on the trained CNNs | **Complete** |
| 4 | Faithfulness metrics under perturbation baselines | **Complete** |
| 5 | Challenging synthetic benchmark and evaluator discrimination | **Complete** |
| 6A | Resolving the receptive-field confound | **Complete** |
| 6B | Genomic foundation models | **Complete** |
| 7 | Real sequencing-data validation | **Complete** |
| 8 | Final scientific validation and claim audit | **Complete** |

## Step 1 — Synthetic benchmark (Complete)

Commit `90e191a`. 4,000 sequences / 2,000 matched pairs at 150 and 300 bp, seed
42, 70/15/15 pair-level splits. Non-palindromic motif `ACGTTGCA`;
composition-matched negatives; precomputed reverse-complement pairs with
verified coordinate mapping. 50/50 pytest tests, 9/9 dataset validation checks.
→ [report](../reports/step_01_dataset_setup.md)

## Step 2 — CNN baseline (Complete)

Train a lightweight 1D CNN whose behaviour can later be interrogated by XAI.
Two configurations, identical architecture and splits:

- **Model A** — standard training on original sequences.
- **Model B** — training with reverse-complement augmentation.

Separate models per sequence length (150 bp, 300 bp) to avoid length
confounding; three seeds per configuration. Evaluation covers accuracy,
precision, recall, macro-F1, ROC-AUC and confusion matrices, plus
reverse-complement **prediction** consistency (agreement rate, probability
difference, flip fraction).

No XAI methods and no foundation models at this step.

Commit `3d65b2f`, job `486758` on `mi2101x` (1x MI210, 1 m 23 s). All 12 runs
converged in ~13 epochs; ROC-AUC ≥ 0.9977 everywhere and recall exactly 1.000
in all 24 evaluations, so every error is a false positive.

RC augmentation produced **no detectable change** in reverse-complement
prediction consistency — the standard model was marginally higher at both
lengths, within seed noise. Expected on a benchmark whose labels are already
strand-symmetric, and it makes Models A and B a controlled pair for Step 3:
indistinguishable as classifiers, so any divergence in their explanations
cannot be blamed on accuracy.

Carried into Step 3: prediction agreement is 96–99 %, but per-sequence
probability shifts under reverse complement reach 0.37–0.57. Decisions look
strand-stable while scores are not, and faithfulness metrics are computed from
the scores.

Running on the cluster first required working around broken hipBLASLt gfx90a
kernels in the `pytorch/2.10.0` module — see the report §5 and
`src/strandxai/nn/rocm_compat.py`.
→ [report](../reports/step_02_cnn_baseline.md)

## Step 3 — Attribution methods (Complete)

Commit `5bd2858`, job `486781` on `mi2101x` (1x MI210, 3 m 24 s). Seven
attribution variants over the 12 frozen Step 2 checkpoints: saliency (signed
and channel-L2), input×gradient, Integrated Gradients against zero and uniform
baselines, DeepLIFT (Captum), and in silico mutagenesis. 23,040 localization
rows, 22,320 consistency rows, both orientations.

**Every method finds the motif.** Precision@8 is 0.95–1.00 against a random
baseline of 0.053 (150 bp) / 0.027 (300 bp); mutagenesis reaches 1.000 and puts
74–79 % of attribution mass inside 8 positions.

**The headline is a metric artifact, not a method ranking.** Mutagenesis has
top-8 overlap 0.9993–1.0000 and cosine 0.985 across strands — perfect agreement
on the positions that matter — yet the *lowest* whole-map Spearman (0.166).
Whole-map rank correlation is dominated by the ~292 background positions whose
ordering is numerical noise. Two metrics rank mutagenesis first, one ranks it
last, with nothing but the summary statistic changing.

**Explanation disagreement does not track prediction shift.** Spearman is flat
(0.246–0.259) across strata whose mean |Δp| differs 55-fold; the sequence-level
correlation is 0.033. Parameter-randomization sanity check passes: trained vs
re-initialised attributions correlate −0.015 to +0.031.

No faithfulness claim is made — that is Step 4.
→ [report](../reports/step_03_xai_attribution.md)

## Step 4 — Metric bias experiments (Complete)

Commit `87bfbee`, job `486836` on `mi2101x` (1x MI210, 2 min). Five
perturbation operators over the 12 frozen CNNs and Step 3's stored
attributions: 37,440 faithfulness rows, 720 controlled interventions.

**The operator changes the ranking; the strand does not.** Changing only the
perturbation operator reverses up to 19.4 % of method pairs, with
`deeplift_zero` and `saliency_l2` each swinging 4 of 9 ranks — while the
oracle, random and reversed controls never move. Across orientations the
ranking is identical, so strand changes the noise, not the ordering.

**Out-of-distribution operators destroy the link to ground truth.** Spearman
between faithfulness ranking and Step 3's localization ranking is +0.54
(composition-matched) and +0.49 (random substitution) but −0.09 (zero-mask)
and −0.14 (all-A). The operators measurably are out of distribution: all-A
shifts composition L1 by 1.50, zero-mask is not DNA at all, and random
substitution creates a spurious motif in 0.46 % of sequences.

**The caveat that constrains the claim.** 95 % paired-bootstrap CIs for all six
real methods overlap each other and the oracle; only random and reversed
separate. The evaluator separates good explanations from bad ones reliably and
cannot order good ones among themselves — so the 4-rank swings are a reordering
of statistically indistinguishable scores.

Controlled intervention: replacing the planted motif with its exactly
composition-neutral matched negative drops the logit 7.44 ± 2.79 and flips
94.3 % of positives.
→ [report](../reports/step_04_faithfulness_bias.md)

## Roadmap change at Step 5

The original roadmap went straight from the metric-bias experiments to
foundation models. Step 4 made that unwise: on the `v1` benchmark every
attribution method localized the motif at 0.95–1.00 precision@8, so there was
no headroom to tell a good explanation from a slightly worse one, and any
foundation-model comparison would have inherited that ceiling. A benchmark step
was inserted and the later steps renumbered; nothing was removed.

- **Step 5** (new): challenging synthetic benchmark and evaluator discrimination.
- **Step 6** (was 5): genomic foundation models.
- **Step 7** (was 6): real sequencing-data validation.

## Step 5 — Challenging benchmark and evaluator discrimination (Complete)

Commit `f090fc2`, job `486996` on `mi2101x` (1x MI210, 9 m 47 s). Two new
benchmark conditions, 24 new CNNs, 126,720 faithfulness rows, 1,848 paired
comparisons. `v1` is untouched and still reproducible.

**V2-A (hard negatives) failed as a difficulty intervention** — accuracy 0.987
versus v1's 0.968. A two-position transposition at the motif span keeps the
nucleotide multiset identical but appears to *sharpen* the decision boundary
rather than blur it.

**V2-B (interacting motifs) worked.** Accuracy 0.774, AUC 0.808, and the
spread of XAI localization across methods widens nearly ninefold, 0.047 → 0.420.
The ranking inverts: in silico mutagenesis is the best localizer on v1 and the
worst on V2-B, because single-position perturbation is structurally blind to a
rule that needs both motifs.

**Evaluators do recognise explanation quality** when it genuinely varies:
against a ladder of synthetic explanations with mathematically known quality,
every operator recovers the ordering at Spearman +0.66 to +0.92.

**Step 4's central caveat was substantially a statistical artifact.** Step 4
asked whether methods' *individual* CIs overlapped; because methods share
sequences, the correct test is a bootstrap of the *paired* difference.
Re-analysing the same v1 data that way, 27–33 % of method pairs were
distinguishable all along. The harder benchmark still helps, mainly through
effect size: |d_z| reaches 0.80 on V2-B versus 0.32 on v1.

**Ground-truth localization and faithfulness come apart** on V2-B: mutagenesis
ranks 1st for faithfulness with the worst localization, and the label-rule
oracle ranks 15th–16th of 24 — because the global-max-pool CNN does not
implement the spacing rule. Whether V2-B's difficulty is intrinsic or an
artifact of that architecture is the open question Step 6 must settle first.
→ [report](../reports/step_05_challenging_benchmark.md)

## Step 6A — Resolving the receptive-field confound (Complete)

Commit `15c84ad`, job `488278` on `mi2101x` (1x MI210, 29 m 34 s). Step 5 left
open whether V2-B was intrinsically hard or merely hard for a global-max-pool
CNN reaching 21 bp against a rule spanning 46 bp. Three architectures on the
same data settle it; Step 5's CNN is reused, not retrained.

The design hinges on the control: B (4 layers, dilation 1, RF 25 bp) and C
(4 layers, dilations 1/2/4/8, RF 71 bp) have **identical parameter counts**, so
any gap is reach rather than capacity.

**Receptive field explains V2-B.** C reaches 0.948 accuracy (AUC 0.987) against
B's 0.768 and A's 0.774 — B, with C's parameter count, does not beat A at all.

**A and B never used spacing.** Their accuracy on `bad_spacing` negatives —
both motifs present, wrong distance — is 0.054 and 0.139, worse than guessing,
and their factorial spacing effect is −0.07, indistinguishable from zero. They
are motif *counters*; a 0.77 aggregate accuracy hid a total failure on the
rule. C reaches 0.904 and a spacing effect of +8.26.

**This revises a Step 5 headline.** V2-B's ninefold XAI localization spread
largely reflected the *model*, not the benchmark: on C the spread falls from
0.224 to 0.087. Mutagenesis's localization/faithfulness discrepancy largely
resolves, and the label-rule oracle rises from 15th–16th of 24 to 2nd of 22.

**But operator-dependence survives**, and the methods become *more*
distinguishable — 13–14 of 15 pairs separate on C versus 7–8 on B. Localization
agreement and faithfulness distinguishability moved in opposite directions on
the same models.

**A new warning for Step 6.** The stronger the model, the less strand-
equivariant it is without augmentation: RC agreement for the unaugmented
dilated model is 0.483, i.e. chance, against 0.930 when augmented.
→ [report](../reports/step_06a_architecture_confound.md)

## Step 6B — Foundation models (Complete)

Commit `e48b238`, job `488967` on `mi2101x` (1x MI210, 46 min). Nucleotide
Transformer v2 (50M, multi-species, revision `81b29e57`, CC-BY-NC-SA) on the
same V2-B data and splits, frozen-encoder and fine-tuned, 24 systems.

**A 164k-parameter CNN beats a 54M-parameter pretrained transformer here.**
Fine-tuned NT reaches 0.872 accuracy / 0.931 AUC against the dilated CNN's
0.948 / 0.987, and 0.779 vs 0.904 on spacing-violating negatives. Fine-tuning
is essential: the frozen encoder with a mean-pooled linear probe stays at
chance (0.501) after 40 epochs.

**The strand finding replicates on a second architecture.** Unaugmented, the
fine-tuned transformer agrees with itself across strands 47.4 % of the time —
chance — while classifying at 0.872 forward. Its augmentation gain (+0.427)
nearly matches the dilated CNN's (+0.447). Pretraining on multi-species
genomes did not confer strand invariance.

**Capability and explainability came apart.** The transformer classifies worse
than the CNN but its base-resolution mutagenesis localizes the motifs far
better (0.788 vs 0.444) — while ranking *last* for faithfulness under every
operator, the Step 5 dissociation re-appearing on a new architecture.

**A false negative was caught and withdrawn.** The first full run found both
systems at chance and would have concluded that foundation models cannot learn
V2-B. Its validation AUC was still rising at the epoch cap; a validation-only
pilot found lr 3e-5 over 40 epochs reaches val AUC 0.9643. The superseded run
is kept rather than deleted. Tokenization work (6-mers, an 8 bp motif always
straddling 2–3 tokens, a measured 0.80 token-resolution ceiling) means token
and base attributions are never pooled.
→ [report](../reports/step_06b_foundation_models.md)



## Step 7 — Real sequencing-read validation (Complete)

Commit `7b09081`, job `491306` on `mi2101x` (1x MI210, 26 min). Four Illumina
runs from PRJEB29504, verified against ENA before download. Two arms of the
dilated CNN differing in one thing — authentic read backgrounds versus a
length-matched 101 bp synthetic control — plus exploratory species
classification on held-out runs from independent studies.

**The strand finding replicates on real reads.** Unaugmented models agree with
themselves across strands 52.3 % of the time on real backgrounds and 48.7 % on
synthetic — both chance — while classifying at 0.99 forward. Across a CNN, a
pretrained transformer and real sequencing data, RC augmentation is a
requirement, not an option.

**Evaluator behaviour transfers from synthetic to real** (rank Spearman +0.84
to +0.92), so the Steps 3–6 results are not an artifact of uniform synthetic
background.

**But operator disagreement largely vanishes here** — reversal rates
0.017–0.056 against up to 0.51 in Steps 5–6A. Reported as a scope condition:
the instability needs a hard task or near-tied methods, and at 101 bp with
AUC 1.000 the operators agree. The report states this rather than repeating the
earlier headline unconditionally.

**Which method wins depends on the background.** In silico mutagenesis leads on
synthetic (0.600) and falls to 4th on real (0.434), while integrated gradients
leads on real (0.620) — qualifying a Step 5 claim. Real backgrounds also widen
the between-method spread (0.266 vs 0.165), discriminating methods better than
uniform synthetic sequence.

Two deviations from the brief, both deliberate and recorded: the verified runs
are 101 bp rather than 150, and the study has one run per species, so 150 bp
alternatives would have confounded species with study and platform. Batch
control was preferred, with a length-matched synthetic control added so the
real-vs-synthetic contrast varies background realism only.
→ [report](../reports/step_07_real_sequencing_validation.md)

## Step 8 — Final scientific validation (Complete)

Jobs `491346`, `492494`, `492514` on `mi2101x`. This step tried to break the
project's claims rather than extend them.

**The strand result survived falsification.** A model strand-invariant *by
construction* scores exactly 1.0000 agreement through the identical pipeline,
a deliberately asymmetric one 0.577, and the RC transform is an involution
preserving labels and masks. The chance-level agreement is a model property,
not a measurement artifact. It then replicated a fourth time after leakage
correction: CNN 0.5017, fine-tuned Nucleotide Transformer 0.4923 ± 0.0162.

**Two claims were withdrawn.** The Step 7 real-vs-synthetic XAI reversal does
not replicate under matched subsampling — and, more strongly, three analyses of
the same real backgrounds give three different winning methods, so no ranking
of XAI methods on real reads is supportable under this design.

**Genomic leakage was real and is now fixed by construction** — 4.7–20.6 % of
placed reads sat in split-spanning windows; 10 kb blocks with 200 bp buffers
give 1391 blocks and 0 spanning splits. Correcting it left classification and
strand results unchanged (planted-motif labels give no incentive to memorise
background) but moved XAI localization by up to 0.135. The guarantee covers
mapped, retained reads only (65.5 %), and retention is strongly species-biased
(*B. subtilis* 22.9 %).

**Mapping is specific but incomplete** (24–86 %). *B. subtilis* aligns at 0.950
identity — a divergent strain; the *spizizenii* hypothesis was tested and
refuted.
→ [report](../reports/step_08_final_scientific_validation.md)
 · [claims](paper_claims.md) · [manuscript outline](manuscript_outline.md)

## Next phase — StrandGuard (proposed; execution gated)

**Step 8 — Final scientific audit:** Experiments complete and reported ([report](../reports/step_08_final_scientific_validation.md)); **awaiting scientific review**. Covered dataset-size matching, reference-region leakage audit and correction, RC falsification, foundation-model real-read evaluation, and claim reconciliation ([claims](paper_claims.md)).

**Steps 9–14 — StrandGuard applied-methods research:** Proposed only, NOT started. Full scope, data/label safeguards, go/no-go criteria and deliverables: [StrandGuard application roadmap](strandguard_roadmap.md).

| Step | Focus | Status |
|---|---|---|
| 8 | Final StrandXAI scientific validation and audit | **Experiments complete; pending review** |
| 9 | TB drug-resistance application feasibility, phenotype and variant provenance | **Complete — CONDITIONAL GO** |
| 10 | Leakage-resistant resistance prediction and biological controls | Proposed |
| 11 | StrandGuard calibrated explanation-reliability algorithm | Proposed |
| 12 | Strong baseline comparisons, ablations, selective risk–coverage evaluation | Proposed |
| 13 | External-isolate validation, mutation rarity, triage utility | Proposed |
| 14 | Evidence-based venue decision and manuscript planning | Proposed |

**Execution rule:** Finish and scientifically review Step 8 first. Start each subsequent step only after explicit authorization; no new downloads, training jobs, or manuscript work are initiated by this roadmap change.

## Step 9 — Biomedical application feasibility (Complete)

Feasibility study only; no training and no StrandGuard implementation.
**Decision: CONDITIONAL GO** for *M. tuberculosis* rifampicin resistance on the
CRyPTIC compendium.
→ [report](../reports/step_09_application_feasibility.md)

Every source was probed live rather than taken from a publication. CRyPTIC is
openly retrievable from EMBL-EBI (HTTP 200): 12,287 isolates, of which
**10,310 are usable** for rifampicin (HIGH/MEDIUM phenotype quality, binary
R/S) at **41.2 % resistant** — 6,063 S / 4,247 R. Per-isolate masked VCFs are
~24 KB each (~258 MB for the cohort), and lineage joins at 100 % coverage.

**Conditional, because of confounding rather than availability.** Per-site
resistance ranges 0.097–0.935 across 11 sites — a **9.7-fold spread** — so the
primary evaluation must hold out entire sites; the proposed split does that
(test sites 03/10, n=2,159, rate 0.421 against an overall 0.412) with subjects
grouped within site. Lineage still shifts after site-holdout (test 46 % L2 /
45 % L4 vs train 31 % / 48 %) and is reported, not hidden. Clonality beyond
subject is listed as a condition, to be audited with the published pairwise
SNP-distance matrix rather than assumed benign.

**The binding scientific constraint is explanation ground truth.** Of 1,599
rpoB × rifampicin catalogue entries, only **141** are graded "Associated with
resistance" while **825 (52 %) are "Uncertain significance"** — so catalogue
silence is not evidence of an explanation error, and overlap alone cannot be
the error target. WHO grades are used strictly as independent evidence and
never as training labels. No external cohort was established; site-holdout is
within-study independence only.
