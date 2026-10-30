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
| 5 | Genomic foundation models | Not started |
| 6 | Real-data validation | Not started |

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

## Step 5 — Foundation models (Not started)

Extend to pretrained genomic models (e.g. DNABERT-family, Nucleotide
Transformer) to test whether the metric artifacts are architecture-specific.

## Step 6 — Real-data validation (Not started)

Replicate the key findings on a real benchmark (e.g. TF ChIP-seq), where the
ground truth is approximate rather than exact.
