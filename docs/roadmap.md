# StrandXAI — Research Roadmap

**Central question.** Can commonly used XAI evaluation methods produce
misleading or inconsistent assessments of genomic explanation faithfulness under
biologically meaningful and artificial DNA sequence transformations?

| Step | Scope | Status |
|---|---|---|
| 1 | Synthetic DNA benchmark with known motif positions | **Complete** |
| 2 | CNN baselines (standard vs. RC-augmented) + RC prediction consistency | **In progress** |
| 3 | XAI attribution methods on the trained CNNs | Not started |
| 4 | Faithfulness metrics under perturbation baselines | Not started |
| 5 | Genomic foundation models | Not started |
| 6 | Real-data validation | Not started |

## Step 1 — Synthetic benchmark (Complete)

Commit `90e191a`. 4,000 sequences / 2,000 matched pairs at 150 and 300 bp, seed
42, 70/15/15 pair-level splits. Non-palindromic motif `ACGTTGCA`;
composition-matched negatives; precomputed reverse-complement pairs with
verified coordinate mapping. 50/50 pytest tests, 9/9 dataset validation checks.
→ [report](../reports/step_01_dataset_setup.md)

## Step 2 — CNN baseline (In progress)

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
→ [report](../reports/step_02_cnn_baseline.md)

## Step 3 — Attribution methods (Not started)

Saliency / input×gradient, integrated gradients across baselines,
DeepLIFT/DeepSHAP, occlusion, *in silico* mutagenesis. Two metric families kept
deliberately separate:

- **Ground-truth agreement** against the known motif masks from Step 1.
- **Model faithfulness** (deletion/insertion, comprehensiveness, sufficiency).

## Step 4 — Metric bias experiments (Not started)

The core experiment: strand consistency of faithfulness scores, baseline
sensitivity, composition confounding, and ground-truth-versus-faithfulness
divergence. See `docs/experiment_protocol.md` §1 for hypotheses H1–H4.

## Step 5 — Foundation models (Not started)

Extend to pretrained genomic models (e.g. DNABERT-family, Nucleotide
Transformer) to test whether the metric artifacts are architecture-specific.

## Step 6 — Real-data validation (Not started)

Replicate the key findings on a real benchmark (e.g. TF ChIP-seq), where the
ground truth is approximate rather than exact.
