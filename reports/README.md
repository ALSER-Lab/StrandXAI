# StrandXAI — Report Index

Scientific reports for each completed research step. Every report records what
was actually run and measured; hypotheses are labelled as such and kept
separate from observed findings.

| Step | Report | Status | Commit | Summary |
|---|---|---|---|---|
| 1 | [Synthetic DNA benchmark](step_01_dataset_setup.md) | Complete | `90e191a` | 4,000 sequences, 2,000 matched pairs, 150/300 bp, seed 42. 50/50 tests and 9/9 dataset checks passed. |
| 2 | [CNN baseline + RC consistency](step_02_cnn_baseline.md) | Complete | `3d65b2f` | 12 runs (2 lengths x 2 configs x 3 seeds) on 1x MI210. ROC-AUC ≥ 0.9977, recall 1.000 throughout. RC augmentation gave no detectable consistency gain; per-sequence RC probability shifts reach 0.57. 89/89 tests passed. |
| 3 | [XAI attribution + strand consistency](step_03_xai_attribution.md) | Complete | `5bd2858` | 7 attribution variants over 12 CNNs. Precision@8 0.95–1.00 vs random 0.053/0.027. Mutagenesis: top-8 overlap 1.000 across strands but lowest whole-map Spearman (0.166) — the metric inverts the method ranking. Explanation disagreement does not track prediction shift. 144/144 tests passed. |
| 4 | [Perturbation faithfulness + evaluator bias](step_04_faithfulness_bias.md) | Complete | `87bfbee` | 5 operators x 6 methods + 3 controls over 12 CNNs, 37,440 rows. Changing only the perturbation operator reverses up to 19.4 % of method pairs (4-rank swings) while controls never move; OOD operators invert the sign of agreement with ground truth. But all real methods' bootstrap CIs overlap, so the disturbed ranking was never resolvable. 195/195 tests passed. |
| 5 | [Challenging benchmark + evaluator discrimination](step_05_challenging_benchmark.md) | Complete | `f090fc2` | Two new benchmarks, 24 CNNs, 126,720 rows. V2-A failed (easier than v1); V2-B works — XAI localization spread widens 0.047 → 0.420 and mutagenesis flips from best to worst. Evaluators do track known explanation quality (Spearman +0.66 to +0.92). Step 4's "methods indistinguishable" was a statistical artifact: with the correct paired test, 27–33 % of v1 pairs separated all along. 241/241 tests passed. |
| 6A | [Resolving the architecture confound](step_06a_architecture_confound.md) | Complete | `15c84ad` | Dilated CNN (RF 71 bp) reaches 0.948 on V2-B vs 0.768 for an undilated control with identical parameters — receptive field, not capacity. The Step 2/5 CNN never used spacing (bad_spacing accuracy 0.054). Step 5's wide XAI spread largely reflected the model: it falls 0.224 → 0.087. Operator-dependence survives and pairs become more distinguishable (13–14/15). 277/277 tests passed. |
| 6B | [Genomic foundation models](step_06b_foundation_models.md) | Complete | `e48b238` | Nucleotide Transformer v2 on V2-B. A 164k-param CNN beats the 54M-param transformer (0.948 vs 0.872); frozen encoder stays at chance. The strand finding replicates: unaugmented NT agrees across strands 47 % of the time while classifying at 0.872. Its mutagenesis localizes best (0.788) yet ranks last for faithfulness. A false-negative "foundation models fail" result was caught as undertraining and withdrawn. 292/292 tests passed. |
| 7 | [Real sequencing-read validation](step_07_real_sequencing_validation.md) | Complete | `7b09081` | Four verified Illumina runs; V2-B rule on authentic read backgrounds vs a length-matched synthetic control. Strand inconsistency replicates on real reads (52.3 % agreement, chance). Evaluator rankings transfer synthetic→real (ρ +0.84–0.92), but operator disagreement largely vanishes (reversal 0.017–0.056) — a scope condition on Steps 4–6A. Mutagenesis leads on synthetic, 4th on real. 314/314 tests passed. |
| 8 | [Final scientific validation](step_08_final_scientific_validation.md) | Complete | see HEAD | Falsification controls confirm the strand result is real (by-construction model scores exactly 1.0000); replicated post-leakage-correction on CNN (0.5017) and NT (0.4923). Genomic-block splits give 0/1391 spanning blocks. Two claims withdrawn: the real-vs-synthetic XAI reversal, and any XAI ranking on real reads — three analyses give three winners. |
| 9 | [Biomedical application feasibility](step_09_application_feasibility.md) | Complete — **CONDITIONAL GO** | see HEAD | CRyPTIC verified live at EMBL-EBI: 10,310 usable rifampicin isolates (41.2 % R), 100 % lineage coverage, ~258 MB of VCFs. Conditional on confounding, not availability: per-site resistance spans 9.7-fold, so sites must be held out. Binding constraint is explanation ground truth — only 141 of 1,599 rpoB entries are graded resistance-associated, 52 % uncertain. No external cohort established. |

## Conventions

- Every report states the commit it describes.
- Numerical results in reports are copied from machine-readable files under
  `results/`, never retyped from memory.
- Large artifacts (datasets, checkpoints) live under `$WORK` and are referenced
  by path and checksum, never committed.

See [`docs/research_workflow.md`](../docs/research_workflow.md) for the full
reporting and reproducibility rules, and [`docs/roadmap.md`](../docs/roadmap.md)
for project progress.
