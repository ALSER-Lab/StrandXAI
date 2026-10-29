# StrandXAI — Report Index

Scientific reports for each completed research step. Every report records what
was actually run and measured; hypotheses are labelled as such and kept
separate from observed findings.

| Step | Report | Status | Commit | Summary |
|---|---|---|---|---|
| 1 | [Synthetic DNA benchmark](step_01_dataset_setup.md) | Complete | `90e191a` | 4,000 sequences, 2,000 matched pairs, 150/300 bp, seed 42. 50/50 tests and 9/9 dataset checks passed. |
| 2 | [CNN baseline + RC consistency](step_02_cnn_baseline.md) | See report | — | Standard vs. reverse-complement-augmented 1D CNNs; classification metrics and RC prediction consistency. |

## Conventions

- Every report states the commit it describes.
- Numerical results in reports are copied from machine-readable files under
  `results/`, never retyped from memory.
- Large artifacts (datasets, checkpoints) live under `$WORK` and are referenced
  by path and checksum, never committed.

See [`docs/research_workflow.md`](../docs/research_workflow.md) for the full
reporting and reproducibility rules, and [`docs/roadmap.md`](../docs/roadmap.md)
for project progress.
