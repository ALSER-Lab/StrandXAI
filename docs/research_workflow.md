# StrandXAI — Research Workflow

Permanent rules for reporting, reproducibility and version control. They apply
from Step 2 onward and are not optional.

## Deliverables per step

Every completed research step ships all of:

1. **Tested source code** under `src/strandxai/`.
2. **Experiment configurations** under `configs/` — committed, not improvised at
   the command line.
3. **Small machine-readable result files** under `results/step_NN/` (CSV/JSON).
4. **A Markdown scientific report** at `reports/step_NN_<name>.md`.
5. **Figures** under `results/step_NN/` (PNG).
6. **Updated roadmap** — `docs/roadmap.md`.
7. **Updated report index** — `reports/README.md`.
8. **Git commit and push** with a meaningful message, e.g.
   `step-02: train CNN DNA classifiers and report RC consistency`.
9. **Verification of the remote commit** — local and remote SHA compared
   explicitly after the push.

## Reporting rules

- **Never invent results.** Every number in a report is copied from a file under
  `results/`, produced by code in the repository.
- **Distinguish observation from hypothesis.** Findings state what was measured;
  anything predicted, expected or inferred is labelled as a hypothesis.
- **Report failures and blockers honestly.** If training did not run, the step is
  marked *In Progress* with job identifiers and the next commands, not presented
  as complete.
- **State the commit** each report describes.
- Report mean ± standard deviation across seeds, and say how many seeds ran.
- No hyperparameter tuning against the test set; checkpoint selection uses
  validation data only.

## Reproducibility rules

- Fixed seeds, recorded in the config and in the result files.
- Environment versions (Python, PyTorch, ROCm, partition, GPU model) recorded in
  every experiment summary.
- Dataset identity pinned by SHA-256 digest, so a report can be tied to the
  exact data it describes.
- Checkpoints are referenced by **path and SHA-256 checksum**; the checksum is
  committed, the checkpoint is not.
- Automated tests accompany new code and must pass before a step is marked
  complete.

## Repository hygiene

- **Never force-push. Never silently overwrite existing work.** History is
  append-only; earlier steps stay reproducible.
- **Never commit credentials, tokens or private keys.**
- **Never commit** full datasets, model checkpoints, or any large binary.
  `.gitignore` enforces this; bulk artifacts live under `$WORK`.
- Figures and small result files are committed so reports render on GitHub
  without the cluster.

## Cluster rules (AMD HPC Fund)

- The login node is for editing, packaging and seconds-long CPU tests only.
  **No training, inference or benchmarking on the login node**, and never on its
  GPUs.
- Training runs through SLURM with an explicit partition, node/task count and
  wallclock limit, plus the lab QoS `alloc_malser_04012026_03312027`.
- Prefer the cheapest sufficient partition: `devel` (0.1x, 30 min) for smoke
  tests, `mi2101x` (0.1x, 12 h) for real runs.
- Checkpoints, datasets and logs go to `$WORK`; `$HOME` is a 24 GB quota for
  code.
- Acknowledge AMD support in any publication arising from this work.
