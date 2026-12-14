# Step 6A-FixedEpoch — Matched Training Budget for Models B and C

**Status.** Complete. 48 training runs finished (24 primary + 24 replicate), 0 failures.
**Commit of the code that ran.** `bbb516e` (branch `worktree-step06a-fixed-epoch`; the figure-label fix and this report are in the commit after it).
**Experiment.** SLURM job `610984`, partition `mi2101x`, 1x AMD Instinct MI210, 31 m 10 s. Smoke test: job `610979` (`devel`, 4 m 07 s).
**Results.** [`results/step_06a_fixed_epoch/`](../results/step_06a_fixed_epoch/) · **Config.** [`configs/step06a_fixed_epoch.json`](../configs/step06a_fixed_epoch.json)
**Preserved.** Step 6A code, configs, `results/step_06a/` and `$WORK/.../step_06a/` were only read.

---

## 1. The concern

> "The architectural comparison is somewhat confounded by different realized
> training durations (because of early stopping in some cases), making it
> difficult to attribute improvements solely to receptive field size."
> — M. Patterson

Step 6A's own report (§10.1) had already flagged this as *not fully excluded*.

## 2. Audit of the original Step 6A runs (job 488278)

Sources are listed in [`original_audit.csv`](../results/step_06a_fixed_epoch/original_audit.csv). No epoch count was inferred from wall-clock time.

* **B.** Everything comes from the job's own records: the full per-epoch history CSV, plus epochs run, best epoch and seconds per run. The log and the CSV agree at every logged epoch (0 disagreements).
* **C.** C's per-epoch history and per-run seconds in `$WORK/.../step_06a/C_dilated/training/` were **overwritten on 2026-10-31** by a later 101 bp run that reused the directory. Epochs run and best epoch are therefore recovered from the job log (`early stop at epoch N (best epoch M)`) and, for the three runs that hit the 60-epoch cap, from the `best_epoch` stored in the checkpoint. The learning curve survives only at epoch 1 and every 5th epoch (`original_val_curves.csv`, `source=log`).
* **Checkpoint authenticity.** All 24 original checkpoints, re-scored on the test split, reproduce the committed per-run test accuracies in `results/step_06a/classification_metrics.csv` exactly.

Updates per epoch = ⌈1 400 training sequences / 64⌉ = 22 (no `drop_last`).

| Model | Len | Aug | Seed | Epochs run | Best val epoch | Early stop? | Updates run | Updates to **selected** ckpt | Train s |
|---|---|---|---|---|---|---|---|---|---|
| B | 150 | std | 0 | 18 | 8 | yes | 396 | 176 | 5.81 |
| B | 150 | std | 1 | 25 | 15 | yes | 550 | 330 | 3.67 |
| B | 150 | std | 2 | 22 | 12 | yes | 484 | 264 | 3.31 |
| B | 150 | RC | 0 | 37 | 27 | yes | 814 | 594 | 5.48 |
| B | 150 | RC | 1 | 18 | 8 | yes | 396 | 176 | 2.65 |
| B | 150 | RC | 2 | 27 | 17 | yes | 594 | 374 | 4.21 |
| B | 300 | std | 0 | 25 | 15 | yes | 550 | 330 | 6.18 |
| B | 300 | std | 1 | 17 | 7 | yes | 374 | 154 | 3.55 |
| B | 300 | std | 2 | 25 | 15 | yes | 550 | 330 | 5.17 |
| B | 300 | RC | 0 | 28 | 18 | yes | 616 | 396 | 5.99 |
| B | 300 | RC | 1 | 24 | 14 | yes | 528 | 308 | 5.19 |
| B | 300 | RC | 2 | 33 | 23 | yes | 726 | 506 | 7.30 |
| C | 150 | std | 0 | 29 | 19 | yes | 638 | 418 | n/a¹ |
| C | 150 | std | 1 | 51 | 41 | yes | 1122 | 902 | n/a¹ |
| C | 150 | std | 2 | 60 | 53 | **cap** | 1320 | 1166 | n/a¹ |
| C | 150 | RC | 0 | 47 | 37 | yes | 1034 | 814 | n/a¹ |
| C | 150 | RC | 1 | 51 | 41 | yes | 1122 | 902 | n/a¹ |
| C | 150 | RC | 2 | 55 | 45 | yes | 1210 | 990 | n/a¹ |
| C | 300 | std | 0 | 44 | 34 | yes | 968 | 748 | n/a¹ |
| C | 300 | std | 1 | 42 | 32 | yes | 924 | 704 | n/a¹ |
| C | 300 | std | 2 | 51 | 41 | yes | 1122 | 902 | n/a¹ |
| C | 300 | RC | 0 | 60 | 58 | **cap** | 1320 | 1276 | n/a¹ |
| C | 300 | RC | 1 | 60 | 60 | **cap** | 1320 | 1320 | n/a¹ |
| C | 300 | RC | 2 | 39 | 29 | yes | 858 | 638 | n/a¹ |

¹ Overwritten; only the aggregate survives (505 s for all 12 C runs versus 70.9 s for B, from `results/step_06a/experiment_summary.json`).

**The confound was real and large.** The checkpoint Step 6A actually evaluated had **328 ± 131** optimizer updates for B against **898 ± 264** for C, a 2.7-fold difference. Early stopping ended every B run (epochs 17–37). C ran 29–60 epochs, and three C runs were themselves cut off by the 60-epoch cap while still improving (best epochs 53, 58, 60).

## 3. Design of the controlled experiment

* Architectures: B (undilated, RF 25 bp) and C (dilated 1/2/4/8, RF 71 bp) as in Step 6A, **163 841 parameters each** (verified at runtime).
* Data: the same V2-B records, splits and loader construction (`build_dataloaders`). Optimizer, LR (1e-3), weight decay (1e-2), batch size (64) and loss are unchanged.
* **Exactly 60 epochs = 1 320 optimizer updates per run**, with no early stopping and no best-checkpoint restoration. Checkpoints at epochs 10, 20, …, 60 are the live weights of that epoch. The epoch-60 snapshot is asserted to equal the final weights.
* Grid: 2 architectures × 2 lengths × {standard, RC-augmented} × seeds {0, 1, 2} = 24 runs, ordered pair by pair.
* **Trainer.** [`step06a_fixed_epoch/trainer.py`](../src/strandxai/step06a_fixed_epoch/trainer.py) is a copy of `nn.train.train_model` without the stopping and restoration logic; Step 6A's trainer is untouched. On CPU it reproduces `train_model`'s trajectory **bitwise**, for standard and RC-augmented training, including with the extra per-epoch read-only measurements (unit tests).
* **Matching, verified in all 12 pairs** ([`matching_checks.csv`](../results/step_06a_fixed_epoch/matching_checks.csv)):
  * identical initial weights (SHA-256 over all parameters and buffers);
  * identical minibatch order and identical augmented input tensors at every epoch (per-epoch hashes);
  * identical update counts (1 320 = 1 320).

  Dropout masks are drawn from the same GPU generator in the same order, but this was not hashed.
* **Pre-specified primary endpoint** (in the config before any run): forward-strand **test accuracy on incorrect-spacing (`bad_spacing`) negatives at epoch 60**, threshold 0.5. The definition is identical to `step06a.pipeline.negative_subtype_analysis`.
* Learning curves use validation data only. Test data were scored at the six fixed checkpoints and never used to select anything.

### 3.1 GPU non-determinism (found by the smoke test)

The ROCm build has no deterministic kernel for `adaptive_max_pool2d_backward`, and `use_deterministic_algorithms` is set to warn only. The smoke test's repeat of one B run gave a different trajectory. The full job therefore trained the whole grid **twice**. Replicate 1 is primary by pre-specification; replicate 2 (`results/.../replicate_2/`) is a robustness check.

| | Replicate 1 = replicate 2 (bitwise, epoch 60) | Replays the original Step 6A checkpoint bitwise |
|---|---|---|
| **C** | 12/12 | 6/6 at 150 bp; 0/6 at 300 bp (test-decision agreement 0.917–0.973) |
| **B** | 0/12 | 0/12 (test-decision agreement 0.817–0.983) |

So C trains deterministically on this platform and B does not. "Seed" therefore means *same initialization, data order and augmentation*, not a bit-identical trajectory, and the new runs are fresh replications of the original protocol rather than exact continuations of it.

## 4. Results

### 4.1 Primary endpoint — test accuracy on incorrect-spacing negatives at epoch 60

Values are mean ± SD over 3 seeds. CIs are 95 % crossed bootstrap intervals (seeds × test sequences, 10 000 replicates).

| Stratum | B | C | C − B (pp) | 95 % CI (pp) | C > B |
|---|---|---|---|---|---|
| 150 bp, standard | 0.185 ± 0.116 | 0.951 ± 0.028 | **+76.5** | [+61.1, +90.7] | 3/3 |
| 150 bp, RC-aug. | 0.222 ± 0.064 | 0.821 ± 0.126 | **+59.9** | [+45.7, +72.8] | 3/3 |
| 300 bp, standard | 0.121 ± 0.038 | 0.958 ± 0.028 | **+83.6** | [+72.1, +92.7] | 3/3 |
| 300 bp, RC-aug. | 0.230 ± 0.103 | 0.830 ± 0.073 | **+60.0** | [+47.9, +72.1] | 3/3 |
| **All 12 pairs** | **0.190 ± 0.086** | **0.890 ± 0.093** | **+70.0** (SD 12.9) | **[+64.2, +75.7]** | **12/12** |

* Seed-level differences (mean of the 4 strata within a seed): +69.2, +70.2, +70.6 pp.
* Exact sign-flip test on the 12 pair differences: p = 2/4096 = 0.00049. On the 3 seed-level differences: p = 0.25, the smallest value three seeds can produce.
* Every one of the 12 per-pair item-bootstrap intervals excludes zero; the smallest lower bound is +38.9 pp ([`paired_differences_epoch60.csv`](../results/step_06a_fixed_epoch/paired_differences_epoch60.csv)).
* **Replicate 2:** B 0.168, C 0.890, C − B **+72.1 pp** [+65.7, +78.3], 12/12.

### 4.2 Secondary endpoints at epoch 60 (all 12 pairs)

| Endpoint | B | C | C − B | 95 % CI | C > B |
|---|---|---|---|---|---|
| Overall accuracy | 0.751 ± 0.029 | 0.954 ± 0.016 | +20.3 pp | [+18.2, +22.4] | 12/12 |
| Balanced accuracy | 0.751 ± 0.029 | 0.954 ± 0.016 | +20.3 pp | [+18.2, +22.4] | 12/12 |
| AUROC | 0.803 ± 0.026 | 0.991 ± 0.008 | +0.188 | [+0.168, +0.209] | 12/12 |
| AUPRC | 0.737 ± 0.035 | 0.990 ± 0.008 | +0.253 | [+0.219, +0.279] | 12/12 |
| Positive-class accuracy | 0.822 ± 0.074 | 0.982 ± 0.017 | +15.9 pp | [+11.6, +20.8] | 12/12 |
| `a_only` negatives | 0.966 ± 0.025 | 0.953 ± 0.029 | −1.3 pp | [−5.5, +2.6] | 4/12 (1 tie) |
| `b_only` negatives | 0.951 ± 0.053 | 0.942 ± 0.045 | −0.9 pp | [−5.8, +3.9] | 5/12 (2 ties) |
| Test BCE loss | 1.219 ± 0.371 | 0.160 ± 0.068 | −1.059 | — | C lower 12/12 |
| Validation loss | 1.012 ± 0.255 | 0.164 ± 0.064 | −0.848 | — | C lower 12/12 |
| Training loss | 0.072 ± 0.050 | 0.018 ± 0.011 | −0.054 | — | C lower 12/12 |
| Optimizer updates | 1 320 | 1 320 | 0 | — | — |

Balanced accuracy equals overall accuracy because the test set is exactly 50 % positive. Per-stratum values are in [`stratified_summary_epoch60.csv`](../results/step_06a_fixed_epoch/stratified_summary_epoch60.csv).

### 4.3 Original (early stopping) versus fixed 60 epochs

**Deliverable A.** Twelve runs per architecture; ± is SD over runs.

| | B, original | B, 60 epochs | C, original | C, 60 epochs |
|---|---|---|---|---|
| Updates in evaluated checkpoint | 328 ± 131 | **1 320** | 898 ± 264 | **1 320** |
| Test acc., incorrect spacing | 0.139 ± 0.138 | 0.190 ± 0.086 | 0.904 ± 0.077 | 0.890 ± 0.093 |
| Test accuracy | 0.768 ± 0.047 | 0.751 ± 0.029 | 0.948 ± 0.024 | 0.954 ± 0.016 |
| Test AUROC | 0.805 ± 0.013 | 0.803 ± 0.026 | 0.987 ± 0.013 | 0.991 ± 0.008 |

| Paired C − B gap (12 pairs) | Original | Fixed 60 epochs | Change |
|---|---|---|---|
| Incorrect-spacing accuracy | +76.5 pp (SD 10.7) | +70.0 pp (SD 12.9) | −6.4 pp |
| Overall accuracy | +18.0 pp (SD 5.9) | +20.3 pp (SD 3.4) | +2.3 pp |
| AUROC | +0.181 | +0.188 | +0.006 |

Per-run detail: [`original_vs_fixed.csv`](../results/step_06a_fixed_epoch/original_vs_fixed.csv).

### 4.4 Does B catch up? (validation curves; test values only descriptive)

* B's validation incorrect-spacing accuracy stays at **0.12–0.25** (seed means at epochs 50–60) in every stratum. Its slope over epochs 41–60 averages +0.0011 per epoch (range −0.0073 to +0.0046), which is flat (Fig. A).
* **B fits the spacing rule on its training data but not on new data.** At epoch 60, B's eval-mode accuracy on *training-set* incorrect-spacing negatives is 0.963 on average (≥0.99 on average in the standard runs; lowest single run 0.865). Validation accuracy on the same subtype stays near 0.2, so B memorizes training examples it cannot generalize from.
* **B's validation loss reaches its minimum at epochs 10–32 and then rises** to 1.01 by epoch 60 (Fig. B). C's minimum falls at epochs 42–59. Longer training overfits B; if anything, C is the model a 60-epoch budget still limits.
* C passes 0.80 validation incorrect-spacing accuracy within 20–30 epochs in the standard runs. RC-augmented C is slower and noisier, settling at 0.76–0.77 (seed mean) by epoch 60.

### 4.5 Figures

All are in [`results/step_06a_fixed_epoch/figures/`](../results/step_06a_fixed_epoch/figures/) as vector PDF (TrueType fonts embedded) and 600 dpi PNG, at 122 mm LNCS text width, in the Okabe–Ito palette (B orange, C blue).

* **Fig. A** `figA_val_bad_spacing_accuracy`: validation incorrect-spacing accuracy versus epoch. Thin lines are seeds, the thick line is the mean, and ▼ marks where Step 6A's early stopping ended each run.
* **Fig. B** `figB_val_loss`: validation loss versus epoch, same layout.
* **Fig. C** `figC_epoch60_test_comparison`: epoch-60 test accuracy (primary endpoint and overall), with each seed's B and C joined by a line.
* **Fig. D** `figD_original_vs_fixed_epoch`: each run's original early-stopped result joined to its fixed-epoch result.

Validation curves are noisy from epoch to epoch because each length has only 49 (150 bp) or 39 (300 bp) validation incorrect-spacing negatives.

## 5. Interpretation

**Does C outperform B under identical training budgets?** Yes. Both models made 1 320 updates on identical minibatches from identical initial weights. C is better on the primary endpoint by +70.0 pp [+64.2, +75.7] and wins all 12 pairs; replicate 2 gives +72.1 pp, also 12/12.

**Does B eventually catch up?** Not within 60 epochs, and the curves give no sign it would. Its validation accuracy on the spacing subtype is flat, its validation loss has been rising since epochs 10–32, and it has already fit the training examples of that subtype. This is a failure to generalize, not a lack of training.

**Does the difference persist across seeds?** Yes: in all 12 pairs, both replicates, and with seed-level differences of +69 to +71 pp. With only three seeds, though, a seed-level test cannot go below p = 0.25. The evidence for consistency is the 12/12 direction and the size of the effect, not a small seed-level p-value.

**Is the improvement concentrated on the spacing-dependent subtype?** Yes. C − B is +70.0 pp on incorrect-spacing negatives against −1.3 and −0.9 pp (CIs spanning zero) on the motif-absent subtypes, which B already solves at ≥0.95. Positive-class accuracy also improves (+15.9 pp), which is consistent with C treating "both motifs, valid gap" as a unit. The overall-accuracy gain (+20.3 pp) is essentially these two components.

**Does early stopping explain the original gap?** No. Matching the budget moved the primary gap from +76.5 to +70.0 pp, a 6.4 pp (8 %) narrowing. That narrowing comes from B's mean rising 0.139 → 0.190, which is within B's run-to-run variation (replicate 2: 0.168). The overall-accuracy gap *widened* from +18.0 to +20.3 pp. The direction of the original confound was also the reverse of the worry: early stopping cut B off near its validation-loss minimum, so it *protected* B rather than starving it.

**What residual confounders remain?**

1. **Receptive field and dilation are confounded by design.** B and C differ in dilation only, so every difference between them is simultaneously "larger receptive field" and "dilated, sparse sampling".
2. **Padding and boundary handling differ.** C's last layer pads 16 bp per side against B's 2 bp. For a global-max-pooled model this changes which edge positions contribute.
3. **Hyperparameters are shared, not tuned per model.** They were not tuned for either model. Because B fits its training data, a different optimizer setting is unlikely to fix it. Stronger regularization was not tested.
4. **The budget is one budget, 60 epochs.** It favors neither model in the direction of the concern, since C was the one still improving.
5. **Numerical non-determinism.** B is not bitwise reproducible on this GPU stack (§3.1). The 12/12 result holds in both replicates.
6. **Scope and power.** One synthetic benchmark, three seeds, and 54–55 incorrect-spacing test sequences per length.

**How much can be attributed to receptive field versus dilation itself?** This experiment cannot split the two. It establishes that, at **fixed parameters, data, initialization, minibatch order and number of updates**, the dilated network beats the undilated one by about 70 pp on the spacing-dependent subtype. It does not show whether reach or the dilated sampling pattern causes this. Mechanistically, receptive field is the more plausible cause: B's 25 bp field cannot span the 46 bp rule, and B behaves exactly like a motif counter (it fits training examples but generalizes at about 0.2). That is an argument, not a test. Two controls would separate the factors:

* **Dilated but short:** dilations chosen so the RF stays below 46 bp. Does dilation without reach help?
* **Undilated but wide:** for example larger kernels or a pooling stage reaching ≥ 71 bp. Does reach without dilation help? Larger kernels change the parameter count, so this control would need capacity matching.

Neither was run, since both fall outside this brief.

## 6. Manuscript-ready text

**Results paragraph (Deliverable F).**
> To rule out training duration as an explanation for the architectural
> difference, we retrained Models B (undilated, receptive field 25 bp) and C
> (dilated, 71 bp; both 163,841 parameters) for exactly 60 epochs (1,320
> optimizer updates) without early stopping, using identical data, splits,
> hyperparameters, initial weights, minibatch order and augmentation draws
> within each of 12 paired conditions (2 sequence lengths × 2 augmentation
> settings × 3 seeds). In the original experiment the evaluated checkpoints had
> received 328 ± 131 (B) versus 898 ± 264 (C) updates. Under the matched
> budget, Model C classified incorrect-spacing negatives correctly in
> 89.0 ± 9.3% of cases versus 19.0 ± 8.6% for Model B at epoch 60, a paired
> difference of +70.0 percentage points (95% CI +64.2 to +75.7, crossed bootstrap
> over seeds and test sequences), with C better in all 12 pairs. The advantage
> was confined to the spacing-dependent subtype: accuracy on motif-absent
> negatives was indistinguishable (B 0.966/0.951, C 0.953/0.942). Overall
> accuracy rose from 0.751 to 0.954 and AUROC from 0.803 to 0.991. Model B did
> not converge toward C: its validation accuracy on incorrect-spacing negatives
> remained at 0.12–0.25 while it fitted 96% of the corresponding training
> examples, and its validation loss rose after epochs 10–32. Matching the budget
> changed the original gap only marginally (+76.5 to +70.0 pp), so early
> stopping does not account for the difference.

**Limitations paragraph (Deliverable G).**
> Models B and C differ only in dilation, so this comparison cannot separate the
> effect of receptive-field size from that of dilated sampling itself; controls
> that vary reach and dilation independently are needed for that attribution.
> The analysis uses three training seeds, which bounds any seed-level test
> (minimum attainable p = 0.25); we therefore rely on the consistency of the
> effect across all 12 paired conditions and on a crossed bootstrap that
> resamples both seeds and the shared test sequences. Training on our GPU
> platform was not bitwise reproducible for Model B because a pooling
> backward kernel is non-deterministic; a full replicate of all runs gave the
> same conclusion (+72.1 pp, 12/12 pairs). Hyperparameters were shared rather
> than tuned per architecture, a single 60-epoch budget was examined, and the
> result is established on one synthetic benchmark with 54–55 incorrect-spacing
> test sequences per length.

**Response to Prof. Patterson (Deliverable H).**
> Thank you. This was a fair concern: in Step 6A the checkpoints we evaluated
> had seen 2.7 times more optimizer updates for the dilated model (898 vs 328
> on average), because early stopping ended every undilated run after 17–37
> epochs. We have repeated the comparison with the budget fixed at exactly 60
> epochs (1,320 updates) and no early stopping. Within each of 12 pairs the two
> models also share initial weights, minibatch order and augmentation draws.
> The result is unchanged in substance. The dilated model's advantage on the
> spacing-dependent negatives is +70.0 pp (95% CI 64.2–75.7; 12/12 pairs)
> versus +76.5 pp originally, and an independent replicate gives +72.1 pp.
> Longer training does not help the undilated model: it fits 96% of the
> training examples of that subtype but stays near 20% on held-out ones, and
> its validation loss has been rising since epochs 10–32. Early stopping was
> therefore protecting it rather than holding it back. One caveat that this
> experiment cannot remove: because B and C differ only in dilation, we can
> attribute the gain to "the dilated, larger-receptive-field architecture" but
> not separately to receptive-field size versus dilation per se. We have
> revised the text accordingly and propose two short controls if you think the
> distinction matters for the paper.

## 7. Is the concern resolved? (Deliverable I)

**The training-duration confound is resolved.** With identical updates, data order and initialization, the gap persists at essentially its original size, in every pair and in both replicates, and the learning curves show B is not converging toward C.

**"Attribute improvements solely to receptive field size" is not fully resolved,** and this experiment cannot resolve it. The comparison is equally a dilation comparison (§5, items 1–2). The manuscript should say "the dilated architecture with a receptive field covering the motif pair" rather than "receptive field alone", unless the two controls in §5 are run.

## 8. Reproducibility (Deliverable D)

```bash
cd ~/strandxai                      # at commit containing scripts/step06a_fixed_epoch.sbatch
mkdir -p "$WORK/strandxai/outputs/step_06a_fixed_epoch/logs"
sbatch scripts/step06a_fixed_epoch.sbatch          # mi2101x, ~31 min, 0.1x charge
# optional smoke test first (devel, ~4 min; writes only to $WORK/.../step_06a_fixed_epoch_smoke)
sbatch scripts/step06a_fixed_epoch_smoke.sbatch
```

The job runs four stages: `audit` (original Step 6A runs), `train` (24 runs, then replicate 2), `analyze` (tables and figures), and the tests. The script **resumes**: runs whose `runs/<id>.json` is complete and has a matching config hash are skipped. To rerun stages individually inside a job:

```bash
python -m strandxai.step06a_fixed_epoch.cli audit   --device cuda
python -m strandxai.step06a_fixed_epoch.cli train   [--only L150_standard_seed0 ...] [--force]
python -m strandxai.step06a_fixed_epoch.cli analyze
```

The sbatch scripts set `PYTHONPATH=$REPO/src:$PYTHONPATH`. The venv's editable install points at the main checkout, and the `pytorch/2.10.0` module supplies torch through `PYTHONPATH`, so the order matters.

**Environment.** `pytorch/2.10.0` module (torch 2.10.0+rocm7.1, HIP 7.1.25424; the module swaps the post-2026-12-08 default `rocm/10.2` for `rocm/7.1.0`), venv `$WORK/venvs/strandxai` (Python 3.12.12), `DISABLE_ADDMM_CUDA_LT=1` plus the hipBLAS route from `nn/rocm_compat.py`, 1× MI210. Full provenance (git commit, node, job id) is recorded in every `runs/*.json`.

**Tests.** Job 610984 passed 40 tests: `test_step06a_fixed_epoch.py` (11), `test_dilated_architecture.py` and `test_nn_training.py`. The new tests cover the bitwise equivalence with `train_model`, no early stopping, the update count, the final snapshot being the live weights, B/C matching of initialization, order and augmentation, metric definitions against sklearn, the exact sign-flip test, and log parsing.

## 9. Files (Deliverables B, E)

| File | Content |
|---|---|
| `runs/<run_id>.json` (24) | full per-epoch history (train/val losses and metrics, val subtype accuracies, eval-mode train metrics, update counter), test metrics at 6 checkpoints (forward and RC), fingerprints, replay check, environment, git |
| `predictions/<run_id>.npz` | per-sequence test probabilities at each checkpoint; validation probabilities at every epoch |
| `per_epoch_history.csv` | all 1 440 epoch rows |
| `per_run_checkpoint_metrics.csv` | 144 rows (run × checkpoint epoch) |
| `paired_differences_epoch60.csv` | 12 pairs, all endpoints, per-pair item-bootstrap CI |
| `stratified_summary_epoch60.csv` | mean/SD, paired differences, CIs, counts, sign-flip p per stratum and overall |
| `checkpoint_trajectory_summary.csv`, `catch_up_validation.csv` | catch-up analysis |
| `original_audit.csv/.json`, `original_val_curves.csv` | audit of Step 6A |
| `original_vs_fixed.csv`, `gap_original_vs_fixed.csv` | Deliverable A |
| `matching_checks.csv` | initialization, order, augmentation and update matching; replay results |
| `analysis_summary.json` | machine-readable summary, including the config |
| `replicate_2/` | the same set for the robustness replicate |
| `$WORK/strandxai/outputs/step_06a_fixed_epoch/checkpoints/` | 144 checkpoints (+144 for replicate 2), 187 MB in total; SHA-256 recorded in each run JSON |

**Configuration (Deliverable E).** `configs/step06a_fixed_epoch.json`, config hash `3978b78cf30cff7b`. Code commits on branch `worktree-step06a-fixed-epoch`: `7cadb45` (implementation), `bbb516e` (the code job 610984 ran), followed by the results and report commit.

*Acknowledgement wording for the paper, as AMD requests:* "This work was supported in part by Advanced Micro Devices, Inc. under the AMD University Program's AI & HPC Cluster."
