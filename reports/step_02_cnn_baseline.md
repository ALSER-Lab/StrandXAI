# Step 2 — CNN Baseline and Reverse-Complement Prediction Consistency

**Status.** Complete.
**Commit described.** `3d65b2f`.
**Experiment.** SLURM job `486758`, partition `mi2101x`, 1x AMD Instinct MI210, 1 m 23 s wallclock.
**Results.** [`results/step_02/`](../results/step_02/)

---

## 1. Research objective

Step 2 produces the classifier that later steps will interrogate with XAI. It
is deliberately not a modelling contribution: the CNN exists so that Steps 3–4
have a model whose decision rule we already know the ground truth for, since
the Step 1 benchmark records exactly where the discriminative motif sits.

The step also makes a first measurement that matters for the project's central
question. If the same sequence read on the opposite strand is the *same*
biological object, then a model's prediction should not depend on which strand
it was handed. We measure that here at the level of **predictions**. Whether
*explanations* are equally strand-stable is the Step 3/4 question, and nothing
in this report answers it.

## 2. Dataset

Unchanged from Step 1 (commit `90e191a`); no data was regenerated.

| Property | Value |
|---|---|
| Sequences | 4,000 (2,000 matched positive/negative pairs) |
| Lengths | 150 bp and 300 bp, trained separately |
| Motif | `ACGTTGCA` (non-palindromic), or its reverse complement |
| Negatives | Composition-matched to their partner |
| Splits | 70/15/15 at the **pair** level — 1,400 train / 300 val / 300 test per length |
| Seed | 42 |

Splits are taken from Step 1 and never re-drawn. Both members of a matched
pair stay in the same split, so a model cannot meet a sequence in training and
its near-identical partner at test time. The leakage check re-runs on every
experiment and is recorded in `experiment_summary.json`:

```json
"leakage_check": {"n_records": 4000, "n_pairs": 2000, "leaked_pairs": [],
                  "leaked_sequences": 0, "duplicate_sequences": 0,
                  "label_mismatches": [], "rc_label_mismatches": [], "passed": true}
```

## 3. Architecture

A deliberately small 1D CNN over one-hot DNA (`A,C,G,T` → 4 channels):

| Stage | Configuration |
|---|---|
| Conv blocks | 3x (Conv1D → BatchNorm → ReLU), channels 64/64/128, kernels 11/7/5 |
| Pooling | Global max pool over position |
| Head | Dropout 0.2 → Linear(128→64) → ReLU → Linear(64→1) |
| Output | One logit, `BCEWithLogitsLoss` |
| Parameters | 81,537 |

Global max pooling is the deliberate choice: it makes the model
position-agnostic, so a motif is detectable wherever it occurs, which is the
property Step 3's attribution methods will be probing.

## 4. Training configurations

Two configurations, identical in architecture, data and splits, differing only
in augmentation:

- **Model A — standard.** Trains on sequences as given.
- **Model B — RC-augmented.** Each training sequence may be replaced by its
  reverse complement, label preserved. Validation and test are never augmented.

| Hyperparameter | Value |
|---|---|
| Optimiser | AdamW, lr 1e-3, weight decay 0.01 |
| Batch size | 64 |
| Max epochs | 60 (early stopping, patience 10) |
| Checkpoint selection | Best **validation** ROC-AUC only |
| Seeds | 0, 1, 2 |
| Decision threshold | 0.5 |

No hyperparameter was tuned against the test set; the test split was read once,
after checkpoint selection. Every run early-stopped, between epoch 12 and 15
(mean 13.2), far below the 60-epoch cap.

## 5. HPC environment

| Component | Value |
|---|---|
| Node | `k006-006-v7`, partition `mi2101x` |
| GPU | 1x AMD Instinct MI210 (`gfx90a`) |
| PyTorch | 2.10.0+rocm7.1 (`module load pytorch/2.10.0`) |
| HIP | 7.1.25424 |
| Python / NumPy | 3.12.12 / 2.4.3 |
| Wallclock / charge | 1 m 23 s on a 0.1x partition |

### A ROCm defect had to be worked around first

The first submission (job `486739`) failed after 35 s. Every GEMM aborted with
`hipErrorFileNotFound` while convolutions ran fine. With `AMD_LOG_LEVEL=4` the
HIP runtime names the file:

```
hipModuleLoad ( .../torch/lib/hipblaslt/library/Kernels.so-000-gfx90a.hsaco )
hip_fatbin.cpp:473 : Cannot map the file descriptor
```

The module's hipBLASLt gfx90a code objects are present and non-empty but
cannot be mapped, and unlike the rocBLAS bundle beside them they ship no
`-xnack+`/`-xnack-` variants, so the runtime has no fallback and reports the
file as missing. The rocBLAS gfx90a kernels in the same install are intact.

`strandxai.nn.rocm_compat` therefore keeps every GEMM off hipBLASLt. Two
switches are needed and **neither works alone** — verified separately on the
GPU:

| Switch | Fixes | Alone |
|---|---|---|
| `DISABLE_ADDMM_CUDA_LT=1` | fused `addmm` (`gemm_and_bias`) | insufficient |
| `preferred_blas_library("hipblas")` | plain GEMM / `matmul` | fixes matmul, not `Linear` |

`DISABLE_ADDMM_HIP_LT` and `TORCH_BLAS_PREFER_HIPBLASLT` are **silently
ignored** by this build — neither string occurs in `libtorch_hip.so`. Both are
plausible-looking and both do nothing, which is worth recording for anyone
debugging the same failure on this cluster.

This is a site/module defect, not a property of MI210 hardware, and the
workaround is a no-op on a healthy install (`STRANDXAI_SKIP_ROCM_COMPAT=1`
bypasses it). Whether it was active is recorded in every result file:

```json
"rocm_blas_workaround": {"addmm_env": "1", "preferred_blas": "hipblas",
                         "env_applied": true, "backend_applied": true}
```

**Numerical caveat.** Routing GEMMs to rocBLAS instead of hipBLASLt can change
results in the last bits. It does not affect the validity of anything below,
but exact reproduction requires the same BLAS path.

## 6. Classification results

Test set, 300 sequences per length. Mean ± sd over seeds 0/1/2.

### 150 bp

| Model | Orientation | Accuracy | Precision | Recall | Macro-F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| A standard | forward | 0.9711 ± 0.0212 | 0.9464 ± 0.0370 | 1.0000 ± 0.0000 | 0.9711 ± 0.0213 | 0.9996 ± 0.0006 |
| A standard | RC | 0.9733 ± 0.0208 | 0.9503 ± 0.0369 | 1.0000 ± 0.0000 | 0.9733 ± 0.0209 | 0.9989 ± 0.0014 |
| B RC-aug | forward | 0.9811 ± 0.0019 | 0.9636 ± 0.0036 | 1.0000 ± 0.0000 | 0.9811 ± 0.0019 | 0.9994 ± 0.0009 |
| B RC-aug | RC | 0.9767 ± 0.0120 | 0.9557 ± 0.0218 | 1.0000 ± 0.0000 | 0.9766 ± 0.0120 | 0.9998 ± 0.0003 |

### 300 bp

| Model | Orientation | Accuracy | Precision | Recall | Macro-F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| A standard | forward | 0.9622 ± 0.0324 | 0.9320 ± 0.0550 | 1.0000 ± 0.0000 | 0.9621 ± 0.0326 | 0.9985 ± 0.0002 |
| A standard | RC | 0.9578 ± 0.0366 | 0.9249 ± 0.0606 | 1.0000 ± 0.0000 | 0.9576 ± 0.0369 | 0.9994 ± 0.0009 |
| B RC-aug | forward | 0.9578 ± 0.0164 | 0.9227 ± 0.0285 | 1.0000 ± 0.0000 | 0.9577 ± 0.0165 | 0.9977 ± 0.0011 |
| B RC-aug | RC | 0.9544 ± 0.0236 | 0.9177 ± 0.0403 | 1.0000 ± 0.0000 | 0.9543 ± 0.0238 | 0.9987 ± 0.0010 |

### Confusion matrices, summed over seeds and both orientations

| Length | Model | TN | FP | FN | TP |
|---|---|---|---|---|---|
| 150 | A standard | 850 | 50 | 0 | 900 |
| 150 | B RC-aug | 862 | 38 | 0 | 900 |
| 300 | A standard | 828 | 72 | 0 | 900 |
| 300 | B RC-aug | 821 | 79 | 0 | 900 |

**Recall is exactly 1.000 in all 24 evaluations — not one false negative in
3,600 positive predictions.** Every error is a false positive. The task is
easy in the direction it was built to be easy: a planted 8-mer is always found,
and the only mistakes are composition-matched negatives that happen to contain
something motif-like. ROC-AUC ≥ 0.9977 everywhere, so the residual errors are
threshold artefacts rather than ranking failures — at 0.5 the models are
slightly over-eager, not confused.

## 7. Reverse-complement prediction consistency

Each test sequence is scored, then its Step 1 reverse complement is scored, and
the two are compared. Mean ± sd over seeds.

| Length | Model | Agreement | Flip fraction | mean &#124;Δp&#124; | median &#124;Δp&#124; | max &#124;Δp&#124; | Prob. correlation |
|---|---|---|---|---|---|---|---|
| 150 | A standard | 0.9867 ± 0.0058 | 0.0133 ± 0.0058 | 0.0337 ± 0.0064 | 0.0152 ± 0.0101 | 0.3676 ± 0.1223 | 0.9896 ± 0.0023 |
| 150 | B RC-aug | 0.9822 ± 0.0069 | 0.0178 ± 0.0069 | 0.0310 ± 0.0117 | 0.0097 ± 0.0040 | 0.4996 ± 0.0648 | 0.9875 ± 0.0071 |
| 300 | A standard | 0.9689 ± 0.0222 | 0.0311 ± 0.0222 | 0.0416 ± 0.0070 | 0.0136 ± 0.0102 | 0.5704 ± 0.1901 | 0.9795 ± 0.0045 |
| 300 | B RC-aug | 0.9633 ± 0.0088 | 0.0367 ± 0.0088 | 0.0445 ± 0.0122 | 0.0212 ± 0.0126 | 0.4588 ± 0.1059 | 0.9811 ± 0.0069 |

Accuracy is essentially orientation-independent (largest mean drop 0.0044,
smaller than its own sd), so neither configuration is meaningfully better on one
strand than the other.

## 8. Standard versus RC-augmented

**Observed.** RC augmentation did **not** improve reverse-complement prediction
consistency. The standard model scored marginally *higher* agreement at both
lengths (0.9867 vs 0.9822 at 150 bp; 0.9689 vs 0.9633 at 300 bp). Both gaps are
smaller than the seed-to-seed spread, so the honest reading is **no detectable
difference**, not a win for either. Classification accuracy is likewise within
noise, except a modest RC-augmented gain at 150 bp (0.9811 ± 0.0019 vs
0.9711 ± 0.0212) that rests mainly on the standard model's higher variance.

**Why this is unsurprising, and a caution.** The Step 1 benchmark labels a
sequence positive if it contains the motif *or its reverse complement*. The
task is already strand-symmetric by construction, so a standard model must
learn both orientations to fit the training data at all, and augmentation adds
little. **Hypothesis (untested):** on a dataset where only the forward motif
carries the label, the two configurations would separate sharply. Nothing here
tests that.

**The result that matters for Step 3.** Agreement is high but not perfect, and
the aggregate hides the spread: mean &#124;Δp&#124; is ~0.03–0.04, yet
max &#124;Δp&#124; reaches **0.37–0.57**. Individual sequences shift by half the
probability range under an operation that preserves their biological content.
These models are strand-consistent *on average and in their decisions*, while
being visibly strand-sensitive *in their scores* on particular inputs.

Faithfulness metrics are computed from exactly those per-sequence scores, not
from accuracy. So a metric evaluated on the forward strand and on the reverse
strand may disagree on individual sequences even for a model whose decisions
look strand-stable. **This is a hypothesis for Steps 3–4, not a finding** — it
is the mechanism the project was built to test, and Step 2 establishes only
that the prerequisite score instability exists.

## 9. Figures

| File | Content |
|---|---|
| [`training_curves.png`](../results/step_02/training_curves.png) | Train/val loss and val ROC-AUC per epoch, all 12 runs |
| [`confusion_matrices.png`](../results/step_02/confusion_matrices.png) | Confusion matrices per length/model/orientation |
| [`rc_consistency.png`](../results/step_02/rc_consistency.png) | Forward vs RC probabilities and &#124;Δp&#124; distribution |

## 10. Automated tests

**89 passed**, 0 failed — 50 from Step 1, 33 added with the Step 2
implementation, 6 added with the BLAS workaround. The suite runs on the login
node (CPU) and was re-run inside job `486758` on the MI210 node.

Step 2 tests cover one-hot encoding, Conv1D tensor shapes, label handling,
split integrity and pair co-location, checkpoint save/reload equality,
inference reproducibility, and that the two BLAS switches are actually set
(a silent regression there does not raise — it makes every GPU run abort).

## 11. Scientific interpretation

1. The benchmark is learnable and the classifier is a usable XAI subject:
   ROC-AUC ≥ 0.9977 across all 12 runs, converging in ~13 epochs with 81,537
   parameters.
2. Errors are **entirely** false positives. Any Step 3 analysis of "what the
   model got wrong" is an analysis of negatives that look motif-like.
3. Strand consistency is high in decisions, imperfect in scores. The
   decision-level view (98–99 % agreement) would license "this model is
   strand-invariant"; the score-level view (max &#124;Δp&#124; up to 0.57)
   does not. Which summary one reports changes the conclusion.
4. 300 bp is consistently slightly harder and less strand-consistent than
   150 bp — the same motif in more background sequence.
5. RC augmentation bought nothing measurable **on this strand-symmetric
   benchmark**. This constrains later claims: any Step 3/4 difference between
   Model A and Model B cannot be attributed to a classification-performance gap,
   because there isn't one.

## 12. Limitations

- **Synthetic data.** One fixed 8-mer against composition-matched negatives.
  Real regulatory sequence has degenerate motifs, co-occurring factors and
  correlated background. Nothing here generalises to genomic data without
  Step 6.
- **Three seeds.** Enough to show these differences are within noise; not
  enough for a powered test of a small true effect.
- **One architecture.** A small CNN with global max pooling. Findings may not
  transfer to attention models or models with positional encoding.
- **Prediction consistency only.** Explanation consistency is untested. The
  Step 3 hypothesis in §8 is stated as a hypothesis for exactly this reason.
- **The task is easy.** Near-ceiling AUC compresses the dynamic range of any
  faithfulness metric computed on it; a harder variant may be needed in Step 4.
- **Decision threshold fixed at 0.5.** Since every error is a false positive,
  agreement and flip-fraction would change under a tuned threshold.
- **BLAS path.** Results were produced through rocBLAS, not hipBLASLt (§5).

## 13. Reproduction

```bash
# Step 1 data (already present; regenerates identically from seed 42)
python -m strandxai.data.cli generate --config configs/synthetic_v1.json

# Step 2, on a GPU node — never on the login node
sbatch scripts/train_step02.sbatch            # mi2101x, ~1.5 min, 0.1x charge

# Same grid interactively
salloc -N 1 -n 4 -p devel -t 00:30:00 -q alloc_malser_04012026_03312027
module load pytorch/2.10.0 && source "$WORK/venvs/strandxai/bin/activate"
python -m strandxai.nn.cli train --config configs/cnn_step02.json \
    --out-dir results/step_02 --device auto

# Tests
python -m pytest -q
```

Checkpoints are **not** in git. Their paths, SHA-256 digests, best epoch and
parameter counts are in
[`checkpoint_manifest.json`](../results/step_02/checkpoint_manifest.json);
the files live under
`$WORK/strandxai/outputs/step_02/checkpoints/L{length}_{model}_seed{n}.pt`.

## 14. Recommendations for Step 3

1. **Attribute against known ground truth.** Step 1 records exact motif
   positions, so attribution can be scored against truth rather than only by
   self-consistency. Keep ground-truth agreement and model faithfulness as
   separate metric families — conflating them is one of the biases this project
   is meant to expose.
2. **Run every attribution method on both strands.** Step 2 establishes that
   scores move under reverse complement even when decisions do not. Map
   attributions back through the Step 1 coordinate mapping and compare
   per-position, per-sequence.
3. **Report distributions, not just means.** The headline RC finding here is
   invisible in a mean and obvious in a maximum. Step 3 should adopt that habit
   from the start.
4. **Use both Model A and Model B.** They are statistically indistinguishable
   as classifiers (§8), which makes them a controlled pair: any divergence in
   their *explanations* cannot be explained away by accuracy.
5. **Treat the 0.5 threshold as a variable**, given that all errors are false
   positives.
6. **Consider a harder benchmark variant** (degenerate motif, lower
   signal-to-noise) if near-ceiling accuracy compresses faithfulness scores.

---

*Generated from `results/step_02/`, job `486758`, commit `3d65b2f`. Every
number above is copied from those machine-readable files.*
