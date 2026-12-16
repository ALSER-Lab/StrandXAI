# Step 12B — Testing the pooling hypothesis: it is not supported

**Status.** Complete. Declared **secondary** experiment to Step 12.
**Pre-registration.** [`results/step_12b/preregistration.md`](../results/step_12b/preregistration.md)
and [`configs/step12b_positional_readout.json`](../configs/step12b_positional_readout.json),
committed at **`75b2745`, before job `615024` ran**. Every decision rule below was fixed in
advance, including the expectation that all arms might fail.
**Experiment.** Job `615024`, `mi2101x`, 5 min 31 s, **0.009 billing node-hours**.
**Results.** [`results/step_12b/`](../results/step_12b/). **Figure.**
[`fig_step12b_positional.png`](../results/step_12b/figures/fig_step12b_positional.png).
**Preserved.** Step 12 is untouched — no file under `results/step_12/` and no line of
`reports/step_12_synthetic_foundation_models.md` was modified. Steps 6A, 6B and 11D untouched.
No fine-tuning, no architecture change, no model development.

> **Data.** The same generated, non-clinical toy V2-B 150 bp split. No clinical, resistance,
> pathogen or MPRA data.

---

## 0. Answer in one paragraph

**Pooling is not the explanation, and Step 12's leading limitation was wrong.** Step 12
proposed that masked-mean pooling destroyed the positional information the spacing rule
needs. Tested directly, that hypothesis **fails both of its pre-registered conditions**.
Giving the readout full positional resolution — down to 6 bp bins, finer than the 10–30 bp
gap being judged — moves the primary endpoint by at most +0.102 AUROC, and **1 of 12**
positional arms beats the Step 12 baseline with a CI excluding 0, which does not survive the
pre-declared Holm correction over that family of 12. Decisively, **no positional arm beats
the shuffled-position capacity control** anywhere: the one nominally significant arm
(HyenaDNA, 25 bins) is +0.062 [−0.040, +0.163] against a control with *identical* feature
count and *identical* classifier whose positional correspondence has been destroyed. What
little the extra features buy is **capacity, not position**.

**The reason is more fundamental, and the pre-registered control names it.** A one-hot
readout with **perfect positional information and no encoder at all** scores
**0.489** — chance — indistinguishable from the Step 12 baseline (+0.009 / +0.042 / −0.001,
all CIs spanning 0). The spacing rule is a conjunction over a *relative distance*
(`both motifs present AND gap ∈ [10,30]`), which a linear function of position-indexed
features cannot express without an interaction term. **The binding constraint is the
linearity of the readout, not the pooling and not the encoders.** Pre-registration rule 4
therefore applies: **neither Step 12 nor Step 12B bounds what these encoders represent.**

---

## 1. Cache verification, done before anything else

Step 12 §7 states that no per-token arrays were stored. **Verified true.** All 14 cached
arrays under `$WORK/strandxai/outputs/step_12/features/` are 2-D `(2000, hidden)` pooled
matrices — `nt500m` 1024, `dnabert2` 768, `hyenadna` 256, `nt50m` 512 — and no
`(n, tokens, hidden)` array exists anywhere. **Positional representations were regenerated
from scratch** with fresh forward passes; nothing was reconstructed from the pooled cache.
Per-token arrays were again never written to disk: each batch is binned and projected on
the device and only the `(n, bins, 64)` result leaves. Empty-bin rate at the finest
resolution: **0.000** for all three models.

The `mean_full` arm reads the Step 12 cache and **reproduces Step 12 exactly** — 0.447
(DNABERT-2), 0.480 (NT-500M), 0.490 (HyenaDNA) — which is the check that the two steps are
on the same footing.

## 2. Design: identical conditions, one thing varied

Every arm uses the **same** split, the same per-feature z-score with training-split
statistics only, the same `LogisticRegression(lbfgs, max_iter=5000)`, the same
`C ∈ {0.01, 0.1, 1, 10}` chosen on **validation AUROC only**, the same threshold 0.5 and
the same forward-only deterministic probe. **The classifier class never changes.** Only the
feature construction varies, so capacity differences reduce to feature count — which the
shuffle control holds fixed exactly.

Positional features bin over **base positions** (not token indices), so the three models
share one resolution; token base spans come from cumulative content-token lengths and are
asserted to tile the 150 bp input exactly. Hidden size is reduced H → 64 by a fixed seeded
Gaussian projection applied identically in every positional arm.

## 3. Results

Primary endpoint: AUROC restricted to positives vs `bad_spacing`, forward orientation.

| Arm | n features | NT-500M | DNABERT-2 | HyenaDNA |
|---|---|---|---|---|
| `mean_full` *(Step 12 baseline)* | H | 0.480 | 0.447 | 0.490 |
| `mean_proj` | 64 | 0.499 | 0.434 | 0.550 |
| `bins2_proj` (75 bp) | 128 | 0.495 | 0.412 | 0.553 |
| `bins5_proj` (30 bp) | 320 | 0.530 | 0.440 | 0.536 |
| `bins10_proj` (15 bp) | 640 | 0.548 | 0.466 | 0.545 |
| `bins25_proj` (6 bp) | 1600 | 0.530 | 0.508 | **0.592** |
| **`bins25_proj_shuffled`** *(capacity control)* | 1600 | **0.536** | **0.549** | **0.530** |
| `onehot_composition` | 4 | 0.500 | 0.500 | 0.500 |
| `onehot_bins25` | 100 | 0.532 | 0.532 | 0.532 |
| **`onehot_full`** *(perfect position, no encoder)* | 600 | **0.489** | **0.489** | **0.489** |

The one-hot arms are encoder-free, so they are identical across models by construction — a
useful internal consistency check that they are wired correctly.

### Decision rule 1 — is there a positional gain over Step 12's baseline?

Paired bootstrap of the **difference** on the same test examples, resampling pair groups.

| Model | 2 bins | 5 bins | 10 bins | 25 bins |
|---|---|---|---|---|
| NT-500M | +0.016 [−0.068, +0.098] | +0.050 [−0.039, +0.138] | +0.068 [−0.012, +0.149] | +0.050 [−0.041, +0.140] |
| DNABERT-2 | −0.035 [−0.128, +0.055] | −0.007 [−0.099, +0.084] | +0.019 [−0.072, +0.107] | +0.061 [−0.031, +0.152] |
| HyenaDNA | +0.063 [−0.010, +0.138] | +0.046 [−0.032, +0.119] | +0.054 [−0.027, +0.131] | **+0.102 [+0.025, +0.183]** |

**1 of 12** excludes 0. The declared family was these 12 comparisons, Holm-adjusted; a single
nominal hit at roughly p ≈ 0.02–0.04 does not survive Holm over 12. There is also **no
monotone trend** with resolution — DNABERT-2 is *worse* at 2 bins than at mean, and NT-500M
peaks at 10 bins then falls — which is not what a positional-information story predicts.

### Decision rule 2 — is any gain actually about position? (capacity control)

| Model | 2 bins | 5 bins | 10 bins | 25 bins |
|---|---|---|---|---|
| NT-500M | −0.040 [−0.149, +0.060] | −0.006 [−0.111, +0.094] | +0.012 [−0.090, +0.118] | −0.006 [−0.117, +0.108] |
| DNABERT-2 | **−0.137 [−0.259, −0.021]** | **−0.109 [−0.218, −0.001]** | −0.083 [−0.199, +0.029] | −0.041 [−0.150, +0.061] |
| HyenaDNA | +0.023 [−0.070, +0.121] | +0.006 [−0.098, +0.106] | +0.015 [−0.089, +0.117] | +0.062 [−0.040, +0.163] |

**Not one positional arm beats the shuffled control.** Two DNABERT-2 arms are significantly
**worse** than it. HyenaDNA's single nominally-significant arm fails here
(+0.062, CI spans 0), so **rule 1's requirement that an arm beat *both* references is not met
by any arm of any model.**

The control destroys positional correspondence with an **independent permutation per
sequence**, keeping feature count and classifier identical. (A single fixed permutation
would be no control at all — a linear model is invariant to it. A unit test asserts this.)

### Decision rule 4 — what can a linear positional readout do *at best*?

`onehot_full` has **perfect positional information and no encoder**: 150 × 4 one-hot bases,
600 features. It scores **0.489**, chance, and is statistically indistinguishable from the
Step 12 mean baseline (NT-500M +0.009 [−0.079, +0.101]; DNABERT-2 +0.042 [−0.046, +0.133];
HyenaDNA −0.001 [−0.096, +0.098]) and from the shuffled control.

**This is the decisive measurement.** Position is not the bottleneck, because a readout
handed position perfectly still cannot do the task. A linear function of position-indexed
features can express "a motif-like pattern sits at position *i*", but the label depends on
`|i − j| ∈ [10,30]`, a relation between two positions that needs an interaction term. Rule 4
was written before the run precisely so this could not be presented as a post-hoc excuse.

### An internal validation worth recording

`onehot_composition` scores **exactly 0.500**, with valid-positive recall 1.000 and
invalid-gap rejection 0.000 — it is the all-positive baseline. This is **predicted** by
Step 12's pairing verification: every `bad_spacing` negative preserves its positive's
nucleotide composition exactly (333/333), so a composition-only readout provably cannot
separate them. Two independent parts of the pipeline agree.

## 4. What this revises in Step 12

Step 12's Limitation 1 reads: *"The readout, not the encoder, is almost certainly what failed
on spacing … a masked mean is permutation-invariant, so it can erase exactly the positional
information the spacing rule needs."*

**The first clause survives; the mechanism does not.** It is still true that the readout, not
the encoder, is what failed — Step 12B strengthens that, since even a perfect-position
encoder-free readout fails. But **"permutation-invariance of the mean" is not the mechanism**,
and "a readout that preserves position should recover spacing" is now directly refuted.

Corrected statement:

> The **linear** readout class, not the pooling, is what failed on spacing. The rule is a
> conjunction over a relative distance, which no linear function of position-indexed features
> can express without an interaction term; an encoder-free readout given perfect positional
> information is itself at chance (0.489). Consequently **neither Step 12 nor Step 12B
> bounds what these encoders represent about spacing.**

A standalone correction notice is at
[`results/step_12b/step_12_limitation_correction.md`](../results/step_12b/step_12_limitation_correction.md).
**Step 12's report and results are deliberately left unmodified**, per the instruction to
preserve them; this report and that notice carry the revision.

**Nothing in Step 12's *measurements* changes.** The spacing numbers, the localization
numbers (DNABERT-2 P@16 0.535, NT-500M 0.415) and the paired diagnostic (both motifs detected
while the matched invalid partner is accepted — 35 % and 20 % of pairs) all stand. Step 12B
changes only the *explanation* offered for the spacing failure, and it makes Step 12's
headline localization result **more** secure, not less: that result never depended on the
pooling account.

## 5. Status of the hypothesis

| Claim | Verdict |
|---|---|
| Position-preserving readout recovers spacing (**H1**) | **Refuted.** Fails both pre-registered conditions. |
| Apparent positional gains are capacity, not position | **Supported.** No arm beats the shuffled control; 2 are significantly worse. |
| Positional resolution shows a monotone trend | **Contradicted.** Non-monotone in 2 of 3 models. |
| A linear readout can express this rule at all | **Contradicted.** `onehot_full` = 0.489 with perfect position and no encoder. |
| Step 12 or 12B bounds the encoders' spacing capacity | **No** — rule 4. Both bound the readout only. |
| Step 12's localization and paired-diagnostic results | **Unaffected and preserved.** |

## 6. Limitations

1. **This bounds linear readouts, and now demonstrably so.** It says nothing about what a
   non-linear probe, an attention readout, or fine-tuning would extract. Step 6B's fine-tuned
   NT reached 0.779 `bad_spacing` accuracy, so the task *is* learnable from these models'
   inputs — and that remains the only evidence about capacity.
2. **The obvious next experiment is a readout that can represent interactions.** It was
   deliberately *not* run here: adding a hand-built distance feature would build the answer
   into the probe, and a non-linear probe changes the classifier class that this design holds
   fixed. Either needs its own pre-registration.
3. Binning is itself pooling within a bin, but at 6 bp bins it is finer than the 10–30 bp gap,
   and the one-hot bound makes the point independently of binning.
4. The H → 64 random projection loses information; `mean_proj` vs `mean_full` shows it is
   small and sometimes favourable (HyenaDNA 0.490 → 0.550), and every positional arm pays it.
5. Still the **reused** V2-B test split, now evaluated in a seventh step.
6. 54 `bad_spacing` negatives and 150 positives: the CIs are wide, and this design can only
   exclude large effects.

## 7. Resource use

| Stage | Job | Partition | Elapsed | Charge | Billing node-hours |
|---|---|---|---|---|---|
| Step 12B | `615024` | `mi2101x` | 5 min 31 s | 0.1× | **0.009** |

**Step 12 + 12B total: 0.051 of the 0.3 approved (17 %).** Remaining: 0.249. No new weights
were downloaded; no per-token array was written to disk. 32 unit tests pass (22 Step 12 +
10 Step 12B).

## 8. Reproduction

```bash
sbatch scripts/step12b_positional.sbatch      # mi2101x, ~6 min
python -m strandxai.step12b.cli --models nt500m dnabert2 hyenadna --out results/step_12b
```

- **Code:** `src/strandxai/step12b/` (`features.py`, `figures.py`, `cli.py`).
- **Tests:** `tests/test_step12b.py`, 10 tests — token spans tiling the input for 6-mer,
  single-nucleotide and variable BPE tokenisation; one-hot binning; projection
  reproducibility; the uniform-signal binning identity; and an explicit test that a *fixed*
  permutation cannot change a linear model, which is why the capacity control permutes per
  sequence.

---

This work was supported in part by Advanced Micro Devices, Inc. under the AMD University
Program's AI & HPC Cluster.
