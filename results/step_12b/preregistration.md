# Step 12B — pre-registration (written and committed before any 12B result was computed)

**Declared secondary experiment to Step 12.** Step 12 stands unchanged; nothing in
`results/step_12/` or `reports/step_12_synthetic_foundation_models.md` is modified.

## 0. Cache verification (done first, as instructed)

Step 12 §7 claims no per-token arrays were stored. **Verified true.** All 14 cached
arrays under `$WORK/strandxai/outputs/step_12/features/` are 2-D `(2000, hidden)`
pooled matrices (`nt500m` 1024, `dnabert2` 768, `hyenadna` 256, `nt50m` 512). No
`(n, tokens, hidden)` array exists anywhere. **Positional representations are therefore
regenerated from scratch** with fresh forward passes; nothing is reconstructed from the
pooled cache.

## 1. The hypothesis, stated so it can fail

Step 12 observed that frozen encoders with a **masked-mean** readout are at chance on
valid-vs-invalid spacing while above chance on motif presence, and offered pooling as the
explanation. **That explanation is a hypothesis, not a conclusion, and Step 12B tests it.**

- **H1 (pooling hypothesis).** The mean over content tokens is permutation-invariant and
  destroys the positional information the spacing rule needs. A readout that *preserves
  position* should recover spacing discrimination from the same frozen representations.
- **H0.** It does not. Either the representations do not linearly encode the spacing
  relation at all, or any apparent gain is explained by classifier capacity rather than
  by position.

**H1 is not assumed anywhere in the analysis.** Two controls below can refute it, and the
report will state the refutation as the result if that is what the data show.

## 2. Arms — identical splits, standardisation, classifier and evaluation

Every arm uses the **same** pipeline as Step 12: features → per-feature z-score with
**training-split statistics only** → `LogisticRegression(lbfgs, max_iter=5000)` with
`C ∈ {0.01, 0.1, 1, 10}` chosen on **validation AUROC only** → threshold 0.5 fixed in
advance. Same V2-B 150 bp split, same test records, same forward-only deterministic probe.
**The classifier class never changes; only the feature construction does.**

Positional features are built by **binning over BASE positions**, so all three models are
compared at the same resolution. Each content token's base span is derived from cumulative
token-string lengths (the Step 12 smoke test verified that content tokens concatenate back
to the input exactly for all three models); a token is assigned to the bin containing its
span midpoint, and bins average the tokens assigned to them. Hidden size is reduced
H → d = 64 by a **fixed seeded Gaussian random projection**, identical across every
positional arm and both orientations for a given model.

| Arm | Features | Role |
|---|---|---|
| `mean_full` | H | **The Step 12 baseline, recomputed.** Must reproduce Step 12's numbers exactly. |
| `mean_proj` | 64 | What the H → 64 projection alone costs. |
| `bins2_proj` | 2 × 64 | positional resolution ladder (75 bp bins) |
| `bins5_proj` | 5 × 64 | (30 bp bins) |
| `bins10_proj` | 10 × 64 | (15 bp bins) |
| `bins25_proj` | 25 × 64 | (6 bp bins — finer than the 10–30 bp gap being tested) |
| **`bins25_proj_shuffled`** | 25 × 64 | **Capacity control.** Identical dimension, identical classifier, but bin order is permuted **per sequence**, destroying positional correspondence while preserving everything else. |
| `onehot_composition` | 4 | base composition only, no encoder |
| `onehot_bins25` | 25 × 4 | positional, no encoder |
| **`onehot_full`** | 150 × 4 | **Upper bound / positive control.** Perfect positional information, no encoder at all. |

A *fixed* permutation of features changes nothing for a linear model, so the shuffle
control uses an **independent permutation per sequence**, which is what actually destroys
positional correspondence.

## 3. Primary endpoint and decision rules — fixed before results

**Primary endpoint:** AUROC restricted to positives vs `bad_spacing`, forward orientation,
forward-only probe. This is exactly Step 12's primary spacing endpoint, so the arms are
directly comparable to its 0.480 / 0.447 / 0.490.

**Uncertainty:** paired percentile bootstrap, 10,000 resamples, seed 1212, resampling
**pair groups** so a positive and its matched invalid partner always move together. For
every arm-vs-baseline comparison the bootstrap is of the **paired difference** on the same
test examples, not a comparison of two independent intervals.

Decision rules, applied in this order:

1. **H1 is SUPPORTED only if both hold:** some `bins_k` arm exceeds `mean_full` on the
   primary endpoint by a margin whose paired 95 % CI excludes 0, **and** it also exceeds
   `bins25_proj_shuffled` by a margin whose paired 95 % CI excludes 0.
2. **H1 is REFUTED as "capacity, not position"** if `bins_k` exceeds `mean_full` but does
   **not** exceed `bins25_proj_shuffled`. Then the gain is extra parameters, not position.
3. **H1 is REFUTED as "no positional gain"** if no `bins_k` arm exceeds `mean_full` with a
   CI excluding 0.
4. **Independently of 1–3:** if `onehot_full` — perfect positional information, no encoder —
   is itself near chance on the primary endpoint, then **the linear readout class is the
   binding constraint**, and *neither* Step 12 *nor* Step 12B bounds what the encoders
   represent. This must be reported whichever way the other rules fall, because it
   determines what any of these numbers can mean.

**Pre-stated expectation, recorded so it cannot be retrofitted:** the spacing rule is a
conjunction over a *relative distance* (`both motifs present AND gap ∈ [10,30]`). A linear
function of position-indexed features can express "motif-like pattern at position i" but
not "|i − j| ∈ [10,30]" without an interaction term. It is therefore entirely possible that
**every** arm here, including `onehot_full`, fails. That outcome would be informative, not a
failed experiment, and rule 4 exists to name it.

**Multiplicity.** Family = 3 models × 4 `bins_k` arms = 12 primary comparisons against
`mean_full`, Holm-adjusted within the family. The shuffle and one-hot comparisons are
separate, named controls, not members of that family. Everything else is exploratory and
labelled so.

## 4. Scope, and what this cannot do

- Still **frozen encoders**. No fine-tuning, no architecture change, no model development.
- Still the **reused** V2-B test split (evaluated in Steps 5, 6A, 6A-FixedEpoch,
  6A-MatchedXAI, 6B and 12).
- Binning is itself a pooling operation within each bin, so a bin coarser than the signal
  can still destroy it. The ladder down to 6 bp bins exists so this is visible rather than
  assumed.
- A random projection to d = 64 loses information; `mean_proj` vs `mean_full` measures how
  much, and every positional arm pays the same cost.
- Results bound **these readouts on these frozen representations**, never the encoders'
  capacity, and nothing clinical.

## 5. Budget

Approved Step 12 cap 0.3 billing node-hours; Step 12 used 0.042, leaving **0.258**.
Step 12B is estimated at **≈ 0.03** (one `mi2101x` job: regenerate positional features,
then CPU-bound logistic fits). Outputs go to `results/step_12b/`; `results/step_12/` is
untouched. Any overrun is reported before it is spent.
