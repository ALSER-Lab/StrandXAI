# Step 12 — protocol and decision rules

**Committed before any test prediction was scored.** The machine-readable form is
[`configs/step12_synthetic_foundation_models.json`](../../configs/step12_synthetic_foundation_models.json);
this file records the decision rules and the verified manifest hashes.

Branched from `b0ffcb5`, the exact tip of `step06a-matched-xai` (local and remote,
confirmed by `git merge-base --is-ancestor`). Step 11D is untouched: no Step 11D
file, branch or worktree is read or written by this step.

## 1. Question and scope

Can a specialised DNA model, used as a **frozen encoder with a trained linear
readout**, distinguish valid from invalid motif spacing; how much do its scores
move when the same example is reverse-complemented; and can its explanations
localize both motifs even when it performs poorly on spacing?

**Scope limit, stated up front.** A frozen encoder with a trained classifier
measures *what that particular readout extracts from the representation*. It
cannot establish the encoder's full capacity, a clinical result, or an
architecture-only causal effect. The 150 bp pilot is a scoped comparison and is
**not** comparable to any CNN number averaged over 150 and 300 bp.

## 2. Verified provenance

All checks below were run and passed before the protocol was committed.

| Item | Value |
|---|---|
| Dataset | `$WORK/strandxai/data/v2b/sequences.jsonl` |
| SHA-256 | `aa91474395d8a66462a885c875f37a014bf12a71d6cb112b456f69d449728ccf` ✓ matches `checksums.json` |
| Records at 150 bp | 2000 (train 1400 / val 300 / test 300) |
| Test at 150 bp | 150 positive, 150 negative — `a_only` 48, `b_only` 48, `bad_spacing` 54 |
| Localization manifest | first 60 test positives by ascending `record_id` |
| Manifest SHA-256 | `dfdc1a84189508b4c49bb80c4e14c70ac3e70ffaf5534439ef703317639d1add` |
| Manifest agreement | ✓ **equal** to `sampling.positive_subset_ids["150"]` stored by Step 6A |
| Manifest endpoints | first `L150-v2b-p00011-pos`, 60th `L150-v2b-p00408-pos` |
| Sequence lengths | all exactly 150 bp |
| Alphabet | `{A, C, G, T}` only — no `N`, so no tokenizer shattering |
| Masks | `|A| = |B| = 8`, `|A ∪ B| = 16`, A ∩ B = ∅, for all 1000 positives |
| RC mask alignment | RC mask flipped back == forward mask, exactly |
| RC motif text | RC-strand motif text == revcomp of forward motif, exactly |
| Negative masks | all-zero by construction (negatives carry `a_span = b_span = null`) |

**The dataset is NOT regenerated.** `generate_v2` shares one RNG stream between
pair drafting and the split permutation, so regeneration is only bit-stable under
identical code. The existing files plus `checksums.json` are the safe reuse path.

### This is a reused benchmark

The v2b **test split has been evaluated in Steps 5, 6A, 6A-FixedEpoch,
6A-MatchedXAI and 6B**. Step 6B additionally discarded a 10-epoch run after its
test result was seen. No step anywhere claims the v2b test split is sealed or
single-use; that discipline is claimed only for the real CRyPTIC data in Steps
9A/10A/10B. Every Step 12 number inherits that history and is reported as a
**reused-benchmark** result, never as a fresh holdout.

### Split separation

Splits are assigned at the **pair** level (`assign_pair_splits`), so a positive
and its matched negative never land on opposite sides. Backgrounds are drawn
fresh per pair, so no background is shared between pairs, and the only
within-background sharing is a positive with its own negative — confined to one
split by construction. The shipped `validation_report.json` records 0 duplicate
sequences and 0 sequences equal to another's reverse complement across all 4000
records; this was independently re-confirmed (4000 distinct sequences).

## 3. Pairing — verified, so the paired diagnostic is licensed

| Check | Result |
|---|---|
| `bad_spacing` pairs at 150 bp | 333 |
| Same background **and** both motif instances shared | **333 / 333 (1.000)** |
| Nucleotide composition preserved | 333 / 333 |
| Observed bad gaps | 31–60 bp, **all outside** the valid window [10, 30] |

A `bad_spacing` negative is literally its positive with the 8 bp motif-B segment
swapped with an equal-length background segment. Motif A is never touched. The
link field is `pair_id`.

**Two traps, handled explicitly in code:**
1. A negative's `generation["gap"]` is the **positive partner's valid gap**, not
   the negative's bad gap. The real gap is computed from
   `present_a_span` / `present_b_span` (`bad_gap_of`).
2. `generation["negative_kind"]` is present on **both** members of a pair, so on
   a positive it describes its partner. `negative_kind()` returns `None` for
   positives to stop that mislabelling a cohort.

## 4. Readout — frozen before any result

**Primary: `meanmask_logistic`.** Masked mean of the last hidden state over
**valid content tokens only** (padding and every special token excluded *by token
id*), per-feature z-score with mean/sd from the **training split only**, then
`LogisticRegression(lbfgs, max_iter=5000)`. `C` is chosen from
`{0.01, 0.1, 1.0, 10.0}` on **validation AUROC only**; ties resolve to the
smaller `C`. The test split is never consulted for any selection.

**Declared secondaries** (separately reported, never substituted for the primary):
- `cls_logistic` — identical standardisation/classifier at the CLS position.
  **Only for models with a genuine CLS token.** HyenaDNA is a decoder-only causal
  LM with none and is *excluded* rather than given a last-token substitute that
  would not be the same quantity.
- `orig_head_cls_tanh_mlp_sgd` — the checkpoint's own `EsmClassificationHead`
  (dropout → dense → tanh → dropout → out_proj) trained by SGD with Step 6B's
  frozen-system settings. **Bridge model only.**

**Known limitation, labelled wherever it matters:** a mean over content tokens is
permutation-invariant across token positions, so it can *erase the positional
information the spacing rule depends on*. Any weak spacing result under this
readout is therefore a statement about the readout, not about the encoder.

## 5. Seeds — what is and is not an independent fit

| Regime | Seeds 0/1/2 | `n_effective_fits` |
|---|---|---|
| `forward_only` | **bitwise identical** — a convex deterministic fit on a fixed feature matrix | **1** |
| `rc_augmented_resampled` | genuinely different: one orientation drawn per training record at p = 0.5 | 3 |
| `rc_augmented_fixed_both` | seed-independent: every record contributes both orientations | 1 |

Determinism is **verified empirically** by a coefficient fingerprint, not assumed.
Deterministic duplicate fits are **never** counted as independent seeds and are
excluded from any across-seed spread. `rc_augmented_resampled` matches the
original per-example orientation draw but **not** per-epoch resampling — a convex
one-shot fit has no epochs. That departure is declared, not hidden.

## 6. Evaluation — fixed before testing

Threshold **0.5**, fixed in advance, and **identical for forward and RC**. It is
never re-fitted per orientation, which would hide the very discrepancy being
measured.

**Prediction:** valid-positive recall; invalid-gap rejection; their balanced
accuracy; AUROC restricted to positives vs `bad_spacing`; overall AUROC; accuracy
by negative subtype.

**Strand:** paired |Δp| (mean and 95th percentile); threshold disagreement rate;
predicted-positive rate per orientation; constant-output check.

Probability averaging across orientations is **not** in the primary analysis. If
reported at all, its symmetry is labelled **guaranteed by construction**, with
discrimination and threshold performance reported separately.

**Trivial baselines are always reported alongside**, because a system can look
good on one endpoint alone: all-negative must give invalid-gap rejection 1.000 and
positive recall 0.000; all-positive the mirror image.

## 7. Localization — fixed before testing

The **exact Step 6A input-perturbation score (ISM)** at base resolution, on the
frozen-encoder **+ probe system** (the probe is part of the explained function).

- Score target: the **readout logit**, not a probability.
- Sign: `attribution = -(logit(mutant) - logit(reference))`.
- Aggregation: arithmetic mean over the **3 non-observed** bases.
- After every single-base edit the **complete 150 bp input is rebuilt and
  re-tokenised from scratch**. Token scores are **never** copied onto bases and
  token indices are **never** equated with base positions — a 6-mer or BPE token
  spans several nucleotides, so either would report a measurement at a resolution
  at which it was never made.
- Ranking by |attribution| descending, ties to the **lower index** (matching
  Step 6A). Tie sensitivity is quantified by counting positions tied at the k = 16
  boundary.
- Scored against `motif_masks(record)["combined"]` with **k = 16**: `p16`,
  `cov_a`, `cov_b`, `both_half` (≥ 4 of 8 of **each** motif), `both_any`,
  aligned forward/RC correlation, top-16 overlap.
- **Constant maps have undefined correlation.** Their counts are preserved and
  reported; they are never dropped or imputed as 0.
- Controls: random, oracle and the spacing-blind **motif scan**, reused from
  `step06a_matched_xai.scoring`.
- **All 60 predetermined positives stay in the primary analysis**, including ones
  the model gets wrong.
- The **obsolete motif-A-only P@8** score is not revived.

B/C references are recomputed from Step 6A's **saved** per-sequence outputs at
**150 bp only**. No CNN is retrained or re-attributed.

## 8. Statistics

Paired percentile bootstrap (10,000 resamples, seed 1212) resampling **pair
groups**, so a positive and its matched invalid partner always move together and
forward/RC predictions for one record are never split apart.

Per-seed results are always shown individually; seed variation is never pooled
with example-level uncertainty. **No significant model ranking is claimed from 3
seeds**, and three model means are not correlated as primary evidence.

Multiplicity family, declared here: 3 models × 2 primary prediction endpoints
= **6 tests, Holm-adjusted**. Everything else is labelled exploratory. Failures
and null results are recorded.

## 9. Extension rule — predeclared, independent of the result

Extension to 300 bp happens **only** if all of: (a) all three models pass the
smoke test, (b) measured 150 bp pilot cost ≤ 0.3 billing node-hours, and (c)
remaining lab allocation > 500 node-hours. This rule is fixed here, before any
result is seen, and does not depend on the observed effect direction.

**No full fine-tuning and no additional model development in this step.**

## 10. Budget

User-approved on 2026-12-15: download (~2.5 GB) + smoke test + 150 bp pilot,
capped at **~0.3 billing node-hours**. Any overrun is reported before it is spent.
Compute runs under Slurm only (`devel` for smoke, `mi2101x` for the pilot, QOS
`alloc_malser_04012026_03312027`); nothing runs on the login node. The `$WORK`
project filesystem was at **96 %** (311 GB free of 6.4 TB, shared with the lab)
when this step began, so pooled features are streamed and cached per
(checkpoint, orientation) and full per-token arrays are never stored.
