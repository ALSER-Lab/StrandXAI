# Step 12 — Do the Step 6A findings extend to specialised DNA models?

**Status.** Complete as a scoped 150 bp pilot. Three checkpoints ran; none failed.
**Protocol.** [`results/step_12/protocol.md`](../results/step_12/protocol.md) and
[`configs/step12_synthetic_foundation_models.json`](../configs/step12_synthetic_foundation_models.json),
committed at `c9f84c2` **before any test prediction was scored**.
**Code that ran.** `48398b0` on `step12-synthetic-foundation-models`, branched from
`b0ffcb5` — the exact tip of `step06a-matched-xai`, local and remote.
**Experiments.** Smoke `614921`, `614927`, `614932`, `614934`, `614937` (`devel`, 6 min 10 s total);
pilot `614939` (`mi2101x`, 18 min 43 s). **Measured cost 0.042 billing node-hours** of
the 0.3 approved.
**Results.** [`results/step_12/`](../results/step_12/). **Figure.**
[`figures/fig_step12_overview.png`](../results/step_12/figures/fig_step12_overview.png).
**Preserved.** Step 11D untouched. No Step 6A/6B file, result or branch was modified;
Step 6A outputs were only read. No weights, caches or raw arrays are committed.

> **Data.** Only the existing generated, non-clinical toy sequences of the
> artificial V2-B benchmark. No clinical, resistance, pathogen or MPRA data.

---

## 0. Answer in one paragraph

**No, not in this configuration — and the reason is the readout, not the models.**
Used as **frozen encoders with a standardised linear logistic readout on masked-mean
pooled representations**, all three specialised DNA models are **at or below chance at
distinguishing valid from invalid spacing**: AUROC restricted to positives vs
`bad_spacing` is 0.480 (NT-500M), 0.447 (DNABERT-2) and 0.490 (HyenaDNA). They are
*not* at chance overall (AUROC 0.588 / 0.629 / 0.551), and they reject the
motif-deletion negatives far better than the spacing negatives — `a_only` 0.69/0.75/0.58
against `bad_spacing` 0.32/0.30/0.39. The representation reaching the readout therefore
carries **motif presence but essentially no spacing information**. That is the predicted
consequence of a permutation-invariant mean, which was **declared as a limitation before
the run**, so this result bounds *this readout*, not the encoders.

**The second question gives a positive and more interesting answer.** On the same 60
held-out positives, attribution still finds the motifs on a model that cannot use them
relationally: ISM precision@16 is **0.535 [0.489, 0.581]** for DNABERT-2 and
**0.415 [0.380, 0.449]** for NT-500M against a random level of 0.107, and both motifs
appear in the top 16 for 87 % and 83 % of positives (lenient). On **verified matched
pairs**, DNABERT-2 detects both motifs on 45 % of positives while accepting 70 % of
those positives' own invalid-gap partners, and does **both on the same pair in 35 % of
cases**. High localization and acceptance of invalid gaps coexist, in the same model, on
the same example. This is Step 6A's finding reproduced on a pretrained transformer, in a
stronger form: here the spacing failure is near-total rather than partial.

HyenaDNA is the exception that sharpens the point: its localization is barely above
random (0.169 [0.129, 0.212]), so it fails both questions and supports neither claim.

---

## 1. What ran, and what it measures

| Model | Pinned revision | Params | Status |
|---|---|---|---|
| `InstaDeepAI/nucleotide-transformer-v2-500m-multi-species` | `06615c1660c8` | 493,084,113 | ran |
| `zhihan1996/DNABERT-2-117M` | `7bce263b1537` | 117 M (card silent) | ran |
| `LongSafari/hyenadna-small-32k-seqlen-hf` | `8fe770c78eb1` | 3,277,568 | ran |
| `InstaDeepAI/nucleotide-transformer-v2-50m-multi-species` | `81b29e578672` | 53,534,401 | bridge only |

Selection was fixed on licence, tokenizer/context compatibility and cost **before any
result was seen** ([`model_selection.md`](../results/step_12/model_selection.md)), including
the resolution of the ambiguous "NT 500M" name (v2-multi-species over v1-human-ref) and
the HyenaDNA size (smallest confirmed `-hf`).

**The exact system under test.** Encoder frozen (no parameter updated) → last hidden
state → **masked mean over valid content tokens**, padding and every special token excluded
*by token id* → per-feature z-score with **training-split statistics only** → logistic
regression, `C` chosen on **validation AUROC only** from `{0.01, 0.1, 1, 10}` →
threshold **0.5 fixed before testing and identical for both orientations**.

**This measures what that readout extracts from the representation.** It cannot
establish the encoder's capacity, any clinical result, or an architecture-only causal
effect. The 150 bp pilot is **not** comparable to a CNN number averaged over 150 and 300 bp;
every CNN reference below is recomputed at 150 bp alone.

### The benchmark is reused, not a sealed holdout

The V2-B **test split has been evaluated in Steps 5, 6A, 6A-FixedEpoch, 6A-MatchedXAI and
6B**, and Step 6B discarded a 10-epoch run after seeing its test result. No step anywhere
claims this split is single-use. Every number here inherits that history.

### Provenance, verified before the protocol was committed

| Check | Result |
|---|---|
| `sequences.jsonl` SHA-256 | `aa914743…` ✓ matches `checksums.json`; dataset **not regenerated** |
| 60-positive manifest | ✓ **bitwise equal** to Step 6A's stored `positive_subset_ids["150"]` |
| Manifest endpoints | `L150-v2b-p00011-pos` … `L150-v2b-p00408-pos`, SHA-256 `dfdc1a84…` |
| Masks | \|A\|=\|B\|=8, \|A∪B\|=16, disjoint, all 1000 positives |
| RC alignment | RC mask flipped back == forward mask, exactly; RC motif text == revcomp |
| Lengths / alphabet | all 150 bp; `{A,C,G,T}` only, no `N` |
| Split separation | pair-level assignment; 4000 distinct sequences, 0 duplicates, 0 RC-duplicates |
| Negative masks | all-zero by construction |

**Matched pairing verified** (this licenses the paired diagnostic): **333/333** `bad_spacing`
pairs share the same background **and both motif instances**, nucleotide composition
preserved, observed bad gaps 31–60 bp — all outside the valid [10, 30] window.

Two generator traps are handled explicitly in code: a negative's `generation["gap"]` is its
**positive partner's valid gap**, so the real gap is recomputed from `present_a_span`/
`present_b_span`; and `negative_kind` is present on *both* members of a pair, so it is
returned as `None` for positives.

---

## 2. Question 1 — valid vs invalid spacing, and strand

Masked-mean + logistic, forward-only probe, test split, threshold 0.5.
CIs are paired percentile bootstraps resampling **pair groups**.

| Model | Valid-positive recall | Invalid-gap rejection | Balanced acc. | **AUROC pos vs bad** | AUROC overall |
|---|---|---|---|---|---|
| NT-500M | 0.653 [0.580, 0.733] | 0.315 [0.204, 0.444] | 0.484 | **0.480** | 0.588 |
| DNABERT-2 | 0.593 [0.513, 0.673] | 0.296 [0.185, 0.426] | 0.445 | **0.447** | 0.629 |
| HyenaDNA | 0.527 [0.447, 0.607] | 0.389 [0.259, 0.519] | 0.458 | **0.490** | 0.551 |
| *all-negative baseline* | *0.000* | *1.000* | *0.500* | — | — |
| *all-positive baseline* | *1.000* | *0.000* | *0.500* | — | — |

**No model beats chance on the relational endpoint.** All three two-class AUROCs bracket
0.5, and all three balanced accuracies are *below* 0.5. The trivial baselines are printed
alongside because each one maxes out a single endpoint: a system reporting only
invalid-gap rejection could score 1.000 by predicting "negative" always.

### Where the above-chance overall AUROC comes from

| Model | `a_only` | `b_only` | **`bad_spacing`** |
|---|---|---|---|
| NT-500M | 0.688 | 0.604 | **0.315** |
| DNABERT-2 | 0.750 | 0.646 | **0.296** |
| HyenaDNA | 0.583 | 0.562 | **0.389** |

The readout rejects negatives that are **missing a motif** roughly twice as well as
negatives that have **both motifs at a wrong distance**. That is a motif-presence detector,
not a spacing detector — the same signature Step 6B recorded for the 3-layer CNNs
(`bad_spacing` 0.054 and 0.139).

### Strand discrepancy, same threshold both orientations

| Model | mean \|Δp\| | p95 \|Δp\| | Threshold disagreement | Pred-pos rate fwd / RC |
|---|---|---|---|---|
| NT-500M | 0.154 | 0.371 | 0.330 | 0.563 / 0.573 |
| DNABERT-2 | 0.177 | 0.441 | 0.380 | 0.520 / 0.527 |
| HyenaDNA | 0.147 | 0.361 | 0.347 | 0.510 / 0.530 |

Forward and RC predictions of the *same* example disagree across the fixed threshold on
a third of examples, and no output is constant. **This must not be read as a strand
finding of the kind in Steps 3–4 and 6B.** Those compared strand behaviour in models that
had *learned the task*; here the classifier is near chance on spacing, and a near-chance
classifier disagrees with itself readily for trivial reasons. Step 6B labelled its own
frozen system's RC number "at chance; not interpretable", and the same caution applies.
The numbers are reported because they were predeclared, not because they support a claim.

Probability averaging across orientations was **not** used. Had it been, its symmetry
would be guaranteed by construction and would say nothing about the model.

---

## 3. Question 2 — localization, and whether it coexists with accepting invalid gaps

Base-resolution ISM on the **same 60 positives as Step 6A**, scored against
`motif_masks(record)["combined"]` with k = 16. The complete 150 bp input is rebuilt and
**re-tokenised from scratch** after every single-base edit; token scores are never copied
onto bases. The explained function is the **frozen encoder + probe system**.

| System | **P@16** [95 % CI] | cov A | cov B | both ≥4/8 | both ≥1/8 | RC-aligned P@16 | strand *r* | top-16 overlap |
|---|---|---|---|---|---|---|---|---|
| **DNABERT-2** | **0.535** [0.489, 0.581] | 0.633 | 0.438 | 0.433 | **0.867** | 0.605 | 0.386 | 0.370 |
| **NT-500M** | **0.415** [0.380, 0.449] | 0.425 | 0.404 | 0.233 | **0.833** | 0.448 | 0.433 | 0.315 |
| **HyenaDNA** | **0.169** [0.129, 0.212] | 0.171 | 0.167 | 0.050 | 0.417 | 0.156 | 0.163 | 0.077 |
| random | 0.107 | — | — | — | — | — | — | — |
| oracle / **model-free motif scan** | **1.000** | — | — | — | — | — | — | — |
| CNN B (RF 25), standard · *Step 6A saved* | 0.788 | 0.631 | 0.944 | 0.678 | 0.917 | 0.840 | 0.768 | 0.734 |
| CNN B (RF 25), RC-aug · *Step 6A saved* | 0.918 | 0.878 | 0.959 | 0.922 | 0.989 | 0.917 | 0.899 | 0.893 |
| CNN C (RF 71), standard · *Step 6A saved* | 0.991 | 0.990 | 0.992 | 0.994 | 1.000 | 0.612 | **−0.063** | 0.608 |
| CNN C (RF 71), RC-aug · *Step 6A saved* | 0.997 | 0.995 | 0.999 | 1.000 | 1.000 | 0.994 | 0.955 | 0.991 |

B/C are recomputed from Step 6A's **saved** per-sequence outputs at 150 bp, ISM, replicate 1,
the same 60 ids. **No CNN was retrained or re-attributed.** The obsolete motif-A-only P@8
score is not revived.

**Tie sensitivity: nil.** The mean number of positions tied at the k = 16 boundary is
exactly **1.000** for every model, so Step 6A's lower-index tie convention changes nothing
here. **Constant maps: none** (0 forward, 0 RC for all three), so no strand correlation was
undefined and none was dropped or imputed.

### The paired diagnostic — individual-level, on verified matched pairs

Restricted to the 20 pairs whose positive is in the 60-ID manifest **and** whose partner is
a `bad_spacing` negative. Because the pairing is verified (same background, same motif A and
B instances, only the gap differs), this is an individual-level statement, not a group average.

| Model | n pairs | Both motifs detected on the positive | Matched invalid partner **accepted** | **Both, on the same pair** |
|---|---|---|---|---|
| **DNABERT-2** | 20 | 0.450 | 0.700 | **0.350** |
| **NT-500M** | 20 | 0.250 | 0.700 | **0.200** |
| HyenaDNA | 20 | 0.100 | 0.600 | 0.000 |

**This is the step's substantive result.** For DNABERT-2, on 7 of 20 matched pairs the
attribution finds at least half of each motif on the positive while the model simultaneously
accepts the example that differs *only* by moving motif B to an invalid distance. Correct-looking
localization and a failure of the relation are not merely both present in the cohort — they
occur together on the same sequence pair.

And the control that bounds what localization can mean is unchanged from Step 6A: a
**model-free motif scanner that knows nothing about spacing scores 1.000**.

---

## 4. The Step 6B frozen result — a reporting error, corrected, and a bridge experiment

Step 6B reports its frozen system as bounding "**mean-pooled** frozen embeddings with a
linear head" (`reports/step_06b_foundation_models.md` §6). **The code did not do that.**
It used `AutoModelForSequenceClassification`, whose `EsmClassificationHead` is
**CLS-token pooled** — `x = features[:, 0, :]` — through a `dropout → dense → tanh →
dropout → out_proj` MLP (verified in the cached `modeling_esm.py`, lines 1407–1423).
Step 6B's chance result therefore bounded a **CLS-pooled tanh-MLP head**, not a mean-pooled
linear probe.

**No historical result is modified.** Step 6B's numbers stand; only the description of what
they bound is wrong. A correction for the manuscript is drafted in
[`results/step_12/step_06b_correction.md`](../results/step_12/step_06b_correction.md).

**Bridge experiment** — one frozen encoder (the cached NT-50M), one split, three readouts,
to separate *pooling* from *head*:

| Readout | Pooling | Head | val AUROC | Recall | Rejection | **AUROC pos vs bad** | AUROC overall |
|---|---|---|---|---|---|---|---|
| `mean_logistic` | mean | linear logistic | 0.563 | 0.613 | 0.370 | **0.495** | 0.548 |
| `cls_logistic` | CLS | linear logistic | 0.541 | 0.507 | 0.463 | **0.512** | 0.528 |
| `orig_head_cls_tanh_mlp_sgd` | CLS | EsmClassificationHead, AdamW 40 ep | 0.537 | 0.407 | 0.630 | **0.491** | 0.518 |

**All three are at chance on spacing.** Changing the pooling moves the two-class AUROC by
0.017; changing the head moves it by 0.021. So Step 6B's frozen chance result is **not** an
artifact of either choice — it survives both, and the mislabelling did not change its
conclusion. Note the heads reach the same (null) discrimination at very different operating
points: the original head rejects 0.630 of invalid gaps but recalls only 0.407 of positives,
which is close to the all-negative baseline's behaviour and is why discrimination must be
read from AUROC rather than from either rate alone.

**This is not a reproduction of Step 6B and is not claimed as one.** Step 6B trained through
the full stack's own forward path and recomputed the encoder each epoch; this fits a head on
cached CLS features. Its reported frozen accuracy 0.5014 / AUC 0.5073 is *quoted*, not
reproduced (nearest here: accuracy 0.527 / AUROC 0.518).

### Declared secondary: CLS vs masked-mean on the Step 12 checkpoints

| Model | Pooling | Recall | Rejection | AUROC pos vs bad | AUROC overall |
|---|---|---|---|---|---|
| NT-500M | mean | 0.653 | 0.315 | 0.480 | 0.588 |
| NT-500M | **CLS** | 0.560 | 0.593 | **0.562** | 0.558 |
| DNABERT-2 | mean | 0.593 | 0.296 | 0.447 | 0.629 |
| DNABERT-2 | **CLS** | 0.487 | 0.500 | 0.460 | 0.536 |

HyenaDNA is **excluded**: it is a decoder-only causal LM with no genuine CLS token, and a
last-token substitute would not be the same quantity. NT-500M's CLS readout is the single
best spacing number in the step (0.562) but is still weak, and it was a predeclared
secondary, so it is reported, not promoted.

---

## 5. Seeds, regimes and what counts as an independent fit

The predeclared determinism claim was **verified empirically by coefficient fingerprint**:

| Regime | Distinct fits over seeds 0/1/2 | Reported as |
|---|---|---|
| `forward_only` | **1 of 3** (bitwise identical, all 5 model × pooling cells) | `n_effective_fits = 1` |
| `rc_augmented_fixed_both` | 1 (seed-independent by construction) | `n_effective_fits = 1` |
| `rc_augmented_resampled` | **3 of 3** distinct | 3 genuine fits |

A convex logistic fit on a fixed feature matrix is deterministic, so forward-only "seeds"
are duplicate computations. **They are never counted as three independent seeds.**

Across the genuinely distinct RC-resampled fits, the two-class AUROC spread is small and
still centred on chance (NT-500M 0.488/0.491/0.528; DNABERT-2 0.476/0.422/0.486;
HyenaDNA 0.554/0.516/0.588). RC resampling raises threshold disagreement (to 0.43–0.53 from
0.33–0.38), as expected when each training example contributes only one of its two
orientations. **No model ranking is claimed from three seeds**, and the three model means
are not correlated as evidence.

Multiplicity: the declared family was 3 models × 2 primary endpoints = 6 Holm-adjusted
tests. **No test was run**, because no model's two-class AUROC is distinguishable from
chance and there is no positive effect to protect against false discovery. Reporting this
is the honest outcome of a predeclared correction, not an omission.

---

## 6. Feasibility: three real defects, diagnosed not worked around

All three were found by the smoke test on train/val examples only, before any test
prediction existed.

1. **NT cannot be loaded with `AutoModel` at all.** Its `auto_map` registers only
   MaskedLM / TokenClassification / SequenceClassification. Fix: load the masked-LM wrapper
   and take its `.esm` encoder — which also avoids instantiating a randomly initialised
   classifier head that plays no part in a frozen study.
2. **DNABERT-2 fails the `config_class` consistency check**, because `bert_layers.BertModel`
   inherits `config_class` from the **stock** `BertConfig` while `auto_map` points `AutoConfig`
   at the repo's **own** `BertConfig`. Fix: pass an explicit stock `BertConfig`, which preserves
   `alibi_starting_size`, without patching remote code.
3. **DNABERT-2 then failed at triton kernel compilation** (`tl.dot(..., trans_b=True)`, an
   argument removed from modern triton). ROCm's PyTorch **bundles** `pytorch-triton-rocm`, so
   the repo's `try: from .flash_attn_triton import …` *succeeds* and selects an incompatible
   kernel. Hiding triton at load time selects the checkpoint's **own documented PyTorch
   fallback** (`bert_layers.py` 28–31, 124–127). **Recorded as a departure**; equivalence of the
   two attention paths is asserted by the repo, not verified here.

Two batching findings that changed the code:

- **HyenaDNA pads on the LEFT and returns no attention mask.** Left padding a causal model
  contaminates every downstream content position — measured leakage **2.18**. Masked mean still
  excludes pads from the *average*, but the hidden states had already seen them. A hard guard now
  refuses any batch needing padding for such a model.
- **DNABERT-2's BPE gives 31–40 tokens for sequences of identical 150 bp length**, so padding is
  unavoidable for it. It right-pads with an attention mask and its measured leakage is 3 × 10⁻⁶,
  so padding is safe. `pad_policy` makes this explicit per model instead of assuming it.

All four checkpoints are bitwise **deterministic in eval mode** (max |Δ| exactly 0),
single-item == batched, finite, non-constant, no truncation, no UNK, and the token round-trip
reproduces the input. `remote_code` was read before execution was enabled: no `exec`, `eval`,
subprocess, network or filesystem writes in any of the nine `.py` files.

Remaining `trust_remote_code` caveats and the review are in
[`model_selection.md`](../results/step_12/model_selection.md). DNABERT-2's `BertModel` also
instantiates a randomly initialised `pooler`; it is **never used** — pooling reads
`last_hidden_state`.

---

## 7. Resource use

| Stage | Jobs | Partition | Elapsed | Charge | Billing node-hours |
|---|---|---|---|---|---|
| Smoke (×5) | 614921, 614927, 614932, 614934, 614937 | `devel` | 6 min 10 s | 0.1× | 0.0103 |
| Pilot | 614939 | `mi2101x` | 18 min 43 s | 0.1× | 0.0312 |
| **Total** | | | **24 min 53 s** | | **0.042** |

Approved cap 0.3 — **used 14 % of it**. Lab allocation at submission: 80.6 of 1150 used.
Downloads 2.4 GB into the existing `HF_HOME=$WORK/hf_cache`; `$WORK` was at 96 %
(311 GB free of 6.4 TB, shared with the lab). Pooled features are cached once per
(checkpoint, orientation, pooling) — 14 arrays, ≈ 40 MB total. **No per-token array was ever
stored**; the ISM sweep streamed 54,120 forward passes per model (GPU 129.6 s / 61.5 s / 23.4 s
for NT-500M / DNABERT-2 / HyenaDNA). The pilot was CPU-bound in `lbfgs`, not GPU-bound.

**Missing runs: none.** `pilot_summary.json` records an empty `missing` list.

---

## 8. Status of each question

| Question | Verdict |
|---|---|
| Can a frozen encoder + linear readout distinguish valid from invalid spacing? | **Contradicted.** All three at or below chance (two-class AUROC 0.447–0.490). |
| Does it carry motif *presence*? | **Supported.** Overall AUROC 0.551–0.629; `a_only`/`b_only` rejection roughly double `bad_spacing`. |
| How much do scores move under reverse complement? | **Measured, not interpretable as a strand finding.** \|Δp\| 0.147–0.177, disagreement 0.33–0.38, on a near-chance classifier. |
| Can explanations find both motifs despite poor spacing performance? | **Supported** for DNABERT-2 and NT-500M (P@16 0.535 and 0.415 vs 0.107 random; both motifs present for 87 % / 83 % leniently). **Contradicted** for HyenaDNA (0.169). |
| Does high localization coexist with accepting invalid gaps? | **Supported, at the individual level on verified matched pairs.** DNABERT-2 35 %, NT-500M 20 % of matched pairs show both at once. |
| Is Step 6B's frozen chance result an artifact of CLS pooling? | **Contradicted.** Mean vs CLS moves the two-class AUROC by 0.017 on the same encoder; both at chance. |
| Do these models match the CNNs? | **No**, on localization at 150 bp: 0.415–0.535 against CNN C's 0.991–0.997 and CNN B's 0.788–0.918. |
| Any model ranking among the three? | **Not claimed.** Three seeds, and forward-only seeds are deterministic duplicates. |

---

## 9. Limitations — strongest first

1. **The readout, not the encoder, is almost certainly what failed on spacing.** A masked
   mean over content tokens is **permutation-invariant across token positions**, so it can
   erase exactly the positional information the spacing rule needs. This was declared before
   the run and the data are consistent with it: motif *presence* survives pooling, motif
   *arrangement* does not. **Nothing here bounds what these encoders represent**, only what a
   linear probe on a pooled vector can read out. This single limitation conditions every
   spacing number in the report.
2. **Frozen encoders only. No fine-tuning was run.** Step 6B's own history is the warning:
   its fine-tuned NT reached 0.872 accuracy and 0.779 `bad_spacing` accuracy, while its frozen
   system sat at chance — and an earlier undertrained run nearly produced a confident false
   negative about foundation models. **"These models cannot learn spacing" is not supported by
   this step and is not claimed.**
3. **Reused benchmark.** The V2-B test split has been evaluated in five prior steps.
4. **Strand numbers are not interpretable as a strand finding** here (§2), because the
   classifier is near chance on the relational endpoint.
5. **One attribution method (ISM), one benchmark, one length (150 bp), one checkpoint per
   family.** Nothing generalises across model sizes or families; HyenaDNA-small is 3.3 M
   parameters and is not representative of the HyenaDNA family.
6. **The paired diagnostic rests on 20 matched pairs**, the intersection of the 60-ID manifest
   with `bad_spacing` partners. The direction is clear; the precision is not.
7. **DNABERT-2 ran on its PyTorch attention fallback**, not the triton kernel it ships.
   Equivalence is asserted by the repo, not verified here.
8. **The bridge is not a reproduction of Step 6B** (§4), and no claim of one is made.
9. Attribution explains the **encoder + probe system**; the probe is part of the explained
   function, so a weak probe is inside every localization number.

---

## 10. Extension rule — satisfied, but not exercised

The predeclared rule (fixed before any result, independent of effect direction) required:
(a) all three models pass the smoke test — **met**; (b) measured pilot cost ≤ 0.3 billing
node-hours — **met, 0.042**; (c) remaining allocation > 500 node-hours — **met, ≈ 1069**.

**All three conditions hold**, so a 300 bp extension is permitted by the rule. It was **not
run**, because the approved budget covered the 150 bp pilot only. Estimated cost of the
300 bp extension, scaled from measured throughput: **≈ 0.06 billing node-hours** (~35 min on
`mi2101x`; ISM doubles to 108,240 forwards per model).

**The more informative next action is not the extension.** Because the dominant limitation is
the pooling, the question "do these encoders represent spacing?" is better answered by a
readout that can see position — a declared secondary on the same cached features, e.g. a probe
over positionally-resolved token representations rather than their mean. That reuses the
existing feature cache and costs **≈ 0.03 billing node-hours**. Both would need approval.

No full fine-tuning and no further model development were done in this step.

---

## 11. Reproduction

```bash
mkdir -p "$WORK/strandxai/outputs/step_12/logs"
sbatch scripts/step12_smoke.sbatch     # devel,   ~75 s, train/val only
sbatch scripts/step12_pilot.sbatch     # mi2101x, ~19 min
python -m strandxai.step12.cli pilot --models nt500m dnabert2 hyenadna --bridge
```

- **Code:** `src/strandxai/step12/` (`encoders.py`, `probe.py`, `evaluate.py`, `ism.py`,
  `pilot.py`, `run_pilot.py`, `figures.py`, `cli.py`).
- **Tests:** `tests/test_step12.py`, 22 tests, CPU-only — RC involution, RC coordinate
  reversal, tie policy, oracle/random scorer behaviour, constant-map undefined correlation,
  ISM sign and 3-base aggregation, probe determinism, trivial baselines, the
  partner's-gap trap, and group-resampling in the bootstrap.
- **Environment:** `pytorch/2.10.0` (ROCm 7.1, torch 2.10.0+rocm7.1), venv
  `$WORK/venvs/strandxai`, `transformers==4.46.3`, `tokenizers==0.20.3`,
  `huggingface_hub==0.34.4`, plus `einops`, `scikit-learn`, `pandas`.
  `DISABLE_ADDMM_CUDA_LT=1` and `HF_HUB_OFFLINE=1` on compute nodes.

---

This work was supported in part by Advanced Micro Devices, Inc. under the AMD University
Program's AI & HPC Cluster.
