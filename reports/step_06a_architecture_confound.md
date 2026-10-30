# Step 6A — Resolving the Architecture Confound

**Status.** Complete.
**Commit described.** `15c84ad`.
**Experiment.** SLURM job `488278`, partition `mi2101x`, 1x AMD Instinct MI210, 29 m 34 s.
**Results.** [`results/step_06a/`](../results/step_06a/)

---

## 1. Objective

Step 5 found that V2-B — positive iff motifs A and B occur within a 10–30 bp
gap — dropped CNN accuracy to 0.774 and spread XAI localization across methods
ninefold. It could not say **why**. The Step 2 CNN reaches only 21 bp, while
V2-B's evidence spans up to 46 bp (8 + 30 + 8), so a unit never sees both
motifs at once. V2-B's difficulty might have been a property of the task or an
artifact of the architecture, and every Step 5 conclusion about XAI on V2-B
inherited that ambiguity.

**Question.** Are the Step 5 differences between XAI localization and model
faithfulness caused by the evaluation methods, or by the CNN's inability to
learn the rule?

## 2. Design

| Model | Layers | Dilations | Receptive field | Parameters | Covers 46 bp? |
|---|---|---|---|---|---|
| **A** — Step 5 CNN *(reused, not retrained)* | 3 | 1,1,1 | 21 bp | 81,537 | no |
| **B** — undilated control | 4 | 1,1,1,1 | 25 bp | **163,841** | no |
| **C** — dilated | 4 | 1,2,4,8 | **71 bp** | **163,841** | **yes** |

**B is the point of the design.** Dilation changes *which* inputs a kernel
reads, never *how many weights* it has, so B and C have identical parameter
counts. If C beats B, the cause is reach, not capacity. Without B, any gain
could be dismissed as "the bigger model won".

Receptive fields are computed programmatically
(`1 + Σ(kᵢ−1)·dᵢ`) and asserted in tests, not quoted from the design.

Neither network encodes a motif string, a spacing window or the label rule.
Same V2-B data, same splits, same training procedure, same
validation-based checkpoint selection, seeds 0/1/2, 150 and 300 bp, standard
and RC-augmented — 24 new models.

**Pre-specified primary contrasts** (Bonferroni α = 0.05/3 = 0.0167):
C vs B on accuracy, C vs B on spacing effect, and C vs A on localization
spread. Everything else is labelled exploratory.

## 3. Q1 — Does receptive field improve V2-B classification?

**Yes, decisively.**

| Architecture | Mean accuracy | Mean ROC-AUC |
|---|---|---|
| A (RF 21) | 0.7739 | 0.8078 |
| **B (RF 25, same params as C)** | **0.7678** | 0.8053 |
| **C (RF 71)** | **0.9481** | **0.9865** |

Primary contrast **C − B = +0.1803** accuracy. The undilated control, with
*identical parameters*, does not beat A at all (−0.006). The entire gain is
attributable to receptive field.

Per cell, C reaches 0.9289–0.9656 against B's 0.7156–0.8044.

## 4. Q2 — Does the stronger classifier actually use spacing?

**Yes, and the weaker ones use it not at all.** This is the clearest result in
the step.

Negative-subtype accuracy — a negative is `a_only`, `b_only`, or `bad_spacing`
(both motifs present, wrong distance):

| Architecture | positives | a_only | b_only | **bad_spacing** |
|---|---|---|---|---|
| A | 0.9250 | 0.9564 | 0.9378 | **0.0536** |
| B | 0.8617 | 0.9794 | 0.9785 | **0.1393** |
| **C** | 0.9628 | 0.9578 | 0.9433 | **0.9038** |

**A and B are motif *counters*.** They solve "is a motif missing?" almost
perfectly and fail `bad_spacing` at 5.4 % and 13.9 % — worse than guessing.
Their 0.77 aggregate accuracy is exactly what a counter scores when two of
three negative subtypes are solvable that way.

The factorial intervention agrees, in logit units
([`motif_interaction_analysis.csv`](../results/step_06a/motif_interaction_analysis.csv)):

| Architecture | effect A | effect B | interaction | **spacing effect** |
|---|---|---|---|---|
| A | 3.637 ± 0.062 | 3.645 ± 0.060 | 1.874 ± 0.055 | **−0.073 ± 0.039** |
| B | 4.157 ± 0.076 | 3.785 ± 0.063 | 2.620 ± 0.070 | **−0.072 ± 0.041** |
| **C** | 12.982 ± 0.160 | 12.855 ± 0.155 | **10.289 ± 0.159** | **+8.262 ± 0.225** |

For A and B the spacing effect is **indistinguishable from zero and slightly
negative**: relocating motif B outside the valid window changes the logit by
−0.07. Their mean logit under `bad_spacing` (1.350) is in fact *higher* than
under `intact` (1.283). For C it falls from +6.712 to −1.569 — across the
decision boundary.

Primary contrast **C − B spacing effect = +8.334**.

Every condition is a transposition or a segment swap, so the nucleotide
multiset is unchanged in all five; a logit change cannot be composition drift.
599/600 counterfactuals were valid, the one failure flagged and excluded.

## 5. Q3 — Does the XAI localization spread narrow when the model learns the rule?

**It narrows sharply — the opposite of the natural guess.**

Precision@16 against the combined evidence mask
([`xai_localization.csv`](../results/step_06a/xai_localization.csv)):

| Method | A | B | C |
|---|---|---|---|
| `integrated_gradients_zero` | 0.5750 | 0.5472 | 0.4438 |
| `in_silico_mutagenesis` | 0.3811 | 0.4637 | 0.4420 |
| `integrated_gradients_uniform` | 0.4980 | 0.5333 | 0.3835 |
| `deeplift_zero` | 0.4888 | 0.4047 | 0.3895 |
| `saliency_l2` | 0.3515 | 0.2503 | 0.3706 |
| `input_x_gradient` | 0.3640 | 0.2749 | 0.3564 |
| **spread (max − min)** | **0.2235** | **0.2969** | **0.0874** |
| mean | 0.4318 | 0.3927 | 0.3918 |

On the model that actually learned the rule, the methods **converge**: spread
falls from 0.224 to 0.087, a 2.6-fold narrowing. Mean localization does *not*
improve — it is flat at ~0.39.

**Interpretation, stated carefully.** Step 5 read V2-B's wide spread as the
benchmark successfully separating explanation methods. Step 6A shows a large
part of that spread was the methods disagreeing about a model that had **not**
learned the rule — each picking up a different part of an incoherent decision
function. When the model is coherent, the methods largely agree.

**This revises Step 5's headline.** The ninefold spread was a property of the
*model*, not only of the benchmark. Supported.

## 6. Q4 — Does the mutagenesis localization/faithfulness discrepancy persist?

**It largely resolves.**

On Model A (Step 5), in-silico mutagenesis had the **worst** localization
(0.381) while ranking **1st** for faithfulness — the dissociation Step 5
highlighted. On Model C, mutagenesis localizes at 0.4420 (**2nd of 7**) and
still ranks **1st of 22** for faithfulness under both primary operators. The
two measures now point the same way.

Per-motif mass shows why mutagenesis was never really failing: it places
0.3618 on motif A and 0.4119 on motif B (combined 0.774), while every gradient
method reaches only 0.364–0.445 combined. Mutagenesis was the **only** method
covering both motifs; its low Step 5 precision@16 reflected the incoherent
model it was explaining, not a defect in the method.

The combined mask hides this, which is why it is reported split
([`per_motif_attribution.csv`](../results/step_06a/per_motif_attribution.csv)).

## 7. Q5 — Does the oracle become more faithful as the model learns the rule?

**Yes.** The label-rule oracle's faithfulness rank:

| Architecture | random_substitution | composition_matched |
|---|---|---|
| A *(Step 5, of 24 maps)* | — | 15th–16th |
| B (of 22) | 5th | 4th |
| **C (of 22)** | **5th** | **2nd** |

As the model's decision function converges on the label rule, an explanation
that *is* the label rule becomes a better account of the model. On A the oracle
sat in the bottom half; on C it is second only to mutagenesis.

*Caveat:* A's rank comes from Step 5's ladder of 24 maps, B and C from 22 here,
so the comparison is by percentile rather than exact rank.

## 8. Q6 — Do operators still disagree about method rankings?

**Yes, and the methods are now far more distinguishable.**

| Architecture | Spearman between operators | Pairwise reversal rate |
|---|---|---|
| B | −0.822 – 0.974 | 0.052 – 0.801 |
| C | 0.013 – 0.986 | 0.035 – 0.511 |

Disagreement persists and is, if anything, larger than Step 5's 0.052–0.208 —
the ladder here includes out-of-distribution operators across 22 maps.

Real-method pairs distinguishable by **paired bootstrap** (Step 5's correction),
at 95 % and at the Bonferroni-adjusted level:

| Architecture | Operator | 95 % | Bonferroni |
|---|---|---|---|
| B | random_substitution | 8/15 | 7/15 |
| B | composition_matched | 7/15 | 5/15 |
| **C** | random_substitution | **13/15** | **12/15** |
| **C** | composition_matched | **14/15** | **13/15** |

**A dissociation worth stating plainly.** On the better model the localization
spread *narrows* (§5) while faithfulness distinguishability *rises* — 13–14 of
15 pairs separate, versus 7–8 on B. The methods agree more about *where* the
evidence is and differ more measurably in *how faithfully* they describe the
model. These are different quantities, and this is the sharpest evidence the
project has produced that they move independently.

So the answer to the step's framing question: the Step 5 differences were
caused **by both**, and separably. The *localization* spread was largely the
model; the *operator-dependence of rankings* is not, and survives a model that
learns the rule.

## 9. Q7 — Does RC augmentation help, and does that change with architecture?

**Yes, and the effect grows dramatically with model strength.**

RC prediction agreement:

| Architecture | standard | RC-augmented | gain |
|---|---|---|---|
| A | 0.8550 | 0.9539 | +0.0989 |
| B | 0.7722 | 0.9333 | +0.1611 |
| **C** | **0.4828** | 0.9300 | **+0.4472** |

**The dilated model trained without augmentation is at 0.483 — chance.** Given
a sequence and its reverse complement it reaches opposite decisions about as
often as not, while classifying at 0.957 accuracy in the forward orientation.

The better a model gets at V2-B, the more strand-specific its solution becomes
unless explicitly augmented. A larger receptive field gives more orientation-
dependent structure to latch onto, and nothing in the forward-only objective
penalises using it. Step 2 found RC augmentation made no measurable difference
on v1; here it is the difference between a usable model and one that contradicts
itself on the same molecule.

## 10. Alternative explanations

1. **Does C simply train longer?** C took 505 s against B's 71 s, so it also ran
   more epochs before early stopping. The confound is real but limited: both
   used identical early-stopping criteria on validation ROC-AUC, so B stopped
   because it *stopped improving*, not because of a budget. **Not fully
   excluded** — a fixed-epoch replication would settle it.
2. **Is the spacing effect just bigger logits?** C's logits have a wider range
   (intact +6.71 vs A's +1.28), so absolute logit effects are not directly
   comparable. But the *sign* comparison is scale-free: A and B's spacing
   effects are negative, and `bad_spacing` accuracy (0.054, 0.139, 0.904) is a
   proportion, not a logit. The conclusion does not rest on the logit scale.
3. **Does the narrowed localization spread come from lower mean localization?**
   Mean localization is flat (0.432 → 0.392), so the spread narrowed without the
   methods collectively getting worse. Still, both numbers are modest in
   absolute terms and no method exceeds 0.58 on V2-B.
4. **Is C's gain specific to dilation, or would any wider model do?** Untested.
   A strided or pooled architecture of the same reach would separate "dilation"
   from "receptive field"; this step only establishes the latter.
5. **Three seeds**, no cross-seed significance testing, and 1,320 paired
   comparisons of which only three contrasts were pre-specified.

## 11. What this means for Step 6 (foundation models)

1. **The Step 5 open confound is closed: V2-B is learnable** (0.948, AUC 0.987)
   and its difficulty for the Step 2 CNN was architectural. V2-B remains a valid
   benchmark, but results on it must name the model's receptive field.
2. **Report receptive field, or its analogue, for every model.** For attention
   models the context window plays this role; a model that cannot see both
   motifs cannot learn the rule, and its explanations will be explanations of a
   motif counter.
3. **Always run the spacing-violation subtype.** Aggregate accuracy hid a total
   failure to use spacing (5.4 %) behind a respectable 0.774. One subtype
   column exposed it.
4. **Expect foundation models to make V2-B easy** — they have long context — in
   which case the interesting question becomes whether their *explanations*
   converge the way C's did.
5. **Carry the RC finding forward as a warning.** The strongest model here was
   the least strand-equivariant without augmentation. Pretrained genomic models
   are usually trained forward-only; their strand behaviour should be measured,
   not assumed.
6. **Keep both measures.** §8 shows localization agreement and faithfulness
   distinguishability moved in opposite directions on the same models.

## 12. Tests

**277 pass** (241 from Steps 1–5, 36 added), on the login node and inside job
`488278`.

New coverage: receptive-field arithmetic against hand-computed cases and with
stride; that C covers the 46 bp evidence span and B and A do not; that B and C
have identical parameter counts; that dilations are actually applied to the
layers; padding preserves length; forward shapes and finiteness; config
round-trip and rejection of malformed specs; training reproducibility;
checkpoint round-trip preserving predictions; Step 3 XAI and Step 4
faithfulness both accepting the new architecture; and for the counterfactuals —
label correctness re-derived from each sequence, composition preservation, that
each condition disrupts exactly what it claims, that `bad_spacing` keeps both
motifs while breaking only the gap, that no condition creates a spurious motif
copy, reproducibility, and the factorial decomposition on additive and
pure-interaction synthetic cases.

## 13. Reproduction

```bash
mkdir -p "$WORK/strandxai/outputs/step_06a/logs"
sbatch scripts/step06a.sbatch            # mi2101x, ~30 min, 0.1x charge

python -m strandxai.step06a.cli run --out-dir results/step_06a --device auto
python -m pytest -q
```

24 checkpoints, attribution arrays and curve arrays (~10 MB per architecture)
are **not** in git; paths, byte counts and SHA-256 digests are in
[`experiment_summary.json`](../results/step_06a/experiment_summary.json).

## 14. Summary of claims

| Claim | Status |
|---|---|
| Receptive field, not capacity, explains V2-B | **Supported** — C−B = +0.180 accuracy with identical parameters |
| The Step 2/5 CNN uses motif *presence* and ignores spacing | **Supported** — bad_spacing accuracy 0.054; spacing effect −0.073 |
| The dilated model learns the interaction | **Supported** — spacing effect +8.26, bad_spacing accuracy 0.904 |
| V2-B is intrinsically hard | **Unsupported** — it is learnable at 0.948 with adequate reach |
| Step 5's wide XAI spread reflected the benchmark | **Partly overturned** — it largely reflected the *model*; spread falls 0.224 → 0.087 |
| Mutagenesis localization/faithfulness discrepancy | **Largely resolved** on a coherent model |
| The oracle becomes more faithful as the model learns the rule | **Supported** — rank 15th–16th/24 → 2nd/22 |
| Operators still reorder methods | **Supported**, and pairs are now 13–14/15 distinguishable |
| RC augmentation matters more for stronger models | **Supported** — gain +0.099 → +0.447; unaugmented C is at chance |
| C's advantage is dilation specifically rather than reach generally | **Inconclusive** — not separated (§10.4) |

---

*Generated from `results/step_06a/`, job `488278`, commit `15c84ad`. Every
number above is copied from those machine-readable files.*
