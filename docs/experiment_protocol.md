# StrandXAI — Experiment Protocol

**Status:** Steps 1–5 and 6A complete. Benchmark built (Step 1), CNN baselines
trained (Step 2), attribution evaluated for localization and strand consistency
(Step 3), perturbation-based faithfulness measured under five operators
(Step 4), and a harder benchmark plus a known-quality explanation ladder used to
test whether evaluators can discriminate at all (Step 5).

Step 5 revised two Step 4 conclusions and one protocol assumption:

- The claim that faithfulness evaluators "cannot order good explanations among
  themselves" was substantially a **statistical artifact** of comparing
  individual confidence intervals rather than bootstrapping the *paired*
  per-sequence difference. See `reports/step_05_challenging_benchmark.md` §9.
- Evaluators **do** recover a known explanation-quality ordering (Spearman
  +0.66 to +0.92) when quality genuinely varies.
- §8 below warned that the label-generating motif is not what the model learns.
  Step 5's V2-B makes that concrete: the label-rule oracle ranks 15th–16th of
  24 for faithfulness, because a global-max-pool CNN cannot represent a
  spacing rule. **Step 6A confirmed the mechanism directly** — that CNN's
  accuracy on spacing-violating negatives is 0.054, and its factorial spacing
  effect is −0.07. Given an architecture that *can* represent the rule
  (receptive field 71 bp), the oracle rises to 2nd of 22 and the XAI
  localization spread collapses from 0.224 to 0.087. §8's warning is therefore
  a statement about model–rule mismatch, not about explanations.

StrandXAI asks whether the *evaluation* of genomic explanations is itself biased
by the sequence perturbations those evaluations rely on. Almost every
faithfulness metric in genomic XAI — deletion/insertion curves, occlusion,
ablation, sufficiency/comprehensiveness, *in silico* mutagenesis — works by
transforming DNA and watching the model's output move. If the transformation
introduces artifacts, the metric measures the artifact as well as the
explanation.

**Central question.** Can commonly used XAI evaluation methods produce
misleading or inconsistent assessments of genomic explanation faithfulness under
biologically meaningful and artificial DNA sequence transformations?

## 1. Research hypotheses

- **H1 (reverse-complement inconsistency).** Reverse complementation is
  label-preserving by construction in this benchmark, so a faithful explanation
  should map onto the reverse strand under the coordinate transformation
  `start -> L - start - k`. Faithfulness scores computed on a sequence and on
  its reverse complement will nonetheless disagree, by an amount that depends on
  the model's own strand equivariance rather than on explanation quality.
- **H2 (perturbation-distribution artifacts).** Occlusion-style metrics that
  replace bases with a baseline (all-N, all-A, zeros, dinucleotide shuffle)
  score explanations differently depending on the baseline, because the
  perturbed sequence leaves the data distribution the model was trained on. The
  ranking of explanation methods will not be stable across baselines.
- **H3 (composition confounding).** Where positive and negative classes differ
  in nucleotide composition, faithfulness metrics reward explanations that track
  composition rather than the causal motif. Matched negative controls, which
  remove that difference, should shrink or remove the effect — which is why this
  benchmark is composition-matched by construction.
- **H4 (ground-truth divergence).** Agreement between an explanation and the
  *known label-generating motif* is not the same quantity as faithfulness to the
  *trained model*. The two will diverge, most visibly where the model has
  latched onto incidental background statistics.

## 2. Synthetic data generation

A binary sequence-classification benchmark where the causal feature is known
exactly, down to its coordinates.

| Parameter | Value |
|---|---|
| Discriminative motif | `ACGTTGCA` (reverse complement `TGCAACGT`) |
| Sequence lengths | 150 bp and 300 bp |
| Examples per length | 2,000 (1,000 matched pairs) |
| Class balance | 50 % positive / 50 % negative, by construction |
| Alphabet | A, C, G, T (no ambiguity codes) |
| Background | i.i.d. uniform over the four bases |
| Random seed | 42 |
| Splits | 70 % train / 15 % validation / 15 % test, assigned per pair |

The motif is deliberately **non-palindromic**: `ACGTTGCA` is not equal to its
own reverse complement, so orientation is a real, observable variable. (It *is*
a plain string palindrome, which is irrelevant here — what matters for DNA is
the reverse *complement*.) Its composition is also balanced — two of each base —
so planting it does not shift GC content on its own.

**Label definition.** A sequence is positive if it contains the motif **or its
reverse complement**, negative if it contains neither. This definition is
strand-symmetric, which is precisely what makes the reverse-complement
transformation label-preserving (see §5).

**Per-pair construction** (`src/strandxai/data/synthetic.py`):

1. Draw a uniform background of the target length; **reject** it outright if it
   already contains the motif in either orientation.
2. Draw an insertion offset uniformly over all valid positions and an
   orientation by a fair coin, then write the motif over that span.
3. **Reject** the result unless the planted occurrence is the *only* occurrence.
   Writing a motif into a background creates two new junctions, and a junction
   can spawn an accidental second match; if the stored coordinates were not the
   complete ground truth, every attribution metric built on them would be
   subtly wrong. 9 such collisions were rejected across the 2,000 pairs.
4. Build the matched negative (§4) from the same background.
5. **Reject** the pair if either sequence duplicates one already generated.

Rejection sampling, rather than post-hoc filtering, is what guarantees that
accidental motif occurrences never contaminate the labels.

## 3. Ground-truth attribution masks

Every record carries a binary mask over positions, available via
`strandxai.data.records.attribution_mask`:

- **Positives:** ones over `[motif_start, motif_end)`, zeros elsewhere — exactly
  8 positions of the 150 or 300.
- **Negatives:** all zeros. Nothing in a negative sequence causes its label; the
  label follows from an *absence*. This asymmetry is itself a finding to be
  careful about: metrics that assume every example has positive evidence are
  ill-posed on the negative class.
- **Reverse strand:** `attribution_mask(record, reverse=True)` returns the mask
  aligned to `rc_sequence`; it equals the forward mask reversed.

These masks are the *known label-generating ground truth*. See §8 for why they
must not be confused with what a trained model learns.

## 4. Matched negative construction

For each positive, the matched negative is built from the **same background**.
The planted motif span is overwritten with a **random permutation of its own
eight bases**, rejecting any permutation that reconstitutes the motif or its
reverse complement anywhere in the sequence.

Consequences, all asserted in the test suite:

- The two members of a pair have **byte-identical nucleotide composition**, so
  identical GC content. Across the generated dataset, the GC distributions of
  the two classes coincide exactly (mean 0.5001, same min and max).
- They are **identical outside the 8 bp span**: the pair differs only in the
  ordering of eight bases.
- The task therefore depends on **motif identity**, not composition. A model
  cannot reach above chance by counting bases, and an explanation that
  highlights GC-rich regions cannot be rewarded for it.

Both members stay in the same split (§6).

## 5. Reverse-complement transformation

For every record the reverse complement is precomputed and stored alongside the
original, with coordinates.

**Coordinate algebra.** A zero-based half-open interval `[s, s + k)` in a
sequence of length `L` maps to

```
[L - s - k, L - s)
```

in the reverse complement, and the orientation flips (`+` ↔ `-`). The mapping is
its own inverse: applying it twice returns `[s, s + k)`. Both the algebra and
its agreement with actual string slicing are verified in
`tests/test_motifs.py::test_rc_interval_is_involutive_and_matches_the_actual_slice`
over 300 randomized cases, and against the full dataset in
`validation.check_motif_coordinates`.

Worked example (record `L150-p00000-pos`, L = 150, k = 8):

```
forward : motif_start = 26,  sequence[26:34]     = ACGTTGCA  (strand +)
reverse : rc_start = 150 - 26 - 8 = 116
          rc_sequence[116:124] = TGCAACGT  (strand -)   = reverse_complement(ACGTTGCA)
```

**Label preservation.** Because the label is defined as "contains the motif or
its reverse complement", and reverse complementation maps one orientation onto
the other, `label(rc(s)) == label(s)` identically. This is a construction-time
guarantee, not an empirical observation — but it is re-checked on every record
anyway (`validation.check_labels`).

This is the lever for H1: any faithfulness score that changes when a sequence is
replaced by its reverse complement is reporting something other than the
explanation's relationship to the ground truth, because the ground truth moved
in a fully known way.

## 6. Dataset splitting and leakage prevention

Splits are assigned at the level of **matched pairs**, never individual
sequences. A positive and its negative share 142 (or 292) bases of background;
splitting them apart would put near-identical sequences on both sides of the
train/test boundary and inflate every downstream number.

Enforced and verified:

- Each `pair_id` appears in exactly one split (`check_pair_integrity`).
- No sequence is duplicated anywhere in the dataset, and no forward sequence
  equals another record's reverse complement — which would leak once
  reverse-complement augmentation is applied (`check_duplicates`).
- Splits are 70/15/15 of pairs *within each length*, so both lengths and both
  classes are proportionally represented in every split.

## 7. Downstream evaluation metrics

**Status.** Ground-truth agreement and the strand-consistency probe were
implemented in Step 3 (`src/strandxai/xai/`, commit `5bd2858`). The
model-faithfulness metrics and the baseline-sensitivity probe were implemented
in Step 4 (`src/strandxai/faithfulness/`, commit `87bfbee`); see
[`reports/step_04_faithfulness_bias.md`](../reports/step_04_faithfulness_bias.md).
The composition-control probe (matched vs deliberately unmatched benchmark)
remains unimplemented.

**Explanation methods to compare:** saliency (input × gradient), integrated
gradients (across baselines), DeepLIFT/DeepSHAP, occlusion, *in silico*
mutagenesis, attention where applicable.

*Implemented in Step 3:* saliency (signed and channel-L2), input × gradient,
Integrated Gradients (zero and uniform baselines), DeepLIFT via Captum, and in
silico mutagenesis. Note that on one-hot input the observed-channel projections
of saliency and input × gradient are **analytically identical**, so they are
one measurement under two names; `saliency_l2` is the distinct saliency.
Occlusion and attention remain unimplemented (attention does not apply to this
architecture).

**Ground-truth agreement** (against §3 masks): precision/recall of the top-k
attributed positions, AUPRC over positions, motif-span attribution fraction.

*Implemented in Step 3*, with first-hit rank added and a closed-form
random-ranking reference reported beside every metric — without it, the low
motif prevalence (8 of 150 or 300 positions) is easy to mistake for skill.
These are computed on **positives only**: a negative's mask is empty, so they
are undefined there rather than zero.

**Model-faithfulness metrics** (the ones under suspicion): deletion and
insertion curves, comprehensiveness and sufficiency, occlusion correlation —
each computed under several perturbation baselines (all-N, uniform-random base,
dinucleotide shuffle, matched-negative substitution).

*Implemented in Step 4:* deletion and insertion AUC (raw and normalised by each
operator's own dynamic range), mean drop over the first eight positions,
comprehensiveness, and sufficiency against an explicitly named reference input.
Operators: random substitution, composition-matched substitution, all-A,
zero-masking, and matched-negative motif replacement. Dinucleotide shuffle was
not implemented. Two cautions Step 4 established: raw AUCs are **not**
comparable across operators, because each drives the sequence to a different
endpoint; and sufficiency is undefined without naming its reference input.

**Consistency probes** (the actual experiment):

- *Strand consistency:* the same metric on `sequence` versus `rc_sequence`,
  compared after applying the coordinate map. Disagreement is the H1 signal.
  **Measured in Step 3 for explanations** (not yet for faithfulness scores).
  Result: explanations disagree substantially across strands, and the
  disagreement does not track the model's own prediction shift. The caution
  Step 3 adds is that *which* disagreement statistic is chosen can invert the
  ranking of methods — whole-map Spearman is dominated by background positions
  whose ordering is noise, while top-k overlap and cosine track the signal.
  Step 4 should report both families.
- *Baseline sensitivity:* rank correlation of explanation-method orderings
  across perturbation baselines. Instability is the H2 signal.
  **Measured in Step 4.** Rank correlation between operators is 0.72–0.98 with
  up to 19.4 % of method pairs reversing, and agreement with ground-truth
  localization inverts in sign between DNA-preserving and out-of-distribution
  operators. The constraint on reading this as bias: all real methods'
  bootstrap CIs overlap, so the reordering is of statistically
  indistinguishable scores (Step 4 §11, §13).
- *Composition control:* the same analysis on this matched benchmark versus a
  deliberately unmatched variant. The gap is the H3 signal. Still
  unimplemented. Step 5 instead held composition **exactly** fixed in both new
  conditions — V2-A's negatives are transpositions of the motif, so the
  nucleotide multiset is identical inside the planted span — which removes
  composition as a confound rather than measuring its effect.
- *Ground-truth versus faithfulness divergence:* correlation between
  mask-agreement and model-faithfulness scores. Low correlation is the H4
  signal. **Measured in Step 4**, and it is operator-dependent: Spearman +0.54
  (composition-matched) and +0.49 (random substitution) versus −0.09
  (zero-mask) and −0.14 (all-A). The divergence is therefore a property of the
  operator as much as of the explanation.

## 8. The label-generating motif is not what the model learns

This distinction governs how every later result must be read.

`ACGTTGCA` is the **cause of the labels**. It is known exactly, by construction,
with coordinates. A **trained classifier is a separate object**: it will learn
*some* decision rule that correlates with the labels on the training
distribution. That rule may be a partial motif (a 5-mer that is nearly as
discriminative), a position-biased or orientation-biased variant, or a shortcut
in incidental background statistics that happens to track the label in this
sample.

Therefore:

- An explanation that matches the ground-truth mask may be **unfaithful to the
  model** — it describes the data, not the computation.
- An explanation that is faithful to the model may **miss the ground truth** —
  it correctly describes a model that learned the wrong thing.
- A faithfulness metric that disagrees with the ground-truth mask is therefore
  *not automatically wrong*. Deciding which of the three is at fault requires
  reporting both quantities separately, which is why StrandXAI keeps
  mask-agreement and model-faithfulness as distinct metric families throughout.

Knowing the ground truth exactly does not resolve this; it is what makes the gap
measurable at all.

## 9. Known limitations

- **One motif, one occurrence per sequence.** Real regulatory sequence has
  multiple, co-operating, degenerate sites. Extensions to multi-motif and PWM
  (degenerate) motifs are planned for later steps.
- **Uniform i.i.d. background.** Real genomic background has strong
  dinucleotide structure and repeats; a uniform background makes the task easier
  and the perturbation baselines better behaved than they would be in practice.
  A dinucleotide-preserving background variant is a planned ablation.
- **The negative class has no positive evidence.** Negatives are defined by
  absence, so their ground-truth mask is empty and ground-truth-agreement
  metrics are only defined on positives.
- **Synthetic throughout.** Findings about metric behaviour transfer to real
  data only as far as the mechanisms generalize; validation on a real dataset
  (e.g. a TF ChIP-seq benchmark) belongs in a later step.
