# Step 5 — A Challenging Benchmark, and Whether Evaluators Can Tell Explanations Apart

**Status.** Complete.
**Commit described.** `f090fc2`.
**Experiment.** SLURM job `486996`, partition `mi2101x`, 1x AMD Instinct MI210, 9 m 47 s.
**Results.** [`results/step_05/`](../results/step_05/)

---

## 1. Motivation

Step 4 reported that perturbation operators reorder XAI methods, then undercut
its own result: on `v1` every method localized the motif at 0.95–1.00
precision@8, and no pair of methods looked distinguishable. Reordering
statistically identical scores is not evidence about evaluators.

Step 5 attacks that in two ways — a harder benchmark, and a ladder of
explanations whose quality is **known in advance**. It also corrects a
statistical error in Step 4 that turns out to matter more than the benchmark
does (§10).

Conclusions below are labelled **supported**, **unsupported** or
**inconclusive**.

## 2. Dataset-generation rules

Shared by both conditions: 4,000 sequences per condition (2,000 matched pairs)
at 150 and 300 bp, balanced classes, 70/15/15 **pair-level** splits, seed 2026,
rejection sampling to enforce label correctness, and exact stored coordinates.
`v1` is untouched; a test asserts its digest is unchanged.

Labels are always re-derived **from the sequence string**. A generator that
wrote wrong coordinates into its own metadata would validate itself, so
`label_v2a` / `label_v2b` are the single source of truth and the validator
re-runs them on every record.

## 3. V2-A and V2-B

### V2-A — hard negatives

The negative carries a **two-position transposition** of the motif at the same
span. The transposition is the whole design: swapping two positions holding
different bases changes the string at exactly two places while leaving the
nucleotide multiset **identical**. Positive and negative therefore match on
composition globally *and* inside the planted segment, so only exact 8-mer
order separates them.

Observed: Hamming distance exactly 2 for **all 2,000 pairs**; GC 0.5000 ±
0.0346.

### V2-B — interacting motifs

Positive iff motif A (`ACGTTGCA`) **and** motif B (`TGACCATG`) both occur with
a gap in [10, 30]. Negatives are A-only, B-only, or both-at-invalid-spacing in
equal thirds (668 / 666 / 666), so neither motif alone carries the label.

The gap is defined between genomic *intervals*, which reverse complementation
maps while preserving their separation — so the label is strand-invariant by
construction, and a test asserts the invariance directly rather than assuming
it. Observed gap 19.98, range [10, 30].

Masks are stored per motif **and** as a union. The union marks where the
evidence sits, but the rule is an *interaction*: neither span alone makes a
sequence positive, so the 16 positions are **not** 16 independently causal
positions.

## 4. Label validation

**12/12 independent checks pass for both conditions**
([`benchmark_validation.json`](../results/step_05/benchmark_validation.json)):
sequence validity, RC correctness, labels-from-sequence and RC label
invariance, mask coordinates, RC mask alignment, motif spacing, near-miss
construction, matched composition, pair/split integrity, duplicate and RC
leakage, accidental motif occurrences, class balance.

Two generator bugs were caught by these checks and fixed: `bad_spacing`
negatives were not composition-preserving (they now relocate motif B by
**swapping** two equal-length segments rather than rewriting), and motif
junctions occasionally created a second copy (now rejected during sampling).

## 5. Benchmark difficulty

Test accuracy, mean ± sd over 3 seeds
([`classification_metrics.csv`](../results/step_05/classification_metrics.csv)):

| Benchmark | 150 standard | 150 RC-aug | 300 standard | 300 RC-aug | mean | mean AUC |
|---|---|---|---|---|---|---|
| v1 | 0.9711 ± 0.0173 | 0.9811 ± 0.0016 | 0.9622 ± 0.0264 | 0.9578 ± 0.0134 | **0.9681** | 0.9988 |
| **V2-A** | 0.9800 ± 0.0072 | 0.9778 ± 0.0191 | 0.9978 ± 0.0016 | 0.9933 ± 0.0072 | **0.9872** | 1.0000 |
| **V2-B** | 0.7478 ± 0.0495 | 0.7956 ± 0.0042 | 0.7778 ± 0.0299 | 0.7744 ± 0.0211 | **0.7739** | 0.8078 |

**V2-A failed as a difficulty intervention — it is *easier* than v1**
(0.987 vs 0.968, AUC 1.0000). **Supported, and it was not the expected
result.** Making the negative a near-miss at the exact motif span appears to
*sharpen* the decision boundary rather than blur it: a convolutional filter
that must distinguish `ACGTTGCA` from a fixed two-position transposition has a
cleaner target than one facing arbitrarily shuffled segments, and v1's
negatives were already composition-matched, so V2-A added no new constraint
the model had to overcome.

**V2-B is substantially harder** — accuracy 0.774, AUC 0.808. **Supported.**

**An architectural caveat that constrains the interpretation.** The Step 2 CNN
ends in **global max pooling**, which discards position by design. A rule
about the *spacing between* two motifs is close to unrepresentable in that
architecture: the network can detect that A is present and that B is present,
but not easily how far apart they are. V2-B's difficulty is therefore partly a
task–architecture mismatch, not purely intrinsic difficulty, and a positional
architecture might find it much easier. This is an **alternative explanation**
the step cannot rule out (§13).

**RC augmentation now matters.** On v1 it made no measurable difference
(Step 2 §8). On V2-B it raises RC prediction agreement from 0.832 to 0.959 at
150 bp and 0.878 to 0.949 at 300 bp. **Supported**, and consistent with the
Step 2 explanation: v1's labels were already strand-symmetric, so augmentation
was redundant; a spacing rule gives the model more orientation-specific
structure to get wrong.

## 6. XAI localization

Precision@k against the known evidence mask, mean ± sd over configurations
([`xai_localization.csv`](../results/step_05/xai_localization.csv)):

| Method | v1 | V2-A | **V2-B** |
|---|---|---|---|
| `in_silico_mutagenesis` | 0.9998 ± 0.0003 | 0.9986 ± 0.0024 | **0.3811 ± 0.0492** |
| `integrated_gradients_zero` | 0.9894 ± 0.0034 | 0.9872 ± 0.0027 | **0.5750 ± 0.1077** |
| `deeplift_zero` | 0.9837 ± 0.0065 | 0.9792 ± 0.0048 | 0.4888 ± 0.0992 |
| `integrated_gradients_uniform` | 0.9774 ± 0.0075 | 0.9603 ± 0.0068 | 0.4980 ± 0.1026 |
| `input_x_gradient` | 0.9683 ± 0.0086 | 0.9504 ± 0.0064 | 0.3640 ± 0.0652 |
| `saliency_l2` | 0.9599 ± 0.0042 | 0.9537 ± 0.0079 | 0.3515 ± 0.0760 |
| **spread (max − min)** | **0.047** | **0.059** | **0.420** |

**V2-B separates the methods; V2-A does not. Supported.** The spread widens
nearly **9-fold**, from 0.047 on v1 to 0.420 on V2-B. This is exactly the
property Step 4 said was missing.

**The ranking inverts.** `in_silico_mutagenesis` is the *best* localizer on v1
and V2-A (0.9998) and among the **worst** on V2-B (0.3811);
`integrated_gradients_zero` takes the top spot. **Supported**, and
mechanistically expected: single-position mutagenesis perturbs one nucleotide
at a time, and a rule that requires *both* motifs is largely invisible to such
a perturbation — destroying one base of motif A matters only in the context of
motif B, which single-position ISM never varies. Mutagenesis is structurally
blind to interactions.

## 7. Controlled explanation-quality experiment (Part F)

Fifteen synthetic explanations per benchmark with mathematically defined
localization quality, built by three independent mechanisms so a result cannot
be an artifact of one way of degrading an explanation:

| Mechanism | Definition | Expected precision@k |
|---|---|---|
| `shift(s)` | move the mask `s` positions | `max(0, w − s) / w` — exact |
| `partial(j)` | attribute only `j` of `m` true positions | `j / m` — exact |
| `contaminated(p)` | background weight `λ·U(0,1)`, `λ = 1 / (1 − k(1−p)/(L−m))` | `p` — in expectation |
| `random` | noise | `m / L` |
| `reversed` | least-attributed first | ~0 |

Validation: `shift` and `partial` reproduce their predicted precision to within
0.00–0.03; `contaminated` deviates by up to 0.14 at the bottom of its range
and is flagged non-exact throughout.

**Do perturbation-based evaluators recognise quality they are told in
advance?** Spearman between known quality and measured faithfulness
([`explanation_quality_controls.csv`](../results/step_05/explanation_quality_controls.csv)):

| Operator | V2-A | V2-B |
|---|---|---|
| `random_substitution` | **+0.880** | **+0.660** |
| `composition_matched` | **+0.917** | **+0.859** |
| `all_a` | +0.920 | +0.884 |
| `zero_mask` | +0.920 | +0.913 |

**Yes — clearly. Supported.** Every operator on both benchmarks recovers the
quality ordering with Spearman +0.66 to +0.92. The evaluators are not broken;
given explanations that genuinely differ, they order them correctly.

Discrimination is **weaker on V2-B** (+0.660 for random substitution) than on
V2-A (+0.880). **Inconclusive** as to cause: the harder task also has a weaker
classifier (AUC 0.81), so there is less signal for any perturbation to move.

One anomaly, reported rather than smoothed: `contaminated_00` scores *better*
than its nominal 0.0 quality on both benchmarks. Its construction keeps true
positions at weight exactly 1.0, so they remain tied at the top of the ranking
and the deterministic tie-break favours them. The mechanism degrades
*contamination*, not the signal itself — a limitation of that rung, not of the
evaluator.

## 8. Perturbation-based faithfulness and ranking disagreement

Rank disagreement between operators, with the quality ladder included so there
are 24 ranked maps
([`ranking_disagreement.csv`](../results/step_05/ranking_disagreement.csv)):

| Benchmark | Spearman range | Kendall tau-b range | Pairwise reversal rate |
|---|---|---|---|
| V2-A | 0.761 – 0.901 | 0.610 – 0.792 | **0.104 – 0.195** |
| V2-B | 0.739 – 0.975 | 0.584 – 0.896 | **0.052 – 0.208** |
| *v1 (Step 4)* | *0.717 – 0.983* | *0.611 – 0.944* | *0.028 – 0.194* |

**The primary question: do operators still produce materially different
evaluations when explanations are genuinely distinguishable? Yes. Supported.**
Reversal rates on the harder benchmarks (up to 0.208) are at least as large as
on v1 (up to 0.194), and real methods still swing — up to 9 ranks of 24 for
`integrated_gradients_uniform` on both conditions. The Step 4 instability is
**not** merely an artifact of near-tied methods.

**A striking dissociation on V2-B.** `in_silico_mutagenesis` ranks **1st** for
faithfulness under three of four operators while having the **worst**
ground-truth localization (0.381). The `oracle_motif` control — which is by
construction perfect on ground truth — ranks **15th–16th of 24** for
faithfulness. **Supported, and it is the cleanest demonstration the project has
produced that ground-truth localization and model faithfulness are different
quantities.** The oracle describes the *label rule*; the CNN does not implement
the label rule (§5), so an explanation faithful to the model should and does
disagree with the oracle. On v1 this distinction was invisible because the
model and the rule nearly coincided.

## 9. Evaluator ranking uncertainty — and a correction to Step 4

Step 4 asked whether two methods differ by checking whether their **individual**
confidence intervals overlap. That test is wrong here. Methods are scored on
the *same* sequences, so their scores are strongly correlated and the variance
of the *difference* is far smaller than the two marginal variances suggest.
Step 5 bootstraps the **paired per-sequence difference**, resampling sequences,
and calls a pair distinguishable only when the CI of the difference excludes
zero.

Fraction of real-method pairs distinguishable
([`paired_method_differences.csv`](../results/step_05/paired_method_differences.csv)):

| Benchmark | random_substitution | composition_matched | overall |
|---|---|---|---|
| **v1, re-analysed with the paired test** | **4/15 (26.7 %)** | **5/15 (33.3 %)** | — |
| V2-A | 3/15 (20.0 %) | 4/15 (26.7 %) | 29/60 (48.3 %) |
| V2-B | **8/15 (53.3 %)** | **9/15 (60.0 %)** | 25/60 (41.7 %) |

**Step 4's central caveat was substantially a statistical artifact.
Supported.** Re-analysing *the same v1 data* with the correct paired test,
27–33 % of method pairs were distinguishable all along. Step 4's conclusion
that "the evaluator cannot order good explanations among themselves" overstated
the case, and the cause was the test, not the benchmark.

**The harder benchmark still helps, mainly through effect size.** On V2-B under
the primary operators, 53–60 % of pairs separate, with paired effect sizes
reaching |d_z| = 0.80 (`in_silico_mutagenesis` vs `integrated_gradients_uniform`,
d = −0.0342, CI [−0.0418, −0.0269]). On v1 the largest was |d_z| = 0.32. The
differences are not only more often detectable, they are several times larger
relative to their own variability.

## 10. Comparison with v1

| Property | v1 | V2-A | V2-B |
|---|---|---|---|
| Mean test accuracy | 0.968 | **0.987** | **0.774** |
| Mean test ROC-AUC | 0.999 | 1.000 | **0.808** |
| XAI localization spread | 0.047 | 0.059 | **0.420** |
| Best localizer | ISM (1.000) | ISM (0.999) | **IG-zero (0.575)** |
| Distinguishable pairs (paired test, primary ops) | 27–33 % | 20–27 % | **53–60 %** |
| Max paired effect size \|d_z\| | 0.32 | 0.18 | **0.80** |
| Operator reversal rate | 0.028–0.194 | 0.104–0.195 | 0.052–0.208 |
| RC augmentation helps? | no | no | **yes** |

**V2-B achieves what Step 5 set out to build; V2-A does not.** Supported.

## 11. Statistical limitations

- **Three seeds.** No significance testing across seeds; none is claimed.
- **Pseudoreplication is avoided by pairing**, not by independence. Each
  sequence appears under 24 attribution maps and 4 operators; the bootstrap
  resamples sequences, and every comparison is paired on `record_id`.
- **V2-B's classifier is weak** (AUC 0.81), so faithfulness scores there
  measure perturbation response in a model that is itself uncertain. Dynamic
  ranges are correspondingly smaller.
- **1,848 paired comparisons were computed and none are multiplicity-corrected.**
  At a nominal 5 % level, ~5 % of null pairs would cross zero by chance. The
  reported fractions (42–60 %) are far above that, but individual pairs should
  not be read as confirmatory.
- **Exploratory versus confirmatory.** The Part F ladder and the paired test
  were specified before the results were seen, and the thresholds live in
  `configs/faithfulness_step05.json`. The *re-analysis of v1* in §9 is
  **exploratory** — it was prompted by the Step 5 result, not pre-registered.
- **Test sets are untouched by benchmark design.** V2-A and V2-B were generated
  once, validated, and not regenerated after seeing any downstream result. Had
  a revision been needed, it would have been a new version rather than an edit.

## 12. Sanity checks

**241 tests pass** (195 from Steps 1–4, 46 added here), on the login node and
inside job `486996`.

| Check | Result |
|---|---|
| v1 dataset unchanged | digest asserted identical |
| Labels from sequence, both strands | 12/12 validation checks, both conditions |
| Near-miss construction | Hamming exactly 2 for all 2,000 V2-A pairs |
| Matched composition | identical for every pair in both conditions |
| Gap invariance under RC | asserted directly on intervals |
| Overlapping-motif boundary case | gap returns −1, never counted as valid |
| Duplicate / RC leakage | none |
| Pair–split integrity | no pair straddles a split |
| Reproducibility | same seed ⇒ identical sequences; different seeds differ |
| Quality ladder | `shift`/`partial` match predicted precision; monotone |
| Paired bootstrap | detects a real shift, ignores a shared trend, uses only shared sequences |
| Training-time leakage check | extended to V2-B's interaction rule |

## 13. Alternative explanations

1. **V2-B's difficulty may be architectural, not intrinsic (§5).** Global max
   pooling discards position, so a spacing rule is near-unrepresentable. A
   positional architecture might solve V2-B easily, in which case the
   localization spread in §6 would shrink. **This is the most important
   unresolved confound in Step 5** and is directly testable in Step 6.
2. **The §6 ranking inversion may be about perturbation granularity, not about
   methods.** ISM's weakness on V2-B follows from single-position perturbation
   being blind to interactions — a property of the *probe*, not of mutagenesis
   as an idea. A pairwise or motif-level ISM would likely recover.
3. **§9's improvement may be partly the weaker model.** Lower-confidence
   predictions have more room to move, which can enlarge paired differences
   without the explanations being more distinct.
4. **V2-A's unexpected easiness** may be specific to the transposition
   operator; other near-miss constructions (point mutations, indels) might
   behave differently. Untested.

## 14. Implications for genomic foundation models (Step 6)

1. **Use V2-B, not V2-A.** V2-A does not separate explanations and is easier
   than v1.
2. **Settle the architecture confound first (§13.1).** Run a positional
   architecture on V2-B before attributing anything to the data. If a
   positional model solves V2-B, Step 6's comparison changes meaning entirely.
   Foundation models have positional attention, so they may make V2-B easy —
   which would be an informative result in itself.
3. **Keep the paired test.** §9 shows the choice of statistic changed the
   headline conclusion of a whole step.
4. **Keep the quality ladder as a calibration instrument.** It gives any new
   model or evaluator a known-answer check before its results are interpreted.
5. **Expect the oracle to disagree with faithfulness, and do not treat that as
   failure** (§8). It is the signature of a model that does not implement the
   label rule — which will be the normal case for pretrained models.
6. **Report localization and faithfulness separately, always.** V2-B produced a
   method that is worst on one and best on the other.

## 15. Reproduction

```bash
# Benchmarks (deterministic; the job re-generates and re-validates them)
python -m strandxai.data.cli_v2 generate \
    --report results/step_05/benchmark_validation.json

# Full Step 5 pipeline on a GPU node
mkdir -p "$WORK/strandxai/outputs/step_05/logs"
sbatch scripts/step05.sbatch              # mi2101x, ~10 min, 0.1x charge

# Interactively
python -m strandxai.step05.cli run --out-dir results/step_05 --device auto

python -m pytest -q
```

Datasets (`$WORK/strandxai/data/v2a`, `v2b`), 24 checkpoints, attribution
arrays, deletion/insertion curves (9.8 MB per benchmark) and the 126,720-row
per-sequence table (18.5 MB) are **not** in git. Paths, byte counts and SHA-256
digests are in
[`experiment_summary.json`](../results/step_05/experiment_summary.json) and in
each dataset's `checksums.json`.

## 16. Summary of claims

| Claim | Status |
|---|---|
| V2-A is harder than v1 | **Unsupported** — it is easier (0.987 vs 0.968) |
| V2-B is harder than v1 | **Supported** (0.774 vs 0.968) |
| V2-B separates XAI methods | **Supported** (spread 0.420 vs 0.047) |
| Evaluators recognise known explanation quality | **Supported** (Spearman +0.66 to +0.92) |
| Operator still reorders methods on a harder benchmark | **Supported** (reversal up to 0.208) |
| Step 4's "methods indistinguishable" conclusion | **Overturned** — a statistical artifact; 27–33 % were distinguishable on v1 all along |
| Ground-truth localization ≠ faithfulness | **Supported** — ISM worst on one, best on the other; oracle ranks 15th–16th of 24 |
| V2-B's difficulty is intrinsic rather than architectural | **Inconclusive** — global max pooling cannot represent spacing (§13.1) |

StrandXAI has not solved genomic XAI evaluation. Step 5 shows the evaluators
work better than Step 4 implied, that the choice of statistic can decide a
step's headline, and that a benchmark where the model does not implement the
label rule is where the interesting disagreements live.

---

*Generated from `results/step_05/`, job `486996`, commit `f090fc2`. Every
number above is copied from those machine-readable files.*
