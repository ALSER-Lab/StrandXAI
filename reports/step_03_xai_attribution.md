# Step 3 — Genomic XAI Attribution and Strand Consistency

**Status.** Complete.
**Commit described.** `5bd2858`.
**Experiment.** SLURM job `486781`, partition `mi2101x`, 1x AMD Instinct MI210, 3 m 24 s wallclock (145 s of attribution).
**Results.** [`results/step_03/`](../results/step_03/)

---

## 1. Objective and hypotheses

Do genomic XAI attribution methods identify the true discriminative motif, and
do their explanations survive reverse complementation?

| | Hypothesis | Outcome in this step |
|---|---|---|
| **H1** | Explanations may change under reverse complementation even when decisions do not | **Supported**, with an important qualification (§7) |
| **H2** | Different XAI methods differ in strand consistency | **Supported**, and the *ranking depends on the metric* (§7) |
| **H3** | Ground-truth agreement and explanation stability are distinct properties | **Supported** — near-perfect localization coexists with low whole-map agreement (§10) |

These remain hypotheses under test. Step 3 measures localization and
consistency; it does **not** measure faithfulness, which is Step 4.

## 2. Implementation

New package `src/strandxai/xai/`, consuming Step 2 read-only:

| Module | Role |
|---|---|
| `attribution.py` | the five methods, baselines, completeness, nucleotide projection |
| `alignment.py` | reverse-complement coordinate and channel algebra |
| `localization.py` | Experiment A metrics and their random-ranking references |
| `consistency.py` | Experiment B metrics, Spearman without SciPy, degenerate handling |
| `models.py` | checkpoint loading, checksum verification, weight fingerprints |
| `experiment.py` | orchestration across the 12 checkpoints |
| `report.py` | result files and figures |

**Step 2 was not disturbed.** All 12 checkpoints were verified against the
SHA-256 digests in `results/step_02/checkpoint_manifest.json` before use;
parameters are loaded with `requires_grad=False`; and a fingerprint of every
parameter and buffer is compared before and after each model's attribution.
All 12 report `weights_unchanged: true`. No model was retrained and the
dataset was not regenerated.

## 3. Method definitions

All attributions target the **raw positive-class logit**, never the sigmoid:
these models are confident, and the gradient of a saturated sigmoid explains
the sigmoid rather than the model. Models run in `eval()` mode (dropout off,
BatchNorm in inference mode), and no global `no_grad()` is applied on any
gradient path.

| Name | Definition | Projection |
|---|---|---|
| `saliency_signed` | ∂logit/∂x | observed base's channel |
| `saliency_l2` | ∂logit/∂x | L2 norm over the 4 channels |
| `input_x_gradient` | x ⊙ ∂logit/∂x | observed base's channel |
| `integrated_gradients_zero` | IG, zero baseline, 64 midpoint steps | observed |
| `integrated_gradients_uniform` | IG, 0.25-per-channel baseline, 64 steps | observed |
| `deeplift_zero` | DeepLIFT (Rescale) via Captum 0.9.0, zero baseline | observed |
| `in_silico_mutagenesis` | −Δlogit for each of 3 substitutions per position | mean over the 3 non-observed channels |

**Channel → nucleotide projection, stated exactly.** This choice changes the
numbers, so it is passed per method rather than inferred:

- **`observed`** — the value at the channel of the base actually present. The
  other three channels describe counterfactual bases. For `input_x_gradient`
  and for IG against the zero baseline those channels are identically zero, so
  this equals the channel sum; for raw saliency it does not.
- **`channel_l2`** — the L2 norm across all four channels: an unsigned measure
  of how much a position matters at all, counterfactuals included.
- **`non_observed_mean`** — the mean over the three substituted channels.
  Mutagenesis *requires* this: its observed channel is identically zero
  (substituting a base for itself is a no-op), so an `observed` projection
  would return zero everywhere. A test asserts exactly that.

**An analytic identity, reported rather than hidden.** On strictly one-hot
input the `observed` projection of `saliency` and of `input_x_gradient` are
**identical**, because the input is 1 at that channel. Every number for
`saliency_signed` and `input_x_gradient` below therefore agrees to the last
digit. This is a property of one-hot encoding, not a bug and not a coincidence
of these models; `tests/test_xai_attribution.py` asserts it so it stays
visible. `saliency_l2` is what makes saliency a distinct measurement.

**Mutagenesis sign convention.** Attribution is `−Δlogit`, so a substitution
that *lowers* the logit yields *positive* attribution. Without the flip the
convention would be opposite to every gradient method and cross-method
correlations would come out spuriously negative.

**Baselines are numerical references, not DNA.** Neither the zero input nor a
0.25-everywhere input is a realisable sequence. IG completeness gaps at 64
steps are small and are reported rather than assumed: mean |gap| 0.0071 (zero
baseline) and 0.0062 (uniform), max 0.025 and 0.025.

**DeepLIFT was available.** Captum 0.9.0 and tqdm were installed into the
project venv. DeepLIFT runs on the MI210 and reproduces completeness to 1.5e-8
on a linear probe. It is reported as DeepLIFT, not approximated by something
else.

## 4. Experimental configuration

From `configs/xai_step03.json`, with analysis thresholds fixed **before** any
result was inspected:

| Setting | Value |
|---|---|
| Models | all 12 Step 2 checkpoints (150/300 bp x standard/RC-augmented x seeds 0,1,2) |
| Gradient-method scope | all 300 test sequences per length, both orientations |
| Mutagenesis scope | 60 positives per length, per model, per seed |
| Subset rule | first 60 positive test records by ascending `record_id` — deterministic, identical across methods and models, so comparisons stay paired |
| Top-k | 8 (the motif width) |
| IG steps | 64, midpoint Riemann |
| Experiment C strata | large \|Δp\| ≥ 0.10, small \|Δp\| < 0.01 |
| Randomization check | 20 sequences per model, re-initialised at seed 1234 |

Sample sizes actually produced: **23,040** localization rows and **22,320**
consistency rows. Mutagenesis contributed 720 sequence-level comparisons
(60 x 12 models). Nothing was silently reduced.

## 5. Dataset and models

Unchanged from Steps 1–2 and re-verified here. Test split: 300 sequences per
length (150 positive, 150 negative). Models: 81,537 parameters each,
ROC-AUC ≥ 0.9977 (Step 2 §6).

Environment: torch 2.10.0+rocm7.1, HIP 7.1.25424, AMD Instinct MI210, with the
Step 2 hipBLASLt workaround active (`rocm_blas_workaround.backend_applied:
true` in every result file).

## 6. Experiment A — ground-truth motif localization

Positive test sequences only. A negative's mask is empty — its label follows
from an *absence* — so these metrics are undefined there, not zero, and are
excluded with `evaluable: false` rather than averaged in as zeros. No
motif-localization AUROC/AUPRC is computed on negatives.

**Random-ranking reference** (a random map already scores this):

| Length | precision@8 | AUPRC | mass fraction | first-hit rank |
|---|---|---|---|---|
| 150 bp | 0.0533 | 0.0533 | 0.0533 | 16.78 |
| 300 bp | 0.0267 | 0.0267 | 0.0267 | 33.44 |

**Observed, forward strand, mean ± sd over the three seeds:**

| Length | Model | Method | Precision@8 | AUPRC | Mass fraction | First-hit rank |
|---|---|---|---|---|---|---|
| 150 | standard | in_silico_mutagenesis | 0.9993 ± 0.0012 | 0.9999 | 0.7567 | 1.000 |
| 150 | standard | integrated_gradients_zero | 0.9919 ± 0.0057 | 0.9967 | 0.5559 | 1.002 |
| 150 | standard | deeplift_zero | 0.9858 ± 0.0130 | 0.9958 | 0.5322 | 1.002 |
| 150 | standard | integrated_gradients_uniform | 0.9858 ± 0.0134 | 0.9957 | 0.5524 | 1.002 |
| 150 | standard | saliency_signed / input_x_gradient | 0.9800 ± 0.0156 | 0.9947 | 0.5480 | 1.000 |
| 150 | standard | saliency_l2 | 0.9631 ± 0.0443 | 0.9868 | 0.4558 | 1.004 |
| 150 | rc_augmented | in_silico_mutagenesis | 1.0000 ± 0.0000 | 1.0000 | 0.7933 | 1.000 |
| 150 | rc_augmented | integrated_gradients_zero | 0.9936 ± 0.0050 | 0.9978 | 0.5802 | 1.013 |
| 150 | rc_augmented | deeplift_zero | 0.9922 ± 0.0060 | 0.9976 | 0.5563 | 1.013 |
| 150 | rc_augmented | saliency_l2 | 0.9606 ± 0.0316 | 0.9875 | 0.4806 | 1.013 |
| 300 | standard | in_silico_mutagenesis | 1.0000 ± 0.0000 | 1.0000 | 0.7606 | 1.000 |
| 300 | standard | integrated_gradients_zero | 0.9867 ± 0.0067 | 0.9967 | 0.5481 | 1.002 |
| 300 | standard | deeplift_zero | 0.9742 ± 0.0055 | 0.9933 | 0.5180 | 1.013 |
| 300 | standard | saliency_signed / input_x_gradient | 0.9558 ± 0.0347 | 0.9868 | 0.5385 | 1.011 |
| 300 | standard | saliency_l2 | 0.9528 ± 0.0348 | 0.9814 | 0.4432 | 1.024 |
| 300 | rc_augmented | in_silico_mutagenesis | 1.0000 ± 0.0000 | 1.0000 | 0.7383 | 1.000 |
| 300 | rc_augmented | integrated_gradients_zero | 0.9856 ± 0.0059 | 0.9945 | 0.5378 | 1.020 |
| 300 | rc_augmented | saliency_l2 | 0.9631 ± 0.0071 | 0.9872 | 0.4248 | 1.004 |

Full grid in [`attribution_metrics.csv`](../results/step_03/attribution_metrics.csv).

**Every method finds the motif, overwhelmingly.** Precision@8 runs 0.95–1.00
against a random baseline of 0.053 (150 bp) and 0.027 (300 bp) — an 18x to 37x
margin. The first-hit rank is ~1.0 everywhere: the single highest-attributed
position is almost always inside the 8 bp motif.

**Mutagenesis is the sharpest localizer**, at or within 0.001 of a perfect
1.0000 precision@8 in all four configurations, and it concentrates 74–79 % of
total attribution mass inside 8 of 150 or 300 positions. Gradient methods put
43–58 % of their mass there — still enormous relative to the 2.7–5.3 % a
random map would, but visibly more diffuse.

**`saliency_l2` is consistently the weakest localizer** (0.953–0.963) and has
the lowest mass fraction (0.42–0.48). Taking the magnitude across all four
channels mixes the observed base with three counterfactuals, which blurs the
signal.

## 7. Experiment B — reverse-complement explanation consistency

Each test sequence's RC map is pulled back into forward coordinates
(`aligned[i] = rc[L-1-i]`; channel maps also undo base complementation) and
compared to the forward map. Mean ± sd over seeds; **zero degenerate maps** in
22,320 comparisons.

| Length | Model | Method | Spearman | Cosine | Top-8 overlap | Δ localization |
|---|---|---|---|---|---|---|
| 150 | standard | saliency_l2 | 0.4086 ± 0.0426 | 0.8990 | 0.7633 | +0.0017 |
| 150 | standard | integrated_gradients_uniform | 0.3273 ± 0.0485 | 0.8000 | 0.7363 | +0.0025 |
| 150 | standard | saliency_signed / input_x_gradient | 0.3226 ± 0.0355 | 0.7936 | 0.7524 | +0.0028 |
| 150 | standard | integrated_gradients_zero | 0.3106 ± 0.0572 | 0.7960 | 0.7388 | −0.0006 |
| 150 | standard | **in_silico_mutagenesis** | **0.2936 ± 0.0346** | **0.9865** | **0.9993** | −0.0007 |
| 150 | standard | deeplift_zero | 0.2864 ± 0.0579 | 0.7705 | 0.7281 | +0.0014 |
| 300 | standard | saliency_l2 | 0.2756 ± 0.0374 | 0.8632 | 0.7400 | −0.0003 |
| 300 | standard | integrated_gradients_uniform | 0.1949 ± 0.0275 | 0.7753 | 0.7226 | −0.0025 |
| 300 | standard | saliency_signed / input_x_gradient | 0.1901 ± 0.0308 | 0.7774 | 0.7275 | −0.0008 |
| 300 | standard | **in_silico_mutagenesis** | **0.1664 ± 0.0336** | **0.9868** | **0.9993** | +0.0007 |
| 300 | standard | deeplift_zero | 0.1724 ± 0.0319 | 0.7438 | 0.7178 | −0.0033 |

RC-augmented models behave almost identically; full grid in
[`rc_attribution_consistency.csv`](../results/step_03/rc_attribution_consistency.csv).

### The central result: the metric decides the answer

Read the mutagenesis rows against the gradient rows.

- By **Spearman over the whole map**, mutagenesis is the *least*
  strand-consistent method (0.166 at 300 bp) and `saliency_l2` the most
  (0.276–0.409).
- By **top-8 overlap**, mutagenesis is *essentially perfectly* consistent
  (0.9993–1.0000 — the same eight positions on both strands, every time) while
  every gradient method sits at 0.72–0.76.
- By **cosine similarity**, mutagenesis is again the most consistent
  (0.985–0.987) and gradient methods trail at 0.74–0.80.

**Two of the three metrics rank mutagenesis first; the third ranks it last.**
Nothing about the model or the explanation changed between those three
columns — only the summary statistic did.

The mechanism is not mysterious, and it is the point. Whole-map Spearman ranks
all 150 or 300 positions. Outside the 8 bp motif, mutagenesis deltas are
essentially zero and their *ordering* is numerical noise; 292 of 300 ranks are
therefore uninformative and dominate a rank correlation. Top-8 overlap and
cosine weight positions by how much attribution they actually carry, so they
report the motif.

This is precisely the failure mode StrandXAI set out to document: **a
defensible, widely used evaluation metric can invert the ranking of XAI
methods**. H2 is supported, but the direction of the effect is not a property
of the method alone — it is a joint property of the method and the metric.

**Consistency decreases with sequence length.** Spearman drops from ~0.29–0.41
at 150 bp to ~0.17–0.29 at 300 bp, while top-8 overlap barely moves
(0.73–0.76 → 0.72–0.76). Consistent with the same mechanism: doubling the
background doubles the number of noise-ranked positions.

**Localization is equally good in both orientations.** The Δ-localization
column is between −0.006 and +0.003 everywhere — far below seed variation.
Both explanations find the motif; they disagree about everything else.

## 8. Experiment C — prediction versus explanation stability

Step 2 found 96–99 % RC prediction agreement with individual probability shifts
up to 0.57. Does explanation disagreement follow those prediction shifts?

Strata fixed in the config before results were seen
([`prediction_explanation_relationship.csv`](../results/step_03/prediction_explanation_relationship.csv),
`input_x_gradient` shown; other methods differ by < 0.01):

| Stratum | n | Spearman (mean) | Top-8 overlap | mean \|Δp\| |
|---|---|---|---|---|
| all | 3600 | 0.2577 | 0.7461 | 0.0377 |
| same predicted class | 3511 | 0.2586 | 0.7445 | 0.0312 |
| different predicted class | 89 | 0.2201 | 0.8104 | 0.2948 |
| small \|Δp\| (< 0.01) | 1595 | 0.2525 | 0.6660 | 0.0037 |
| large \|Δp\| (≥ 0.10) | 349 | 0.2460 | 0.8385 | 0.2029 |
| correct (forward) | 3485 | 0.2575 | 0.7448 | 0.0338 |
| incorrect (forward) | 115 | 0.2611 | 0.7848 | 0.1559 |

**Explanation disagreement does not track the model's prediction shift.**
Spearman is flat — 0.246 to 0.259 — across strata whose mean |Δp| differs by
**55-fold** (0.0037 vs 0.2029). Sequence-level correlation between |Δp| and
attribution Spearman is 0.033 (`input_x_gradient`), and 0.030–0.069 for every
gradient method; mutagenesis gives −0.160.

So the answer to the question the brief poses — *does explanation instability
persist after accounting for prediction changes?* — is **yes**. Sequences the
model scores almost identically on both strands still receive visibly
different whole-map explanations.

**A counter-signal, stated because it cuts the other way.** Top-8 overlap moves
*opposite* to Spearman: 0.666 in the small-change stratum versus 0.839 in the
large-change stratum. Larger prediction shifts come with *more* agreement about
the top positions. The likely confound is signal strength, not stability: the
small-|Δp| stratum is full of negatives and weak examples with no dominant
motif, where the top 8 is noise in both orientations. The strata are defined by
prediction shift but are not balanced on label or confidence, so this
comparison is **not** a clean contrast and should not be read as one.

**What this does not establish.** A model that is not RC-invariant may
legitimately produce different explanations for two different inputs; the
inputs genuinely differ as strings. These results do **not** demonstrate
evaluator bias. They establish the prerequisite: explanation differences are
large, are metric-dependent, and are *not* accounted for by the model's own
prediction change.

## 9. Figures

| File | Content |
|---|---|
| [`motif_localization.png`](../results/step_03/motif_localization.png) | Precision@8 per method and configuration, with the random-ranking line |
| [`rc_attribution_comparison.png`](../results/step_03/rc_attribution_comparison.png) | Spearman distributions, forward vs aligned RC, per method |
| [`prediction_vs_explanation.png`](../results/step_03/prediction_vs_explanation.png) | \|Δp\| against attribution agreement, and the stratum boxplots |
| [`attribution_examples.png`](../results/step_03/attribution_examples.png) | Per-nucleotide maps, forward and aligned RC, with the true motif span and both probabilities |

Example sequences are the **first positives of the paired subset by
`record_id`** — a fixed rule chosen before plotting, not examples selected for
how well they illustrate the hypothesis.

## 10. Statistical interpretation

1. **Localization and consistency are distinct properties (H3).** Every method
   localizes the motif at 0.95–1.00 precision@8 in *both* orientations, with a
   between-orientation difference of ≈ 0. The same explanations have whole-map
   Spearman of 0.17–0.41. A method can be near-perfect on ground truth and look
   unstable, simultaneously. Neither number alone describes the explanation.
2. **The metric can invert the method ranking (H2).** Mutagenesis is first by
   top-8 overlap and cosine, last by Spearman. Any claim of the form "method X
   is the most strand-consistent" is incomplete without naming the statistic.
3. **Explanations differ across strands even when predictions do not (H1).**
   Supported, and not explained by prediction shift (§8).
4. **Seed variability is small relative to the effects.** Seed sd is
   0.005–0.058 for Spearman and 0.000–0.044 for precision@8, against
   method-to-method gaps of 0.10–0.25.
5. **Uncertainty discipline.** Per-seed means are computed first, then mean and
   sd across the three seeds, so sequence-level and training-seed variability
   are not mixed. With **three seeds** no significance test is appropriate, and
   none is claimed; quantiles (q05–q95) are reported in
   `rc_attribution_consistency.csv` so the distributions, not just the means,
   are visible. At 150 bp standard, `input_x_gradient` Spearman runs
   q05 = 0.150, q50 = 0.324, q95 = 0.480 — a wide sequence-level spread around
   a stable seed mean.

## 11. Sanity checks and tests

**144 tests pass** (89 from Steps 1–2, 55 added here), on the login node and
inside job `486781` on the MI210.

| Check | Result |
|---|---|
| Checkpoint checksums | 12/12 match Step 2's manifest |
| Model weights unchanged by attribution | 12/12 fingerprints identical before/after |
| Gradient shapes and finiteness | asserted on every method |
| Attribution determinism | repeated calls bitwise identical |
| RC position alignment | involution, plus agreement with Step 1's stored RC strings |
| RC channel complementation | A↔T, C↔G verified; encoding `rc_sequence` equals complementing the forward encoding on real records |
| Ground-truth mask alignment | `align(rc mask) == forward mask` on 120 real records |
| IG completeness | exact on a linear model; gap shrinks with steps; 0.0062–0.0071 mean on the real models |
| Mutagenesis vs brute force | every sampled Δ equals an explicitly recomputed forward pass |
| Negative sequences | localization returns `evaluable: false`, never a silent zero |
| Constant attribution maps | flagged `degenerate`, Spearman/cosine NaN rather than 0 or 1 |
| **Parameter randomization** | **mean Spearman between trained and re-initialised models: −0.015 to +0.031 across all 12** |

The randomization check is the important one: attributions from a
re-initialised model are **uncorrelated** with those from the trained model, so
these maps reflect learned parameters rather than architecture and input alone.

## 12. Limitations

- **Synthetic benchmark.** One fixed 8-mer, composition-matched negatives.
  Real regulatory sequence has degenerate, co-occurring motifs.
- **Localization is near ceiling.** Precision@8 of 0.95–1.00 leaves little room
  to discriminate between methods on ground truth; the interesting variance is
  all in the consistency metrics.
- **Three seeds.** Enough to show seed variability is small; not a basis for
  significance testing, and none is reported.
- **Whole-map Spearman is background-dominated**, as §7 shows. We report it
  because it is widely used, not because it is the right summary here. It
  should not be read as "the" consistency number.
- **Experiment C strata are not balanced** on label or confidence (§8), so the
  top-8 overlap contrast across prediction-shift strata is confounded.
- **Mutagenesis covers 60 positives per model**, not the full test set, and
  only positives — hence the empty `different_predicted_class` and
  `incorrect_forward` cells in its strata. Gradient methods cover all 300.
- **One architecture.** A small CNN with global max pooling; a model with
  positional encoding or attention may behave differently.
- **Baselines are not DNA** (§3), and IG attributions are only interpretable
  relative to the baseline chosen.
- **No faithfulness claim.** Nothing here shows that the motif *causes* the
  model's decision. That is Step 4.
- **GPU non-determinism.** `adaptive_max_pool2d_backward_cuda` has no
  deterministic implementation; PyTorch warns under
  `use_deterministic_algorithms(warn_only=True)`. Attributions were bitwise
  reproducible within this run, but exact cross-platform reproduction is not
  guaranteed through max-pool backward.

## 13. Reproduction

```bash
# Step 3, on a GPU node — never on the login node
mkdir -p "$WORK/strandxai/outputs/step_03/logs"
sbatch scripts/xai_step03.sbatch          # mi2101x, ~3.5 min, 0.1x charge

# Same experiment interactively
salloc -N 1 -n 4 -p devel -t 00:30:00 -q alloc_malser_04012026_03312027
module load pytorch/2.10.0 && source "$WORK/venvs/strandxai/bin/activate"
python -m strandxai.xai.cli attribute --config configs/xai_step03.json \
    --out-dir results/step_03 --device auto

# Tests
python -m pytest -q
```

Requires Captum and tqdm in the venv (`pip install --no-deps captum tqdm`).

Per-nucleotide arrays — 12 files, 36.7 MB — are **not** in git. Paths, byte
counts, SHA-256 digests and the weight fingerprint of the model that produced
each are recorded in
[`experiment_summary.json`](../results/step_03/experiment_summary.json) under
`array_manifest`; the files live in
`$WORK/strandxai/outputs/step_03/attributions/`. Per-sequence tables are
gzipped in `results/step_03/`.

## 14. Recommendations for Step 4

1. **Report at least two consistency statistics, always.** §7 shows a single
   statistic can invert the method ranking. Step 4's faithfulness metrics
   should be reported as rank-based *and* mass-weighted from the outset.
2. **Separate signal from background explicitly.** The whole-map/top-k split
   explains essentially every discrepancy here. Step 4 should define a
   background region (positions outside the motif) and report metrics restricted
   to signal, to background, and over the whole map — three numbers, not one.
3. **Use mutagenesis as the reference explanation.** It localizes at ~1.000 and
   is perfectly strand-stable on the top-8. It is the closest thing available to
   a trusted explanation against which perturbation-based faithfulness scores
   can be checked.
4. **Balance the strata.** Step 4's prediction-stability contrasts must be
   matched on label and confidence, which §8's are not.
5. **Expect baseline sensitivity to matter.** IG-zero and IG-uniform already
   differ measurably in mass fraction (0.548 vs 0.552 at 150 bp standard) and
   localization. Step 4's deletion/insertion baselines are the same choice in
   another guise, and should be varied deliberately rather than fixed.
6. **Models A and B remain a controlled pair.** They are statistically
   indistinguishable as classifiers (Step 2 §8) and nearly indistinguishable in
   attribution (§6–7), which keeps any Step 4 divergence interpretable.
7. **Consider a harder benchmark variant.** Near-ceiling localization
   compresses the range of every ground-truth metric.

---

*Generated from `results/step_03/`, job `486781`, commit `5bd2858`. Every
number above is copied from those machine-readable files.*
