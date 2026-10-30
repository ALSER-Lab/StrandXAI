# Step 4 — Perturbation-Based XAI Evaluation Bias

**Status.** Complete.
**Commit described.** `87bfbee`.
**Experiment.** SLURM job `486836`, partition `mi2101x`, 1x AMD Instinct MI210, 2 m 00 s wallclock (57 s of evaluation).
**Results.** [`results/step_04/`](../results/step_04/)

---

## 1. Objectives and hypotheses

**Can different DNA perturbation strategies cause automated XAI evaluators to
assign conflicting faithfulness scores or rankings to the same explanations?**

The explanations are fixed — Step 3's stored arrays, checksum-verified, not
recomputed. The models are fixed. The sequences are fixed. Only the
perturbation operator changes. Any ranking change is therefore attributable to
the operator.

Three candidate causes are kept separate throughout:

| | Cause | How this step addresses it |
|---|---|---|
| **C1** | Real differences in explanation faithfulness | Bootstrap CIs on the scores themselves (§11) |
| **C2** | Artifacts of the perturbation operator | Experiments A/C + validity analysis (§3, §6, §10) |
| **C3** | Artifacts of the evaluation metric | Normalisation, §6, and Step 3's metric-choice result |

Disagreement alone is **not** evidence of evaluator bias, and this report does
not treat it as such (§13).

## 2. Framework

`src/strandxai/faithfulness/`, consuming Steps 2–3 read-only:

| Module | Role |
|---|---|
| `perturbations.py` | the five operators, as replacement tables |
| `curves.py` | step schedule, deletion/insertion curves, scalar metrics |
| `rankings.py` | Spearman, Kendall tau-b, pairwise reversals |
| `validity.py` | what each operator does to composition and motif content |
| `signal_background.py` | region split and the threshold sweep |
| `experiment.py` | orchestration across the 12 checkpoints |

**Operators are replacement tables, not perturbation functions.** Each operator
returns what every position *would* become; the perturbation is then
`where(selected, replacement, original)`. This buys three properties the
experiment depends on: position selection is held fixed across operators so the
operator is the only variable; a deletion curve's steps are nested rather than
independently resampled; and reverse-complement coupling is exact, because the
RC table is the channel-complemented, position-reversed forward table.

**Integrity.** All 12 Step 2 checkpoints and all 12 Step 3 attribution arrays
verified against their recorded SHA-256 before use. Model weights fingerprinted
before and after; unchanged. Evaluated sequences are asserted to come only from
the test split, and every method and operator is asserted to see identical
`record_id`s.

**Scope.** 12 models x {150, 300} bp x {standard, RC-augmented} x 3 seeds.
The exact 60-positive-per-length subset Step 3 used for mutagenesis, plus 30
negatives per length analysed separately. Six attribution methods —
`saliency_signed` excluded as analytically identical to `input_x_gradient`
(Step 3 §3) — plus three controls. **37,440 faithfulness rows**, 720
interventions, 57 s on one MI210.

## 3. Perturbation operators

| Operator | What it does | Valid DNA? | Declared in-distribution? |
|---|---|---|---|
| `random_substitution` | uniform over the 3 *other* bases | yes | no — uniform ≠ the benchmark's background |
| `composition_matched` | sampled from the sequence's own base frequencies | yes | yes, to first order only |
| `all_a` | every perturbed position becomes A | yes | no — deliberate simplistic control |
| `zero_mask` | one-hot vector set to zeros | **no** | no — numerical control |
| `matched_negative` | Step 1's composition-matched partner, motif span only | yes | yes — targeted intervention |

`zero_mask` is **not** the nucleotide N. N would be a four-way ambiguity; a zero
vector is an input the encoder can never produce, so the model is queried off
its input manifold entirely. The decoder renders it `-`, never `A`, so it
cannot masquerade as DNA in any downstream count.

## 4. Metrics

**Response is the positive-class logit.** These models are confident, so a
probability-based curve spends most of its range saturated and compresses the
differences under study. Probability versions are recorded as supplementary
columns.

**Schedule**, identical for every method and operator — dense where the 8 bp
motif lives, then coarse:

```
150 bp: 0 1 2 3 4 5 6 7 8 16 32 38 75 150
300 bp: 0 1 2 3 4 5 6 7 8 16 32 75 150 300
```

(deduplicated; at 150 bp, 32 and 25 % = 38 are distinct.)

| Metric | Definition | Direction |
|---|---|---|
| `deletion_auc` | area under f(x with top-k perturbed) vs k/L | lower = more faithful |
| `insertion_auc` | area under f(top-k restored into the fully perturbed input) | higher = better |
| `mean_drop_first_8` | mean of f(x) − f(top-k perturbed), k = 1..8 | higher = better |
| `comprehensiveness` | mean over schedule of f(x) − f(top-k removed) | higher = better |
| `sufficiency` | mean over schedule of f(x) − f(only top-k kept) | lower = better |

**Sufficiency's reference input is the fully perturbed sequence** under the same
operator — stated explicitly because sufficiency is meaningless without naming
it, and it is the reason sufficiency changes with the operator by construction.

**Normalisation.** Raw areas are *not* comparable across operators, because
each drives the sequence to a different endpoint. The headline score is

```
deletion_auc_normalised = AUC[(f(·) − f(fully perturbed)) / (f(x) − f(fully perturbed))]
```

Where that dynamic range falls below 1e-6 the normalised score is undefined and
returned as NaN with a `normalisable: false` flag rather than as a large
number. **In this run 0 of 37,440 rows were non-normalisable**, so no result
below rests on a degenerate denominator.

## 5. Deletion and insertion results

`deletion_auc_normalised` (**lower = more faithful**), averaged over 4
configurations x 3 seeds. Full grid with per-seed sd in
[`faithfulness_metrics.csv`](../results/step_04/faithfulness_metrics.csv).

| Method | random_subst. | composition | all_a | zero_mask |
|---|---|---|---|---|
| `oracle_motif` *(reference)* | 0.0423 | −0.0684 | −0.3068 | −0.4438 |
| `deeplift_zero` | 0.0521 | −0.0357 | −0.2532 | −0.3668 |
| `in_silico_mutagenesis` | 0.0534 | −0.0575 | −0.3007 | −0.4239 |
| `input_x_gradient` | 0.0694 | −0.0372 | −0.2601 | −0.3729 |
| `integrated_gradients_uniform` | 0.0713 | −0.0374 | −0.2548 | −0.3599 |
| `integrated_gradients_zero` | 0.0727 | −0.0360 | −0.2457 | −0.3462 |
| `saliency_l2` | 0.0784 | −0.0320 | −0.2630 | −0.3780 |
| `random` *(control)* | 0.2142 | 0.1884 | 0.0291 | 0.0168 |
| `reversed` *(control)* | 0.6997 | 0.7000 | 0.7474 | 0.7905 |

**The controls behave exactly as they must**, under all four operators: the
oracle is always best, `random` always far worse than every real method, and
`reversed` always worst. The metric is therefore doing its job at coarse
resolution — it cleanly separates a good explanation from a bad one.

**Absolute scores shift wildly across operators** — the same explanation scores
+0.05 under random substitution and −0.42 under zero-masking. This is the
endpoint problem §4 warns about, now measured: comparing raw AUCs across
baselines would be meaningless, and even normalised scores shift because the
operators reach different model states.

Negative normalised values mean the curve falls *below* the fully-perturbed
endpoint: deleting the top-ranked positions drives the logit lower than
destroying the entire sequence does. That is a property of the out-of-
distribution operators, not of the explanations.

## 6. Evaluator ranking disagreement (Experiment C)

Ranking the nine attribution maps under each operator, changing **nothing but
the operator**:

| Method | all_a | composition | random_subst. | zero_mask | **swing** |
|---|---|---|---|---|---|
| `deeplift_zero` | 6 | 6 | **2** | 5 | **4** |
| `saliency_l2` | **3** | 7 | 7 | **3** | **4** |
| `integrated_gradients_uniform` | 5 | 3 | 5 | 6 | 3 |
| `integrated_gradients_zero` | 7 | 5 | 6 | 7 | 2 |
| `in_silico_mutagenesis` | 2 | 2 | 3 | 2 | 1 |
| `input_x_gradient` | 4 | 4 | 4 | 4 | 0 |
| `oracle_motif` | 1 | 1 | 1 | 1 | 0 |
| `random` | 8 | 8 | 8 | 8 | 0 |
| `reversed` | 9 | 9 | 9 | 9 | 0 |

Pairwise agreement between operators:

| Operator A | Operator B | Spearman | Kendall tau-b | Reversal rate | Reversals |
|---|---|---|---|---|---|
| all_a | zero_mask | 0.9833 | 0.9444 | 0.028 | 1 |
| composition | random_subst. | 0.8167 | 0.7222 | 0.139 | 5 |
| all_a | composition | 0.8000 | 0.6667 | 0.167 | 6 |
| random_subst. | zero_mask | 0.7667 | 0.6667 | 0.167 | 6 |
| composition | zero_mask | 0.7500 | 0.6111 | 0.194 | 7 |
| all_a | random_subst. | 0.7167 | 0.6111 | 0.194 | 7 |

**Up to 19.4 % of method pairs reverse order when only the perturbation
operator changes.** `deeplift_zero` moves from 2nd to 6th; `saliency_l2` from
3rd to 7th. The three controls never move at all — so this is not metric noise
washing over everything, it is specifically the *real, mutually similar*
methods that reorder.

The two operators that agree most (all_a vs zero_mask, Spearman 0.983) are the
two **out-of-distribution** controls. The two that are most defensible as DNA
(composition-matched and random substitution) agree with each other at 0.817
and with the OOD pair at 0.72–0.80.

### Faithfulness ranking vs ground-truth localization

Spearman between Step 3's localization ranking and each operator's
faithfulness ranking:

| Operator | Spearman vs ground truth |
|---|---|
| `composition_matched` | **+0.543** |
| `random_substitution` | **+0.486** |
| `zero_mask` | −0.086 |
| `all_a` | −0.143 |

The two DNA-preserving operators recover a moderate positive relationship with
ground-truth motif localization. **The two out-of-distribution operators
destroy it** — under `all_a` or zero-masking, a method's agreement with the
known motif carries essentially no information about its measured
faithfulness, and the sign even inverts. This is the clearest single piece of
evidence in the step that the operator, not the explanation, is driving the
evaluation.

## 7. Forward vs reverse-complement evaluation (Experiment D)

Perturbations are coupled across strands: a biological position receives
corresponding complemented replacements in both orientations (asserted by
test). Paired on `record_id`, n = 720 per cell.

| Operator | mean \|Δ deletion AUC\| | q95 \|Δ\| | paired Spearman |
|---|---|---|---|
| `zero_mask` | 0.48–0.54 | 1.37–1.71 | 0.757–0.813 |
| `all_a` | 0.61–0.73 | 1.65–2.03 | 0.645–0.748 |
| `composition_matched` | 0.70–0.75 | 2.03–2.13 | 0.761–0.797 |
| `random_substitution` | 0.70–0.78 | 1.92–2.24 | 0.743–0.783 |

Individual sequences receive visibly different faithfulness scores on the two
strands — mean absolute differences of 0.5–0.8 with a 95th percentile above
2.0, against method-to-method score gaps of ~0.03.

**But the method ranking does not change between orientations.** All nine
ranks are identical forward and reverse-complement, under every operator.

This is a clean dissociation and it matters for how the result should be
stated: **the perturbation operator changes the ranking; the strand does
not.** Strand changes the noise, not the ordering. Combined with Step 2's
finding that the CNNs are not RC-equivariant, the per-sequence differences are
at least partly the model's own non-equivariance rather than evaluator
pathology — which is why §13 does not count them as evidence of bias.

## 8. Signal versus background (Experiment E)

Step 3 hypothesised that whole-map strand inconsistency was dominated by
low-attribution background positions. Testing that mechanism directly:

| Method | Motif (8 bp) | Background | Whole | Magnitude ratio |
|---|---|---|---|---|
| `in_silico_mutagenesis` | **0.5021** | 0.1363 | 0.2342 | **90.0x** |
| `saliency_l2` | 0.3554 | 0.2737 | 0.3546 | 22.1x |
| `input_x_gradient` | 0.2065 | 0.1707 | 0.2640 | 32.5x |
| `integrated_gradients_zero` | 0.2029 | 0.1633 | 0.2576 | 33.9x |
| `integrated_gradients_uniform` | 0.1940 | 0.1772 | 0.2697 | 33.6x |
| `deeplift_zero` | 0.1478 | 0.1378 | 0.2353 | 30.1x |

Attribution inside the motif is **22–90x** larger than in the background, so
the regions are sharply separated in magnitude.

**The Step 3 mechanism is partly confirmed and partly corrected.** Mutagenesis
behaves exactly as predicted: motif agreement 0.50 against background 0.14.
But for most methods whole-map Spearman (0.23–0.35) is *higher* than either
region taken alone. That is a pooling effect — both maps agree that the motif
outranks the background, and that agreement only exists when the two regions
are pooled. So "the background drags the whole-map number down" is too simple;
the whole-map statistic is measuring region separation, which is a different
thing from within-region agreement.

### Threshold sweep — swept, not chosen

Spearman as low-magnitude positions are progressively dropped:

| Method | q=0.00 | q=0.50 | q=0.75 | **q=0.90** | q=0.95 | q=0.99 |
|---|---|---|---|---|---|---|
| `saliency_l2` | 0.3546 | 0.2173 | 0.5216 | **0.8368** | 0.6158 | −0.2243 |
| `in_silico_mutagenesis` | 0.2342 | 0.3657 | 0.5508 | **0.7960** | 0.6826 | −0.0160 |
| `input_x_gradient` | 0.2640 | 0.1498 | 0.3958 | **0.7634** | 0.5405 | −0.2986 |
| `integrated_gradients_uniform` | 0.2697 | 0.1239 | 0.3807 | **0.7541** | 0.5323 | −0.3007 |
| `integrated_gradients_zero` | 0.2576 | 0.0824 | 0.3184 | **0.7193** | 0.5226 | −0.2257 |
| `deeplift_zero` | 0.2353 | 0.0580 | 0.2824 | **0.6869** | 0.4761 | −0.3792 |

**The relationship is not monotonic, and that is the finding.** Agreement
*falls* when the bottom half is dropped (q=0.50), rises to a maximum of
0.69–0.84 at q=0.90, then **collapses to negative** at q=0.99 where only 1–3
positions survive and a rank correlation is meaningless.

So the honest answer to "does the inconsistency persist when background is
excluded?" is: **it depends entirely on where you cut**, and the same data
supports "explanations are strand-unstable" (0.23 at q=0) or "explanations are
strand-consistent" (0.84 at q=0.90) or "explanations are anti-correlated"
(−0.38 at q=0.99). Had we chosen a single threshold post hoc, any of those
three conclusions was available. This is the same failure mode as §6, in a
different coordinate.

## 9. Controlled motif intervention (Experiment F)

Replacing the planted motif with its Step 1 matched-negative segment — a
composition-preserving edit of exactly 8 positions. n = 720.

| Quantity | Value |
|---|---|
| Mean logit drop | **7.438 ± 2.785** |
| Range | 1.202 to 13.758 |
| Mean probability drop | 0.849 ± 0.184 |
| Flipped to negative | **679 / 720 = 94.3 %** |
| Composition L1 change | **0.0000** |
| GC change | **0.0000** |

Per configuration: 150 bp RC-augmented 9.023, 300 bp standard 7.823, 150 bp
standard 7.062, 300 bp RC-augmented 5.842.

The models are strongly and consistently sensitive to the planted motif: an
8-position, composition-neutral edit flips 94 % of confident positives. This is
the cleanest intervention available here, because the counterfactual is a real
sequence from the benchmark's own generative process rather than a
perturbation operator's invention.

**What it establishes and what it does not.** It measures model sensitivity to
replacing *this* planted motif. It does not establish a general causal account
of the network, and it does not certify any attribution method — a method could
score the motif highly for the wrong reasons.

## 10. Perturbation validity and distribution shift

Measured, not asserted. Means over all perturbed sequences:

| Operator | Valid DNA | Unchanged replacements | \|ΔGC\| | Composition L1 | Dinucleotide L1 | Motif destroyed | **Motif created** |
|---|---|---|---|---|---|---|---|
| `matched_negative` | 1.00 | 0.243 | **0.0000** | **0.0000** | 0.0456 | **1.000** | 0.0000 |
| `composition_matched` | 1.00 | 0.252 | 0.0284 | 0.0986 | 0.2705 | 0.666 | 0.0009 |
| `random_substitution` | 1.00 | 0.000 | 0.0465 | 0.1575 | 0.3097 | 0.664 | **0.0046** |
| `all_a` | 1.00 | 0.250 | **0.5030** | **1.4990** | 1.8735 | 0.667 | 0.0000 |
| `zero_mask` | **0.00** | 0.000 | n/a | 1.0000 | 1.0000 | 0.667 | 0.0000 |

- **`matched_negative` is exactly composition-neutral** (L1 = 0.0000, ΔGC =
  0.0000) and destroys the motif in 100 % of cases. It is the only operator
  here that deserves to be called distribution-preserving, and that is a
  property of Step 1's construction, not of the operator code.
- **`all_a` is a severe distribution shift**: GC moves by 0.503 and composition
  L1 reaches 1.499 of a maximum 2.0. Any faithfulness score computed under it
  is a score on inputs unlike anything the model was trained on.
- **`zero_mask` is not DNA at all** — observed validity 0.00, confirming the
  declaration rather than trusting it.
- **`random_substitution` creates a spurious motif occurrence in 0.46 % of
  sequences.** Small, but it is a genuine confound: in those cases the operator
  did not remove the evidence, it moved it. `composition_matched` does so in
  0.09 %; the others never.
- `composition_matched` and `all_a` leave ~25 % of selected positions unchanged
  (resampling the same base; already being A). `random_substitution` forces a
  change by construction, which is why its composition shift is larger than
  the composition-matched operator's despite being "milder" in intent.

## 11. Statistical analysis

Per-seed means first, then mean and sd across the three seeds, so sequence-level
and training-seed variability are never mixed. Sequences recur under 9 methods
and 4 operators, so those are repeated measurements, not independent samples:
every comparison is **paired on `record_id`**, and the bootstrap resamples
**sequences** (2,000 resamples), not rows.

95 % paired-bootstrap CIs, `random_substitution`, 150 bp standard, n = 60:

| Method | mean | 95 % CI |
|---|---|---|
| `deeplift_zero` | 0.0356 | [−0.0679, 0.1984] |
| `in_silico_mutagenesis` | 0.0689 | [−0.0955, 0.3517] |
| `oracle_motif` | 0.0807 | [−0.1139, 0.4237] |
| `integrated_gradients_uniform` | 0.0932 | [−0.0661, 0.3663] |
| `input_x_gradient` | 0.1088 | [−0.0666, 0.4140] |
| `integrated_gradients_zero` | 0.1140 | [−0.0587, 0.4157] |
| `saliency_l2` | 0.1228 | [−0.0677, 0.4615] |
| `random` | 0.2638 | [0.1127, 0.5255] |
| `reversed` | 0.6925 | [0.6788, 0.7150] |

**This is the most important table in the report.** Every real method's CI
overlaps every other real method's CI, and all of them overlap the oracle's.
Only `random` and `reversed` separate.

So the evaluator **cannot reliably distinguish these six explanation methods at
all** on this benchmark. The point-estimate ranking in §6 is an ordering of
means whose confidence intervals sit on top of one another — and a 4-rank
swing is exactly what one should expect from reordering statistically
indistinguishable quantities. The instability is real and reportable; the
underlying ordering it disturbs was never resolvable in the first place.

With three model seeds no significance test is appropriate, and none is
claimed.

## 12. Sanity checks

**195 tests pass** (144 from Steps 1–3, 51 added here), on the login node and
inside job `486836` on the MI210.

| Check | Result |
|---|---|
| Step 2 checkpoint checksums | 12/12 match |
| Step 3 attribution array checksums | 12/12 match |
| Model weights unchanged | fingerprints identical before/after |
| Perturbation reproducibility | same operator + seed ⇒ identical table |
| Valid nucleotide replacements | substitution never keeps the original base |
| Position selection | only selected positions change; masks nested |
| RC perturbation alignment | position *and* base complementation asserted |
| Deletion/insertion endpoints | schedule starts at 0, ends at L, deduplicated |
| Metrics on a known model | faithful explanation beats unfaithful on all four metrics |
| No-change control | zero dynamic range ⇒ NaN + flag, not a large number |
| Random / reversed controls | present, flagged, and ranked 8th and 9th everywhere |
| Matched-negative correctness | exactly 8 positions selected; stays valid DNA |
| Motif creation by a baseline | detected (0.46 % for random substitution) |
| Exact method/sample pairing | identical `record_id` sets across methods *and* operators |
| Leakage prevention | evaluated IDs asserted ⊆ test split |
| Degenerate metrics | 0 / 37,440 rows non-normalisable |

Two bugs were found by the smoke test and are now pinned by regression tests:
the `reversed` control originally ranked *identically* to the method it
inverts (ranking is by magnitude, so negation is a no-op), and Step 3's RC maps
are stored in forward coordinates and needed re-aligning to index the RC
sequence. Both would have produced plausible-looking but wrong results.

## 13. Does the evidence support evaluator bias?

**Partly, and the qualifications matter.**

**What is established.**

1. The same explanations, same models and same sequences are ranked
   differently by different perturbation operators, with reversal rates up to
   19.4 % and individual methods swinging 4 of 9 ranks (§6). The operator is
   the only variable, so the operator caused it.
2. The relationship between faithfulness and ground-truth localization depends
   on the operator, and **inverts** between DNA-preserving and
   out-of-distribution operators (+0.54 vs −0.14) (§6).
3. Out-of-distribution operators are measurably out of distribution — `all_a`
   shifts composition L1 by 1.50, `zero_mask` is not DNA — so scores computed
   under them describe model behaviour on inputs the model never saw (§10).
4. The conclusion of a signal/background analysis can be reversed by the choice
   of magnitude threshold, across the full range from +0.84 to −0.38 (§8).

**What is not established.**

1. **The rankings being disturbed were not resolvable to begin with** (§11).
   All real methods' CIs overlap. A large part of the observed "disagreement"
   is instability in the ordering of statistically indistinguishable scores —
   which is a criticism of reporting point-estimate rankings at all, and only
   indirectly a claim about the operators.
2. **Forward/RC score differences are not evidence of evaluator bias.** The
   CNNs are not RC-equivariant (Step 2), so different scores for the two
   strands may be a faithful report of a genuinely different model response.
   The ranking is in fact stable across orientation (§7).
3. The metric itself works at coarse resolution: the controls are ordered
   correctly under every operator (§5). This is not a case of a metric that
   measures nothing.

**The defensible claim.** Perturbation-based faithfulness evaluation on this
benchmark is reliable for separating good explanations from bad ones, and
unreliable for ordering good explanations among themselves — and in that
unreliable regime the reported ordering is substantially determined by the
perturbation operator, with out-of-distribution operators additionally
destroying the relationship to ground truth. StrandXAI has **not** solved XAI
faithfulness evaluation, and nothing here identifies a correct operator.

## 14. Limitations and alternative explanations

- **Near-ceiling benchmark.** Step 2 classification ROC-AUC ≥ 0.9977 and Step 3
  localization 0.95–1.00 compress the dynamic range of every metric here. The
  overlapping CIs in §11 may say more about the benchmark's difficulty than
  about faithfulness metrics in general. **This is the single most important
  limitation.**
- **Alternative explanation for §6.** If all real methods produce near-identical
  rankings of the top positions — which Step 3 found, top-8 overlap 0.73–1.00 —
  then their faithfulness scores *should* be nearly equal, and any ordering of
  them is near-arbitrary. Operator-driven reordering of near-ties is a weaker
  phenomenon than operator-driven reordering of genuinely different methods.
  This experiment cannot distinguish the two on this benchmark.
- **Three seeds**; no significance claimed.
- **One architecture, one motif, one synthetic generative process.**
- **Operators are not exhaustive.** Dinucleotide-shuffle and flanking-sequence
  substitution were not implemented.
- **`matched_negative` is restricted to the motif span**, so it is an
  intervention, not a general-purpose deletion operator, and it cannot produce
  a deletion curve.
- **Negatives were evaluated but are reported separately and thinly** — 30 per
  length, and most localization-referenced quantities are undefined for them.
- **The oracle is the optimum for the label rule, not for the model.** It ranks
  first under every operator, but the CNN may genuinely use information outside
  the planted motif.
- GPU non-determinism through max-pool backward, as in Step 3.

## 15. Reproduction

```bash
mkdir -p "$WORK/strandxai/outputs/step_04/logs"
sbatch scripts/faithfulness_step04.sbatch      # mi2101x, ~2 min, 0.1x charge

# Interactively
salloc -N 1 -n 4 -p devel -t 00:30:00 -q alloc_malser_04012026_03312027
module load pytorch/2.10.0 && source "$WORK/venvs/strandxai/bin/activate"
python -m strandxai.faithfulness.cli evaluate \
    --config configs/faithfulness_step04.json --out-dir results/step_04 --device auto

python -m pytest -q
```

Deletion/insertion curve arrays (3.9 MB) are **not** in git; the path, byte
count and SHA-256 are in
[`experiment_summary.json`](../results/step_04/experiment_summary.json) under
`curve_array`, and the file lives in `$WORK/strandxai/outputs/step_04/`.
Per-sequence tables are gzipped in `results/step_04/`.

## 16. Implications for Step 5

1. **Fix the benchmark before scaling the analysis.** §11 and §14 agree: the
   current benchmark cannot resolve differences between good explanation
   methods. A harder variant — degenerate motif, lower signal-to-noise,
   multiple interacting motifs — should come before foundation models, or Step 5
   will inherit uninterpretable confidence intervals.
2. **Report CIs beside every ranking, always.** A ranking table without them
   actively misleads, as §6 versus §11 demonstrates on our own data.
3. **Separate in-distribution from out-of-distribution operators in all
   reporting.** They disagree about ground truth in *sign* (§6). Foundation
   models have far stronger priors over realistic sequence, so this gap should
   widen, which makes it a good test.
4. **Use `matched_negative` as the reference intervention.** It is the only
   exactly composition-neutral operator available (§10) and gives a clean
   counterfactual.
5. **Pre-register the threshold and the summary statistic.** §8 shows the same
   data yields +0.84 or −0.38 depending on a cutoff chosen after the fact.
6. **Keep the RC analysis, but as a model-property probe, not an evaluator
   probe.** Ranking is strand-stable (§7); the per-sequence differences are
   partly the model's own non-equivariance.

---

*Generated from `results/step_04/`, job `486836`, commit `87bfbee`. Every
number above is copied from those machine-readable files.*
