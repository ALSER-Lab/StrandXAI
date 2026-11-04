# Step 11b — the Olson 2014 go/no-go on the low-rank premise

**Verdict: NO-GO.** The pre-registered gate was a median rank@90% ≤ 3 of 19 across the 1,485
GB1 position pairs. The measured median is **7.0**, and only **2.3%** of pairs meet the gate. The
result is stable under every sensitivity analysis run, and survives — unchanged — removal of a
jointly fitted global-epistasis model.

Per instruction 8: the gate was preserved as specified and not moved after seeing the data.
Per instruction 10: the low-rank premise does **not** have the support needed to justify building
a model on it.

CPU only. No GPU job was submitted. Previous Step 11 results are unchanged and untouched.

---

## 1. Dataset verification

The original PMC supplementary file sits behind a bot check that returned an HTML interstitial
rather than the workbook, and PMC4254498 is not open-access through Europe PMC (`errMsg: "Article
with id PMC4254498 is not open access one"`). **I did not attempt to spoof a browser to get past
that check.** Instead I used the MAVE-NN route you supplied: MAVE-NN's packaged dataset is
doubles-only, so I took the upstream raw workbook it is built from, from the public MAVE-NN
repository — `mavenn/examples/datasets/raw/gb1_raw.xlsx` (24,067,138 bytes), which carries all
three original sheets.

| Check | Result |
|---|---|
| Sheets | `wild_type`, `single_mutants`, `double_mutants` |
| Wild-type counts | input 1,759,616 / selection 3,041,819 (ratio 1.728683) |
| Wild-type sequence | `QYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE` (55 aa), per-row WT residue self-consistent |
| Positions | **55**, range 2–56, contiguous |
| Substitutions per position | exactly **19** at every position; no position lists its own WT residue |
| Single mutants | **1,045** rows = 55 × 19 ✓ |
| Position pairs | **1,485** distinct = C(55,2) ✓, all present |
| Double mutants | **535,917** of 536,085 possible = **100.0%**, only **168** missing |
| Fitness cross-check | our computed single-mutant fitness vs Olson's shipped `Mut1 Fitness`: **corr = 1.000000**, max abs diff 5.0e-4 |

**Independent cross-validation of the indexing.** Positions 39/40/41/54 read **V, D, G, V** —
exactly the wild type `VDGV` of the Wu 2016 four-site landscape analysed in Step 11. The two GB1
datasets agree, which confirms the position numbering used throughout.

**Read counts and missingness.**

```
                   min      p1       p25      median    p75       p99        max
single input       2977     4762     15440    23994     41883     114677     215952
single selection   54       101      5065     21044     50279     252239     707845
double input       1        10       104      248       581       4410       64627
double selection   0        0        4        43        264       5469       225561

doubles with selection_count == 0 : 41,430 (7.7%)   -> fitness exactly 0, log undefined
doubles with input_count   <  10  :  5,180 (1.0%)
singles with selection_count == 0 : 0
```

Fitness (enrichment relative to WT): singles median 0.655, max 5.02; doubles median 0.142,
max 14.46, with **7.7% exactly zero**. The zero mass is why a pseudocount is needed, and why
instruction 4's sensitivity analyses matter.

---

## 2. The estimand — and what these data cannot support

**This is WT-background pairwise epistasis, not a 55-site ANOVA decomposition.** Olson measured
only singles and doubles, all on the wild-type background. A pair's 20×20 table therefore averages
over the paired substitution, not over the other 53 sites. The order-2 component of a full 55-site
ANOVA would require measurements across many backgrounds, which these data do not contain. The two
estimands are **not** interchangeable and I have not treated them as such.

Each pair's 20×20 table is assembled as: 361 double mutants (19×19 non-WT combinations), the WT
row and column filled from the 19+19 relevant single mutants, and the WT/WT cell from the wild
type itself — 400 cells in total. Values are `log2` of enrichment relative to WT, with a
pseudocount on the selection count.

**A useful identity, verified numerically.** Double-centering the raw log-fitness table gives the
*same* residual as first subtracting single-mutant effects and then double-centering, because a
row-only and a column-only term are both annihilated by double-centering. Measured on the data:

```
|double_center(Y) - double_center(Y - singles)| max = 1.110e-15
```

So the rank result does not depend on which of those two constructions is used. It is also
covered by a unit test (`test_invariant_to_subtracting_row_only_and_column_only_terms`).

Double-centering caps the attainable rank at **19**, which is the gate's denominator.

---

## 3. Rank of the double-centered interaction matrices — the primary result

All 1,485 pairs, pseudocount 1, all observed cells:

```
pairs analysed: 1485
rank@90%  median = 7.0   mean 6.67   IQR [6, 8]   min 1   max 10
rank@95%  median = 9.0
rank@99%  median = 13.0
effective rank (participation ratio)  median = 3.89
SHUFFLED control rank@90%  median = 9.7
fraction of pairs with rank@90% <= 3 : 0.023
```

**Read this carefully, because it is not a pure null result.** The observed median (7.0) is below
the entry-shuffled control (9.7), so there *is* genuine coherent structure in these interaction
matrices — they are not noise. But "below a shuffled control" is a far weaker claim than
"rank 1–3", and 7 of 19 is not a low-rank matrix in any useful sense. The effective rank
(participation ratio, 3.89) is more flattering than the hard threshold, because energy is
concentrated in the leading directions while a long tail is still needed to reach 90%.

**The gate asked for median ≤ 3. The answer is 7. That is a clear fail, not a borderline one.**

---

## 4. Sensitivity analyses and controls

Every variant reproduces median rank@90% = 7.0:

| Variant | pairs | rank@90% median | rank@99% | frac ≤3 | shuffled control |
|---|---|---|---|---|---|
| **primary** (pseudocount 1) | 1485 | **7.0** | 13.0 | 0.023 | 9.7 |
| pseudocount 0.5 | 1485 | 7.0 | 12.0 | 0.032 | 9.6 |
| pseudocount 2 | 1485 | 7.0 | 13.0 | 0.028 | 9.6 |
| min input ≥ 10 | 1485 | 7.0 | 13.0 | 0.024 | 9.6 |
| min input ≥ 50 | 1466 | 7.0 | 13.0 | 0.038 | 9.4 |
| min input ≥ 100 | 1343 | 7.0 | 12.0 | 0.077 | 9.0 |
| selection count > 0 only | 1480 | 7.0 | 13.0 | 0.022 | 9.4 |

The conclusion is invariant to pseudocount choice, to low-read-count filtering, and to dropping
the zero-selection (left-censored) cells entirely. Raising the input-count floor to 100 raises the
fraction of rank ≤3 pairs from 0.023 to 0.077 — a real but small measurement-quality effect that
moves nowhere near the gate.

The **shuffled control** is the key artifact check. Permuting the entries within each interaction
matrix preserves the entry distribution — including any extreme outlier cells, which is the
specific artifact that could manufacture spurious low rank — while destroying row/column
coherence. Shuffled matrices land at median 9.7 versus the observed 7.0.

---

## 5. Does low-rank structure survive a jointly fitted global-epistasis model?

Instruction 5 asked for a joint fit, not the weaker additive-then-isotonic procedure used on the
Wu 2016 data in Step 11. Implemented as `y = g(φ)`, `φ = Σ β[p,a]`, with `g` monotone
(quantile-binned means + PAVA, linear interpolation) and `β` and `g` fitted **jointly** by
alternating isotonic fit and damped Gauss–Newton updates over 1,045 additive parameters and
536,962 observations.

```
additive baseline (least squares, log2 fitness, 1045 params) : variance explained 0.8643
joint global epistasis (g monotone, fitted jointly)          : variance explained 0.9366

RESIDUAL AFTER JOINT GLOBAL EPISTASIS, 1485 pairs
   rank@90%  median = 7.0   IQR [6, 8]   frac <=3 = 0.006
   rank@95%  median = 9.0
   rank@99%  median = 13.0
```

Two things follow. Global epistasis is substantial — it lifts variance explained from 0.864 to
0.937, so a monotone nonlinearity on an additive trait accounts for most of what looks like
epistasis here. And the residual interaction matrices are **not** low-rank: the median stays at
7.0 and the fraction meeting the gate *falls* to 0.006.

So the Step 11 finding on Wu 2016 — that low-rank structure survives global epistasis — does not
reproduce here. On Olson the structure was never low-rank to begin with.

> **Correction to a number in my own earlier run.** The joint-fit script also printed an
> "additive-only variance explained" of −0.3247. That figure is meaningless: it was computed from
> the uncalibrated latent trait φ, which is not on the scale of `y`. The correct additive baseline,
> computed by least squares on the same design without `g`, is **0.8643**, reported above and in
> `analysis/step11b/olson_additive_baseline.py`.

---

## 6. Held-out prediction

Per pair, 20% of observed cells are masked and the model is fitted on the rest; 300 randomly
chosen pairs × 5 repeats. Low-rank arms use hard-impute matrix completion (additive surface plus
a rank-*r* interaction, EM style). R² is computed against the held-out cells.

```
   model              mean R2    median R2
   grandmean          -0.0175    -0.0074
   additive            0.8492     0.8978
   fullrank_ridge      0.8492     0.8978
   rank-1              0.8252     0.8835
   rank-2              0.7957     0.8615
   rank-3              0.7655     0.8425
   rank-5              0.7391     0.8258
   rank-8              0.7554     0.8495

   paired gain over additive (mean dR2, 95% bootstrap CI of the paired difference):
      rank-1: -0.0240  [-0.0318, -0.0168]
      rank-2: -0.0534  [-0.0618, -0.0458]
      rank-3: -0.0837  [-0.0918, -0.0755]
      rank-5: -0.1101  [-0.1187, -0.1019]
      rank-8: -0.0937  [-0.1014, -0.0865]
```

**Low-rank approximation does not merely fail to help — it actively hurts, at every rank.** All
five confidence intervals exclude zero on the *negative* side, and the damage grows with rank up
to 5. The additive model is the best predictor of held-out amino-acid combinations tested here.

Whatever coherent structure the interaction matrices contain (§3 showed they beat a shuffled
control) does not transfer to unseen amino-acid combinations within the same position pair. For
prediction purposes it behaves like noise.

As anticipated, `fullrank_ridge` coincides exactly with `additive`: a ridge-penalised interaction
term is driven to zero for any cell with no observation, so on held-out *cells* the two models are
identical. That is correct behaviour for that baseline, and it is precisely why borrowing strength
across rows and columns — what low rank is supposed to do — was the only available route to beat
additive. It did not.

---

## 7. Rank distribution, uncertainty, informative pairs, measurement quality

**Distribution and bootstrap.** Over all 1,485 pairs: median 7.0, IQR [6, 8], min 1, max 10.

```
bootstrap 95% CI for the MEDIAN rank@90% : [7.00, 7.00]
```

The CI is degenerate at 7.00 across 2,000 resamples. There is no sampling uncertainty that could
bring the median near the gate of 3.

**Informative pairs.** Defining a pair as informative when its interaction energy exceeds twice
the expected Poisson-noise energy (delta-method variance of log2 fitness from the observed counts):

```
informative pairs: 559 / 1485 = 0.376
rank@90% median among informative pairs: 6.0
```

Restricting to the 37.6% of pairs with interaction signal clearly above noise *lowers* the median
only from 7.0 to 6.0. The gate still fails by a wide margin, so the result is not an artifact of
averaging over uninformative pairs.

**Dependence on measurement quality.** Splitting pairs by their median input read count:

| quartile | median input count | median rank@90% | n |
|---|---|---|---|
| 1 | 18–170 | 7.0 | 373 |
| 2 | 170–284 | 7.0 | 373 |
| 3 | 284–464 | 7.0 | 374 |
| 4 | 464–3590 | 7.0 | 372 |

Flat at 7.0 across all four quartiles — a 200-fold range of read depth produces no change. Taken
with the input-count floors in §4, measurement quality is not driving the result.

---

## 8. Why Step 11 looked different — and the correction it forces

### 8a. My hotspot hypothesis was wrong

I expected Wu 2016's four positions (39/40/41/54) to be an epistatic hotspot, unrepresentative of
the domain. Measured within Olson, those six pairs give:

```
rank@90% values : [6, 6, 7, 7, 7, 6]   median 6.5
percentile of each within all 1,485 pairs : [0.24, 0.24, 0.44, 0.44, 0.44, 0.24]
all-pairs median : 7.0
```

**Entirely typical pairs.** The hotspot explanation is refuted and withdrawn.

### 8b. The real cause — a transform artifact I introduced myself

Step 11 analysed Wu 2016 on **raw fitness**. Step 11b uses **log2 fitness**. Running the identical
pipeline on Olson under both transforms — same data, same pairs, same code, nothing else changed:

| transform | rank@90% median | IQR | frac ≤3 | rank@99% | effective rank |
|---|---|---|---|---|---|
| **raw fitness** (Step 11) | **3.0** | [1, 6] | **0.561** | 8.0 | 1.68 |
| **log2 fitness** (Step 11b) | **7.0** | [6, 8] | 0.023 | 13.0 | 3.89 |

The entire low-rank finding lives in the transform. On raw fitness Olson would have *passed* the
gate (median 3.0, 56% of pairs ≤3).

**Why raw fitness manufactures low rank.** If fitness combines multiplicatively,
`W_ij(a,b) ≈ W_i(a) · W_j(b)`, the 20×20 table is **exactly rank 1** by construction. The effect
is amplified by the dead mass — 26.8% of Olson's cells and 76.9% of Wu 2016's sit near zero — so
on a linear scale the table is close to a binary alive/dead outer product, again rank ≈ 1. Taking
logs converts that multiplicative structure into *additive* row and column terms, where
double-centering removes it, leaving genuine interaction behind.

So log2 is the defensible scale: epistasis is conventionally defined against a multiplicative
null, and analysing raw fitness conflates multiplicativity with interaction.

### 8c. The tie-breaker — prediction under both transforms

Because the gate's verdict flips with the transform, rank alone cannot settle the premise.
Held-out prediction can, and it was run in both spaces (150 pairs × 3 repeats on raw; 300 × 5 on
log2):

```
LOG2 fitness : every low-rank arm LOSES to additive
   rank-1 dR2 = -0.0240 [-0.0318, -0.0168]      rank-5 dR2 = -0.1101 [-0.1187, -0.1019]

RAW fitness  : rank-1 and rank-2 BEAT additive
   additive  mean R2 = 0.5738
   rank-1    mean R2 = 0.7150   dR2 = +0.1412 [+0.0787, +0.2086]  *
   rank-2    mean R2 = 0.6158   dR2 = +0.0420 [+0.0099, +0.0770]  *
   rank-3    mean R2 = 0.5810   dR2 = +0.0071 [-0.0182, +0.0342]
```

This is the clearest statement of what the low-rank structure actually is. In raw space rank-1
beats additive by a wide margin — because additive-in-raw is the *wrong* model for a
multiplicative quantity (mean R² 0.574, versus 0.849 for additive-in-log). The rank-1 term is
recovering multiplicativity, which the log transform gets for free and at no cost in rank.

> **A caveat I will not paper over.** R² computed on raw-fitness targets and on log-fitness targets
> are not strictly comparable — they measure prediction of different quantities on different
> scales. The numbers 0.715 and 0.849 should not be read as a direct head-to-head. The argument
> does not rest on that comparison: it rests on the structural fact that a multiplicative table is
> exactly rank 1 in raw space and exactly additive in log space, and on the fact that in log space
> low rank hurts at every rank tested.

**The premise, correctly interpreted, reduces to multiplicativity / global epistasis.** That is
precisely the novelty objection anticipated in Step 11 §6 — and it now has direct measurements
behind it rather than being a hypothetical reviewer complaint.

---

## 9. What these data cannot establish

Instruction 9, stated plainly and without hedging:

- **Olson contains only single and double mutants.** It therefore **cannot** validate recovery of
  interactions of order ≥ 3, and **cannot** test generalization to triple mutants or beyond.
  Nothing in this report speaks to high-order epistasis.
- The estimand is **WT-background** pairwise epistasis. It is not the order-2 component of a
  55-site ANOVA, and it says nothing about how these pairwise terms would transfer across
  non-WT backgrounds.
- A single protein domain at a single selection pressure. GB1/IgG binding is one assay.
- Per instruction 8, **passing the gate would not have proved architectural novelty** — and since
  the gate failed, that caveat is moot in the direction that matters.

---

## 10. GO/NO-GO

**NO-GO on the low-rank premise.**

The evidence, in order of weight:

1. **The gate failed outright.** Median rank@90% = 7.0 of 19 against a pre-registered ≤ 3, with a
   bootstrap CI degenerate at [7.00, 7.00]. Only 2.3% of 1,485 pairs meet it.
2. **Low rank hurts prediction where it matters.** In log space every low-rank arm loses to
   additive on held-out amino-acid combinations, with all CIs excluding zero on the negative side.
3. **It is not a measurement artifact.** Invariant across three pseudocounts, three input-count
   floors, dropping censored cells, and all four read-depth quartiles; restricting to the 37.6% of
   informative pairs only moves the median from 7.0 to 6.0.
4. **It is not hidden by global epistasis.** After a jointly fitted monotone model explaining
   0.937 of variance, the residual median rank is still 7.0 and the gate-passing fraction falls
   to 0.006.
5. **The Step 11 result was a transform artifact, not a hotspot.** §8 shows the finding lives
   entirely in the raw-vs-log choice, and that the raw-space low rank is multiplicativity — the
   exact objection Step 11 §6 predicted a reviewer would raise.

**Honest statement of the one place the premise survives.** On *raw* fitness the gate passes
(median 3.0) and rank-1 beats additive on held-out cells (+0.141). I am not hiding this. But the
structure it captures is multiplicative, which log-additive models already capture for free, and
which the literature calls global epistasis. Building a method on it would be re-deriving a known
phenomenon under a new name.

**What this means for the project.** All three directions considered in Step 11 are now closed:
the spectral/sparse direction as occupied prior art, the identifiability direction on measurement,
and now the low-rank direction on its own pre-registered gate. I am not proposing a fourth
direction in this report — doing so immediately after three failures, without a demonstrated
limitation to derive it from, would repeat the mistake this whole exercise was designed to avoid.

The defensible asset is the negative-results programme itself: three mechanisms killed cheaply by
measurement before any model was built, plus the methodological finding replicated in Step 10D and
Step 11 that free model-internal baselines beat elaborate proposed mechanisms. That is a real
contribution to how this subfield evaluates proposals, and it is fully supported by data in hand.

---

## Appendix — reproduction

Data cached at `$WORK/data/olson/olson2014.npz` (2.2 MB, parsed from the 24 MB workbook).
Scripts in `analysis/step11b/`; shared, unit-tested implementations in
`src/strandxai/step11b/`; 23 tests in `tests/test_step11b_olson.py`.

| Script | Produces |
|---|---|
| `olson_inspect.py` | workbook structure |
| `olson_load.py` | parse all three sheets to `.npz` |
| `olson_verify.py` | §1 verification |
| `olson_rank.py` | §3 primary result, §4 sensitivities and shuffled controls |
| `olson_global_epistasis.py` | §5 joint global-epistasis fit |
| `olson_additive_baseline.py` | §5 corrected additive baseline |
| `olson_predict.py` | §6 held-out prediction (log2), §7 distribution, §8a hotspot diagnostic |
| `olson_transform_diagnostic.py` | §8b raw vs log2 rank comparison |
| `olson_predict_raw.py` | §8c held-out prediction on raw fitness |
| `olson_verify_module.py` | cross-check that the shared module reproduces median 7.00 |

The module cross-check is an independent reimplementation path: `olson_rank.py` embeds its own
copies of the matrix operations, `src/strandxai/step11b/` holds the tested canonical ones, and
`olson_verify_module.py` confirms both give median rank@90% = **7.00** over the same 1,485 pairs.
