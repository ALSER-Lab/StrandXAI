# Step 11 — Technical novelty assessment and falsifiable experiment proposal

> ## ⚠ SUPERSEDED IN PART — read `step_11b_olson_lowrank_test.md` first
>
> The go/no-go recommended in §6 was run on Olson 2014 (all GB1 singles and doubles across 55
> positions, 1,485 pairs). **It failed, and in doing so it overturned this report's §4.**
>
> - The gate (median rank@90% ≤ 3 of 19) measured **7.0**; only 2.3% of pairs pass.
> - **§4's low-rank finding was a transform artifact.** Step 11 analysed Wu 2016 on *raw*
>   fitness. Re-running the identical pipeline on Olson gives median rank **3.0** on raw fitness
>   and **7.0** on log2 fitness — same data, same pairs, only the transform differs. On a linear
>   scale a landscape with a large dead mass is nearly a binary alive/dead outer product, which is
>   approximately rank 1. That is thresholding, not exploitable low-dimensional structure.
> - The "survives global epistasis" check in §4 is therefore also void: it was run in the same raw
>   space. A *jointly* fitted global-epistasis model on Olson explains 0.937 of variance and leaves
>   residual median rank still at 7.0.
> - My proposed explanation for the discrepancy — that Wu's four positions were an epistatic
>   hotspot — was tested and **refuted**: those 6 pairs rank [6,6,7,7,7,6] within Olson, at
>   percentiles 0.24–0.44 of all 1,485. Entirely typical.
>
> **Everything else in this report stands**, including §1 (the identifiability ceiling), §2
> (spectral/sparse as occupied prior art), §3 (the identifiability direction rejected on
> measurement), and §5a (the Poelwijk reversal). The verdict is now NO-GO on all three directions.


**Status:** investigation only. No model implemented, no StrandGuard code written, the Step 10B
sealed test set was not touched. All computation ran on the login node at ≤4 threads on a
160,000-cell tensor (seconds each); nothing here needed or used a GPU.

**Scope.** Six items were requested. Each is answered below, marked with what was *measured*,
what was *verified in the literature*, and what I **could not verify**.

---

## 0. Headline

Three directions were on the table at the start of this step. Two are now closed by measurement,
one survives:

| Direction | Verdict | Basis |
|---|---|---|
| Spectral / sparse-Walsh epistasis (incl. the low-degree idea **I myself proposed last message**) | **Withdraw — occupied prior art** | PNAS 2022, Nat Commun 2021, arXiv 2210.02604 |
| Identifiability-aware / partial identification (EPISTEME-shaped) | **Reject — fails on measurement** | partial ρ(leverage, error \| prediction) = **−0.018** |
| **Low-rank (not sparse) structure of high-order epistatic components** | **Premise in doubt — one cheap go/no-go first** | survives global epistasis on GB1, but GB1's density does **not** reproduce at L=13 |

The honest summary is that I falsified two of my own candidate mechanisms before writing any model
code, and then **substantially weakened the third with the last measurement of the session**.

I am not recommending a direction to build. I am recommending **one cheap go/no-go experiment**
(§6) that decides whether the third direction has a premise at all. Details below.

**The late result that changed the recommendation.** Everything in §4 rests on GB1 being *dense*
in the Walsh basis with 38.5% of variance at order ≥3. On the Poelwijk 2019 complete 2¹³ landscape
(13 sites, retrieved and verified this session) the picture reverses:

| | GB1 (L=4, q=20) | Poelwijk (L=13, q=2) |
|---|---|---|
| variance at order ≥3 | **0.3851** | **0.1266** |
| coefficients for 90% of energy | 19.3% at order 3 | **17 of 8,191 — 0.21%** |

At 13 sites the spectrum is **strongly sparse and low-order dominated** — exactly the regime the
existing sparse-recovery literature was built for. See §5a.

---

## 1. The GB1 gap, reframed as data-efficient generalization

Your correction is right, and it can now be made exact rather than rhetorical.

**Dataset verified and in hand.** Wu, Dai, Olson, Fraser, eLife 2016 (PMC4985287, open access),
retrieved via the Europe PMC supplementary endpoint. Four sites (V39/D40/G41/V54), wild type
`VDGV`. Columns: variant, Hamming distance, input read count, selected read count, fitness.

| Hamming distance | observed | combinatorially possible | coverage |
|---|---|---|---|
| 1 | 76 | 76 | 100.0% |
| 2 | 2,091 | 2,166 | 96.5% |
| 3 | 26,019 | 27,436 | 94.8% |
| 4 | 121,174 | 130,321 | 93.0% |
| **total** | **149,361** | **160,000** | **93.4%** |

**Exact ANOVA variance decomposition** (orthogonal, computed on the complete 20⁴ tensor with the
6.6% missing cells mean-imputed):

| interaction order | share of total variance |
|---|---|
| 1 (additive) | **0.1856** |
| 2 (pairwise) | 0.4293 |
| 3 | 0.3084 |
| 4 | 0.0767 |

This yields a closed-form ceiling. A model class that can represent only orders ≤ k is capped at
test correlation `r ≤ sqrt(variance fraction at orders ≤ k)`:

- order ≤ 1: `sqrt(0.1856)` = **0.431**
- order ≤ 2: `sqrt(0.6149)` = **0.784**

**The ceiling was confirmed empirically.** Ridge-fit ANOVA models, tested on 20,000 held-out
variants drawn from the whole landscape:

```
design A — SINGLE MUTANTS ONLY (66 in train after the split)
   order<=1 model -> test r = 0.176      order<=2 model -> test r = 0.203

design C — random variants from the WHOLE landscape
   n=   576:  order<=1 r=0.356   order<=2 r=0.420
   n= 2,167:  order<=1 r=0.403   order<=2 r=0.451
   n= 5,000:  order<=1 r=0.422   order<=2 r=0.603
   n=20,000:  order<=1 r=0.432   order<=2 r=0.738
```

The order≤1 model asymptotes at **r = 0.432** against a predicted ceiling of **0.431**.

> **Be honest about what this is.** That three-decimal agreement is *theory working as designed*,
> not a discovery — an order-1 model given enough data recovers the order-1 ANOVA component
> exactly, at which point test r is by construction the square root of the variance it explains.
> The value is that it makes the ceiling exact, computable without training anything, and shows
> the asymptote is reached by n ≈ 5,000.

**The non-trivial content is the finite-sample behaviour**, and it supports your reframing:

- **Singles-only is doubly crippled.** It sits under a 0.431 ceiling *and* is underdetermined:
  66–76 measurements for 77 order-1 parameters. r ≈ 0.1–0.2 is the arithmetic of the design, not
  a statement about what models can learn.
- **Design dominates budget.** At matched budget ≈ 2,000: random variants from the whole
  landscape give **r = 0.451**, while singles + *all* 1,810 available doubles give only
  **r = 0.331**. Same cost, substantially worse generalization.
- With doubles present, order-2 becomes identifiable and the ceiling rises to 0.784. A reported
  r = 0.838 therefore implies the model is capturing genuine order-≥3 structure — which is the
  interesting fact, and the one the rest of this document is built on.

**Correct framing:** *the single-mutant→landscape task is not a performance wall; it is a design
with zero rank in the subspaces holding 81.4% of the variance.*

---

## 2. Prior art — and two references I could not verify

### 2a. Could not verify (I need your source)

- **"July 2026 eWHT preprint."** Not found. No preprint using "evolutionary Walsh–Hadamard
  transform" or "eWHT" surfaced in standard or extended search. The nearest real items are the
  multiallelic WHT extension ([PLOS Comput Biol 2024](https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1012132),
  from [bioRxiv 2023.03.06.531391](https://www.biorxiv.org/content/10.1101/2023.03.06.531391v1.full.pdf)),
  and two unrelated 2026 Zenodo preprints applying WHT to [Boolean gene regulatory networks](https://zenodo.org/records/22653499)
  and to [transformer circuits](https://zenodo.org/records/21913332).
- **"2025 Nature Communications Walsh coefficients."** Not found. The nearest is **Epistatic Net**
  (Aghazadeh et al., *Nature Communications* **2021**).

I am not treating either as established. Please paste the DOIs and I will fold them in — if the
eWHT preprint does what its name suggests, it could affect section 6.

### 2b. Verified, and it closes a door

| Work | Why it matters |
|---|---|
| Brookes, Aghazadeh, Listgarten, **PNAS 2022** — "On the sparsity of fitness functions and implications for learning" (PMID 34937698, open access) | Fitness functions are sparse in the Walsh–Hadamard basis; compressed sensing gives sample-complexity scaling laws. |
| Aghazadeh et al., **Epistatic Net**, *Nat Commun* 2021 | Sparse spectral regularization for deep nets on fitness landscapes. |
| [arXiv 2210.02604](https://arxiv.org/pdf/2210.02604) — "Spectral Regularization Allows **Data-frugal Learning over Combinatorial Spaces**" | Title is nearly verbatim the framing in item 1. |
| [arXiv 2401.00743](https://arxiv.org/pdf/2401.00743); [arXiv 2501.12365](https://arxiv.org/pdf/2501.12365) | Multiallelic Walsh coefficients; efficient sparse q-ary Fourier transform. |

**Consequence:** the Walsh/low-degree/sparse-recovery direction **I proposed to you one message
ago is already occupied.** I withdraw it. Spectral epistasis and sparse recovery are prior art and
must be cited as baselines, not offered as contributions.

### 2c. A spectral-artifact hypothesis I tested and falsified

Before abandoning the spectral angle I tested one way it might still have been open: that GB1's
apparent high-order epistasis is partly a **measurement artifact**.

*Measured:* 76.9% of GB1 variants are "dead" (fitness < 0.01) and 19.7% are **exactly zero**. The
exact zeros are demonstrably a detection floor, not biology — the zero rate falls monotonically
with sequencing depth and the smallest non-zero fitness scales as 1/depth:

```
input reads      n     frac selected==0    min nonzero fitness
      10-25    9,395         74.4%                0.0114
     25-50    11,714         59.6%                0.00559
   100-300    42,838         16.4%                0.000917
     >=1000   22,786          0.0%                0.000144
```

So ~1 in 5 GB1 measurements is **left-censored** and recorded as an exact 0.

*Hypothesis:* censoring inflates apparent high-order epistasis.
*Test:* paired semi-synthetic — same landscape, Poisson detection dropout only (no value noise),
calibrated to reproduce the observed 19.7% zero rate, then swept.

```
alpha=4.0   censored= 18.4%   order>=3 energy = 0.3851   delta = -0.0000
alpha=1.0   censored= 19.7%   order>=3 energy = 0.3851   delta = -0.0000
alpha=0.1   censored= 42.2%   order>=3 energy = 0.3850   delta = -0.0001
```

**Falsified.** Censoring up to 42% moves the order≥3 energy by ≤0.0001. In hindsight the reason is
obvious: censoring maps already-near-zero values to exactly zero, which barely perturbs the
spectrum. I also had to correct my own first reading — the broad dead mass is *genuine biology*
(still 65.4% at depth ≥3000), not an artifact. Recorded here because it was a real candidate and
it is now closed.

---

## 3. The identifiability / EPISTEME direction — tested and rejected

Searches for partial identification, set-valued prediction or conformal methods applied to protein
fitness returned no hits, which looked like a genuine gap. I tested it rather than assuming it.

**Setup.** Train an order≤2 ridge model on singles+doubles only (n = 1,518); conformal-calibrate
on 650 held-out singles+doubles; test on 5,000–20,000 triples/quads. This is exactly the design
shift under which design-aware uncertainty should win and conformal should fail.

```
conformal coverage, in-design calibration : 0.900   (target 0.90)
conformal coverage, SHIFTED test (HD>=3)  : 0.843   <-- degrades, does NOT collapse

ranking the shifted-test errors (Spearman vs |error|):
  design leverage h(x)        : rho = -0.244     <-- BACKWARDS
  |prediction| (free, model-internal) : rho = +0.934

alive-only subset (fitness>0.01), scale effect removed:
  design leverage             : rho = -0.169     <-- still backwards
  |prediction|                : rho = +0.719

partial rho(leverage, error | prediction):  all -0.018   alive -0.024

coverage by leverage quartile (constant-width band):
  lowest-leverage quartile : 0.682      highest-leverage quartile : 0.926
```

**Three independent reasons to reject:**

1. Design leverage ranks errors **in the wrong direction**, on both the full and the
   scale-controlled subset.
2. Controlling for the model's own output, leverage contributes **nothing** (partial ρ ≈ −0.02).
3. Coverage by leverage quartile runs **backwards** — the lowest-leverage points have the *worst*
   coverage (0.682 vs 0.926).
4. Conformal's guarantee formally does not apply under this shift, but empirically it degrades
   only 0.900 → 0.843. The problem the mechanism would solve is not very broken.

**This is the second independent replication of the Step 10D pattern.** In Step 10D the elaborate
explanation mechanism lost to free prediction confidence (occlusion − confidence = −0.0011, 45×
below the pre-registered gate). Here the elaborate uncertainty mechanism loses to free
`|prediction|` (partial ρ = −0.018). Two different domains, two different mechanisms, same
outcome.

That recurrence is itself a result, and it should become a standing protocol rule: **every
proposed mechanism must be pre-registered against the cheapest model-internal scalar**, because in
this project that baseline has now won twice.

---

## 4. One capability, one hypothesis, and the assumptions a theorem would need

### The measurement that opens the door

The sparse-recovery literature assumes fitness functions are **sparse** in the Walsh basis. I
measured whether that holds for the part of GB1 that actually matters.

```
order   var frac   n_dof     frac of coeffs for 90% energy
1       0.1856        76            0.562
2       0.4293     2,166            0.315
3       0.3084    27,436            0.193
4       0.0767   130,321            0.109
```

Order-3 needs 19.3% of its coefficients to carry 90% of its energy. That is **not sparse** in the
compressed-sensing sense. But the same components are dramatically **low-rank**:

```
order-2 components (20x20, max rank 19), rank for 90% energy:
   2, 2, 1, 2, 2, 3        top singular value share 0.65 - 0.94
order-3 components (unfolded 20x400, max rank 20), rank for 90% energy:
   5, 4, 4, 3              top singular value share 0.58 - 0.69
```

**Dense in coefficients, low-rank as tensors.** Sparse recovery and low-rank recovery are
different estimators with different sample complexities, and the separation grows with order:

| order | coefficients for 90% energy | parameters of a rank-r factorization | ratio |
|---|---|---|---|
| 2 | ≈ 682 | 6 × 2 × 40 = 480 | 1.4× |
| 3 | ≈ 5,295 | 4 × 4 × 60 = 960 | **5.5×** |
| 4 | ≈ 14,205 | 4 × 4 × 20 = 320 | **44×** |

The advantage is largest exactly where sparse methods get expensive and where 38.5% of GB1's
variance lives.

### The objection that would kill it — tested first

Near-rank-1 order-2 components are the **signature of global epistasis**: if `f = g(additive)` for
monotone `g`, every interaction component inherits low-rank structure *by construction*. If that
is all this is, there is no new mechanism — global epistasis is well established.

**Test:** fit `g` by isotonic regression on the additive ANOVA score, subtract, re-measure ranks.

```
variance of fitness explained by g(additive) : 0.4201   (additive-only: 0.1856)

residual variance by order: k=1:0.0464  k=2:0.3816  k=3:0.4253  k=4:0.1467
mean order-2 rank@90%:  before 2.0  ->  after 2.7   (of 19)
mean order-3 rank@90%:  before 4.0  ->  after 4.5   (of 20)
residual epistatic variance remaining: 0.5799 of original total
```

Global epistasis is real and substantial — it more than doubles variance explained over additive.
**But 58% of the variance survives it, and the residual components remain low-rank** (2.7/19 and
4.5/20, i.e. ~86% and ~78% rank-deficient). The structure is *not* a restatement of global
epistasis.

> **Caveat I am not hiding.** My global-epistasis fit uses the order-1 ANOVA component as the
> latent trait and fits `g` on it. The stronger version (Otwinowski/Nelson/Plotkin) re-estimates
> the latent trait *jointly* with `g` and would absorb more. The isotonic fit is also in-sample.
> Both must be fixed in the real experiment (§5), and a joint fit absorbing the residual
> low-rank structure would **falsify** this direction.

### The capability not already solved

> Recover the **high-order** epistatic components of a fitness landscape at low measurement budget
> by exploiting **low-rank tensor structure** rather than spectral sparsity — structure that
> survives removal of global epistasis, and that sparse-Walsh recovery is provably unable to
> exploit because the components are dense in the coefficient basis.

### The testable mathematical hypothesis

> **H1.** At matched measurement budget *n*, a rank-constrained ANOVA estimator achieves strictly
> lower held-out error than an ℓ₁/sparsity-constrained ANOVA estimator on the same design, and the
> margin is monotonically increasing in interaction order *k*.

Falsified if the margin is ≤ 0 at any order, or if it fails to increase with *k*.

> **H2 (the sample-complexity claim).** Under the assumptions below, recovering an order-*k*
> component to accuracy ε from uniformly random sequence measurements requires
> `O(r · k · q · polylog)` samples, versus `O(s · log(q^L))` for sparse recovery, where *s* is the
> number of significant Walsh coefficients. On GB1 the measured ratio `s / (r·k·q)` is ≈5.5× at
> order 3 and ≈44× at order 4.

### Assumptions a meaningful theorem would require

1. Finite alphabet of size *q*, *L* sites; function on `[q]^L`.
2. **Bounded CP rank:** the order-*k* ANOVA component has CP rank ≤ *r*, with *r* ≪ q^(k−1).
   (Measured on GB1: r ≈ 2–3 at k=2, r ≈ 3–5 at k=3.)
3. **Incoherence** of the component factors against the measurement basis — required for any
   tensor-completion guarantee and *not* yet checked on GB1.
4. Sub-Gaussian or bounded observation noise. **GB1 violates a clean Gaussian assumption** (77%
   point mass near zero, 19.7% left-censored), so the theorem needs either a censored-observation
   model or an explicit restriction to the non-degenerate subpopulation.
5. Uniformly random design over sequence space. Real DMS designs are *not* uniform (GB1 is 81%
   quadruple mutants), so a design-dependent version is needed for the result to apply in practice.

Assumptions 3–5 are where this is most likely to fail, and they should be stated up front.

---

## 5. The small, falsifiable experiment — specified before any model is built

### Datasets

### 5a. The replication was run, and it did not go our way

| Dataset | Status | Role |
|---|---|---|
| **GB1** (Wu 2016, eLife, PMC4985287) | **verified, in hand** — 149,361/160,000 | primary; exact ANOVA ground truth |
| **Poelwijk 2019** (*Nat Commun* 10:4213, [PMC6746860](https://pmc.ncbi.nlm.nih.gov/articles/PMC6746860)) | **verified, in hand** — supplementary MOESM7, **8,192/8,192 complete, zero missing** | replication at **L = 13** |
| **Olson 2014** (*Curr Biol*, GB1 all singles + doubles across 55 positions) | **NOT yet verified** | the dataset that can actually decide this — see below |

Exact Walsh–Hadamard spectrum of the complete Poelwijk landscape:

```
order   n_coeffs     var frac     cumulative
1       13           0.1374       0.1374
2       78           0.7360       0.8734
3       286          0.0639       0.9372
4       715          0.0361       0.9733
order >=3 total: 0.1266

sparsity: 17 of 8,191 coefficients (0.21%) hold 90% of the energy
```

**This contradicts the premise of §4.** At L = 13 the landscape is overwhelmingly pairwise
(73.6% at order 2), only 12.7% sits at order ≥3, and the spectrum is *extremely* sparse — the
regime in which the existing compressed-sensing literature is exactly the right tool and a
rank-based method has nothing to offer.

**I cannot cleanly attribute the difference,** and will not pretend otherwise. GB1 and Poelwijk
differ in **both** *L* (4 vs 13) **and** alphabet *q* (20 vs 2). Two readings survive:

1. **GB1's density is an artifact of L = 4** — "order ≥3" there spans nearly the whole sequence.
   If so, the low-rank direction is dead.
2. **GB1's density is a q = 20 effect** — with 20 amino acids each site-pair carries a 20×20
   component (361 coefficients), and *that* is where the low-rank structure lives. A binary
   landscape has a single scalar per site-subset, so **Poelwijk is structurally incapable of
   testing the rank claim at all** — there is no rank to measure.

Reading 2 is not special pleading: the rank measurements in §4 are measurements *in the amino-acid
dimension*, which q = 2 does not have. But reading 1 is live and must be excluded before anything
is built.

**The discriminating dataset needs q = 20 *and* L > 4.** That is **Olson et al. 2014** — all
single and double mutants across 55 GB1 positions (~535,000 variants), giving **1,485 position
pairs each with a 20×20 order-2 component**, versus the 6 pairs available in Wu 2016. If order-2
components are rank 1–3 across 1,485 pairs, reading 2 holds and the direction has a premise. If
they are near-full-rank, the direction is dead. I have **not** verified Olson 2014's availability;
that is step one.

### Protocol

**Sample budgets.** n ∈ {250, 500, 1,000, 2,000, 5,000, 10,000}, each at 10 seeds.

**Held-out structure — two distinct generalization axes, reported separately:**
- *Held-out mutation combinations:* train on designs containing site-subsets S, test on variants
  whose mutated-site pattern was never seen. Tests order generalization.
- *Held-out backgrounds:* hold out all variants containing a specific amino acid at a specific
  site. Tests whether the learned components transfer across genetic background.

**Arms (all on identical splits, paired):**
1. additive (order ≤1)
2. pairwise ANOVA, ridge
3. **ℓ₁/sparse-Walsh (the prior-art baseline — Epistatic Net / spectral regularization)**
4. **rank-constrained ANOVA (the proposed mechanism)**
5. global epistasis, latent trait and `g` fit **jointly** (the objection in §4, done properly)
6. **global epistasis + rank-constrained residual** — the arm that decides whether the mechanism
   adds anything *beyond* global epistasis

**Mandatory trivial baselines** — pre-registered because they have beaten the sophisticated option
twice in this project:
7. `|prediction|` / model confidence as the uncertainty signal
8. predict-the-mean, and a nearest-neighbour-by-Hamming-distance predictor

**Primary endpoint.** Paired difference in held-out Spearman between arm 6 and arm 5, bootstrapped
over the paired difference (never overlapping CIs — per the standing project rule).

**Pre-registered gate.** Arm 6 must beat arm 5 by a paired margin whose 95% bootstrap CI excludes
zero, at ≥3 of the 6 budgets, on **both** held-out axes. If it does not, the direction is dropped
and the negative result is published as-is.

**Power.** With 10 seeds × 6 budgets × 2 axes and n_test ≥ 5,000, the paired bootstrap resolves
Spearman differences of ≈0.02. The measured order-3 effect sizes (5.5× parameter advantage) imply
differences far larger than this if H1 holds, so the design is not power-limited — it is
assumption-limited.

**Cost.** Everything above is ridge/ALS on ≤30k features and a ≤160k-row design. The whole sweep
is minutes of CPU. It needs **no GPU**; a single `devel` job (30 min, 0.1×) covers it, and I will
not submit anything without asking you first.

---

## 6. Recommendation, and the reviewer objection it must survive

### Recommendation

**Do not commit to a direction yet.** Run one cheap go/no-go first.

**Step one — the Olson 2014 rank test (hours, CPU only, no model).** Obtain Olson et al. 2014,
compute the 20×20 order-2 ANOVA component for each of the 1,485 position pairs, and report the
distribution of rank-at-90%-energy.

- **If the median rank is ≤ 3 of 19** (as it is for all 6 pairs in Wu 2016), reading 2 of §5a
  holds: low-rank structure is a property of the amino-acid alphabet and survives at L = 55. The
  direction has a premise, and §5's full protocol becomes worth running.
- **If ranks are near-full**, GB1's structure was an L = 4 artifact. **Drop the direction**, and
  write up the negative results instead (see below).

This is the whole recommendation. It is one measurement, it is cheap, and it is the only thing
standing between us and either a real premise or a wasted quarter.

**Why not commit now.** The direction's three strengths are real — it derives from a measured
limitation, it survived the global-epistasis objection, and it has a provable sample-complexity
separation. But its load-bearing premise (dense, high-order, q = 20) is confirmed on exactly
**one landscape with four sites**, and the only other complete landscape I could obtain points the
other way. That is not enough to build on.

Do **not** pursue the spectral/sparse direction (occupied) or the identifiability direction
(measured failure) regardless of how the Olson test comes out.

### The novelty objection a NeurIPS/ICML reviewer will raise

> *"Low-rank models of epistasis are not new. ANOVA decomposition plus a Tucker/CP constraint is a
> standard tensor-completion setup, and latent-variable models of epistasis — global epistasis,
> nonlinear link models (Otwinowski et al. PNAS 2018; Sailer & Harms 2017) — already explain much
> apparent high-order epistasis with a one-dimensional nonlinearity. The authors' own numbers show
> a monotone function of an additive trait explains 0.42 of variance. Showing that some low-rank
> structure remains afterwards is an incremental empirical observation, not a new learning
> mechanism. Furthermore the headline analysis rests on a landscape with **four** variable sites,
> where 'high-order' and 'global' are nearly the same thing — and the authors' own 13-site
> replication shows a sparse, pairwise-dominated spectrum that their method is not needed for."*

The final clause is the sharpest version, and **it is drawn from our own §5a data**. A reviewer
would not have to find that objection — we would be handing it to them. That is the strongest
argument for running the Olson test before writing a line of the paper.

**This objection is substantially correct and must be answered with evidence, not framing.** The
three things that would answer it, all in the §5 protocol:

- Arm 6 vs arm 5 is precisely this objection operationalized. If the rank-constrained residual
  adds nothing over a *properly* fitted joint global-epistasis model, the reviewer is right and we
  stop.
- The Poelwijk 13-site replication removes the "four sites" rebuttal, or confirms it.
- The sample-complexity separation (H2) is the part that is genuinely mathematical rather than
  empirical: a theorem that rank-constrained recovery needs `O(rkq)` where sparse recovery needs
  `O(s log q^L)`, with the gap verified at two orders, is a result about *learnability*, not an
  architecture.

If arm 6 fails the gate, my recommendation is to **publish the negative result plus the
methodological finding from §3** — that in two independent domains, elaborate proposed mechanisms
lost to a free model-internal baseline. That is a real contribution to how this subfield evaluates
itself, and it is already supported by measurements in hand.

### What I need from you

1. **Go/no-go on the Olson 2014 rank test** — this is the one thing I would do next. It needs no
   job submission and no GPU; it is a few minutes of login-node CPU on a public dataset.
2. **The two references I could not verify** (eWHT July 2026; Nat Commun 2025 Walsh coefficients).
   If the eWHT preprint does what its name suggests it may bear directly on §5a.
3. **Approval before any job submission.** Nothing in this step submitted a job or used a GPU, and
   the §5 protocol would need only one `devel` job (30 min, 0.1×) if we ever get that far.

---

## Appendix — reproduction

Scripts in `$CLAUDE_JOB_DIR/tmp/scripts/` (job-scoped; promote to `src/strandxai/step11/` if the
direction proceeds). Data retrieved from Europe PMC, cached under the job tmp dir, **not** written
to `$HOME`.

| Script | Produces |
|---|---|
| `gb1_stats.py` | Hamming composition, read-count coverage |
| `gb1_censor.py` | depth-dependent detection floor |
| `gb1_censor_spectrum.py` | paired censoring→spectrum test (falsified) |
| `gb1_identifiability.py` | ANOVA ceiling and its empirical confirmation |
| `gb1_designshift.py`, `gb1_fairuq.py` | conformal and leverage under design shift (rejected) |
| `gb1_sparsity.py` | sparsity vs low-rank by interaction order |
| `gb1_globalepistasis.py` | global-epistasis discrimination test (survived) |
| `poelwijk_spectrum.py` | exact WHT spectrum of the complete 2¹³ landscape (the §5a reversal) |

Both datasets were retrieved from the Europe PMC `supplementaryFiles` endpoint (GB1: PMC4985287;
Poelwijk: PMC6746860), cached under the job tmp dir, not written to `$HOME`. Both are open access.
