# Step 10D — independent audit of the headroom pilot

**Date:** 2026-11-03 · **Audits:** `3929136` (Step 10D audit and headroom pilot)
**Scope:** audit and one fresh exploratory experiment. **StrandGuard is not implemented. The sealed Step 10B test partition was not read.**

---

## 0. The headline correction

**The NO-GO issued in `3929136` rested on a statistic that does not measure what the decision required, and the pilot's own numbers already contradicted the inference.**

The decisive quantity was reported as

> ρ(mean reliance on scoring positions S, mean reliance on label positions L) = **0.94**

and from it I concluded that occlusion-on-S "nearly determines the oracle", so there was no room for a method contribution. That inference does not hold. The correlation is between **two isolate-level summaries of how sensitive the model is overall**. The benchmark question is whether a reliability score **predicts explanation error**. Those are different quantities, and the first pilot measured both:

| τ | ρ(mean S, mean L) | occlusion-on-S AURC | random AURC | Did occlusion-on-S beat random? |
|---|---|---|---|---|
| 0.70 | 0.9406 | −0.1305 | −0.1584 | **No** |
| 0.80 | 0.9409 | −0.1579 | −0.1454 | Yes (marginally) |
| 0.90 | 0.9421 | −0.1629 | −0.1945 | **No** |

**The "hard baseline" that was supposed to be nearly solving the task was no better than a random ranking at two of three thresholds.** The premise and the conclusion pointed in opposite directions and I did not notice.

Two further defects compounded it:

- **Score direction was never checked.** `occlusion_on_S` was used with "higher = more reliable", but its Spearman correlation with error was **positive** (+0.707), so the correct orientation is the negation. Scoring it in the wrong direction guaranteed a bad AURC and made the benchmark look even more hopeless than the flawed argument implied.
- **Intracluster correlation was assumed to be 1.0**, collapsing 464 rows to an effective n of 3. For a *per-isolate* outcome that assumption is unjustified; ICC must be estimated.

The NO-GO is therefore **withdrawn as unsupported**. What replaces it is in §6 — and it is not a reversal to GO.

---

## 1. ρ(S, L) does not predict explanation error

The two quantities are structurally different:

| | What it is | What it answers |
|---|---|---|
| ρ(mean reliance S, mean reliance L) | correlation of two per-isolate *scalar sensitivity summaries* | "are globally sensitive isolates sensitive everywhere?" |
| AURC of a score against error(x) | ranking quality against the explanation-error target | "does this score tell me which explanations to distrust?" |

An isolate can be uniformly sensitive at every position — making both means large and the correlation high — while the *ordering* of positions within L, which is what average precision scores, is completely unpredicted by anything measured at S. High ρ(S, L) is compatible with zero predictive power for explanation error, and that is what the data showed.

The audit therefore tests the second quantity directly, in both score orientations, on the same held-out error target.

---

## 2. What the correlation actually reflects

Three candidate explanations were distinguishable with a third, disjoint probe position set **G**, used only to estimate per-isolate global sensitivity:

| Candidate | Test |
|---|---|
| **Genuine spatial smoothness** — reliance is locally structured | would survive partialling out a global sensitivity probe |
| **Global prediction sensitivity** — isolates near the decision boundary move under *any* perturbation | ρ(S, L) collapses once the probe is partialled out |
| **Class prevalence** — labels change with τ, dragging the summaries | ρ(S, L) would vary with τ; it does not (0.9406 / 0.9409 / 0.9421) |

The third is already excluded by the original pilot: ρ(S, L) is flat to three decimal places across thresholds that change the label positive rate from 0.406 to 0.099. Prevalence cannot be driving it.

---

## 3. Position-level NOT-EVALUABLE, implemented — and it stopped the benchmark dead

The design specified a position-level NOT-EVALUABLE rule but the first pilot never applied it. Implementing it (reliance must exceed 2× the measured instability) produced an immediate and informative failure.

Per-position reliance, measured on 300 held-out isolates over 160 label positions:

| Statistic of \|Δp\| | Value |
|---|---|
| median | **0.000975** |
| mean | 0.001627 |
| 75th percentile | 0.001768 |
| 90th percentile | 0.002724 |
| 99th percentile | 0.020740 |
| max | 0.168829 |

Instability of the same quantity under stochastic forward passes: **SD ≈ 0.002928**.

| Threshold used by the original pilot | τ | τ / instability SD |
|---|---|---|
| q = 0.70 | 0.000249 | **0.08×** |
| q = 0.80 | 0.000469 | **0.16×** |
| q = 0.90 | 0.001674 | **0.56×** |

**Every threshold sat below the noise floor.** Only **8.9%** of positions exceed 1× the instability SD and **2.75%** exceed 2×. With the NOT-EVALUABLE rule enforced, fewer than 50 isolates retained ten evaluable positions at any threshold, and the audit run reported *"too few evaluable isolates"* at all three.

The original oracle was therefore **thresholding noise**. That alone explains the sign instability across τ and the apparent tracking of label prevalence reported in `3929136`: with labels drawn from noise, the only systematic structure left is the label marginal.

---

## 4. Intracluster correlation, estimated rather than assumed

The previous audit set ICC = 1 and reported an effective n of 3 from 464 rows. That assumption is appropriate for *shared* labels (the biological axis, where every isolate is scored against the same codons) and wrong for a *per-isolate* outcome.

Estimated by one-way ANOVA, the helper recovers 0.896 for deliberately clustered data and 0.000 for unclustered data, so the estimator works. It could not be applied to the audit's error values because no threshold yielded enough evaluable isolates — a consequence of §3, not of the estimator.

**Correction to the record:** the effective sample size for the faithfulness axis was reported as 3 on an assumption, not a measurement. The honest statement is that it is **between 5 (the cluster count) and 800 (the row count)** and was not determined, because the outcome itself could not be computed.

---

## 5. Score directions and baselines on the same target

The original pilot evaluated each feature in one arbitrary orientation. `occlusion_on_S` had Spearman **+0.707** with error — meaning *higher* reliance predicted *worse* explanations — yet was scored as if higher meant more reliable. Its AURC was consequently worse than random, which was then read as evidence against the benchmark.

The audit evaluates both orientations and keeps the better one (`best_oriented`), so a feature can no longer be penalised for a sign convention. This changes the interpretation of the original numbers: **`occlusion_on_S` was not uninformative; it was reported backwards.** Whether it is genuinely useful remains unknown, because §3 prevented the comparison from running on valid labels.

---

## 6. Explanation diversity

A selective-reliability benchmark needs spread in explanation quality: if all explanations are equally good, no score can rank them and a null result is uninformative. The first pilot used a **single** attribution method (input × gradient), so this was never checked.

The audit added saliency, a random attribution and a shuffled input×gradient (same marginal distribution, wrong isolate) to create a deliberate quality spectrum. The spread could not be measured for the same reason as §4.

**This remains an open design requirement, not a resolved one.**

---

## 7. The decisive result: the oracle is not reproducible across equivalent models

Two CNNs were trained on identical data with different seeds. They are statistically indistinguishable:

| | AUROC |
|---|---|
| seed A | 0.9948 |
| seed B | 0.9951 |

Their per-position reliance was then compared on the same isolates and positions:

| Measure | Value |
|---|---|
| **Spearman(reliance A, reliance B), position level** | **+0.0006** |
| Pearson | +0.4023 |
| median \|difference\| | 0.000923 |
| median reliance (the signal) | 0.000975 |

**The rank correlation is zero.** The disagreement between two equally good models is the same size as the quantity being measured. The Pearson value of 0.40 comes entirely from the heavy tail — a handful of genuinely large-reliance positions (p99 = 0.021, max = 0.169) do agree — while the bulk is unrelated.

Label reproducibility, with τ set to the same quantile within each model:

| τ quantile | label agreement | **Jaccard of positive labels** | random-expected Jaccard |
|---|---|---|---|
| 0.70 | 0.554 | **0.147** | 0.176 |
| 0.80 | 0.694 | **0.131** | 0.111 |
| 0.90 | 0.859 | **0.171** | 0.053 |

At the loosest threshold the two models agree on *which positions they rely on* **less than chance would predict**. At the strictest, agreement is about three times chance — consistent with a small set of genuinely reliant positions surrounded by noise.

> **"Which positions does this model rely on" is not a stable property of *the model* for this task.** Two models with equal predictive performance give almost unrelated answers. The oracle is not identifiable at position level.

This is the real reason the benchmark fails, and it is not the reason given in `3929136`.

---

## 8. Decisions

### 8.1 Is the current benchmark unsuitable?

**Yes — but the previous reason was wrong.**

| | `3929136` | This audit |
|---|---|---|
| Stated reason | ρ(mean S, mean L) = 0.94 means a free baseline nearly solves the oracle | **Withdrawn**: that statistic does not measure predictive power for explanation error, and the pilot's own AURCs contradicted it |
| Actual reason | — | **The oracle target is not reproducible across equally good models** (position-level ρ = 0.0006; positive-label Jaccard 0.13–0.17), and its signal lies below the measurement noise floor (τ ≤ 0.56× instability SD; only 2.75% of positions exceed 2× SD) |

### 8.2 Is explanation reliability fundamentally unidentifiable here?

**The model-internal faithfulness target is unidentifiable at position level for this task.** That is a specific, bounded claim and the evidence supports it:

- the task is near-saturated (AUROC 0.995), so many different position sets suffice to classify;
- reliance per position is tiny relative to the variation between equally good models;
- consequently "the features the model relies on" is a property of the *particular trained instance*, not of the task or the model class.

**It does not follow that explanation reliability is unidentifiable in general.** Two things are untested: an oracle restricted to the ~2.75% of positions whose reliance exceeds the noise floor in *both* seeds, and an oracle defined as an expectation over a seed ensemble rather than for one instance. Both are plausible routes and neither was tried.

### 8.3 What would establish genuine headroom?

| Requirement | Why | Available here? |
|---|---|---|
| A task that is **not saturated** | at AUROC 0.995 almost any sufficient feature set works, so reliance is arbitrary | **No** — rifampicin/rpoB is near-deterministic |
| Reliance **above the noise floor** | 97% of positions are currently indistinguishable from zero | Only on ~2.75% of positions |
| **Reliance defined over a model ensemble** | removes instance-specific arbitrariness; makes the target a property of the class | Possible — needs ~10 seeds, cheap here |
| **Sparse, spatially separated dependence** | a single short locus makes everything correlated | **No** — needs multiple distant loci |
| **More independent clusters** | 11 development countries, 5 usable here | **No** — the test countries are spent |
| **Multiple explanation methods** spanning real quality differences | otherwise there is nothing to rank | Buildable, not yet demonstrated |

The minimum viable redesign is an **ensemble-defined oracle restricted to above-noise positions**, on a **non-saturated** task. Only the first is achievable with this project's data.

### 8.4 Verdict

| Component | Decision |
|---|---|
| The Step 10D benchmark **as constructed** | **NO-GO** — the oracle is not reproducible |
| The `3929136` NO-GO **reasoning** | **WITHDRAWN** — the statistic did not support it |
| A novel explanation-reliability algorithm **on this task** | **NO-GO** — target unidentifiable at position level |
| An **ensemble-defined, above-noise** oracle | **EXPLORATORY** — untested, would need a fresh frozen protocol |
| Robustness and evaluation-methodology contribution | **GO** — untouched by any of this |

### 8.5 Protocol hygiene

The original pre-registered pilot (`results/step_10d/headroom_pilot.json`, held-out Spain/Sweden/United Kingdom) is **preserved unchanged**. This audit is a **separate exploratory experiment** with a new seed, a disjoint set of held-out development countries (Australia, Brazil, Peru, South Africa, Switzerland) and its own protocol. Any redesigned benchmark requires a new frozen protocol and fresh evaluation data; neither experiment here may be reused for it. **The sealed Step 10B test partition remains untouched.**
