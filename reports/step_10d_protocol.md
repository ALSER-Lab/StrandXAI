# Step 10D — final evaluation protocol and decision

**Date:** 2026-11-03 · **Builds on:** `8b7c061`
**Scope:** protocol design plus one cross-fitted development experiment. **StrandGuard is not implemented. The sealed Step 10B test partition was not read. No confirmatory protocol is frozen.**

---

## 0. Decision

**The benchmark works. There is nothing for a new method to do.**

| | |
|---|---|
| Benchmark validity (positive control) | **PASSES** — orders explanations of known quality monotonically, concordance 1.00 |
| Benchmark feasibility | **YES, but fragile** — 8 of 11 country folds usable |
| **Prediction confidence vs random** | **−0.0568 AURC**, CI [−0.1044, −0.0091], 6/8 folds — **meets** the pre-registered 0.05 threshold |
| **Occlusion vs prediction confidence** | **−0.0011 AURC**, CI [−0.0039, +0.0018], 2/8 folds — **45× below** threshold |
| **StrandGuard** | **NO-GO** |

A free scalar the practitioner already has — `|p − 0.5|` — captures essentially all of the available signal. The expensive intervention-based feature improves on it by 0.0011 AURC.

This is a different kind of negative result from the three that preceded it. Those were measurement failures (a contaminated noise floor, a degenerate label rule, a statistic that did not measure the target). **This one is substantive**: the benchmark is valid, it discriminates explanation quality, and under it the headroom above a trivial baseline is approximately zero.

---

## 1. Operator-only uncertainty was not an uncertainty

`|r_mask − r_sub| / 2` was used as a standard deviation inside `reliance ± k·SD`. Two problems:

1. It is the **half-range** of two values. The sample SD of two values is `|a − b| / √2`.
2. More fundamentally, **two hand-chosen operators are not a random sample** from a population of operators, so no sampling distribution exists and the interval had no coverage interpretation.

**Replacement — an explicit consensus rule**, which keeps the robustness idea and drops the false statistics:

```
confidently positive :  every operator agrees reliance > τ
confidently negative :  every operator agrees reliance < τ
NOT EVALUABLE        :  the operators disagree
```

Three things are now kept distinct and are never conflated:

| | What it is |
|---|---|
| **Operator consensus** | a robustness statement about the choice of intervention |
| **Confidence interval** | a coverage statement about a sampling distribution — **not available here** |
| **Ground truth** | what the model actually relies on — **unobservable; the oracle is a definition, not a measurement of truth** |

---

## 2. The estimand, and whether masking with N is an artifact

**The operator defines the estimand.** For a model *m*, input *x* and position *p*,

```
reliance_F(m, x, p) = E_{x' ~ F(x,p)} | m(x) − m(x') |
```

is a *different quantity* for each intervention family *F*. Masking with N and substituting a real base ask different questions, so disagreement between them is not measurement error to be averaged away.

**N is effectively absent from the data.** Frequency of the N token across the 27,663 × 3,519 sequence matrix is **6.03 × 10⁻⁵**; only 1,421 isolates carry any N and the median isolate has none. A model has therefore almost never seen N at an arbitrary position.

**And it shows.** Mean absolute prediction shift under each operator, averaged over folds:

| Operator | mean \|Δp\| |
|---|---|
| mask with N | **0.004993** |
| substitute a real base | **0.002792** |
| **ratio** | **1.79×** |

Masking inflates apparent reliance by about 80% relative to a biologically plausible substitution. Some of that is genuine information removal, but with N essentially unseen in training, an out-of-distribution component cannot be excluded.

**Do the operators give different conclusions?** Rank agreement between the two reliance matrices across folds: **min +0.419 (Spain), max +0.866 (Germany), mean +0.614**. They agree moderately and no more. Any result stated for one operator should not be assumed to hold for the other, which is why the protocol requires consensus and reports the disagreement rate.

---

## 3. Label reproducibility and denominators

Leave-one-country-out over all 11 development countries, τ at the 0.70 quantile fitted on a calibration country drawn from the training side of each fold.

| Country | operator ρ | frac. evaluable | **positive** | **negative** | **NOT EVALUABLE** | evaluable isolates |
|---|---|---|---|---|---|---|
| Australia | +0.509 | 0.986 | 5,942 | 213 | 85 | **2** |
| Brazil | +0.694 | 0.731 | 5,118 | 4,237 | 3,445 | 65 |
| Canada | +0.520 | 0.991 | 426 | 12,258 | 116 | 79 |
| Germany | +0.866 | 0.879 | 981 | 10,276 | 1,543 | 33 |
| Peru | +0.764 | 0.838 | 1,456 | 9,274 | 2,070 | 53 |
| South Africa | +0.596 | 0.761 | 2,104 | 7,631 | 3,065 | 79 |
| Spain | +0.419 | 0.663 | 2,048 | 6,435 | 4,317 | 79 |
| Sweden | +0.554 | 0.994 | 12,616 | 101 | 83 | **1** |
| Switzerland | +0.741 | 0.790 | 1,934 | 8,184 | 2,682 | 79 |
| United Kingdom | +0.449 | 0.977 | 12,186 | 314 | 300 | **0** |
| United States | +0.639 | 0.734 | 3,176 | 6,221 | 3,403 | 75 |

**τ does not transfer between countries.** In Australia, Sweden and the United Kingdom the threshold lands almost entirely below or above the held-out country's reliance distribution, so nearly every position takes the same label and no isolate has both classes. **3 of 11 folds are unusable**, and that fragility is a property of the protocol, not of those countries.

---

## 4. Pre-registration (draft, not frozen)

Written before the confirmatory stage and committed as `results/step_10d/preregistration_draft.json`. Key entries:

- **Primary outcome:** AURC of a reliability score against per-isolate explanation error, where error = −(AP − E[AP under random ranking for that isolate's own label vector]).
- **Minimum meaningful improvement: ΔAURC = 0.05**, chosen because the largest effect in any exploratory run was 0.081 with intervals containing zero; a smaller threshold could not be told apart from that noise. Required to hold in **≥8 of 11 folds**.
- **Baselines:** random at matched coverage; prediction confidence; occlusion on scoring positions; attribution entropy; reverse-complement disagreement (TB only).
- **Score directions:** fitted on each fold's calibration country, frozen before the held-out country is scored. Choosing direction from evaluation labels is forbidden.
- **Explanation methods:** input×gradient, saliency, and a synthetic quality ladder as a positive control.
- **Statistics:** paired differences across folds, cluster bootstrap over folds. Overlapping marginal intervals are not a test.
- **Always reported:** positive, negative and NOT-EVALUABLE denominators, plus isolates dropped for lacking a class.

---

## 5. Cross-fitting, and the contamination that cannot be undone

The design above uses country-grouped leave-one-out cross-fitting on development data. **Every one of those 11 countries has already been used in exploratory experiments** (Steps 10D-A, 10D-C and this one). Cross-fitting controls parameter selection within a fold; it does not undo the fact that the dataset has been looked at repeatedly. These results are therefore **exploratory and cannot be confirmatory**.

**What independent data actually remains.** Of 48,081 Release 3 isolates with a usable rifampicin label and a genome, 27,663 were used by Step 10B, leaving **20,418 never used**:

| Pool | n | Usable for confirmatory country-clustered validation? |
|---|---|---|
| Pooled `ENA` / `site.00` | 18,265 | **No** — no site or country identity, so no clustering unit |
| Leftover isolates at already-used sites | 1,952 | **No** — isolate-independent but not country-independent |
| **Site 35, Ireland (St. James's Hospital, Dublin)** | **201** | **One genuinely unused country** |
| Site 01 (CDC, USA) | 125 | No — USA already used via site 19 |
| Site 17 (AHRI, South Africa) | 72 | No — South Africa already used via sites 10/20 |

**Ireland is the only genuinely unused country, with 201 isolates — one cluster.** A single cluster cannot support a cluster-aware confirmatory test. Step 9A and Step 10C established that no external cohort is retrievable.

**Conclusion: no adequate confirmatory dataset exists within reach.** Confirmatory validation would require a new sequestration from the pooled ENA isolates, accepting the loss of country clustering, or an external cohort that does not currently exist in obtainable form.

---

## 6. Does the benchmark discriminate, and do trivial baselines already win?

### 6.1 Positive control — the benchmark is valid

Synthetic explanations of known relative quality, scored by the same pipeline:

| Rung | mean error |
|---|---|
| very_strong | **−0.3884** |
| strong | −0.2183 |
| medium | −0.1175 |
| weak | −0.0657 |
| random | −0.0031 |
| anti | **+0.0512** |

**Monotone, zero inversions in 15 pairs, concordance 1.00.** The metric recovers a known quality ordering, so a null result about real explanations is interpretable rather than vacuous. Real attributions land at the informative end: **input×gradient −0.4394** and **saliency −0.3108**, with input×gradient scoring better than the strongest synthetic rung.

### 6.2 And simple confidence already captures the signal

Paired differences across the 8 usable folds:

| Comparison | mean ΔAURC | 95% CI | folds favouring | excludes 0 | vs 0.05 threshold |
|---|---|---|---|---|---|
| confidence − random | **−0.0568** | [−0.1044, −0.0091] | 6/8 | **yes** | **meets** |
| occlusion_on_S − random | −0.0578 | [−0.1045, −0.0112] | 7/8 | yes | meets |
| **occlusion_on_S − confidence** | **−0.0011** | [−0.0039, +0.0018] | **2/8** | **no** | **45× below** |

There is real signal to capture — confidence beats random by 0.057, clearing the pre-registered threshold. **But the intervention-based feature adds 0.0011 AURC over the free one.** Per fold the two are nearly identical (Brazil −0.4634 vs −0.4633; Peru −0.5086 vs −0.5086; Switzerland −0.7855 vs −0.7857).

---

## 7. Protocol and gates

### 7.1 Final evaluation protocol

1. **Estimand:** `reliance_F` with F declared. Report both operators; never average them into one "true" reliance.
2. **Labels:** operator consensus around τ; disagreement is NOT EVALUABLE. Not a confidence interval.
3. **τ:** fitted on a calibration country inside the training side of each fold. **A fold is discarded if it yields <10 evaluable isolates**, and discarded folds are reported.
4. **Error:** `−(AP − E[AP random])`, baseline estimated per isolate.
5. **Direction:** fitted on calibration, frozen before evaluation.
6. **Folds:** country-grouped leave-one-out; folds are the unit of analysis.
7. **Positive control:** the quality ladder must be monotone or the run is void.
8. **Always report:** positive / negative / NOT-EVALUABLE counts and discarded folds.

### 7.2 GO/NO-GO gates for StrandGuard

| Gate | Requirement | Status |
|---|---|---|
| G1 — benchmark validity | positive control monotone | **PASS** (concordance 1.00) |
| G2 — benchmark stability | ≥8 of 11 folds usable | **PASS** (8/11), fragile |
| G3 — signal exists | some score beats random by ≥0.05 | **PASS** (confidence, −0.0568) |
| G4 — **headroom above a free baseline** | a method beats **prediction confidence** by ≥0.05 AURC in ≥8/11 folds | **FAIL** (occlusion: −0.0011, 2/8) |
| G5 — confirmatory data | an independent clustered dataset exists | **FAIL** (Ireland only, 1 cluster) |

**G4 is the gate that matters and it fails by a factor of 45.** G5 fails independently, so even a passing G4 could not be confirmed.

### 7.3 Feasibility is not novelty

The benchmark is constructible, valid and discriminating. **None of that is evidence that a new method is needed.** The same experiment that establishes the benchmark's validity shows that the signal it measures is already captured by `|p − 0.5|`. A method whose contribution is to recover 0.0011 AURC over a free scalar has no claim to methodological novelty, regardless of how well the benchmark is built.

---

## 8. Recommendation

**NO-GO for StrandGuard on this task.** Not because the measurement failed — this time it worked — but because it returned a clear answer: there is ~0.057 AURC of signal above random, and prediction confidence takes essentially all of it.

**What survives** is unchanged and is the paper: the reverse-complement collapse (forward AUROC 0.9845, reverse 0.4834, restored to 0.9853 by augmentation), the marginal-aware analysis that makes it rigorous, and the provenance audits showing explanation ground truth for TB does not exist in retrievable form. To that can now be added a negative result with a working positive control: **on a near-saturated single-locus genomic task, intervention-based explanation-reliability scoring does not improve on prediction confidence.**

**Prior results preserved.** `headroom_pilot.json`, `audit_experiment.json`, `identifiability.json`, `repair_experiment.json` and `uncertainty_choice.json` are unchanged. This experiment is exploratory; no protocol has been frozen and no readiness is claimed.
