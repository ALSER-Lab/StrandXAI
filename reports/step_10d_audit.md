# Step 10D — critical design audit and headroom pilot

**Date:** 2026-11-03 · **Audits:** `c4d24b8`
**Scope:** audit and minimal pilot. **The Step 10D benchmark is not implemented, StrandGuard is not implemented or trained, and the sealed Step 10B test partition was not read.** All pilot measurements are on development data with three held-out development countries.

---

## 1. The PNAS S1 row count: 1,393, not 1,392

| Measurement | Value |
|---|---|
| `wc -l` (line terminators) | 1,393 |
| `csv.reader` records including header | 1,394 |
| **Data rows** | **1,393** |
| Last byte of file | `0`, **not a newline** |

The file has **no trailing newline**, so `wc -l` counts 1,393 terminators for 1,394 records. Subtracting a header from `wc -l` produced the wrong 1,392. The independent check settles it: **759 `Lab-generated` + 634 `Isolate` = 1,393 exactly.**

The permissive test that accepted either value (`== s1_rows - 1 or == s1_rows`) is replaced by an exact assertion.

---

## 2. The intervention-family ban was incoherent — withdrawn and replaced

### 2.1 The defect

The previous design claimed separation by intervention *type*: scoring could use `F_rc` (reverse complement) and `F_var` (operator variation); the oracle could use `F_occ` (occlusion) and `F_sub` (substitution).

**`F_var` was specified as "zero-mask, composition-matched, random substitution".** Zero-masking **is** occlusion. Random substitution **is** substitution. The two sides were therefore not disjoint at all, and the ban forbade nothing while creating the impression of a guarantee. That is worse than no ban.

### 2.2 The replacement

**Position disjointness is the primary and only structural guarantee:**

> No scoring computation may evaluate the model on an input that differs from the original input **only at label positions**.

Under this rule, intervention-type overlap is harmless. Masking a *scoring* position cannot reveal the model's response at a *label* position, so the two roles may share the same intervention machinery provided the position sets are disjoint. The disjointness is asserted at construction (`PositionSplit` raises on overlap) and checked by test.

**Global transforms are permitted and must be declared.** Reverse complement changes every position, so it does not differ from the input *only* at label positions and is not label leakage. It remains TB-only, since RC is biologically invalid for promoters.

### 2.3 A distinction the first design blurred

| | Definition | Handling |
|---|---|---|
| **Leakage** | the score reads the label | **prevented structurally**; assertion + test |
| **Trivial predictability** | the score correlates with the label because reliance is spatially smooth | **not prevented** — it is a legitimately strong baseline, and it is exactly what the headroom test measures |

Conflating these would either disqualify a fair baseline as cheating, or excuse a genuinely circular design. They are now named and handled separately.

---

## 3. Independence: from CRyPTIC, yes; from the WHO catalogue, not established

The brief is right that these are different questions, and the previous report ran them together.

### 3.1 Independent of CRyPTIC — **yes**

The four primary *M. tuberculosis* studies behind the lab-generated annotations are Ramaswamy 1998, Billington 1999, Morlock 2000 and Campbell 2001. They are site-directed or allelic-exchange experiments, and all predate CRyPTIC sequencing (2017 onward) by at least sixteen years. They cannot contain CRyPTIC isolates. **Independence from the training data holds by construction of history.**

### 3.2 Independent of the WHO catalogue — **not established**

| Search | Result |
|---|---|
| tbdb WHO v2 export, author names | 0 hits |
| tbdb WHO v2 export, the four DOIs | 0 hits |
| WHO 2nd-edition narrative text, author names | 0 hits |

**Absence of a citation is not independence**, and this is reported as *not established* rather than as confirmed. The WHO grades are statistical associations computed from pooled clinical genotype–phenotype data, so these laboratory studies are almost certainly not *inputs* to the grading algorithm. But the expert review, the "Mutation from literature" comments and the choice of which mutations to grade all draw on the same body of literature, and the evidence base itself sits in Web Annex A, which is unavailable (Step 9A).

**Practical consequence.** These labels may be used to evaluate a CRyPTIC-trained model, because they are independent of its training data. They are **not** a clean external check on agreement with WHO grades, because the subject matter overlaps even where the evidence does not. S450L, H445Y and D435V are the most-studied rifampicin mutations in any source; overlap in which positions are examined is expected and is not itself evidence of circularity.

---

## 4. The oracle, formalised

### 4.1 What it is, and what it is not

> The oracle measures **whether a model relies on a position**, established by intervening at that position and observing the output. It is a property of the model. **It is never evidence that a position is biologically causal and must never be described as biological correctness.**

### 4.2 Zero-positive isolates and missing labels

Average precision is undefined when an isolate has no positive label among the evaluated positions. Such isolates are **NOT EVALUABLE** and are reported in their own denominator — never scored as 0 or 1, which would silently reward or punish an explanation for a property of the label vector. Isolates where *every* position is positive are likewise excluded.

### 4.3 The class-prevalence problem with AP

Average precision increases with the positive rate, so raw AP is not comparable between isolates with different numbers of reliant positions. **Subtracting the prevalence is not sufficient**: AP under a random ranking carries a positive finite-sample bias that grows as the evaluated set shrinks, so a prevalence-corrected score still rewards an uninformative explanation.

The reported quantity is therefore

```
skill = AP(labels, |attribution|) − E[AP(labels, random ranking)]
error = −skill
```

with the baseline estimated empirically over 64 random rankings **of that isolate's own label vector**. Verified behaviour: a random explanation scores **−0.012 ± 0.082** (expectation 0), a perfect explanation **0.647**.

Ties in the attribution are broken by a seeded random permutation rather than by index. With index tie-breaking, an explanation that scores every position identically inherits the label ordering and appears informative — measured at skill **0.25** before the fix, **≈0** after.

### 4.4 Thresholds and uncertainty

- `tau` is a quantile of the reliance distribution computed **on training isolates only**, reported at the 70th, 80th and 90th percentiles rather than at one.
- Positions whose reliance cannot be distinguished from zero are masked as NOT EVALUABLE.
- Sampling uncertainty uses a **cluster bootstrap over countries**, paired across methods.

---

## 5. The headroom pilot

**Setup.** Development data only. Three development countries (Spain, Sweden, United Kingdom) held out; a CNN trained on the remaining 12,270 development isolates; 500 held-out isolates evaluated. 160 scoring positions and 160 disjoint label positions, split by fixed seed. Pilot AUROC **0.9981**. The sealed Step 10B test partition was never read.

### 5.1 The headroom test — the result that decides this

The previous step pre-registered a single decisive measurement: the correlation between reliance on the scoring positions and reliance on the label positions. If high, occlusion on S nearly solves the oracle by construction and no algorithm design can create room.

| τ quantile | ρ(reliance on S, reliance on L) |
|---|---|
| 0.70 | **+0.9406** |
| 0.80 | **+0.9409** |
| 0.90 | **+0.9421** |

**ρ ≈ 0.94 at every threshold.** Reliance is spatially smooth across the rpoB locus, exactly as suspected. The hardest baseline — occlusion on positions the oracle does not use — reproduces the oracle almost perfectly.

This is not leakage. The position sets are disjoint and the structural guarantee held. It is **trivial predictability**, and it is fatal to the benchmark's ability to demonstrate a *method* contribution.

### 5.2 Reliability features do not robustly predict explanation error

Spearman ρ between each feature and the held-out explanation error:

| Feature | τ=0.70 | τ=0.80 | τ=0.90 |
|---|---|---|---|
| confidence | **+0.699** | **−0.439** | **+0.653** |
| rc_disagreement | −0.710 | +0.312 | −0.685 |
| occlusion_on_S | +0.707 | −0.427 | +0.657 |
| attribution_entropy | −0.388 | −0.436 | −0.346 |
| random | −0.069 | +0.064 | −0.068 |

**The sign flips with the threshold.** A feature that predicts error at τ=0.70 anti-predicts it at τ=0.80 and predicts again at τ=0.90. The label positive rate moves 0.406 → 0.212 → 0.099 across those thresholds, so what the features track is **label prevalence, not explanation quality**. A genuine reliability signal would not invert when an arbitrary threshold moves.

**`occlusion_on_S` is indistinguishable from `confidence`** (ρ +0.707 vs +0.699; AURC −0.1305 vs −0.1306 at τ=0.70). The expensive intervention-based feature adds nothing over the free one.

### 5.3 Paired risk–coverage against random

AURC differences versus a random ranking (negative favours the feature), cluster bootstrap over countries:

| Feature | τ=0.70 | τ=0.90 |
|---|---|---|
| rc_disagreement | −0.0265, CI [−0.0280, −0.0010] | −0.0294, CI [−0.0319, +0.0127] |
| attribution_entropy | −0.0205, CI [−0.0219, +0.0038] | −0.0180, CI [−0.0181, +0.0143] |
| confidence | **+0.0278** (worse), CI [+0.0020, +0.0331] | +0.0308, CI [−0.0378, +0.0364] |
| occlusion_on_S | **+0.0279** (worse), CI [+0.0021, +0.0341] | +0.0316, CI [−0.0257, +0.0364] |

The intervals that exclude zero do so over **three clusters**, which is not a credible basis for any claim. Effect sizes are ≤0.03 AURC throughout.

### 5.4 A limitation of this pilot, stated plainly

Holding out three countries gives a **cluster-level effective sample size of 3** (464 rows, 3 clusters, design effect 155). Every confidence interval above is therefore uninterpretable, and the pilot cannot establish a small positive effect even if one exists.

This does **not** weaken the headroom finding: ρ(S, L) = 0.94 is an isolate-level correlation over 464 isolates, and a value that high is not a power artifact. The underpowered part is the *feature comparison*, and its conclusion is "not demonstrated", not "demonstrated absent".

---

## 6. Effective sample size, computed separately for the two questions

These were conflated in the previous step and are now reported apart, because they are limited by different things.

| | **Biological validation** | **Model faithfulness** |
|---|---|---|
| Question | do attributions fall where mutations have measured effects? | does the explanation identify what the model relies on? |
| Label unit | the mutated codon | the isolate, clustered by country |
| Labels shared across isolates? | **Yes** — every isolate is scored against the same codons | **No** — each isolate has its own label vector |
| Raw count | 44 lab substitutions over 15 codons | 464 evaluable isolates in this pilot |
| **Effective n** | **≈ 15** (codons) | **≈ 3** here; **≈ 11** at most, the development country count |
| Binding constraint | how many codons have independent experimental evidence | how many independent geographic units exist |

Adding isolates raises neither number. The biological axis is capped by the literature; the faithfulness axis is capped by the 11 development countries, and the Step 10B test countries are spent.

---

## 7. Decision

## NO-GO for a novel explanation-reliability algorithm
## CONDITIONAL GO for the benchmark, restricted to descriptive use

The previous step pre-registered the rule: *"run the headroom test first... if it is high, the benchmark cannot demonstrate a method contribution and no algorithm design will fix that."* The test returned **ρ = 0.94**. Following the pre-registration rather than relitigating it:

| Component | Decision |
|---|---|
| Novel explanation-reliability algorithm (StrandGuard) | **NO-GO** |
| Step 10D benchmark as a *method* benchmark | **NO-GO** |
| Step 10D benchmark as a *descriptive* instrument | **CONDITIONAL GO** |
| Robustness and evaluation-methodology contribution | **GO** (unchanged) |
| PNAS lab-generated labels, descriptive use | **GO**, effective n ≈ 15 |
| Reg-Seq binding windows, concordance proxy | **GO**, never called ground truth |

**Why NO-GO rather than "try harder".** Three independent findings point the same way:

1. **ρ(S, L) = 0.94** — the oracle is nearly determined by a free baseline.
2. **Sign-unstable feature–error relationships** — the apparent signal tracks label prevalence, not explanation quality.
3. **`occlusion_on_S` ≈ `confidence`** — the intervention machinery adds nothing over prediction confidence.

None of these is fixed by a better scoring function. They are properties of the task: for a convolutional model over one short locus, reliance is smooth, so "which positions does the model use" is almost answerable from anywhere in the sequence.

**What survives, and it is a real contribution.** The reverse-complement result is unaffected: forward AUROC **0.9845** against reverse **0.4834**, restored to **0.9853** by augmentation, with the mechanism measured (reverse positive rate 1.0000) and the baseline problem resolved (Cohen's κ exactly 0, so reverse-orientation AUROC is the right statistic). That, plus the provenance audits establishing that explanation ground truth for TB does not exist in retrievable form, is a coherent evaluation-methodology paper. It is narrower than the original StrandGuard roadmap and it is what the evidence supports.

**If the algorithm question is revisited**, it would need a task where reliance is *not* spatially smooth — multiple distant loci, or a model with genuinely sparse dependence — and more than 11 independent clusters. Neither is available in this project's data.

---

## 8. Conditions on the remaining CONDITIONAL GO

1. Report the benchmark descriptively; make no claim that any reliability score beats a baseline.
2. Report ρ(S, L) = 0.94 **whenever** the benchmark is mentioned — it is the reason for the restriction.
3. Report the two effective sample sizes separately (≈15 biological, ≤11 faithfulness) and never the isolate count.
4. Keep position disjointness asserted at construction; the type-based family ban stays withdrawn.
5. Never describe the model-internal oracle as biological correctness.
6. Report τ sensitivity across all three quantiles; a result that appears at one threshold and inverts at another is not a result.
7. Do not reuse the Step 10B sealed test partition.
