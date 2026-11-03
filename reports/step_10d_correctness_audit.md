# Step 10D — correctness audit

**Date:** 2026-11-03 · **Audits:** `4cff61e`
**Scope:** correctness repair and three exploratory experiments. **StrandGuard is not implemented. The sealed Step 10B test partition was not read. No A+ readiness is claimed.**
**Status of everything below: exploratory.** No evaluation protocol has been frozen.

---

## 1. The BatchNorm defect — confirmed, and it had consequences

`scripts/step10d_audit.py` and `scripts/step10d_identifiability.py` enabled stochastic inference with `model.train()`. The CNN contains **four `nn.BatchNorm1d` layers**. Train mode does two things beyond enabling dropout:

1. BatchNorm switches from running statistics to **batch** statistics, changing the predictions;
2. BatchNorm **updates `running_mean` and `running_var`** — the model is modified by being measured.

Verified directly: calling `model.train()` and running one forward pass **changes the state-dict fingerprint**.

**Consequence.** In `step10d_audit.py` the attributions were computed *after* the stochastic sampling loop, so they were taken on a model whose BatchNorm buffers had been altered. In `step10d_identifiability.py` the reliance matrices were computed *before* the loop, so the headline cross-seed comparison was not contaminated — but the noise estimate it was compared against was.

**The fix** (`strandxai.step10d.stochastic`): `mc_dropout()` puts the model in `eval()`, then switches **only** `nn.Dropout`-family modules to train mode, and restores the previous mode on exit. `state_fingerprint()` hashes every parameter and buffer so the no-mutation claim is checked rather than asserted.

Verification on the real architecture:

| Check | Result |
|---|---|
| old `model.train()` mutates parameters/buffers | **True** (the defect) |
| dropout modules enabled by the fix | 1 |
| **BatchNorm modules in train mode** | **0 of 4** |
| parameters and buffers after MC sampling | **unchanged** |
| previous mode restored on exit | yes |
| MC sampling still produces variation | yes |

---

## 2. Four noise sources, measured separately

Collapsing these into one "noise floor" was the second defect. Measured on 300 held-out evaluation isolates over 160 label positions, with a clean checkpoint:

| Source | What varies | median | p90 |
|---|---|---|---|
| **Numerical inference** | nothing; the same model evaluated twice | **0.000000** | 0.000000 |
| **MC dropout** (BatchNorm frozen) | which units are dropped | **0.007793** | 0.044547 |
| **Across trained seeds** | the model instance | **0.000643** | 0.004610 |
| **Across intervention operators** | mask versus substitution | **0.000428** | 0.003180 |

For reference, **median per-position reliance is 0.001008**.

Three things follow immediately:

- **Deterministic inference is exactly reproducible.** There is no numerical noise to account for.
- **MC dropout is by far the largest perturbation** — about 8× the signal — and it is the *least* relevant to an oracle defined on a deterministic model. It answers "would a differently-dropped-out network rely here?", not "does this network rely here?".
- **The two genuinely relevant sources are small**: operator choice (0.000428) and seed (0.000643), both below the median signal.

The previous audit reported a single floor of 0.002928 — a contaminated mixture of dropout and BatchNorm batch statistics — and compared every threshold against it. That comparison is withdrawn.

---

## 3. The evaluability rule was degenerate by construction

The previous rule admitted a position when `reliance > 2·SD`. Since every candidate τ sat below `2·SD`, that condition could only ever be satisfied by positions whose reliance already exceeded τ. **The evaluable set therefore contained no negatives**, average precision was undefined, and the pipeline reported "too few evaluable isolates" — which I read as evidence about the benchmark rather than as a bug in the rule.

The decision is about τ, so the uncertainty interval belongs **around τ**:

```
confidently positive :  reliance − k·SD  >  τ
confidently negative :  reliance + k·SD  <  τ
NOT EVALUABLE        :  otherwise
```

This is implemented in `three_way_labels()` and property-tested: it produces both classes on realistic heavy-tailed reliance, the undecidable band widens with uncertainty, and a regression test reproduces the old rule's all-positive degeneracy.

---

## 4. Cross-seed agreement is unstable, and it was the wrong criterion anyway

`4cff61e` reported a position-level Spearman of **+0.0006** between two equally good models and concluded that the oracle is *not identifiable*. Two corrections.

**First, the number does not replicate.** Re-measured on a clean checkpoint with a different train/evaluation split:

| Experiment | models | eval AUROC | cross-seed Spearman |
|---|---|---|---|
| `4cff61e` identifiability | seeds 20261103/4 | 0.9948 / 0.9951 | **+0.0006** |
| This audit, repaired | seeds 20261104/5 | 0.9853 / 0.9808 | **+0.5952** |

The two runs differ in held-out countries, training countries and seeds. A statistic that moves from 0.00 to 0.60 across two reasonable setups **cannot support a claim about identifiability**. The earlier claim is withdrawn as unreplicated.

A plausible reading, offered as a hypothesis rather than a finding: the first run's models were more saturated (AUROC 0.995 versus 0.985), and at saturation many different position subsets suffice, so reliance becomes more arbitrary. That is testable and untested.

**Second, and more fundamental: cross-seed agreement is not the right criterion.** Faithfulness is defined **relative to a particular trained model** — the question is whether an explanation describes *this* model, not whether two models agree. Two equally accurate networks are entitled to rely on different features; that is underspecification, not a defect in the oracle.

The uncertainty that belongs in an oracle *label* is therefore **within-model**: numerical (exactly 0 here) and the definitional choice of intervention operator (median 0.000428). Across-seed variation (0.000643) is a separate, interesting quantity about the model class and must not enter the label.

---

## 5. A non-degenerate benchmark **is** possible — the degeneracy was my choice of uncertainty

The decisive experiment builds the three-way labels four times, changing only which uncertainty source feeds the band. Evaluation on 300 held-out isolates, 160 label positions, τ from calibration countries only.

Reference magnitudes in this run: **median reliance 0.002302**, MC-dropout SD **0.016236**, operator SD **0.000681**.

| Uncertainty source | SD | positives | negatives | NOT EVALUABLE | isolates | Non-degenerate? |
|---|---|---|---|---|---|---|
| **numerical only** | 0.000000 | 13,961 | 34,039 | 0 | **230** | **yes** |
| **operator only** | 0.000681 | 1,992 | 22,976 | 23,032 | **230** | **yes** |
| MC dropout only | 0.016236 | 490 | **0** | 47,510 | 0 | **no** |
| operator + MC | 0.016250 | 89 | **0** | 47,911 | 0 | **no** |

*(τ at the 0.70 quantile; the pattern is identical at 0.50 and 0.90.)*

**The degeneracy is structural and it is mine, not the benchmark's.** A confident negative requires `reliance + k·SD < τ`, and reliance is non-negative, so whenever `k·SD ≥ τ` no negative can exist for any position. With MC-dropout SD at 0.0162 and τ at 0.0037, that condition is guaranteed. The previous audit used exactly that configuration and read the resulting emptiness as a property of the task.

**With the appropriate uncertainty the benchmark is well-formed.** Using operator-only uncertainty — the only intrinsic uncertainty of an oracle defined on a deterministic model, since numerical noise is exactly zero — the labels are 8% positive, 48% negative and 48% undecidable, over 230 evaluable isolates.

### 5.1 Explanation-error distributions and cluster dependence

| Source | τ | mean error | sd | IQR | **ICC** | **effective n** |
|---|---|---|---|---|---|---|
| numerical | 0.50 | −0.1153 | 0.0478 | 0.0114 | 0.303 | 9.6 |
| numerical | 0.70 | −0.1636 | 0.0497 | 0.0177 | **0.029** | **72.2** |
| numerical | 0.90 | −0.1410 | 0.0482 | 0.0305 | 0.292 | 9.9 |
| **operator** | 0.50 | **−0.3215** | **0.1260** | 0.0685 | **0.000** | **222.0** |
| **operator** | 0.70 | −0.2245 | 0.1307 | 0.0373 | 0.050 | 48.0 |
| operator | 0.90 | −0.0454 | 0.1343 | 0.0702 | 0.495 | 6.0 |

Two corrections to `4cff61e` follow:

- **ICC is nowhere near 1.** It ranges 0.000 to 0.495 depending on configuration, so the effective sample size ranges from 6 to **222** — not the 3 previously asserted from an assumption.
- **There is real spread in explanation quality.** Operator-only gives sd 0.13 on the error, about 2.7× the numerical-only configuration. A selective benchmark needs that spread, and it exists.

### 5.2 Headroom against a strong baseline

Direction chosen on the **calibration countries** and frozen before evaluation, as required.

| Source | τ | confidence AURC | random AURC | difference | 95% CI | excludes 0? |
|---|---|---|---|---|---|---|
| numerical | 0.50 | −0.1208 | −0.1140 | −0.0068 | [−0.0321, +0.0009] | no |
| numerical | 0.70 | −0.1717 | −0.1626 | −0.0091 | [−0.0143, +0.0021] | no |
| numerical | 0.90 | −0.1273 | −0.1424 | +0.0151 | [−0.0007, +0.0465] | no |
| operator | 0.50 | −0.3352 | −0.3160 | −0.0192 | [−0.0235, +0.1627] | no |
| operator | 0.70 | −0.2543 | −0.2225 | −0.0318 | [−0.0347, +0.1439] | no |
| operator | 0.90 | −0.1260 | −0.0450 | −0.0811 | [−0.1431, +0.0009] | no |

**Prediction confidence is not significantly better than a random ranking in any configuration.** Five of six point estimates favour it, effect sizes are ≤0.08 AURC, and **every interval contains zero** — with three evaluation clusters, that is what underpowering looks like, not evidence of absence.

---

## 6. Decisions

### 6.1 Is a reproducible, non-degenerate explanation-error benchmark possible?

**Yes.** With operator-only uncertainty the oracle yields both classes, an explicit undecidable band, 230 evaluable isolates, real spread in explanation error (sd 0.13) and ICC near zero in the better configurations. The previous conclusion that it is degenerate is **withdrawn as an artifact** of three compounding defects: a BatchNorm-contaminated noise estimate, an evaluability rule that excluded negatives by construction, and the use of MC-dropout uncertainty for an oracle defined on a deterministic model.

### 6.2 Is headroom established?

**No — and it is not refuted either.** Every confidence interval against the random baseline contains zero. With three evaluation clusters nothing smaller than a large effect could be detected. The honest status is **undetermined**.

### 6.3 Withdrawn claims

| Claim | Where | Status |
|---|---|---|
| ρ(mean S, mean L) = 0.94 shows no headroom | `3929136` | already withdrawn in `4cff61e` |
| The oracle is not identifiable (cross-seed ρ ≈ 0) | `4cff61e` | **withdrawn** — does not replicate (+0.0006 vs +0.5952) and cross-seed was the wrong criterion |
| The benchmark is degenerate | `4cff61e` | **withdrawn** — an artifact of the uncertainty choice |
| Effective n ≈ 3 | `4cff61e` | **withdrawn** — ICC measured at 0.00–0.50, effective n 6–222 |
| Explanation reliability is unidentifiable on this task | `4cff61e` | **withdrawn** — not supported by corrected measurements |

### 6.4 Current status

| Component | Status |
|---|---|
| Benchmark construction | **FEASIBLE** (operator-only uncertainty) |
| Headroom over strong baselines | **UNDETERMINED** — underpowered, not refuted |
| A novel explanation-reliability algorithm | **UNDETERMINED** — cannot be decided from these data |
| StrandGuard implementation | **still not authorised** — no frozen protocol exists |
| Robustness / evaluation-methodology contribution | **GO**, untouched throughout |

### 6.5 What a decision would require

1. **A frozen evaluation protocol** fixing the uncertainty source (operator-only), k, τ quantile, explanation method and baselines *before* any evaluation.
2. **More evaluation clusters.** Three countries cannot resolve a 0.03–0.08 AURC effect. Development has 11; a 6/2/3 split wastes most of them, and a cross-fold design over all 11 would help.
3. **Fresh evaluation data** not used by any experiment in this audit.
4. A pre-registered **minimum effect size** that would count as headroom, declared in advance.

**Recommendation: do not force StrandGuard, and do not abandon the task on the current evidence.** The benchmark is constructible; whether it can distinguish methods is an open empirical question that these three exploratory runs were not designed to answer. A different biological task is not yet warranted, because the reason for pessimism turned out to be my own measurement errors rather than a property of rifampicin resistance.

### 6.6 Protocol hygiene

All previous negative results and their protocols are preserved unchanged: `headroom_pilot.json` (pre-registered, held-out Spain/Sweden/UK), `audit_experiment.json`, `identifiability.json`. The three experiments in this audit — `repair_experiment.json`, `uncertainty_choice.json` and the fingerprint verification — are **exploratory** and may not be reused as evaluation data. **No A+ readiness is claimed; no protocol has been frozen.**
