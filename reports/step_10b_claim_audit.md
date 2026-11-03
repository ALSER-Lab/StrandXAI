# Step 10B — Claim Audit

**Date:** 2026-11-03 · **Audits:** commit `bc399cb` (Step 10B)
**Constraint respected:** no model was retrained for selection, the frozen protocol was not altered, and the sealed test partition was **not read a second time**. All new measurements are on development data; test-side statements are re-derived analytically from numbers already in `test_results.json`.

---

## 0. Verdicts

| # | Issue | Verdict | Effect on the paper |
|---|---|---|---|
| 1 | Universal 0.5 "chance agreement" baseline | **Confirmed — the claim as framed was wrong** | Headline statistic **replaced** |
| 2 | The underlying phenomenon | **Genuine and now measured more sharply** | Claim **strengthened** |
| 3 | Non-standard NaN in `test_results.json` | **Confirmed** | Fixed |
| 4 | Missing species sensitivity | **Confirmed as a gap** | Supplied; effect negligible |
| 5 | Prediction robustness vs explanation faithfulness | Conflation risk | Separated explicitly |

---

## 1. The 0.5 chance baseline was wrong, and the error was mine

Step 10B reported reverse-complement (RC) agreement of **0.4574** (development) and **0.3809** (test) against a stated chance level of **0.5**, and described the result as "below chance".

**That baseline is only valid when both orientations have balanced marginal positive rates.** The chance level for agreement between two binary predictors with marginals \(p_f\) and \(p_r\) is

$$ p_f p_r + (1-p_f)(1-p_r) $$

not 0.5. Cohen's kappa normalises against exactly this.

Measured on development (3 seeds, 3,000 held-out development isolates):

| Setting | seed | forward +rate | **reverse +rate** | observed agreement | expected under marginals | **kappa** |
|---|---|---|---|---|---|---|
| Unaugmented | 1 | 0.2723 | **1.0000** | 0.2723 | 0.2723 | **0.0000** |
| Unaugmented | 2 | 0.2603 | **1.0000** | 0.2603 | 0.2603 | **0.0000** |
| Unaugmented | 3 | 0.2897 | **1.0000** | 0.2897 | 0.2897 | **0.0000** |

**Cohen's kappa is exactly 0.000 in every seed.** The observed agreement equals the marginal expectation to four decimal places. The "below chance" agreement carried **no information whatsoever** beyond the fact that the reverse-orientation marginal is degenerate. Describing it as sub-chance implied an anti-correlation that does not exist.

The same holds on test without re-running anything: the published sensitivity (0.9250), specificity (0.9728) and prevalence (0.3940) imply a forward positive rate of **0.3809**, and the published agreement is **0.3809**. Identical.

**Withdrawn:** any claim that RC agreement is "below chance", and any use of 0.5 as the comparison point.

---

## 2. The genuine finding survives, and is sharper when measured properly

The right statistic is **AUROC in the reverse orientation**, because AUROC is invariant to the decision threshold and to the marginal — it sidesteps the entire baseline problem.

| Setting | Forward AUROC | **Reverse AUROC** | Drop |
|---|---|---|---|
| **Unaugmented**, 3 seeds | 0.9823 / 0.9857 / 0.9856 → **0.9845** | 0.6489 / 0.3568 / 0.4446 → **0.4834** | **−0.50** |
| **RC-augmented**, 3 seeds | 0.9847 / 0.9843 / 0.9843 → **0.9844** | 0.9854 / 0.9855 / 0.9848 → **0.9853** | +0.001 |

> **A CNN that ranks clinical isolates for rifampicin resistance at AUROC 0.985 in the forward orientation ranks them at 0.483 — chance — on the reverse complement of the same DNA. Reverse-complement augmentation removes the collapse entirely (0.9853) at no cost to forward performance (0.9844 vs 0.9845).**

This is a **stronger and cleaner** claim than the original. It needs no chance baseline, no threshold, and no marginal correction. It also localises the failure precisely: the unaugmented model does not merely mis-threshold under RC — its *ranking* is destroyed, so the discriminative information is genuinely absent, not merely mis-calibrated.

### 2.1 A further caveat the audit exposed

Threshold-based agreement is unreliable here in **both** directions. One RC-augmented seed (3) produced an all-positive marginal in both orientations, giving a degenerate agreement of 1.0000 and an undefined kappa, despite a healthy AUROC of 0.9843. Another (seed 2) gave agreement 0.5790 with kappa 0.2845 while its reverse AUROC was 0.9855.

**Agreement and kappa are therefore not reportable headline statistics for this phenomenon at all.** Reverse-orientation AUROC is, and it is what the paper should carry.

---

## 3. NaN serialization

`test_results.json` contained one bare `"ppv": NaN`, emitted by `json.dumps(..., default=float)`. Python reads it back, but RFC 8259 forbids it: `JSON.parse`, `jq` and most strict parsers reject the file.

Fixed by `metrics.json_safe()`, which maps NaN/±Inf to `null` recursively, with `allow_nan=False` on every write so a regression fails loudly rather than silently emitting invalid JSON. Undefined metrics (PPV with no predicted positives) are now explicit nulls rather than coerced numbers. The file was repaired in place — a serialization defect, not a computation defect, so nothing was recomputed and the test partition was not re-read.

---

## 4. Species sensitivity (the gap)

Step 10B flagged the 293 non-*M. tuberculosis* MTBC isolates as a possible species shortcut but never quantified it. Supplied here from **saved out-of-fold development predictions** — no retraining, no test read, no protocol change.

| Partition | n | non-*M. tuberculosis* | resistant among them |
|---|---|---|---|
| Development | 19,714 | **260 (1.32%)** | 3 (prevalence 0.0115) |
| Test | 7,949 | **30 (0.38%)** | 1 |

Development out-of-fold AUROC, all isolates vs *M. tuberculosis* only:

| Model | All | *M. tb* only | Δ |
|---|---|---|---|
| rule_rrdr | 0.9537 | 0.9537 | −0.00004 |
| logreg:rpoB | 0.9832 | 0.9832 | +0.00002 |
| cnn | 0.6805 | 0.6795 | −0.00099 |
| cnn_rc | 0.9823 | 0.9823 | +0.00005 |

**The species shortcut is not operating**: removing every non-*M. tuberculosis* isolate moves AUROC by at most 0.001 for any model. The concern was legitimate to raise and is now closed with a measurement rather than an assumption.

**An incidental observation.** Pooled out-of-fold AUROC for the unaugmented CNN is **0.6805**, against a mean per-fold AUROC of 0.9216. Pooling out-of-fold scores across folds requires the score *scale* to be comparable between fold models; for the unaugmented CNN it is not, while `cnn_rc` pools to 0.9823 and logistic regression to 0.9832. This is a third, independent symptom of the same instability — and a reminder that pooled OOF metrics are not interchangeable with mean per-fold metrics.

---

## 5. Prediction robustness is not explanation faithfulness

These are different properties and Step 10B must not be read as evidence about the second:

| | Measures | Status |
|---|---|---|
| **Prediction robustness** (Step 10B) | Does the model's *output* survive a transformation of the input that preserves the biology? | Measured: reverse-orientation AUROC 0.4834 vs 0.9853 |
| **Explanation faithfulness** (Step 11, gated) | Do the model's *attributions* identify the features it actually uses? | **Not measured, and not measurable here** |

Nothing in Step 10B licenses a claim about attributions. In particular, a model with perfect RC prediction robustness could still produce unfaithful explanations, and a model with collapsed RC predictions could still attribute to the correct codons in the forward orientation. Step 10A established separately that **no non-circular, resistance-specific explanation ground truth exists** for this task, which is why Step 11 remains gated and why Step 10C below looks for an independent substrate.

---

## 6. Net effect on the Step 10B claims

| Claim | Status |
|---|---|
| RC agreement is "below chance" (0.5 baseline) | **Withdrawn** — kappa is exactly 0.000; the statistic was uninformative |
| Severe RC prediction collapse despite high forward AUROC | **Retained and strengthened** — reverse AUROC 0.4834 vs forward 0.9845 |
| RC augmentation fixes it at no discrimination cost | **Retained** — 0.9853 reverse, 0.9844 forward |
| Discrimination metrics hide the problem | **Retained** — forward AUROC differs by 0.0001 between settings |
| The unaugmented model answers P≈1.0 to every RC sequence | **Retained** — reverse positive rate 1.0000 in all 3 seeds |
| Agreement/kappa as headline statistics | **Withdrawn** — degenerate marginals make them unreportable |
| Species shortcut inflates performance | **Refuted** — |Δ AUROC| ≤ 0.001 |
| Any statement about explanation faithfulness | **Never made, and explicitly out of scope** |
