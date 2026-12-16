# Step 11D.4 — Individual motif effect reliability in the Donohue MPRA

**Branch:** `step11d4-individual-effect-reliability` · **Base:** 11D.3 `10d0c66` · **Date:** 2026-12-16
**Plan committed before any result was examined:** `8a678b9` (+ `configs/step11d4.json`)
**Status:** exploratory, as instructed. Steps 11D.1–11D.3 and their NO-GO conclusions stand unchanged.

---

## 0. Verdicts — one per endpoint

| Endpoint | Type | Statistic (DD, disjoint barcodes) | Verdict |
|---|---|---|---|
| **PRIMARY · relative absolute importance** `\|A\|−\|B\|` | continuous | **0.217** [0.186, 0.247] | **NO-GO** |
| **PRIMARY · which feature is larger** | binary | **κ = 0.076** [0.063, 0.089] | **NO-GO** |
| A main effect | continuous | 0.338 [0.304, 0.373] | **CONDITIONAL GO** |
| B main effect | continuous | 0.361 [0.327, 0.394] | **CONDITIONAL GO** |
| Signed difference `A−B` (= Y10−Y01) | continuous | 0.348 [0.315, 0.380] | **CONDITIONAL GO** |
| Total `A+B` (= Y11−Y00) | continuous | 0.352 [0.320, 0.383] | CONDITIONAL GO (context only) |
| Direction of A / of B | binary | κ = 0.171 / 0.183 | **NO-GO** |
| Conditional effects (all four) | continuous | 0.216 – 0.254 | **NO-GO** |
| Interaction D (11D.3 cross-check) | continuous | 0.065 [0.041, 0.091] | **NO-GO** |

**The headline:** individual motif main effects *are* modestly reproducible — about 0.35,
five times the interaction — but **the quantity we actually need is not**. Knowing *which*
of the two motifs matters more in a given instance is barely better than guessing the more
common one, and that holds after every confounder we could test was excluded.

**Internal cross-check:** D_interaction re-measured here from a different code path gives
0.065 [0.041, 0.091] against 11D.3's 0.074 [0.048, 0.098] — overlapping, as they must be.

---

## 1. The algebra, derived and committed before any result

Everything is a contrast over `(Y11, Y10, Y01, Y00)`:

```
A_marg = ½Y11 + ½Y10 − ½Y01 − ½Y00      B_marg = ½Y11 − ½Y10 + ½Y01 − ½Y00
T = A_marg + B_marg = Y11 − Y00         S = A_marg − B_marg = Y10 − Y01
D = Y11 − Y10 − Y01 + Y00
```

Four facts, verified numerically and pre-registered, that govern what may be concluded:

1. **D is orthogonal to both T and S** (dot products exactly 0). So 11D.3's NO-GO on the
   interaction constrained *nothing* here. This step had to be run to be answered.
2. **Independent-noise amplification** is 2.0 for S and T against **4.0 for D** — the
   quantitative reason main effects could be, and are, several times more reliable.
3. **S is a two-configuration contrast**, `Y10 − Y01`. It is not an independent fourth
   measurement; the signed-difference endpoint *is* that contrast.
4. **Whenever |T| > |S|, `|A|−|B| = S·sign(T)` exactly** (verified on 15,938/15,938
   simulated cases). The primary endpoint is therefore the signed difference with a sign
   flipped by a *separately noisy* quantity.

**Fact 4 is the whole result.** S is reliable at 0.348; `|A|−|B|` is reliable at 0.217.
The drop is not extra measurement noise — it is the cost of multiplying by `sign(T)`,
which is itself estimated with reliability 0.352 and flips whenever T is near zero. The
binary winner then collapses to κ = 0.076, because dichotomising a quantity with 0.217
reliability near its centre discards nearly all the remaining information.

**The contamination worry did not materialise.** We pre-registered the concern that if
var(T) ≫ var(S), A_marg and B_marg would both merely inherit the highly reliable overall
activity. Measured, T (0.352) and S (0.348) are **equally** reliable, so the main effects
are not simply activity in disguise. That worry is dismissed on evidence — and the primary
endpoint still fails, for the different reason above.

---

## 2. Denominators

2,293 post-QC instances; **2,106** with ≥4 barcodes in all four configurations, nested in
**239 motif pairs** across 6 assayed cell types × 3 biological replicates. 12 random
equal-depth splits; 1,000 cluster-bootstrap resamples over motif pairs, with splits
averaged *within* each resample. Full-depth effect estimates cover 12,636 instance ×
cell-type rows. Nothing was excluded on significance, and ties were retained in the
primary analysis.

---

## 3. Relative importance: how much agreement exceeds the right baseline

| Endpoint | observed agreement | majority baseline | **excess** | chance | **κ** |
|---|---|---|---|---|---|
| **which feature is larger** | 0.538 | 0.508 | **+0.030** | 0.500 | **0.076** |
| direction of A | 0.593 | 0.569 | +0.025 | 0.504 | 0.171 |
| direction of B | 0.598 | 0.562 | +0.036 | 0.503 | 0.183 |

Observed agreement of 53.8% sounds unremarkable, and it is: **simply always predicting the
more frequently-winning feature scores 50.8%.** The entire discriminative content is the
**3.0 percentage points** of excess. The pre-registered hard rule — that raw agreement can
never earn a GO — was built for the opposite failure (high agreement from a persistent
preference) and is validated in the test suite; here it did not need to fire, because the
raw agreement is low too.

**Tie-band sensitivity** (secondary, never primary): restricting to instances with a larger
measured gap raises κ monotonically — 0.076 (n=2,106) → 0.088 (n=1,806) → 0.109 (n=1,412)
→ 0.154 (n=894) at `|Δ| ≥ 0.50`. Even discarding 58% of the data, κ reaches only 0.154,
well short of 0.25. This is reported because it was pre-registered, not because it rescues
anything; selecting instances by measured gap is exactly the kind of selection that would
invalidate a later evaluation set.

---

## 4. Adversarial checks

The striking thing is that **almost every confounder came back clean, and the answer is
still NO-GO.** This is not a result produced by an artifact.

| Confounder | Finding | Status |
|---|---|---|
| **Feature-order bias** | the first-named motif wins in **0.492** of instances; prevalence in the split analysis 0.495 | **EXCLUDED** — essentially 50/50, no order preference |
| **Motif annotation length** | r = **0.012** between (A_span − B_span) and A winning; mean spans 18.38 vs 18.47 bp | **EXCLUDED** |
| **Unequal scramble strength** | r = **−0.024** between (A_n_changed − B_n_changed) and A winning; means 12.43 vs 12.47 bases | **EXCLUDED** |
| **Influential motif groups** | leave-one-TF-out (SP1, KLF5, THAP1, NFE2L1, RORA; 148–223 instances dropped each): `\|A\|−\|B\|` 0.204–0.220, κ 0.071–0.079 | **EXCLUDED** |
| **Shared technical noise** | SS shared control inflates `\|A\|−\|B\|` to 0.814 and the winner κ to 0.569 | **HANDLED** by the DD design — and it shows how badly a naive analysis would mislead |
| **Normalization** | reconstructed published (divide): `\|A\|−\|B\|` 0.212, κ 0.077; ours 0.217, κ 0.076; published (multiply, literal reading) 0.098, κ 0.028 | **EXCLUDED** — same answer |
| **Measurement depth** | κ by barcodes/config: m=2 0.029, m=3 0.018, m=4 0.083, m=5 0.075 (476 common instances) | **PARTIAL** — rises with depth but stays far below threshold |
| **Original dataset selection** | 11D.1 established DMCs were chosen for prior co-enrichment | **NOT EXCLUDABLE** — nothing in these measurements can undo it |

**Per cell type**, no cell type reaches threshold on either primary endpoint: `|A|−|B|`
ranges 0.081 (GM12878) to 0.305 (Melanoma), κ 0.022 to 0.112. GM12878 is the weakest and
also the shallowest library (11D.2 recorded a 14× depth imbalance, GM_3 at 1.9 M reads
against COLO_1 at 24.5 M), which is consistent with the depth trend above. Melanoma alone
would cross 0.25 on `|A|−|B|` (0.305) — **selecting it would be exactly the cherry-pick the
plan prohibits**, and its κ is still 0.112.

**Strongest remaining confounder:** the dataset's own selection. The 239 motif combinations
were chosen because their TFs were already co-enriched, so these instances are not a random
sample of regulatory sequence, and the reliability measured here may not transfer to any
other set of sequences. No analysis of these measurements can address that.

---

## 5. What this does and does not license

Keeping the six quantities the brief asks to be distinguished separate:

- **Attribution localization** — *where* a method puts importance. Untouched here. 11D.1
  established motif positions for 2,388/2,388 instances; 11D.3 left an activity-level
  evaluation open (r = 0.890).
- **Relative feature importance** — *which* feature matters more. **This step. NO-GO.**
- **Experimental concordance** — agreement between a model's output and measurement.
  Possible at the activity level only.
- **Model faithfulness** — whether an explanation reflects the model. Not addressable by
  any experimental dataset; it is a property of the model–explainer pair.
- **Functional interaction** — 11D.3, NO-GO (0.074).
- **Spacing sensitivity** — **never measurable in this dataset**: 11D.1 established that
  spacing is never manipulated, so native gaps are observational and confounded.

**Validating any one of these establishes none of the others.** In particular, the
activity-level GO from 11D.3 does not license a relative-importance claim, and this step's
CONDITIONAL GO on single main effects does not license one either — because a comparison
between two features needs their *difference in magnitude*, which is the endpoint that failed.

---

## 6. Answers to the nine questions

1. **Are individual effects reproducible?** **Partly.** Main effects reach ≈0.35
   (CONDITIONAL GO) — about five times the interaction — but the four conditional effects
   (0.216–0.254) and both effect directions (κ 0.171, 0.183) are NO-GO.
2. **Is relative feature importance reproducible?** **No.** `|A|−|B|` = 0.217
   [0.186, 0.247] and κ = 0.076 [0.063, 0.089]. Both NO-GO, with CIs nowhere near 0.25.
3. **How much agreement exceeds the baseline?** **3.0 percentage points** — 53.8% observed
   against a 50.8% majority baseline. κ = 0.076.
4. **How many observations are usable?** 2,106 instances in 239 motif pairs × 6 cell types
   × 3 replicates (12,636 full-depth instance × cell-type estimates). Usable as
   *measurements*; not usable as a *relative-importance* comparison target.
5. **Strongest remaining confounder?** The original selection of motif combinations for
   prior co-enrichment (11D.1). Not excludable from these data. Everything else we could
   test — order bias, motif length, scramble strength, influential TFs, normalization,
   shared noise — was excluded.
6. **Can this support external biological XAI evaluation?** **Not for relative importance.**
   The only defensible external evaluation on this dataset remains the activity-level one
   from 11D.3: predictive concordance and attribution localization against annotated motif
   positions. That is a real evaluation, and it is narrower than what was hoped for here.
7. **Would it address Murray's concern?** **Partially, and less than hoped.** The concern
   is that our XAI validation rests on synthetic ground truth. An activity-level evaluation
   does replace synthetic labels with measured ones on authentic human sequence, which is
   real progress. But the specific question "does the attribution method rank the two
   features the way the experiment does?" — the one that would most directly answer the
   concern — **cannot be asked of this dataset.**
8. **Strongest defensible manuscript claim:**

   > In a published lentiviral MPRA of 239 cis-regulatory motif combinations (Donohue
   > et al., 2022), individual motif main effects were modestly reproducible across
   > biological replicates measured on disjoint barcode sets (r ≈ 0.35), roughly five times
   > the reproducibility of their interaction (r = 0.074). Their *relative* magnitudes were
   > not: the contrast |A|−|B| reproduced at r = 0.217 [0.186, 0.247], and agreement on
   > which of the two motifs had the larger effect was 53.8% against a 50.8% majority
   > baseline (Cohen's κ = 0.076 [0.063, 0.089]). This dataset therefore cannot serve as an
   > external reference for whether an attribution method ranks two regulatory features in
   > the order the experiment does.

   It states reproducibility only, claims no validation of StrandXAI, and says nothing
   about spacing, faithfulness or causality.
9. **Is a subsequent evaluation justified?** **Not for relative importance — no.** The
   decision on whether to pursue the narrower activity-level evaluation (11D.3, GO at 0.890)
   is yours; this audit does not make it. A relative-importance benchmark would need an
   assay with per-replicate plasmid input or far deeper barcode coverage, since even the
   most favourable tie-band restriction reached only κ = 0.154.

---

## 7. Validation, scope and cost

**45/45 checks** on non-biological data with known ground truth, run inside the Slurm job
before the analysis is permitted to start: the contrast identities and orthogonality;
exact recovery of known a, b, d from noiseless Y; end-to-end recovery of a known larger
feature (95.5% against truth); cluster-bootstrap CIs; tie-band exactness; and three
chance-correction traps — pure noise (raw 0.505, κ 0.011), a **fully degenerate persistent
preference** (raw 1.000, κ *undefined* because one class is absent, verdict correctly not
GO), and a **noise-dominated preference** (raw agreement *below* the majority baseline,
κ 0.057, NO-GO).

**A bug found and fixed during the run:** the first leave-one-TF-out used a stale loop
variable and dropped the same 17 instances every time instead of the named TF's 148–223.
Corrected and re-run (job 615080); it changed only that check, and the conclusion was
unaffected.

**Not done, by instruction:** no model training, inference, attribution generation, new
datasets, manuscript changes or GPU use (job accounting confirms 0.00% GPU utilisation).

**Compute:** 4 CPU jobs on `devel` (615066 smoke, 615068, 615080 full, 615085/615086
figures), ~7.5 minutes total at 0.1×, ≈0.013 billing node-hours.
