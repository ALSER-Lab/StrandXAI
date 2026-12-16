# Step 11D.3 — Independent statistical reassessment of the Donohue MPRA benchmark

**Branch:** `step11d3-mpra-independent-reassessment` · **Base:** 11D.2 `3d1e16c` · **Date:** 2026-12-16
**Plan committed before any corrected result was examined:** `f863b85`
**Companion:** `reports/step_11d2_corrections.md` (what was wrong) · this file (what follows from it)

---

## 0. Verdict — one per evaluation level

| Level | Scientific question | Units | r_DD (measured) | Verdict |
|---|---|---|---|---|
| **A — genomic instance** | Does *this* instance show a motif–motif interaction? | 2,106 | **0.074** [0.048, 0.098] | **NO-GO** |
| **B — motif combination** | Does *this motif pair* interact on average? | 239 | **0.076** [0.004, 0.152] | **NO-GO** |
| **C — overall activity** | How active is this construct overall? | 2,106 | **0.890** [0.879, 0.899] | **GO** (different question) |

Thresholds are the ones pre-registered in 11D.2 and were not revisited: GO ≥ 0.5,
CONDITIONAL GO 0.25–0.5, NO-GO < 0.25.

**The review was right about the errors and the errors did not change the answer.**
Correcting every confirmed defect roughly **doubles** the instance-level estimate
(0.082 → 0.154 on the model-dependent scale) and leaves it far below the 0.25 floor.
One correction moved the result the *other* way: the motif-combination level, which
11D.2 offered as reassuring, is **worse** than 11D.2 claimed, not better.

---

## 1. Reproduction before any change (brief §3)

All six requested checks and three more reproduce from the **unchanged** 11D.2 code,
**bit-identically** to the committed outputs (`results/step_11d3/original_reproduction.csv`,
job 614950):

| Quantity | Claimed | Reproduced |
|---|---|---|
| design-complete instances | 2,388 | 2,388 ✓ |
| post-QC instances | 2,293 | 2,293 ✓ |
| split-eligible instances | 2,106 | 2,106 ✓ |
| shared interaction correlation | 0.869 | 0.869431 ✓ |
| disjoint interaction correlation | 0.075 | 0.074620 ✓ |
| estimated reliability | 0.082 | 0.081735 ✓ |
| naive r₃ | 0.946 | 0.945584 ✓ |
| inflation | 0.795 | 0.794811 ✓ |

**No mismatch.** The 11D.2 defects are in its design and reporting, not its arithmetic.

---

## 2. The factual error (brief §1)

11D.2 stated that Donohue et al. publish no MPRA normalization. **That is false.** The
STAR Methods specify plasmid-fraction normalization (their ref 20) followed by DESeq2
`rlog`. Full quotation, the surviving half of the claim (no MPRA **QC** — correct), the
six genuine ambiguities, and the reason exact replication is *impossible in principle*
(the authors' `count_matrix_df_normlog.csv` is read from `../../miseq/.../dk_norm/`,
outside the public repository, so no reconstruction can be checked against their output)
are set out in `reports/step_11d2_corrections.md` §C1.

### What correcting it changes: nothing

Four reconstructions of the published procedure were run on the identical population,
alongside ours. **All were reported; none was selected on its result.**

| Arm | Status | r_SS | **r_DD** |
|---|---|---|---|
| `log2(cpm_RNA+1) − log2(cpm_in+1)` | **ALTERNATIVE** (ours; 11D.2 did not label it so) | 0.869 | **0.074** |
| plasmid-fraction **÷**, log | **PUBLISHED**, reconstructed | 0.719 | **0.064** |
| plasmid-fraction **÷**, shrunk | **PUBLISHED**, reconstructed | 0.672 | **0.054** |
| plasmid-fraction **×**, log | **PUBLISHED**, reconstructed (literal reading) | 0.979 | **0.030** |
| plasmid-fraction **×**, shrunk | **PUBLISHED**, reconstructed (literal reading) | 0.971 | **0.034** |

Every arm lands between 0.030 and 0.074 — all far below 0.25. The published
normalization **does not rescue the endpoint**; if anything our alternative was the most
favourable of the five.

A side observation, not a resolution: the literal "multiplied by the plasmid fractions"
reading drives r_SS to 0.979 while pushing r_DD to 0.030 — i.e. it *amplifies* the shared
plasmid artifact. That is consistent with division being the intended operation, but the
text is what it is and we do not resolve the ambiguity by preference.

---

## 3. Audit of the five statistical concerns (brief §2)

**All five confirmed.** Detail in `step_11d2_corrections.md` §§C2–C6; consequences here.

### A — half depth reported as full depth → **CONFIRMED, material**

0.082 came from split-barcode measurements carrying ~half the barcodes each, but was
reported as the reliability of the full-depth three-replicate mean. Instead of assuming a
correction, 11D.3 **measures** the depth curve on a **common set of 476 instances** (so m
is not confounded with which instances qualify — a trap the first attempt fell into):

| m barcodes/config | 2 | 3 | 4 | 5 |
|---|---|---|---|---|
| **r_DD** (interaction) | 0.018 | 0.043 | **0.055** | 0.050 |
| r_SS (shared) | 0.920 | 0.928 | 0.932 | 0.936 |

The classical error model r(m) = v_T/(v_T + σ²/m) implies 1/r is linear in 1/m **with
intercept exactly 1**. Fitted intercept: **−10.87** (R² 0.884). **The model fails its own
falsifiable check**, so the full-depth extrapolation is reported as **NOT IDENTIFIED**,
not as a number.

What the data *do* say, without any model: r_DD never exceeds **0.055** at any measured
depth, and stops rising between m = 4 and m = 5. Depth does not rescue this endpoint.
Under the (rejected) 1/m law one would need **16.4 barcodes per configuration** to reach
0.25 and **49.2** to reach 0.50, against **8.98** actually available.

### B — identifiability → **CONFIRMED**

Every number in this report is now labelled:
- **EMPIRICAL** — r_SS, r_DS, r_SD, r_DD and their differences. No model.
- **MODEL-DEPENDENT** — the variance split (T 0.074 / B 0.795 / R 0.131 at m = 4.33) and
  any full-depth figure. Identified *given* the additive independent-components model,
  which these observations cannot themselves verify.

No "universal ceiling" is quoted. 11D.2's "0.086 even with infinite replicates" was both
model-dependent **and** depth-specific; it is withdrawn.

### C — the reduction was attributed to a cause the design could not isolate → **CONFIRMED, and 11D.2's attribution is REFUTED**

Switching to disjoint barcodes changes the RNA numerator *and* the plasmid denominator at
once. The 2×2 factorial at identical depth separates them:

| Condition | RNA barcodes | denominator | r (interaction) |
|---|---|---|---|
| **SS** | shared | shared | 0.869 [0.861, 0.876] |
| **SD** | shared | **disjoint** | 0.423 |
| **DS** | **disjoint** | shared | 0.195 |
| **DD** | disjoint | disjoint | **0.074** [0.048, 0.098] |

- removing the **shared denominator**: **0.446** [0.433, 0.458]
- removing the **shared barcodes**: **0.674** [0.656, 0.691]

**Barcode-specific effects contribute more than the shared plasmid denominator.** 11D.2
named the plasmid input as the cause, in its headline and in its paper-safe sentence.
That attribution is wrong and the sentence must be replaced (§7).

The estimator was validated on simulated data with a *known* single cause: a
denominator-only artifact yields SS−SD = 0.564 against SS−DS = 0.001, and a barcode-only
artifact the mirror image (SS−DS = 0.530, SS−SD = 0.000).

### D — unequal partitions → **CONFIRMED, direction favoured the disjoint arm**

`_halves()` splits `a[:n//2], a[n//2:]`: **31.6%** of configuration groups are odd and
**70.9%** of instances had unequal halves (mean surplus **+1.26** barcodes). The surplus
went to the **disjoint** arm, so it cannot have manufactured the collapse — but "matched
for barcode count" was inexact. 11D.3 uses exactly equal sets throughout.

### E — the interval was not a confidence interval → **CONFIRMED**

11D.2's "95% CI [0.676, 0.890]" was a percentile spread over **360 dependent rows** (20
splits × 6 cell types × 3 replicate pairs) — the spread of a repeated measurement, not
sampling uncertainty. 11D.3 uses a **cluster bootstrap over the 239 motif-pair groups**
with splits averaged *within* each resample. Validated: 2.4× wider than a naive row
bootstrap on clustered data, with near-nominal coverage.

Corrected: reduction SS−DD = **0.795** [0.772, 0.820]. The point estimate barely moved;
the interval now means something.

---

## 4. Direct comparison (brief §8)

| Previous claim (11D.2) | Verified issue | Corrected analysis | Updated estimate | Impact on conclusion |
|---|---|---|---|---|
| "no published MPRA normalization" | **Factually false** | Reconstructed published procedure, both readings × 2 transforms | r_DD 0.030–0.064 | **None** — NO-GO unchanged |
| reliability of 3-rep mean = **0.082** | Half-depth reported as full-depth | Measured depth curve + falsifiable model check | model-dependent **0.154**; check **FAILS** → unidentified | **None** — still ≪ 0.25 |
| collapse due to the **shared plasmid input** | Not identified by that design | 2×2 sharing factorial | denominator 0.446 vs **barcodes 0.674** | **Attribution refuted**; wording must change |
| disjoint arms "matched for barcode count" | 70.9% unequal | Exactly equal partitions | r_DD 0.0746 → **0.0739** | Negligible |
| inflation 0.795, "95% CI [0.676, 0.890]" | Not a sampling interval | Cluster bootstrap over 239 motif pairs | 0.795 **[0.772, 0.820]** | Interval now valid |
| variance split; "ceiling 0.086 with infinite replicates" | Model-dependent, depth-specific | Labelled; ceiling withdrawn | T 0.074 / B 0.795 / R 0.131 at m = 4.33 | Claim narrowed |
| DMC level projects to **≈0.46**, so authors' conclusions stand | A Spearman–Brown **projection**, never measured | Measured directly | **0.076** [0.004, 0.152] | **Reversed — worse, not better** |
| activity reliable (0.73) | Correct in substance | Re-measured (per-instance mean over configs) | **0.890** [0.879, 0.899] | Strengthened |

---

## 5. Evaluation levels (brief §6)

### A — individual genomic instance → **NO-GO**
*Answers:* does this specific 135 bp human sequence show a motif–motif interaction?
*This is the level a sequence model is scored at*, because a model predicts from sequence.
*Information lost:* none — it is the finest level.
*Reliability:* **0.074** [0.048, 0.098]; 0.046–0.094 across all six cell types, so **no
choice of cell type could change the verdict**. A true model–biology correlation of 0.40
would attenuate to ≈ 0.11, and a null result would be uninterpretable.
*Addresses the reviewer's concern?* It would — authentic human sequence, measured labels —
if it were measurable. It is not.
*Supports the StrandXAI claim?* Would have tested joint-feature understanding. Cannot.

### B — motif combination → **NO-GO** (reversing 11D.2's reassurance)
*Answers:* does this motif *pair* interact on average across its ~9.6 instances?
*Information lost:* all instance-level and all sequence-context variation — the aggregated
unit is a *motif pair*, not a sequence, so a sequence model cannot be scored on it without
first discarding what it predicts from.
*Reliability:* **0.076** [0.004, 0.152] — the lower bound nearly touches zero.
11D.2 projected ≈ 0.46 by Spearman–Brown. **That projection is refuted by direct
measurement.** It assumed instances within a pair share one common true interaction, so
averaging ~9.6 of them would raise reliability ninefold. Empirically it raises it from
0.074 to 0.076 — essentially not at all. Two explanations are consistent with that and the
data do not separate them: either there is little common DMC-level interaction for
averaging to recover, or the error is itself correlated within a motif pair (shared TFs,
one source cell type per DMC — 11D.1 established each DMC is nested in exactly one) and so
does not average away. **Either way the level is not usable, and 11D.2's "the authors'
DMC-level conclusions are not impugned" was not something it had measured.**
*Note:* this bears on *our* ability to reuse these data per motif pair. The authors'
published DMC-level analysis used a different pipeline and different endpoints; this is not
a refutation of their paper.

### C — overall reporter activity → **GO**, for a question that is not ours
*Answers:* how transcriptionally active is this construct?
*Information lost:* the entire interaction structure — Y11 − Y00 and consensus labels are
**not** interaction evidence, as 11D.2 correctly warned.
*Reliability:* **0.890** [0.879, 0.899] with disjoint barcodes; 0.86–0.92 in every cell
type. (11D.2 reported 0.706/0.728 for a *per-configuration* activity; this is the
per-instance mean over the four configurations, a coarser and therefore more reliable
estimand. The difference is definitional, not a correction.)
*Addresses the reviewer's concern?* **Partly, and this is the one real opening.** It gives
authentic human sequences with experimentally measured labels and no synthetic ground
truth, enough to test **predictive accuracy and attribution localization** on real data —
precisely the "localization" half of our claim, which 11D.1 verified is where motif
positions are known for 2,388/2,388 instances.
*Supports the StrandXAI claim?* **Only the localization half.** It cannot test joint-feature
understanding, and must never be presented as if it did.

---

## 6. What remains unidentifiable

1. **Full-depth interaction reliability.** The 1/m model is rejected (intercept −10.87);
   no validated extrapolation from m ≤ 5 to m = 8.98 exists. Only measured points stand.
2. **The T/B/R split at any depth** — identified only under the additive
   independent-components model, which these data cannot test.
3. **Barcode-specific effects vs. residual per-replicate noise within the DD condition.**
   The factorial separates *shared* from *unshared*, not these two.
4. **Why the DMC level does not improve** (no common signal vs. within-pair correlated
   error) — the two explanations above are not separated by this design.
5. **Whether our reconstruction matches the authors' processing.** Unknowable: their
   normalized matrix is not public. This is a permanent limitation of the dataset, not of
   the effort spent.
6. **Any effective sample size.** The design is nested (barcodes in constructs in
   instances in motif pairs) and crossed (cell types); we report cluster-aware intervals
   over 239 motif pairs and assert no n_eff.

---

## 7. The sentence that is safe to put in the paper

11D.2's paper-safe sentence named the plasmid input as the cause and is **withdrawn**.
Replacement:

> In a published lentiviral MPRA of 239 cis-regulatory motif combinations (Donohue et al.,
> 2022), overall reporter activity was highly reproducible across biological replicates
> (r = 0.89 between replicates measured on disjoint barcode sets), whereas the per-instance
> motif–motif interaction contrast was not (r = 0.074, 95% CI [0.048, 0.098]; cluster
> bootstrap over 239 motif combinations). The apparent reproducibility of the interaction
> under standard processing (r = 0.87) arises because all replicates share a single barcode
> set and a single plasmid input library; when that sharing is removed, barcode-specific
> effects account for more of the loss (0.67) than the shared denominator (0.45), and
> almost no reproducible per-instance interaction signal remains.

This states reproducibility only. It does **not** claim StrandXAI has been validated, and
says nothing about spacing sensitivity, strand consistency, causality or XAI faithfulness.

---

## 8. Scope, validation and cost

**Validation:** 64/64 checks on non-biological data with known ground truth —
exact-equal partitioning for every odd and even count, contrast sign algebra and
mislabelling guards, depth-model recovery *and* its refusal to extrapolate when the model
is wrong, end-to-end attribution of simulated denominator-only and barcode-only artifacts
to the correct component, DD tracking true interaction, cluster-bootstrap width and
coverage. The tests run inside the Slurm job before the analysis is allowed to start.

**Not done, by instruction:** no model training, inference, attribution, manuscript change,
sequence design, or GPU use.

**Compute:** 6 CPU jobs (614950, 615017, 615020, 615023, 615029; 615005 cancelled while
queued when `mi2101x` was fully allocated), ~4.5 minutes total on `devel`/`mi2101x` at
0.1×, ≈0.008 billing node-hours. Raw data and large intermediates stay in `$WORK`.

**Deviations from the plan:** two, both recorded. (i) The depth curve was pinned to a
common 476-instance set after a first version let the eligible cohort change with m. (ii)
`n_splits` is 12 for the main factorial and 6–8 for the auxiliary arms and depth curve,
for runtime; the plan named 12 without qualification.

---

## 9. Answers to the nine closing questions

1. **Which previous claims were incorrect?** "No published MPRA normalization" (false);
   the attribution of the collapse to the shared plasmid denominator (refuted — barcodes
   dominate); "95% CI" on the inflation (not a CI); 0.082 as a full-depth reliability
   (half-depth); the infinite-replicate ceiling (model- and depth-specific); "matched for
   barcode count" (70.9% unequal); and the DMC-level ≈0.46 reassurance (a projection,
   measured at 0.076).
2. **Which numerical results reproduced?** All nine, bit-identically.
3. **Which estimates changed?** Instance-level model-dependent reliability 0.082 → **0.154**
   (and now flagged unidentified); inflation CI → **[0.772, 0.820]**; DMC level 0.46 → **0.076**;
   activity 0.73 → **0.890** (coarser estimand); attribution → **barcodes 0.67 > denominator 0.45**.
4. **Is the original NO-GO still justified?** **Yes, at the instance level, and now also at
   the motif-combination level.** Every corrected estimate, empirical or model-dependent,
   sits below 0.25; reaching it would need 16.4 barcodes per configuration against 8.98.
5. **Is any alternative level defensible?** **Yes — overall activity (GO, r = 0.89)**, for
   predictive accuracy and attribution localization on authentic human sequences. It cannot
   test functional interaction and must not be dressed up as if it could.
6. **What remains unidentifiable?** §6 — six items, led by full-depth interaction
   reliability and the unverifiability of any reconstruction of the published processing.
7. **Strongest result safe to report?** §7.
8. **What next?** Not a rescue of the interaction endpoint — it is closed at both levels.
   The live option is a narrow, honestly-scoped activity-level evaluation (2,106 instances,
   measured labels, motif positions known for 2,388/2,388 from 11D.1) testing localization
   and predictive concordance only. A per-instance interaction benchmark needs an MPRA that
   sequences **plasmid input per replicate**, or carries enough barcodes to split at full
   depth; neither exists in this dataset. **That decision is the user's, not this audit's.**
9. **Branch / commits / jobs.** `step11d3-mpra-independent-reassessment`; plan `f863b85`,
   results in the commit carrying this report; jobs 614950, 615017, 615020, 615023, 615029
   (615005 cancelled while queued).
