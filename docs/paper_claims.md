# StrandXAI — Scientific Claim Audit

Every claim the project could make, with the experiment behind it, the number,
the alternative explanations that survive, and a status. Status meanings:

- **Supported** — tested, replicated, and alternatives addressed.
- **Conditional** — holds under stated conditions; the scope is part of the claim.
- **Exploratory** — measured once, confounded, or underpowered.
- **Unsupported** — tested and not borne out, or withdrawn.

Nothing here infers causation from correlation. Where only an association was
measured, the claim is phrased as an association.

---

## 1. Strand inconsistency

| | |
|---|---|
| **Claim** | Genomic classifiers trained without reverse-complement augmentation are close to **chance** at agreeing with themselves on a sequence and its reverse complement, while classifying accurately in the forward orientation. |
| **Experiments** | Steps 2, 6A, 6B, 7, 8 |
| **Numbers** | Unaugmented RC prediction agreement: dilated CNN **0.483**; fine-tuned Nucleotide Transformer **0.474**; real-read background **0.523**; matched real **0.5007 ± 0.0109**, matched synthetic **0.4872 ± 0.0089**; after genomic-block leakage correction, CNN **0.5017** and fine-tuned NT **0.4923 ± 0.0162**. Forward accuracy in the same models 0.95–0.99. With augmentation: 0.930, 0.901, 0.995, 0.989. |
| **Alternatives tested** | *Wrong RC transform / coordinate misalignment / label mishandling* — all excluded by Step 8's falsification: a model invariant **by construction** scores exactly **1.0000** agreement with 0.0 probability difference through the identical pipeline, a deliberately asymmetric model scores 0.577, double-RC is the identity, labels are RC-invariant and masks align. *Dataset artifact* — replicated on synthetic and real backgrounds. *Architecture-specific* — replicated on a CNN and a pretrained transformer. |
| **Uncertainty** | sd ≤ 0.011 across 9 matched runs; the gap to chance is < 1 sd while the gap to the augmented models is ~45 points. |
| **Status** | **Supported.** The most robust result in the project. |

**What it does not say.** It does not show *why* models become strand-specific,
and it does not establish that strand inconsistency harms any downstream
biological task.

---

## 2. Explanation localization

| | |
|---|---|
| **Claim** | Attribution methods locate planted motifs far above chance, but their *relative* ordering is not stable across conditions. |
| **Experiments** | Steps 3, 5, 6A, 6B, 7, 8 |
| **Numbers** | v1: precision@8 0.95–1.00 vs random 0.053. V2-B: 0.35–0.58, spread 0.42 (9× v1's 0.047). Dilated CNN: spread collapses to 0.087. Matched real vs synthetic (Step 8): in-silico mutagenesis best on **both** (real 0.5406 ± 0.0412, synthetic 0.5207 ± 0.0637). |
| **Alternatives tested** | *Benchmark too easy* — addressed by V2-B. *Model-driven rather than method-driven* — confirmed in Step 6A: a model that learns the rule collapses the spread. *Dataset-size confound* — **this one bit.** Step 7's reported real-vs-synthetic reversal compared 12,000 against 4,000 records; under size-, balance- and split-matched subsampling it **disappears**. |
| **Uncertainty** | Matched sds 0.04–0.11, overlapping across methods; most method-to-method gaps are within noise. |
| **Status** | **Conditional.** Localization above chance is supported. The Step 7 claim that *real backgrounds reverse which method wins* is **withdrawn** — see §6. |

---

## 3. Model faithfulness

| | |
|---|---|
| **Claim** | Ground-truth localization and perturbation-based faithfulness are distinct properties that can move in opposite directions. |
| **Experiments** | Steps 4, 5, 6A, 6B |
| **Numbers** | V2-B/Step 5: mutagenesis ranked 1st for faithfulness with the **worst** localization (0.381). Step 6A: the label-rule oracle ranked 15th–16th of 24 on a model that had not learned the rule, rising to 2nd of 22 on one that had. Step 6B: on the transformer, mutagenesis had the best localization (0.788) and ranked **last** for faithfulness. |
| **Alternatives tested** | *Metric artifact* — the dissociation appears under several operators and both signs. *Model incoherence* — partly true and informative: Step 6A shows the gap narrows when the model actually implements the label rule. |
| **Uncertainty** | Step 6A: 13–14 of 15 method pairs separate under paired bootstrap. Step 6B: only 2 of 6 (underpowered). |
| **Status** | **Supported** that the two measures dissociate; **conditional** on model–rule mismatch, which explains much of the size of the gap. |

---

## 4. Perturbation-operator sensitivity

| | |
|---|---|
| **Claim** | Changing only the perturbation operator can reorder XAI methods. |
| **Experiments** | Steps 4, 5, 6A, 6B, 7, 8 |
| **Numbers** | Step 4 (v1): pairwise reversal up to **0.194**, methods swinging 4 of 9 ranks while all controls stayed fixed. Step 6A: up to **0.51**. Step 6B (transformer): up to 0.33. Step 7 (101 bp, AUC 1.000): **0.017–0.056**. Step 8 matched: **0.048–0.100**, rank Spearman +0.915 to +0.972. Out-of-distribution operators invert the sign of agreement with ground truth: +0.54 (composition-matched) and +0.49 (random) versus −0.09 (zero-mask) and −0.14 (all-A). |
| **Alternatives tested** | *Reordering of statistically indistinguishable scores* — Step 4 said yes; Step 5's paired test showed 27–33 % of v1 pairs were distinguishable all along, so the original "indistinguishable" caveat was itself a statistical artifact. *Task difficulty* — confirmed as the governing variable. |
| **Uncertainty** | Matched paired separation: 7–8 of 15 pairs (real), 10–12 of 15 (synthetic). |
| **Status** | **Conditional.** Real, but it requires a hard task or near-tied methods; on an easy task with a near-perfect classifier it largely vanishes. A manuscript claiming it unconditionally would be refuted by our own Step 7–8 data. |

---

## 5. Biological generalization

| | |
|---|---|
| **Claim** | Findings extend to real sequencing data. |
| **Experiments** | Steps 7, 8 |
| **Numbers** | Experiment A (real backgrounds, synthetic labels): strand result replicates (0.5007 unaugmented). Evaluator rankings transfer synthetic→real, rank Spearman **+0.84 to +0.92**. Experiment B (native species labels): 0.749 ± 0.003 on held-out runs from independent studies; per-species accuracy 0.665–0.865. |
| **Alternatives tested** | *Species confounded with run/platform* — held-out runs differ in platform as well as run, so the drop confounds the two. *GC shortcut* — per-species accuracy tracks GC content almost exactly (*P. aeruginosa* GC 0.540 → 0.865 accuracy; *B. subtilis* GC 0.422 → 0.665), and this design cannot exclude it. *Locus leakage* — audited in Step 8 (§6). |
| **Uncertainty** | Species: sd 0.003 across seeds, but systematic confounds dominate. |
| **Status** | **Exploratory** for native biological labels. **Supported** only for the narrower claim that results hold on *real sequence backgrounds with synthetic labels*. **No claim of native motif function is made** — the inserted motifs are computational edits, not nucleotides observed to be functional. |

---

## 6. Claims withdrawn or revised by later steps

| Claim | Where made | Status now | Why |
|---|---|---|---|
| Faithfulness evaluators cannot order good explanations among themselves | Step 4 | **Withdrawn** | Overlapping individual CIs are the wrong test for shared-sequence comparisons; the paired bootstrap separates 27–33 % of v1 pairs. |
| V2-B is intrinsically hard | Step 5 | **Withdrawn** | Step 6A: learnable at 0.948 once the receptive field covers the 46 bp evidence span. |
| V2-B's wide XAI spread reflects the benchmark | Step 5 | **Revised** | Largely reflects the *model*: spread falls 0.224 → 0.087 on a model that learns the rule. |
| A genomic foundation model cannot learn V2-B | Step 6B (first run) | **Withdrawn** | Undertrained; validation AUC was still rising at the epoch cap. Corrected budget reaches 0.872. |
| Real backgrounds reverse which XAI method wins | Step 7 | **Withdrawn** | Step 8 matched comparison: mutagenesis is best on **both** backgrounds (0.5406 vs 0.5207). Matching changed size, sampling and split composition at once, so the cause is **not isolated**; across-draw sd (0.04–0.11) is a large fraction of the ~0.19 reported effect, making single-draw sampling variation the most parsimonious candidate. |
| Any ranking of XAI methods on real-read backgrounds | Steps 7–8 | **Withdrawn** | Three analyses of the same backgrounds give three different winners: IG-uniform (Step 7), mutagenesis (matched), IG-zero (block split). The ranking is not robustly estimable under this design. |
| Operator-induced ranking instability is general | Steps 4–6A | **Narrowed to conditional** | Steps 7–8: reversal 0.017–0.100 on an easy task. |

---

## 7. Known limitations that remain

1. **Locus leakage is bounded, not eliminated in the original splits.** Step 8's
   audit found 4.7–20.6 % of confidently placed reads in genomic windows
   spanning splits. A block-based split with buffers fixes this by construction
   (0 of 1391 blocks span splits) but retains only 65.5 % of records, and the
   guarantee covers **mapped, retained reads only**. Correcting it changed no
   classification or strand result, but did move XAI localization by up to
   0.135.
2. **Reference mapping is incomplete.** 22.9–85.7 % of reads place confidently.
   *B. subtilis* is the outlier at 24 %, with 95 % median alignment identity —
   a divergent strain. The *B. subtilis* subsp. *spizizenii* hypothesis was
   tested and **refuted** (identical 24 % / 0.950).
3. **Selection bias from excluding unplaced reads.** Species retention is
   22.9 % (*B. subtilis*) versus ~80 % for the others; GC shifts +0.020
   (d = 0.15) and quality +1.0 Phred (d = 0.27).
4. **Three seeds throughout**; no cross-seed significance testing.
5. **One foundation model**, one size, one benchmark family.
6. **101 bp reads**, bacterial WGS only, four species, one primary study.
