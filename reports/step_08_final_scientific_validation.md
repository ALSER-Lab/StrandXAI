# Step 8 — Final Scientific Validation

**Status.** Complete.
**Commit described.** See repository HEAD for Step 8.
**Jobs.** `491346` (falsification, audit, matched comparison, 43 m), `492494` (leakage-corrected rerun, 11 m), `492514` (foundation model on real reads, 43 m). All `mi2101x`, 1x MI210.
**Results.** [`results/step_08/`](../results/step_08/)

This step tried to break the project's own claims rather than extend them. One
claim is strengthened, one is withdrawn, one is replaced by a stronger and less
convenient finding, and one confound is fixed by construction while remaining
incompletely resolved.

---

## 1. Task 2 — Does the strand result survive falsification?

**Yes, decisively.** The claim that models reach chance self-agreement across
strands is only meaningful if the pipeline measuring it is correct. Three
alternatives could fake it: a wrong reverse-complement transform, coordinate
misalignment, or mishandled labels. All three were tested by running
**known-answer models through the identical evaluation path**
([`strand_falsification.json`](../results/step_08/strand_falsification.json)):

| Control | Result | Expected |
|---|---|---|
| Strand-invariant **by construction**, `f(x) + f(rc(x))` | agreement **1.0000**, mean \|Δp\| **0.0** | ~1.0 ✓ |
| Strand-dependent by construction | agreement 0.5767, mean \|Δp\| 0.413 | low ✓ |
| Double reverse-complement = identity | **True** | True ✓ |
| Labels invariant under RC | **True** | True ✓ |
| Ground-truth masks align under RC | **True** | True ✓ |

**Verdict: pipeline validated.** It reports perfect agreement when agreement is
perfect and low agreement when it is not. The chance-level agreement observed
since Step 2 is a property of the models, not of the measurement.

### Replications, including after leakage correction

| System | Background | Unaugmented RC agreement | RC-augmented | Forward accuracy |
|---|---|---|---|---|
| Dilated CNN | synthetic V2-B | 0.4828 | 0.9300 | 0.9617 |
| Fine-tuned NT | synthetic V2-B | 0.4739 | 0.9006 | 0.8717 |
| Dilated CNN | real reads, original split | 0.5228 | 0.9952 | 0.9935 |
| Dilated CNN | matched real / synthetic | 0.5007 / 0.4872 | 0.9887 / 0.9841 | 0.9896 / 0.9850 |
| **Dilated CNN** | **real, genomic-block split** | **0.5017** | **0.9960** | **0.9940** |
| **Fine-tuned NT** | **real, genomic-block split** | **0.4923 ± 0.0162** | **0.9276 ± 0.0094** | **0.9020 ± 0.0291** |

Four architecture × background combinations, including after leakage
correction. **Status: Supported.**

---

## 2. Task 1 — Matched real-versus-synthetic comparison

Step 7 compared 12,000 real-background records against 4,000 synthetic ones and
reported that real backgrounds *reverse* which XAI method wins. Step 8 repeated
it with size-, class-balance- and split-matched subsamples: 3 independent draws
× 2 backgrounds × 2 augmentation variants × 3 seeds, 4,000 records per arm.

Precision@16, mean ± sd across draws
([`matched_xai_localization.csv`](../results/step_08/matched_xai_localization.csv)):

| Method | real | synthetic | real − synth |
|---|---|---|---|
| **in_silico_mutagenesis** | **0.5406 ± 0.0412** | **0.5207 ± 0.0637** | +0.0199 |
| integrated_gradients_uniform | 0.5182 ± 0.0607 | 0.3594 ± 0.1110 | +0.1588 |
| integrated_gradients_zero | 0.5019 ± 0.0373 | 0.4345 ± 0.0895 | +0.0674 |
| deeplift_zero | 0.4413 ± 0.0431 | 0.4088 ± 0.1011 | +0.0325 |
| saliency_l2 | 0.4275 ± 0.0612 | 0.4852 ± 0.0831 | −0.0577 |
| input_x_gradient / saliency_signed | 0.4019 ± 0.0510 | 0.4456 ± 0.0803 | −0.0437 |

**Mutagenesis is best on *both* backgrounds.** Step 7 had it 4th on real
(0.4344) and 1st on synthetic (0.6000). The reversal does not replicate.

**Why — stated without over-claiming.** Matching changed dataset size,
*which* records were drawn, and split composition **simultaneously**, so this
design does not isolate the cause. What the matched design does reveal is that
the across-draw standard deviations (0.04–0.11) are a large fraction of the
~0.19 effect Step 7 reported from a **single draw**. Single-draw sampling
variation is therefore the most parsimonious candidate, but training-set size
and split composition are not excluded. Attributing the disappearance to
dataset size alone would be unsupported.

**Status: the Step 7 claim is withdrawn** (§5).

---

## 3. Task 2b — Reference mapping investigated

Per-organism mapping of source reads to type-strain references, n = 1000 each
([`leakage_audit.json`](../results/step_08/leakage_audit.json)):

| Run | Organism | Any hit | MAPQ ≥ 20 | Median MAPQ | **Median identity** | Mean Phred |
|---|---|---|---|---|---|---|
| ERR2935852 | *E. coli* | 86.1 % | 83.4 % | 60 | **1.000** | 33.5 |
| ERR2935850 | *E. faecalis* | 85.1 % | 80.2 % | 60 | 0.990 | 33.1 |
| ERR2935853 | *P. aeruginosa* | 52.0 % | 50.0 % | 60 | **1.000** | 26.7 |
| **ERR2935851** | ***B. subtilis*** | **44.0 %** | **24.0 %** | **22** | **0.950** | 30.0 |

**The *B. subtilis* cause is strain divergence**, and the diagnosis is specific:

- **Not contamination** — unmapped *B. subtilis* reads map to the other three
  references at 0.0–0.3 %.
- **Not low complexity** — 15 of 560 unmapped reads.
- **Not quality** — mean Phred 29.1 unmapped vs 31.2 mapped.
- **Identity is the signal** — 0.950 median versus 0.99–1.00 for the others. The
  reads align, but to a divergent genome.
- **A specific hypothesis was tested and refuted.** The ZymoBIOMICS standard
  uses *B. subtilis* subsp. *spizizenii*, so a spizizenii reference
  (GCF_000186745.1) was downloaded and tried: **identical** 24.1 % at 0.950
  identity. The exact strain remains unidentified.

*P. aeruginosa* differs: it maps at perfect identity when it maps at all, so its
48 % shortfall is consistent with accessory-genome content absent from PAO1
rather than divergence.

**Per the brief, this is not claimed as solved.** Mapping is **specific but
incomplete**, so the audit gives a lower bound.

---

## 4. Tasks 3 and 4 — Leakage correction and its cost

### The leakage was real and larger than a first sample suggested

Fraction of **confidently placed** reads in 1 kb windows spanning two splits:

| Run | Organism | Placed | **Reads in split-spanning windows** |
|---|---|---|---|
| ERR2935850 | *E. faecalis* | 1250/1500 | **20.6 %** |
| ERR2935852 | *E. coli* | 1285/1500 | 9.7 % |
| ERR2935853 | *P. aeruginosa* | 1244/1500 | 9.5 % |
| ERR2935851 | *B. subtilis* | 362/1500 | 4.7 % |

An early 1.4 % estimate came from a small *B. subtilis* sample and was
unrepresentative — the species with the **worst** mapping had the **least**
apparent leakage, precisely because fewer of its reads were placed.

### The fix

Genomic **blocks** of 10 kb with **200 bp buffers**: a read is kept only if its
whole 101 bp span lies at least 200 bp inside a block, so two kept reads that
overlap are necessarily in the same block. Splitting at block level then makes
cross-split overlap impossible **by construction**.

Verification: **1391 blocks, 0 spanning splits**, dataset validation **12/12**.

### What that guarantee covers — and does not

**It applies to mapped, retained reads only.** 65.5 % of records survive
(7,856 of 12,000). It says nothing about the 34.5 % excluded, and unmapped
reads could still share loci undetectably. This is a bounded guarantee over a
subset, not a solved problem over the original data.

### Selection bias, quantified

Unplaced reads are **excluded**, not assumed independent
([`selection_bias.json`](../results/step_08/selection_bias.json)):

| Property | Before | After | Shift |
|---|---|---|---|
| Records | 12,000 | 7,856 | 65.5 % retained |
| *B. subtilis* | 3,000 | **686** | **22.9 %** |
| *E. faecalis* | 3,000 | 2,368 | 78.9 % |
| *E. coli* | 3,000 | 2,458 | 81.9 % |
| *P. aeruginosa* | 3,000 | 2,344 | 78.1 % |
| Source GC | 0.4910 | 0.5110 | +0.020 (d = 0.15) |
| Source Phred | 32.71 | 33.71 | +1.00 (d = 0.27) |

The corrected dataset is **not a random subsample**: it over-represents
high-quality, mappable, non-*B. subtilis* reads. Species balance moves from
exactly even to roughly 1 : 3.4.

---

## 5. Task 5 — Before versus after the correction

| Measure | Original split | **Block split** | Change |
|---|---|---|---|
| Accuracy, standard | 0.9896–0.9935 | **0.9940 ± 0.0014** | none |
| Accuracy, RC-augmented | 0.9902 | **0.9966 ± 0.0012** | none |
| RC agreement, standard | 0.5007–0.5228 | **0.5017** | none — still chance |
| RC agreement, RC-augmented | 0.9887 | **0.9960** | none |
| Operator reversal rate | 0.048–0.100 | **0.035–0.082** | none |
| Operator rank Spearman | +0.915…+0.972 | **+0.941…+0.986** | none |

**Classification was not inflated by locus leakage**, and the mechanism is
clear: the label is a *planted* motif, so the model has no incentive to
memorise genomic background, and background leakage cannot help it. The
leakage was real; its effect on this particular task was not.

**XAI localization did move**
([`corrected_xai_localization.csv`](../results/step_08/corrected_xai_localization.csv)):

| Method | matched (original split) | block split | Δ |
|---|---|---|---|
| integrated_gradients_zero | 0.5019 | **0.6130** | +0.111 |
| integrated_gradients_uniform | 0.5182 | 0.5900 | +0.072 |
| deeplift_zero | 0.4413 | 0.5760 | +0.135 |
| **in_silico_mutagenesis** | **0.5406** | **0.4882** | **−0.052** |
| saliency_l2 | 0.4275 | 0.4654 | +0.038 |
| input_x_gradient | 0.4019 | 0.4347 | +0.033 |

### The finding that replaces the withdrawn one

Across three analyses of the **same real-read backgrounds**, the best-performing
method is different every time:

| Analysis | Best method | Mutagenesis rank |
|---|---|---|
| Step 7 (12,000, original split) | integrated_gradients_uniform (0.620) | 4th (0.434) |
| Step 8 matched (4,000, original split) | **in_silico_mutagenesis (0.541)** | 1st |
| Step 8 block split (7,856, blocks + buffers) | integrated_gradients_zero (0.613) | 4th (0.488) |

**XAI method ranking on real-read backgrounds is not robustly estimable under
this design.** That is a stronger and less convenient claim than the one
withdrawn, and it is supported by three analyses rather than one. It does not
say the methods are equivalent; it says this experiment cannot order them.

---

## 6. Task 4 (original brief) — Foundation model on real reads: **completed**

Not omitted. Fine-tuned Nucleotide Transformer on the leakage-corrected
dataset, with a **validation-only budget pilot first** per the Step 6B lesson
([`nt_real_reads.csv`](../results/step_08/nt_real_reads.csv),
[`nt_real_pilot.json`](../results/step_08/nt_real_pilot.json)):

Pilot (test split never read): lr 3e-5 → val AUC **0.9375** at epoch 20;
lr 1e-4 → 0.9298. Selected **3e-5**.

| Variant | Accuracy | ROC-AUC | **RC agreement** |
|---|---|---|---|
| standard | 0.9020 ± 0.0291 | 0.9502 | **0.4923 ± 0.0162** |
| RC-augmented | 0.9594 ± 0.0066 | 0.9895 | 0.9276 ± 0.0094 |

A fourth independent replication of the strand result, on a pretrained
transformer, on real reads, after leakage correction. The transformer again
trails the small dilated CNN (0.902 vs 0.994).

**Token-level versus base-level attribution was not repeated here**; Step 6B's
treatment stands and the token-resolution ceiling (≈0.80) still applies to any
token-level number.

---

## 7. What survives, what weakens, what is inconclusive

### Survives the leakage correction

- **Strand inconsistency.** 0.5017 (CNN) and 0.4923 (NT) on block-split real
  reads; falsified against by-construction controls. **Supported.**
- **RC augmentation repairs it.** 0.9960 / 0.9276. **Supported.**
- **Operator sensitivity is conditional.** Reversal 0.035–0.082 after
  correction, unchanged from before and consistent with Step 7's scope
  condition. **Conditional.**
- **Classification is not leakage-inflated** for planted-motif labels, with a
  mechanism. **Supported.**

### Weakens or withdrawn

- **Real-vs-synthetic XAI ranking reversal — withdrawn** (§2, §5).
- **Any claim ordering XAI methods on real backgrounds — withdrawn.** Three
  analyses give three different winners.
- **Original-split real-read results** should be read as indicative; the
  block-split numbers supersede them.

### Inconclusive

- **Whether locus leakage matters for other tasks.** Shown not to matter for
  planted-motif labels; untested for native biological labels, where background
  memorisation *would* help.
- **The true extent of leakage**, since only 24–86 % of reads place.
- **Species classification** (Step 7): still confounded with platform and
  plausibly GC-driven.
- **What drove the Step 7 reversal**, since matching altered three things at once.

---

## 8. Limitations

1. The zero-overlap guarantee covers **mapped, retained reads only** (65.5 %).
2. **Mapping is incomplete** (24–86 %); the *B. subtilis* strain is unidentified
   and the *spizizenii* hypothesis was refuted.
3. **Selection bias is substantial** for species composition (*B. subtilis*
   22.9 % retained) though small for GC and quality (d = 0.15, 0.27).
4. **Three seeds**, three draws; no cross-seed significance testing.
5. Method-level differences are mostly **within the across-draw spread**.
6. One foundation model; four bacterial species; 101 bp.

## 9. Reproduction

```bash
python -m strandxai.step08.cli run --out-dir results/step_08 --device auto
sbatch scripts/step08.sbatch
python -m pytest -q
```

Reads, references, checkpoints and attribution arrays are on `$WORK` with
SHA-256 manifests. See [`docs/paper_claims.md`](../docs/paper_claims.md) for the
full claim audit and [`docs/manuscript_outline.md`](../docs/manuscript_outline.md)
for the figure and table plan.

---

*Generated from `results/step_08/`, jobs 491346 / 492494 / 492514.*
