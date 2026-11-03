# Step 10D — benchmark design and feasibility assessment

**Date:** 2026-11-03 · **Builds on:** `6a9a3b3`
**Scope:** design and assessment only.
> ## ⚠ Design audit (2026-11-03)
>
> A critical audit of this design ([`step_10d_audit.md`](step_10d_audit.md)) made three
> corrections. **(i)** The S1 row count is **1,393**, not 1,392 — the file has no trailing
> newline, so subtracting a header from `wc -l` was wrong; 759 + 634 = 1,393 exactly.
> **(ii)** The intervention-family type ban in §3.2 is **withdrawn as incoherent**: `F_var`
> contained zero-masking (which *is* occlusion) and random substitution (which *is*
> substitution), so it forbade nothing. It is replaced by **position disjointness** as the
> primary guarantee. **(iii)** Independence is split: these labels are independent of
> **CRyPTIC** (by date and method) but independence from the **WHO catalogue is not
> established** — no citation was found, but absence of a citation is not independence.

 **Step 10D is not implemented, Step 11 is not started, and StrandGuard is not trained.**

---

## 1. Bolourchi et al. (PNAS 2025) — the first genuinely independent resistance labels

**"Evolution and evolvability of rifampicin resistance across the bacterial tree of life"**, PNAS 2025, DOI `10.1073/pnas.2424307122`, PMID 40737327, **PMC12337354, open access, supplementary retrieved**.

### 1.1 What the datasets contain

| Dataset | Rows | Content |
|---|---|---|
| **S1** | 1,393 | per-mutation records: species, strain, nucleotide and amino-acid positions **in native *and* E. coli numbering**, substitution, **`Origin`**, `Ref_code` |
| **S2** | 124 | reference table: `Ref_code` → year, species, full citation, DOI |
| **S3** | 1,439 | genome-screen results: species → accession → mutations present |

**`Origin` is the provenance field the brief asks for**, and it takes exactly two values.

### 1.2 Experimental screens separated from clinical association

| Origin | Rows | Meaning |
|---|---|---|
| **`Lab-generated`** | **759** | mutants constructed and tested in the laboratory |
| **`Isolate`** | **634** | mutation observed in a clinical or environmental isolate |

Distinct *E. coli*-numbered substitutions:

| | Count |
|---|---|
| From lab-generated mutants | **59** |
| From isolates | 77 |
| **Lab-only (never seen in an isolate)** | **26** |
| Shared | 33 |
| **Lab substitutions inside the RRDR** | **44** |

Mapping into our coordinates (verified anchor: *E. coli* position − 81 = our genome codon, checked on 507/516/526/531/533 → 426/435/445/450/452) the lab-generated evidence covers **15 genome codons**: 426, 428, 430, 431, 432, 434, 435, 436, 441, 445, 446, 448, 450, 451, 452. **All 15 lie inside our RRDR window, and our feature space covers 26 of 27 RRDR codons**, so every lab-validated codon is representable.

### 1.3 Independence from CRyPTIC and WHO

*M. tuberculosis* rows split **18 lab-generated / 346 isolate** — the Mtb evidence in this compilation is overwhelmingly clinical association, i.e. exactly the circular kind. The 18 lab-generated Mtb rows come from four references:

| Ref | Year | DOI |
|---|---|---|
| Ramaswamy1998 | 1998 | `10.1054/tuld.1998.0002` |
| Billington1999 | 1999 | `10.1128/AAC.43.8.1866` |
| Morlock2000 | 2000 | `10.1128/AAC.44.12.3298-3301.2000` |
| Campbell2001 | 2001 | `10.1016/S0092-8674(01)00286-0` |

**All four predate CRyPTIC (2017 onward) and the WHO catalogue (2021 onward)**, and all are site-directed or allelic-exchange studies rather than clinical association. They are independent of our phenotype source by construction of history. They cover genome codons **426, 429, 432, 435, 441, 445, 450**.

### 1.4 Limitations

1. **This is a curated compilation, not a new screen.** `Origin` is Bolourchi et al.'s annotation of the primary literature; we did not verify each primary study.
2. **Binary presence, not effect size.** No MIC, no quantitative measurement.
3. **741 of 759 lab rows are non-*M. tuberculosis***; only 18 are Mtb.
4. **Only 145 of 759 lab rows carry an *E. coli* coordinate**, limiting cross-species mapping.
5. The −81 offset is verified **only inside 507–533**; the alignment has gaps elsewhere and the offset must not be extrapolated.

### 1.5 Verdict — **GO**, with the size caveat that dominates §5

Small but genuinely independent, resistance-specific, experimentally-derived labels. This is the best evidence the project has found, and it is still only **15 codons / 44 substitutions**.

---

## 2. Reg-Seq binding windows are proxies, not ground truth

The brief is right to push back, and the previous framing is corrected.

The binding windows are **the authors' own inferred calls**: each window is the region over which an energy matrix was fitted by MCMC to the MPRA data, with the window boundaries chosen during their analysis. They are one inferential step removed from the measurement (sequencing counts per barcode), and two from the biology.

| Artifact | Nature |
|---|---|
| Sequencing counts (SRA `PRJNA599253`) | measured |
| Information footprint | **inferred** (bias-corrected mutual information) |
| Energy matrix | **inferred** (MCMC fit) |
| **Binding window** | **inferred** (chosen during matrix fitting) |

**Reclassification:** binding-window membership is a **biological-concordance proxy** — "does the attribution agree with where the original authors concluded a binding site lies?" — not independent experimental ground truth. Agreement with it is evidence of *concordance with a published analysis*, which is a weaker claim and must be worded as such.

This does not make it useless. It makes it a **secondary, descriptive axis**, reported alongside and never merged with the faithfulness oracle of §3.

---

## 3. An independent model-faithfulness oracle

### 3.1 The circularity to avoid

StrandGuard's planned reliability features include a counterfactual/occlusion response. If the faithfulness *label* is also an occlusion response, the benchmark is self-referential: the score and the label are the same measurement, and any method that computes occlusion will appear excellent.

### 3.2 Intervention families

Interventions are partitioned into **families**, and families are assigned to roles that never overlap:

| Family | Definition | Role |
|---|---|---|
| **F_rc** | reverse-complement of the input | **scoring** (TB only — invalid on Reg-Seq, §2 of the follow-up) |
| **F_var** | evaluator-operator variation (zero-mask, composition-matched, random substitution) | **scoring** |
| **F_occ** | single-position occlusion / revert-to-reference | **label** |
| **F_sub** | substitution to each of the three alternate bases | **label** |

**Rule:** a reliability score may use only `F_rc` and `F_var`. The oracle may use only `F_occ` and `F_sub`. No family appears on both sides.

### 3.3 The oracle

For a model *m*, isolate *x* and position *p* in the label position set:

```
reliance(m, x, p) = | m(x) − m(x with p intervened) |          averaged over F_occ ∪ F_sub
oracle_label(x, p) = 1 if reliance(m, x, p) > tau, else 0
```

`tau` is fixed as a quantile of the reliance distribution computed **on training promoters/isolates only**, before any calibration or test data is touched.

This label is **model-internal and biology-free**: it answers "does this model rely on this position?", which is the only question a faithfulness metric can answer without a biological ground truth the field does not have (Step 10A, Step 10C).

---

## 4. The explanation-error target, precisely

### 4.1 Definition

For an explanation *e(x)* producing per-position attributions, restricted to the **label position set** L:

```
error(x) = 1 − AP( oracle_label(x, ·) , |e(x)| )        over p ∈ L
```

where AP is average precision. The **explanation-error target** is `error(x)`, and the reliability score is evaluated by how well it predicts `error(x)` *without seeing it*.

### 4.2 Uncertainty

- **Oracle uncertainty.** `reliance` is a difference of two model outputs; its noise is estimated by repeating each intervention under dropout/seed resampling and reporting the standard deviation. Positions whose reliance is within 2 SD of zero are **NOT EVALUABLE** and carry their own denominator — the Step 10A rule, retained now that labels are model-internal.
- **Label uncertainty from `tau`.** Reported as a sensitivity analysis at the 70th, 80th and 90th percentiles.
- **Sampling uncertainty.** Cluster bootstrap over promoters (Reg-Seq) or countries (TB), paired across methods — never overlapping marginal CIs.

### 4.3 Leakage controls

1. **Position-level:** L (label positions) and S (scoring positions) are disjoint, assigned by fixed seed before any model runs.
2. **Promoter/isolate-level:** train / calibration / test by whole promoter (Reg-Seq) or whole country (TB). No unit in two splits.
3. **Family-level:** the `F_rc`/`F_var` vs `F_occ`/`F_sub` ban of §3.2, enforced by test.
4. **Threshold-level:** `tau` fitted on training units only.
5. **Sealed data:** the Step 10B test partition is spent and is not reused for explanation work.

### 4.4 Baselines

| # | Baseline | Why it is strong |
|---|---|---|
| 1 | Prediction confidence \|m(x) − 0.5\| | the default thing a practitioner already has |
| 2 | Attribution magnitude concentration (entropy of \|e(x)\|) | needs no interventions at all |
| 3 | **Occlusion on scoring positions S** | *the hardest baseline* — same measurement type as the oracle, different positions |
| 4 | Operator variance alone (`F_var`) | one component of StrandGuard |
| 5 | RC disagreement alone (`F_rc`, TB only) | the other component |
| 6 | Uncalibrated sum of 4 + 5 | ablates the calibration contribution |
| 7 | Random ranking at matched coverage | the floor |

**Baseline 3 is the one that decides whether this project has a method contribution**, and §5 is about that.

### 4.5 Splits

| Substrate | Unit | Train | Calibration | Test |
|---|---|---|---|---|
| Reg-Seq | promoter (~100) | 60% | 20% | 20% |
| TB (Step 10B development only) | country (11) | 7 | 2 | 2 |

Positions within every unit are split 50/50 into S and L by the same fixed seed.

---

## 5. Does this support a new algorithm, or only a narrower contribution?

**Honest assessment: the evidence strongly supports a robustness-and-evaluation contribution, and only weakly supports a new explanation-reliability algorithm.**

### 5.1 What is strongly supported

The reverse-complement result is a clean, surprising, well-measured finding on a real clinical task: forward AUROC **0.9845**, reverse AUROC **0.4834**, with augmentation restoring **0.9853** at no cost. The marginal-aware audit makes it rigorous (Cohen's kappa exactly 0, so the naive agreement statistic was uninformative, while reverse AUROC is threshold- and marginal-free). The mechanism is measured, not inferred: the unaugmented model assigns probability ≈1.0 to **every** reverse-complemented input. That is a publishable methodological result about how genomic models are evaluated.

### 5.2 What is weakly supported, and why

**The independent label set is small.** The PNAS lab-generated evidence covers **15 codons / 44 substitutions**. Crucially, those labels are *shared across isolates*: every test isolate is scored against the same 15 codons, so observations cluster and the **effective sample size is ~15, not ~8,000**. A risk–coverage comparison on 15 clustered units cannot separate methods that differ by a few points.

**The remaining substrates are proxies.** Reg-Seq binding windows are inferred (§2). The model-internal oracle (§3) is well-defined but is not biology.

**Baseline 3 is close to the oracle by construction.** Both are occlusion-type measurements; they differ only in *which* positions. If attribution reliance is spatially smooth — which for a convolutional model over a 3,519 bp locus it plausibly is — then occlusion on S predicts occlusion on L well, and the headroom for a new algorithm is small. This is testable before committing: measure the correlation between reliance on S and reliance on L. **If that correlation is high, the benchmark cannot demonstrate a method contribution, and no amount of algorithm design will fix it.**

### 5.3 Recommendation

Frame the paper as **robustness and evaluation methodology**, with the RC collapse and the marginal-aware analysis as the primary contribution, and the Step 10A/10C provenance audits as the supporting methodological argument that explanation ground truth for TB does not exist. Treat StrandGuard as a **secondary, conditional** contribution: include it only if the §5.2 correlation test shows real headroom and it beats Baseline 3 by a pre-registered margin.

This is a narrower claim than the original StrandGuard roadmap envisaged. It is also the one the evidence supports.

---

## 6. Updated Step 10D decision

## CONDITIONAL GO — scope narrowed to evaluation methodology

| Component | Decision |
|---|---|
| PNAS lab-generated labels (biological concordance, independent) | **GO** — small, use descriptively |
| Reg-Seq binding windows | **GO as a proxy**, relabelled; never called ground truth |
| Reg-Seq footprint thresholding | **remains WITHDRAWN** |
| Model-internal faithfulness oracle | **GO** — well defined, leakage-controlled |
| rpoB DMS / Zhao 2024 rifampicin labels | **remain NO-GO** |
| **A new explanation-reliability algorithm** | **CONDITIONAL** on the §5.2 headroom test |

**Binding conditions:**

1. Run the **headroom test first**: correlation between reliance on S and reliance on L. Report it whatever it shows. If high, do not claim a method contribution.
2. Report the PNAS axis with **effective sample size ~15 codons**, not the isolate count.
3. Call Reg-Seq agreement **biological concordance with a published analysis**, never ground truth.
4. Enforce the family ban, position split, unit split and `tau` fitting rule **by test**.
5. Keep Target A (biological) and Target B (faithfulness) as separate reported quantities.
6. Never compute RC-based reliability on Reg-Seq.
7. Do not reuse the Step 10B sealed test partition.
8. Carry the NOT-EVALUABLE denominator through, even though labels are now model-internal.
