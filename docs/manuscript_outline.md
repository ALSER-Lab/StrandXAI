# StrandXAI — Manuscript Outline (ICCABS)

**Not a draft.** This fixes the central hypothesis, the figure and table plan,
and the limitations that must appear, so the eventual write-up reports what was
measured rather than what would read well.

---

## Central hypothesis

> The apparent reliability of genomic XAI evaluation depends on methodological
> choices that are rarely reported — the perturbation operator, the model's
> ability to represent the labelling rule, and DNA strand orientation — and
> some widely used practices are unreliable in ways that are measurable on a
> benchmark with known ground truth.

Three sub-claims, in decreasing strength:

1. **Strand (primary).** Models trained without RC augmentation reach chance
   self-agreement across strands while classifying accurately — across
   architectures and on real sequencing backgrounds.
2. **Model–rule mismatch (secondary).** Much of what looks like disagreement
   *between explanation methods* is disagreement *about a model that has not
   learned the labelling rule*.
3. **Operator sensitivity (conditional).** Perturbation operators reorder XAI
   methods when the task is hard or methods are near-tied, and
   out-of-distribution operators invert agreement with ground truth.

Sub-claim 3 **must** be stated with its scope condition. Our own Steps 7–8 data
refute the unconditional version.

---

## Recommended figures

| # | Figure | Source | Makes the point |
|---|---|---|---|
| **1** | Benchmark and method schematic: V2-B rule, the three negative subtypes, real-read backgrounds | — | Readers must see that negatives differ in *why* they are negative |
| **2** | **Strand agreement across architectures and backgrounds**, with the by-construction controls plotted alongside | Steps 2/6A/6B/7/8 | The headline, *with* its falsification visible |
| **3** | Receptive field vs spacing-violation accuracy (0.054 → 0.904) | Step 6A | Model–rule mismatch, the cleanest causal-looking contrast in the project |
| **4** | XAI localization spread by model and background, matched sizes | Steps 5/6A/8 | Spread is a property of the model, not only the data |
| **5** | Operator × method rank heatmap, easy vs hard task side by side | Steps 4/6A/7/8 | Operator sensitivity *and* its scope condition in one panel |
| **6** | Known-quality explanation ladder: measured faithfulness vs designed quality | Step 5 | Evaluators do work when quality genuinely varies (ρ 0.66–0.92) |

Supplementary: read QC, leakage audit and block-split diagram, token-resolution
ceiling, the undertrained-vs-corrected foundation-model curves.

## Recommended tables

| # | Table | Content |
|---|---|---|
| **1** | Benchmark versions | v1, V2-A, V2-B, real_v1, real_blocked — sizes, labels, validation |
| **2** | Classification across architectures | CNN variants, NT frozen/fine-tuned, real and synthetic |
| **3** | **Claim audit** | Condensed from `docs/paper_claims.md`, including withdrawn claims |
| **4** | Operator disagreement by task difficulty | Reversal rates from 0.017 to 0.51 with the governing variable named |

Table 3 is unusual for a methods paper and is the right call here: the project's
credibility rests on having tested its own claims, including five it withdrew.

---

## Narrative order

1. Genomic XAI evaluation is widely used and rarely audited.
2. A benchmark with exactly known evidence positions and a *relational* rule.
3. **Strand result** — the strongest, with falsification controls.
4. **Model–rule mismatch** — reinterprets apparent method disagreement.
5. **Operator sensitivity, with its scope condition.**
6. Real sequencing backgrounds: what transfers and what does not.
7. Recommendations for practice.

## Recommendations to foreground

1. Measure strand equivariance; treat RC augmentation as required.
2. Report the model's receptive field or context window beside any explanation.
3. Report at least two faithfulness statistics — rank-based and mass-weighted.
4. Use paired bootstrap on shared items; never infer "no difference" from
   overlapping marginal CIs.
5. Separate in-distribution from out-of-distribution perturbation operators.
6. Include the spacing-violation (relational) negative subtype; aggregate
   accuracy hid a total rule failure behind 0.774.

---

## Limitations that must appear

1. Synthetic labels throughout; **no native motif function is validated**.
   Experiment A is a real *background* with a synthetic *label*.
2. Locus leakage bounded, not eliminated: 4.7–20.6 % of placed reads in
   split-spanning windows before correction; the block split fixes it by
   construction but retains 65.5 % of records.
3. Reference mapping incomplete (22.9–85.7 %); *B. subtilis* is a divergent
   strain and the *spizizenii* hypothesis was refuted.
4. Selection bias from excluding unplaced reads, quantified in §7 of the claims
   audit.
5. Three seeds; one foundation model; four bacterial species; 101–300 bp.
6. Species classification is exploratory and possibly GC-driven.

## Readiness

Ready to draft **once** the corrected-split results are folded in. The
experimental programme is complete; what remains is writing, not measurement.
The honest framing is a *methodological audit* of genomic XAI evaluation that
reports its own withdrawn claims — not a paper announcing a new method.
