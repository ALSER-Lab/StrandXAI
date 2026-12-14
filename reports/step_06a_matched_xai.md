# Step 6A — Matched XAI Localization on the Fixed-Epoch B/C Models

**Status.** Complete. 48 checkpoints were attributed: 2 replicates × 2 architectures × 12. There were 0 failures and **no training**.
**Code that ran.** Commit `aa3647a` on branch `step06a-matched-xai`, which branches from `worktree-step06a-fixed-epoch`. Figures D and E were redrawn afterwards from the saved CSVs; no number changed.
**Experiment.** SLURM job `611480`, partition `mi2101x`, 1× AMD Instinct MI210, 12 min 33 s.
**Smoke test.** Job `611460`, `mi2101x` (the `devel` slot was occupied), 2 min 20 s.
**Results.** [`results/step_06a_matched_xai/`](../results/step_06a_matched_xai/)
**Config.** [`configs/step06a_matched_xai.json`](../configs/step06a_matched_xai.json). All metrics, example sets, controls and tests were fixed in this file before any attribution was computed.
**Arrays.** `$WORK/strandxai/outputs/step_06a_matched_xai/` (145 MB), including 46,080 per-sequence score rows (`per_sequence_scores.csv.gz`).
**Preserved.** The following were only read: all checkpoints, `results/step_06a*/`, `$WORK/.../step_06a*/`, and `xai/experiment.py`. The one shared-code edit is additive: `xai/models.load_model` now also accepts the architecture tags `B_undilated`/`C_dilated`. Existing tags behave as before.

---

## 0. Answer in one paragraph

Yes. An attribution method can localize both motifs on a classifier that fails the spacing rule. Trained for the same 60 epochs as C, B rejects only 19 % of incorrectly spaced negatives, yet its maps put 50–88 % of their top-16 positions on motif A ∪ B (random: 5–11 %). Under ISM, 85 % of B's positives have at least half of each motif in the top 16.

The converse also holds, and it limits what localization can mean. C's +70 pp gain in spacing accuracy is matched by **no consistent localization gain**:
- the mean over methods is +4.0 pp [+1.2, +6.4] in replicate 1, and the replicate-2 interval (+3.6 pp [−1.8, +7.7]) includes zero;
- per method, the sign depends on the method: saliency-L2, Input×Gradient and ISM favour C (+11 to +14 pp), IG-uniform favours B (−12 pp), and IG-zero and DeepLIFT do not separate the two.

A model-free motif scanner that knows nothing about spacing scores **P@16 = 1.000**. Localization against A ∪ B therefore measures *where* evidence is, not whether the *relationship* between the two motifs was learned.

Two further results revise earlier statements:
1. **The preliminary "B localizes better than C" result was a training-duration artifact.** It held on the early-stopped checkpoints (B 0.71–0.74 vs C 0.62–0.64). After matched training, B's gradient-map localization falls by about 11 pp and C's does not move.
2. **The claim that the "dilated model collapses the method spread" depends on the legacy metric.** It holds under motif-A P@8 (spread C − B −0.44 [−0.59, −0.16]) but not under the corrected P@16 (+0.08 [−0.01, +0.20]).

## 1. What was measured, and how

### 1.1 Models and verification (before any XAI)

The models are the epoch-60 checkpoints of Step 6A-FixedEpoch:
- **B:** undilated, RF 25 bp.
- **C:** dilated (1, 2, 4, 8), RF 71 bp.
- Both have 163,841 parameters, identical initial weights, minibatch order and RC-augmentation draws, and 1,320 updates.

The grid is lengths 150/300 × standard/RC-augmented × seeds 0–2, giving 12 matched pairs per replicate. Replicate 2 is the second independent training of the same grid.

| Check | Result |
|---|---|
| SHA-256 of all 48 files vs hash recorded at training | 48/48 match ([`checkpoint_verification.csv`](../results/step_06a_matched_xai/checkpoint_verification.csv)) |
| Architecture tag, dilations, RF (25/71), parameters (163,841), epoch 60, length/aug/seed in payload | 48/48 |
| Re-verification inside `xai.experiment` (its own SHA check) | 48/48 |
| Test predictions vs the fixed-epoch run's stored epoch-60 probabilities | max \|Δp\| = 9.2 × 10⁻⁷; decisions identical; accuracy and incorrect-spacing accuracy reproduced exactly in 48/48 ([`classification_reproduction.csv`](../results/step_06a_matched_xai/classification_reproduction.csv)) |
| Masks: every positive has 16 evidence positions = A ∪ B, A ∩ B = ∅, k = 16 | 300/300 positives at both lengths |
| RC alignment: RC-coordinate mask flipped back = forward mask; RC-strand motif text = revcomp of forward motif | exact, both lengths |
| Independent scorer (this step) vs the pipeline's own `localization_metrics` | max \|Δ\| = 0.0 over all cells ([`scorer_crosscheck.csv`](../results/step_06a_matched_xai/scorer_crosscheck.csv)) |
| Legacy motif-A P@8 re-scored on the **original** Step 6A arrays vs committed `results/step_06a/xai_localization.csv` | 56/56 cells, max \|Δ\| = 1.1 × 10⁻¹⁶ ([`legacy_step06a_reproduction.csv`](../results/step_06a_matched_xai/legacy_step06a_reproduction.csv)) |
| Signed saliency vs Input×Gradient (observed projection, one-hot input) | max \|Δ\| = 2.9 × 10⁻⁶ over all maps — **identical**; counted once, as Input×Gradient ([`duplicate_method_check.csv`](../results/step_06a_matched_xai/duplicate_method_check.csv)) |
| GPU attribution determinism (smoke: same checkpoint attributed twice) | C: bitwise identical. B: not bitwise (IG ≤ 1.9 × 10⁻³, others ≤ 2 × 10⁻⁶) — `adaptive_max_pool` backward is non-deterministic |

### 1.2 Methods

The methods and settings are those of `configs/xai_step05.json`, unchanged:
- saliency L2 (channel L2 projection);
- Input×Gradient (≡ signed saliency);
- Integrated Gradients with zero and uniform (0.25) baselines, 64 steps;
- DeepLIFT with a zero baseline;
- in-silico mutagenesis (ISM; mean over the three substitutions).

That is **6 distinct methods**.

### 1.3 Metrics (defined in the config before running)

For each map, positions are ranked by |attribution|, with ties broken by lower index. T_k is the top-k set.

| Metric | Definition |
|---|---|
| **P@16** (primary) | \|T₁₆ ∩ (A ∪ B)\| / 16. Equals recall@16 and *combined coverage*, because \|A ∪ B\| = 16 |
| Motif A / B coverage | \|T₁₆ ∩ A\| / 8, \|T₁₆ ∩ B\| / 8 |
| Both detected (primary) | ≥ 4 of 8 positions of **each** motif in T₁₆; lenient variant: ≥ 1 of each |
| Legacy P@8 | \|T₈ ∩ A\| / 8 (motif A only), the pre-December-2026 scoring |
| Strand consistency r | Pearson r between the forward map and the RC map aligned to forward coordinates |
| Strand top-16 overlap | \|T₁₆(fwd) ∩ T₁₆(RC aligned)\| / 16 |
| RC P@16 | P@16 of the aligned RC map |

**Example sets**

- **Primary:** the same 60 positives per length for every method, model and replicate. These are the first 60 test positives by `record_id`, which is the pipeline's ISM subset.
- **Full set:** all 150 positives per length, gradient methods only.
- **Sensitivity:** positives correctly classified by the given model, and positives correctly classified by both models of a pair.

**Controls**

- **Random ranking:** 16/L, i.e. 0.107 at 150 bp and 0.053 at 300 bp. An empirical seeded random map agrees (0.111 and 0.053).
- **Oracle:** score = mask; 1.000.
- **Model-free motif scan:** 1 inside any exact occurrence of A, B or their reverse complements.

### 1.4 Statistics

The unit is the **matched pair**: one length × augmentation × seed condition, 12 per replicate.

**Confidence intervals** are 95 % percentile intervals from a **crossed bootstrap** with 10,000 resamples:
- seeds are resampled with replacement, with one draw shared by all strata;
- the 60 positives are resampled with replacement, with one draw per length shared by both models and all methods.

Both shared factors are therefore respected, and sequences are never treated as independent replicates.

**Tests**

- An exact sign-flip test on the 12 pair differences, with a Holm adjustment across the 6 methods.
- An exact sign-flip test on the 3 seed-level differences. Its minimum attainable p is 0.25, so with 3 seeds **no seed-level test can be significant**. It is reported so this is visible.

**Verdict labels**

- "C higher" / "B higher": the CI excludes 0.
- "Practically equivalent": the whole CI lies within ±0.05.
- Otherwise "inconclusive". A non-significant difference is never reported as "no difference".

## 2. Primary result: P@16 by method (replicate 1, 60 common positives, forward maps)

Values are means ± SD over the 12 runs. The random level is 0.107 at 150 bp and 0.053 at 300 bp. The motif-scan control and the oracle both score 1.000.

| Method | B | C | C − B [95 % CI] | pairs C>B | p (12) | Holm p | Verdict |
|---|---|---|---|---|---|---|---|
| Saliency L2 | 0.500 ± 0.035 | 0.639 ± 0.058 | **+0.139** [+0.109, +0.168] | 12/12 | 0.0005 | 0.003 | C higher |
| Input×Gradient (= signed saliency) | 0.498 ± 0.045 | 0.609 ± 0.063 | **+0.112** [+0.080, +0.141] | 12/12 | 0.0005 | 0.003 | C higher |
| IG, zero baseline | 0.670 ± 0.048 | 0.679 ± 0.064 | +0.009 [−0.032, +0.053] | 7/12 | 0.64 | 1.00 | inconclusive |
| IG, uniform baseline | 0.643 ± 0.052 | 0.527 ± 0.110 | **−0.116** [−0.228, −0.028] | 1/12 | 0.002 | 0.007 | **B higher** |
| DeepLIFT, zero | 0.686 ± 0.074 | 0.670 ± 0.045 | −0.016 [−0.062, +0.021] | 4/12 | 0.51 | 1.00 | inconclusive |
| ISM | 0.877 ± 0.062 | 0.991 ± 0.010 | **+0.114** [+0.090, +0.140] | 12/12 | 0.0005 | 0.003 | C higher |
| **Mean of 6** | 0.646 ± 0.038 | 0.686 ± 0.049 | **+0.040** [+0.012, +0.064] | 9/12 | 0.013 | — | C higher (small) |

For reference, the fixed-epoch classification results on the same models are:

| | Incorrect-spacing accuracy | Overall accuracy |
|---|---|---|
| B | 0.190 | 0.751 |
| C | 0.890 | 0.954 |
| C − B | +70.0 pp | +20.3 pp |

By the seed-level test, every per-method result has p ≥ 0.25. The seed-level differences nonetheless have a consistent sign for saliency-L2, I×G, IG-uniform and ISM (3/3 seeds each). They are listed in [`paired_B_vs_C.csv`](../results/step_06a_matched_xai/paired_B_vs_C.csv).

**Stratified (length × augmentation; [`paired_B_vs_C.csv`](../results/step_06a_matched_xai/paired_B_vs_C.csv)).**
- Saliency-L2, I×G and ISM favour C in all four strata. ISM's effect is largest at 150 bp unaugmented (+0.20).
- IG-uniform favours B in all four strata (−0.10 to −0.13).
- IG-zero and DeepLIFT change sign between strata.
- The mean-over-methods gain is confined to 150 bp (+0.07 and +0.06). At 300 bp it is +0.014 [−0.033, +0.072] and +0.021 [−0.028, +0.061].

**Full positive set** (150 per length, gradient methods): the pattern is the same. Saliency-L2 is +0.146, I×G +0.110 and IG-uniform −0.116; IG-zero is inconclusive. DeepLIFT is now *practically equivalent* (−0.015 [−0.049, +0.012]), and the mean is +0.027 [−0.017, +0.057], inconclusive.

## 3. Central questions

### A. Does B localize both motifs despite poor incorrect-spacing accuracy?

**Largely yes, with a method-dependent motif bias.** B's P@16 is 5–16× random for every method.

| B, replicate 1 | Sal-L2 | I×G | IG-0 | IG-U | DL-0 | ISM |
|---|---|---|---|---|---|---|
| Motif A coverage | 0.18 | 0.30 | 0.86 | 0.86 | 0.67 | 0.80 |
| Motif B coverage | 0.82 | 0.70 | 0.48 | 0.42 | 0.70 | 0.95 |
| Both ≥ 4/8 | 0.16 | 0.26 | 0.53 | 0.42 | 0.69 | **0.85** |
| Both ≥ 1/8 | 0.36 | 0.57 | 0.92 | 0.85 | 0.93 | 0.95 |

On B, gradient maps (saliency-L2, I×G) concentrate on **motif B** and largely miss motif A. Path methods (IG) concentrate on **motif A**. ISM covers both. "B attends to one motif" is therefore not a property of the model that any single method reveals: the same checkpoints yield opposite motif preferences depending on the method.

The legacy motif-A metric hid this entirely. It scored B's saliency-L2 at 0.07 and its IG at 0.64.

### B. Does C's +70 pp spacing gain produce a corresponding localization improvement?

**No.**
- On the primary endpoint, a +70.0 pp classification gain coincides with +4.0 pp [+1.2, +6.4] mean P@16 in replicate 1 and +3.6 pp [−1.8, +7.7] in replicate 2. The pooled effect is small and not robust across replicates.
- Per method, effects range from −11.6 to +13.9 pp.
- The "both motifs ≥ 4/8" rate rises by more on average (+9.3 pp [+2.8, +15.5] in replicate 1), but replicate 2 is inconclusive (+4.1 [−8.9, +15.9]).
- The lenient both-detected rate rises consistently: +16.3 pp [+9.8, +21.6] and +15.3 pp [+8.6, +23.1]. Most of this comes from the gradient methods finding motif A on C (A coverage +0.39 saliency-L2, +0.26 I×G).

### C. Does the localization–classification relation differ by method?

**Yes, in sign.** Across the 24 runs, Spearman ρ between incorrect-spacing accuracy and P@16 is:

| Method | ISM | Sal-L2 | I×G | IG-0 | DL-0 | IG-U |
|---|---|---|---|---|---|---|
| Replicate 1 | +0.79 | +0.73 | +0.64 | −0.12 | −0.33 | **−0.67** |
| Replicate 2 | +0.71 | +0.61 | +0.50 | −0.11 | −0.17 | **−0.68** |

These across-architecture correlations are driven by the B/C contrast (Fig. B shows two clusters). *Within* an architecture, ρ is near zero or negative for every method (|ρ| ≤ 0.60, no consistent sign; [`classification_vs_localization.csv`](../results/step_06a_matched_xai/classification_vs_localization.csv)). Across seeds and augmentations of one architecture, a run with better spacing accuracy does not have better localization. Spearman ρ is descriptive here; with 12 points from 3 seeds it is not a test.

### D. Does RC augmentation improve attribution consistency while leaving localization relatively unchanged?

**Yes, for both architectures, and much more so for C.** The table gives RC-augmented minus standard over 6 pairs per architecture, mean over methods, with the CI and the number of pairs in the stated direction.

| | Δ P@16 (forward) | Δ strand r | Δ top-16 overlap |
|---|---|---|---|
| B | +0.021 [−0.013, +0.067] | **+0.097** [+0.063, +0.137], 6/6 | +0.064 [+0.038, +0.090], 6/6 |
| C | +0.017 [−0.028, +0.056] | **+0.791** [+0.699, +0.860], 6/6 | +0.383 [+0.334, +0.439], 6/6 |

Forward localization is not detectably changed by augmentation for any method except ISM on B (+0.079 [+0.034, +0.129]).

Without augmentation, C's maps for a sequence and for its reverse complement are essentially unrelated: mean r = 0.02, and −0.29 for ISM. This is not an attribution artifact. **Unaugmented C classifies reverse-complement inputs at 50.1 % accuracy**, versus 96.3 % forward (from the fixed-epoch run records). It has not learned a strand-symmetric function, and its RC-orientation maps localize poorly (RC P@16 0.32 vs 0.68 forward). B, with its 25 bp receptive field, is far more strand-symmetric without augmentation (RC accuracy 0.75 vs 0.74 forward; r = 0.68).

The pattern is the same one recorded in Steps 3–4: the model that learns the task better is less strand-equivariant unless augmented.

### E. Does moving from legacy P@8 to P@16 change the original conclusions?

**Yes, for rankings and for the spread claim.**
- **Rankings on B** change at the top. Under legacy P@8: IG-uniform #1, IG-zero #2, … ISM #4, saliency-L2 #6. Under P@16: ISM #1, DeepLIFT #2, IG-zero #3, IG-uniform #4, saliency-L2 #5, I×G #6. On C, ISM is #1 under both, and IG-uniform falls from #3 to #6 ([`method_rankings.csv`](../results/step_06a_matched_xai/method_rankings.csv); Fig. D).
- **Method spread (best − worst method mean).**

  | | B | C | C − B [95 % CI] |
  |---|---|---|---|
  | Legacy P@8 | 0.591 | 0.148 | **−0.44** [−0.59, −0.16] |
  | P@16 | 0.380 | 0.464 | +0.08 [−0.01, +0.20] |

  The Step 6A statement "a model that learns the rule collapses the spread" (`docs/paper_claims.md` §2: "Dilated CNN: spread collapses to 0.087") **does not survive the corrected scoring on matched-budget models**. It should be withdrawn or restated as specific to motif-A P@8.
- **B vs C at P@8:** C is higher for saliency-L2, I×G and ISM; B is higher for both IGs. Under P@16, IG-zero becomes inconclusive. The direction of the gradient-method and ISM effects is unchanged.

### F. Are the findings consistent across both replicates?

**Per-method findings: yes. The pooled mean: no.** Across replicates, every per-method P@16 verdict keeps its sign and significance:
- saliency-L2 +0.120, I×G +0.099 and ISM +0.114 favour C;
- IG-uniform −0.130 favours B;
- IG-zero and DeepLIFT are inconclusive.

The mean-over-methods difference is significant in replicate 1 and inconclusive in replicate 2.

Replicate 2 is an independent re-run **only for B**. C's training was bitwise reproducible, so its replicate-2 checkpoints, and hence its attributions, are identical to replicate 1 (84/84 run × method cells identical). B's attributions differ between replicates by a mean 0.045 P@16 per run × method cell (max 0.164). This is the size of B's training non-determinism as seen through XAI.

### Sensitivity: correctly classified positives only

The pattern is unchanged.

| | Saliency L2 | I×G | IG-U | ISM | Positives used (of 60) |
|---|---|---|---|---|---|
| Correct-only, B vs C | 0.517 vs 0.643 | 0.525 vs 0.612 | 0.650 vs 0.529 | 0.926 vs 0.992 | 49.2 (B), 58.3 (C) |
| Jointly correct | essentially identical | | | | 47.8 |

B's 10.8 misclassified positives carry part of its ISM deficit: 0.877 on all positives vs 0.926 on correct ones.

## 4. Comparison with the preliminary CPU results

The review (`review/2026-12_localization_and_strand_fixes/`) scored the **original early-stopped** checkpoints under the corrected mask. All figures below are combined P@16, forward maps, mean over 12 runs.

| | Preliminary (review's maps) | Original Step 6A GPU arrays, re-scored here | **Matched 60-epoch (this step)** |
|---|---|---|---|
| B, mean of 5 distinct gradient methods | 0.711 | 0.741 | **0.600** |
| C, mean of 5 distinct gradient methods | 0.639 | 0.620 | **0.627** |
| B, ISM (60-subset) | — | 0.985 | **0.877** |
| C, ISM (60-subset) | — | 0.986 | **0.991** |

The two "original-checkpoint" columns come from separately computed attribution arrays, with per-method differences up to 0.065. The committed GPU arrays are authoritative: their legacy P@8 reproduces the published Step 6A table exactly. Both columns agree that **on the early-stopped checkpoints B localized at least as well as C**.

That ordering reverses on matched-budget models for saliency-L2, I×G and ISM, because **B's localization degrades with longer training while C's does not**:
- saliency-L2 0.69 → 0.50;
- ISM 0.985 → 0.877.

B's original selected checkpoints were at a median of about 15 epochs. Over 60 epochs it fits 96 % of its training bad-spacing examples while generalizing at about 0.2 (Step 6A-FixedEpoch §5). Its maps over the same period move off the motifs.

The architecture comparison of localization was therefore confounded by training duration in the same way the classification comparison was. Here the confound changed the *direction* of the result.

## 5. Figures

All figures are in [`results/step_06a_matched_xai/figures/`](../results/step_06a_matched_xai/figures/) as vector PDF and 600-dpi PNG. They use LNCS width with B orange and C blue, the Step 6A-FixedEpoch style.

- **Fig. A** `fig_A_p16_by_method`. P@16 by method, B vs C. Bars are means, whiskers SD, and dots the 12 runs; random and oracle lines are shown.
- **Fig. B** `fig_B_spacing_accuracy_vs_localization`. Per-run incorrect-spacing accuracy vs P@16, one panel per method. Marker shape shows augmentation; an outline marks 300 bp.
- **Fig. C** `fig_C_attribution_maps`. |attribution| for two positives chosen by a pre-registered rule: the first two subset positives at 150 bp with gap ≤ 20 and > 20. Maps are for seed 0, standard training, under saliency-L2, IG-zero and ISM, on B and C. Motifs are shaded and top-16 positions dotted. In the first example B assigns p = 0.15 to a true positive, and its saliency map misses motif A entirely.
- **Fig. D** `fig_D_legacy_vs_corrected`. Legacy P@8 (open) vs P@16 (filled) per method, with ranks.
- **Fig. E** `fig_E_strand_consistency`. Forward vs aligned-RC Pearson r, and RC-map P@16, by architecture × augmentation.

## 6. Manuscript-ready text

**Methods.**

> To test whether attribution methods can localize the evidence for a relational rule on a classifier that has not learned the rule, we attributed the epoch-60 checkpoints of two CNNs trained under an identical budget: B (undilated, receptive field 25 bp) and C (dilated, 71 bp). Both have 163,841 parameters, 1,320 updates, and shared initial weights, minibatch order and augmentation draws (12 matched pairs: two lengths × two augmentation regimes × three seeds).
>
> Six attribution methods were computed for 60 fixed test positives per length: saliency (channel L2), Input×Gradient (identical to signed saliency on one-hot input), Integrated Gradients with zero and uniform baselines, DeepLIFT, and in-silico mutagenesis. Localization was scored as precision at k = 16 against the union of the two 8-bp motifs (A ∪ B). We also report per-motif coverage and the fraction of sequences in which at least half of each motif appears in the top 16.
>
> Differences between architectures were estimated per matched pair. 95 % confidence intervals come from a crossed bootstrap (10,000 resamples) over seeds and sequences, and an exact sign-flip test over the 12 pairs was Holm-adjusted across methods. A second, independent training replicate was analysed identically.

**Results.**

> The model that failed the spacing rule still localized the motifs. Model B rejected only 19 % of incorrectly spaced negatives, yet its attributions placed 50–88 % of their top-16 positions on the two motifs (chance: 5–11 %). Under in-silico mutagenesis, 85 % of its positives had at least half of each motif in the top 16.
>
> Model C rejected 89 % of such negatives (+70 percentage points), but this improvement was not matched by localization. The mean gain across methods was 4.0 points (95 % CI 1.2–6.4) in one replicate and inconclusive in the other (3.6; −1.8 to 7.7). The direction depended on the method: saliency, Input×Gradient and mutagenesis favoured C by 11–14 points (12/12 pairs each), whereas Integrated Gradients with a uniform baseline favoured B by 12 points (11/12 pairs), and the remaining two methods did not separate the models.
>
> Within each architecture, runs with higher spacing accuracy did not localize better. A motif scanner with no knowledge of spacing achieved perfect localization.

**Discussion.**

> Ground-truth localization on a relational task measures whether an explanation finds the components of the rule, not whether the model implements the rule. A classifier can fail the relationship and still be explained "correctly", and a large gain in relational accuracy need not change localization at all. The architecture comparison of localization was also sensitive to training duration: early-stopped checkpoints had suggested the opposite ordering, because B's maps drift off the motifs as it overfits.
>
> Reverse-complement augmentation left localization essentially unchanged but raised forward/reverse explanation agreement from r ≈ 0.0 to 0.81 in the dilated model, which without augmentation classified reverse-complemented inputs at chance. Benchmarks of genomic attribution should therefore report relational-rule accuracy, localization and strand consistency as separate quantities, together with a model-free motif-scan baseline, rather than treating localization as evidence of mechanism.

## 7. Novelty assessment (honest)

- **Supported and, to our knowledge, not previously shown in this form.** On a matched-budget, matched-initialization pair of genomic CNNs, a 70-point difference in *relational* (spacing) accuracy produced at most a small and method-dependent difference in ground-truth localization. The sign of that difference depends on the attribution method.

  The underlying idea, that ground-truth localization cannot certify model reasoning, is established in the general XAI literature (e.g. the sanity-check, ROAR and "shortcut" lines of work). The contribution here is a controlled genomic demonstration with paired statistics, a free model-free baseline, and an explicit replicate.
- **Useful methodological finding.** The early-stopping confound reversed a localization conclusion. Method rankings and the "spread collapse" claim depend on the scoring mask. Both are cautions with direct consequences for this project's own earlier claims.
- **Not novel.** The strand-symmetry results (unaugmented models are not strand-equivariant; RC augmentation fixes it) replicate Steps 3–4 and known results in the genomics literature.

## 8. Limitations

1. **Three seeds per cell.** Seed-level tests cannot reach p < 0.25. The 12-pair tests treat the four length × augmentation strata as exchangeable conditions. Strata are reported separately.
2. **Replicate 2 is independent only for B.** C's checkpoints are bitwise identical across replicates.
3. **One benchmark (V2-B), one architecture family, one pair of receptive fields.** Receptive field and dilation are not separated (Step 6A-FixedEpoch §8).
4. **Localization uses a 60-sequence subset per length** for the common comparison. The full-set gradient-method results agree.
5. **"Both detected" thresholds** (≥ 4/8 and ≥ 1/8) were pre-specified but are conventions. The coverage values are given so other thresholds can be applied.
6. **Faithfulness was not measured in this step.** Localization, strand consistency and faithfulness are distinct, and only the first two are reported here.
7. **The randomization sanity check built into `xai.experiment` is excluded.** It rebuilds the model through `CNNConfig.from_dict`, which drops `dilations`, so for C it randomizes an undilated network. This is a pre-existing issue that also affected Step 6A; it is recorded in `attribution_summary.json` but not interpreted.
8. **B's GPU attributions are not bitwise reproducible.** IG maps vary by up to 2 × 10⁻³, and per-run P@16 varies by about 0.045 between independently trained replicates.

## 9. Reproducibility

```
mkdir -p "$WORK/strandxai/outputs/step_06a_matched_xai/logs"
sbatch scripts/step06a_matched_xai.sbatch                    # attribute 48 checkpoints + analyze + tests (~13 min)
python -m strandxai.step06a_matched_xai.cli figures          # redraw figures from the CSVs only
```

- **Code:** `src/strandxai/step06a_matched_xai/` (`attribute.py`, `scoring.py`, `analysis.py`, `figures.py`, `cli.py`).
- **Tests:** `tests/test_step06a_matched_xai.py`, 8 tests. They cover tie-breaking identical to `rank_order`, P@16 and legacy P@8 vs the reference implementation, mask size and RC alignment, controls, signed-saliency ≡ I×G, loader tags, and config completeness. In the job, 18/18 passed, including the existing XAI localization and model tests.
- **Environment:** `pytorch/2.10.0` module (ROCm 7.1, torch 2.10.0+rocm7.1), venv `$WORK/venvs/strandxai`, `DISABLE_ADDMM_CUDA_LT=1`.

---

This work was supported in part by Advanced Micro Devices, Inc. under the AMD University Program's AI & HPC Cluster.
