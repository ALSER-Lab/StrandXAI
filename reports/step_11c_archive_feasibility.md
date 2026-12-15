# Step 11C.1 — External benchmark data availability and statistical reproducibility audit

**Date:** 2026-12-15 · **Branch:** `step11c-archive-feasibility` (from `step11b-reproducibility-assessment`, commit `f214890`)
**Subject:** Seitz, McCandlish, Kinney & Koo, *Nat Mach Intell* **6**:701–713 (2024), DOI `10.1038/s42256-024-00851-5` — the SQUID paper.

**Scope actually executed.** Archive inventory, metadata, existing numerical summaries and statistical feasibility. **No code from the downloaded archive was executed. No model training or inference. No biological sequence processing. No new predictions. No clinical data.** The manuscript (`docs/paper_claims.md`, `docs/manuscript_outline.md`) was not modified. The downloaded archive is **not committed** — it lives in `$WORK/strandxai/step11c/archive/`.

**Deliverables:** `results/step_11c_archive_feasibility/{archive_manifest.csv, statistical_outputs_inventory.csv, availability_matrix.csv, feasibility_summary.json}`.

---

> **Update (2026-12-15, Step 11C.2).** The recomputation this report made every GO conditional on **has now been run and passed**: all 12 published means reproduce exactly (max \|Δ\| = 0.0000 at 4 dp). Two corrections follow from it — the Enformer wild-type file `CAGI5_onehots_centered_393216.h5` is **absent from the public repo** (A1's "missing: none" was wrong; a validated substitute exists), and three line references cited here were off (296-299 -> 301-304, 301-304 -> 307-310, 538 -> 540). See `reports/step_11c2_statistical_reproduction.md`.

## 0. Headline

## GO — conditional on a recomputation step

The archive contains a **complete, perfectly balanced 4-method × 3-model × 15-locus set of per-locus attribution maps: 180/180, zero missing cells**, and the CAGI5 measured variant effects are in the public GitHub repo. Every statistical question in the brief becomes answerable.

**But not by reading numbers off a file.** The deposit stores **no correlation, no p-value, no summary statistic — zero, anywhere.** Table 1 cannot be reproduced by lookup; it must be **recomputed** from the deposited maps. That recomputation is deterministic and needs no DNN inference, but it is real work and it is Step 11C.2, not this step.

So the honest classification is: **GO on data sufficiency, with recomputation as a precondition that has not yet been validated.**

---

## 1. Corrections to Step 11B — all five verified independently

The review was right on all five points, and **three of them were errors in my Step 11B report**. All are now corrected in `reports/step_11b_reproducibility_assessment.md`, each marked and with the withdrawn claim struck rather than silently deleted.

| # | Correction | Verdict | Evidence |
|---|---|---|---|
| 1 | Ridge-vs-ISM test exists in the authors' code | **Confirmed** | `calc_correlations.py:524` — `stats.wilcoxon(ADD_diff_ISM_L, alternative='greater')` |
| 2 | Significance of the 0.0012 difference is unknown | **Confirmed — my §2.2 heading was an overclaim, withdrawn** | See §1.2 |
| 3 | Published supplementary is available | **Confirmed** | `evanseitz.com/uploads/squid_suppl.pdf`, HTTP 200, 1.53 MB, 5 pages, PDF 1.6 |
| 4 | 15 observations = 14 distinct elements | **Confirmed, and stronger than stated** | See §1.4 |
| 5 | A failed DOI retrieval does not establish a broken DOI | **Confirmed — I was wrong** | See §1.5 |

### 1.1 The Ridge-vs-ISM test was computed but not reported

The authors' public analysis script computes **five** paired Wilcoxon tests per model:

| Code variable | Comparison | Line | Published in Table 1? |
|---|---|---|---|
| `ADD_diff_ISM` | SQUID-GE − ISM | 532 | yes (star band) |
| `ADD_diff_SAL` | SQUID-GE − Saliency | 533 | yes (star band) |
| `ADD_diff_ADD_L` | SQUID-GE − SQUID-Ridge | 538 | yes (star band) |
| **`ADD_diff_ISM_L`** | **SQUID-Ridge − ISM** | **524** | **not reported** |
| **`ADD_diff_SAL_L`** | **SQUID-Ridge − Saliency** | **525** | **not reported** |

**Five computed, three reported.** My Step 11B wording ("the untested 9 include the pair that inverts") implied the comparison was never made. It was made. The accurate, observable finding is that **two computed tests do not appear in the paper** — a more precise statement than the one I originally recorded, and one only inspection of the code could have produced.

> **Correction (2026-12-15, Step 11C.2).** Earlier wording in Steps 11B and 11C.1 described these results as "withheld" and as "selective reporting". **Both assert intent, which is not supported by any evidence available to me and is withdrawn.** What is observable is only that the code computes five tests and the paper reports three. Reasons for that difference are not recoverable from code or deposit, and none is claimed. Routine explanations — scope, length limits, reviewer-driven edits — are at least as consistent with the evidence.

ISM vs Saliency is the only within-model pair neither computed nor published.

Two further details matter. The tests are coded `alternative='greater'` on (Ridge − ISM), i.e. one-sided *in the direction favouring the surrogate*; for Enformer, where ISM is numerically ahead, that as-coded test is uninformative. And every p-value is `print()`ed, never written to disk — so **the authors' own values are permanently unrecoverable from the deposit.** Anything we obtain is our recomputation, not theirs.

### 1.2 The 0.0012 margin: unknown, not null — correction accepted

Step 11B §2.2 was headed *"The 0.0012 margin cannot be distinguished from zero, and the table proves why."* **That is an overclaim and is withdrawn.**

The body of that section already supplied the refutation of its own heading. Enformer GE−ISM = **+0.0303 → \*\***, while ResBind GE−Ridge = **+0.0345 → \***: a *larger* mean gap with *weaker* evidence. Since mean gap and evidential strength are not monotonically related in this table, the "29× smaller than the smallest resolved gap" heuristic bounds nothing. Without the 15 paired differences, the significance of 0.0012 is **undetermined — neither significant nor null.** The corrected report now says exactly that, and §7 condition 3 now forbids calling it null as explicitly as it forbids calling it significant.

### 1.3 The published supplementary is available, and the numbering differs by version

Retrieved from the corresponding author's site: 5 pages, containing **Supplementary Table 1** (TF consensus sequences — metadata) and **Supplementary Figures 1–3**. The published Supplementary **Figure 1** is the per-locus figure; the preprint places the same content at Supplementary **Figure 5**. Step 11B's version-mismatch finding is confirmed, and its claim that the supplementary was reachable only via the preprint is corrected.

**The central negative finding survives unchanged:** the published supplementary contains **zero decimal performance values**. The per-locus data behind Table 1 exists there only as plot geometry. Its caption, verbatim: *"Performance of attribution methods at predicting variant effects at individual loci. Pearson correlation scores for each of the 15 disease-associated loci assayed in CAGI5, computed for the attribution methods and DNNs listed in Table 1."*

### 1.4 Fourteen distinct elements — and the dependence is far stronger than "repeated across contexts"

The locus list contains both `TERT-HEK293T` and `TERT-GBM`. Verified from the authors' own deposited files:

| Property | Finding |
|---|---|
| Variant key set (chrom/pos/ref/alt) | **Identical**, all 771 |
| Unique positions / window | 257 / 258 bp — identical |
| Measured effect values | Differ (only 7/771 equal) |
| **Measured-effect vectors** | **Pearson r = 0.7629** |
| **ISM attribution maps** | **Bitwise identical — all three models** |
| Saliency maps | r = 1.0000 |
| SQUID-Ridge maps | r = 0.9899 – 0.9927 |
| Any other locus pair sharing a position | **None** |

So the two TERT observations do not merely come from one element: **their predictor vectors are essentially the same vector**, and they differ only in the measured ground truth. This is consistent with the design — GOPHER `class_idx` is `NaN` for both rows, and the ENFORMER model is the cell-type-**agnostic** DNASE head — so it is an observation about the evaluation, not an allegation of error.

The statistical consequence stands regardless of intent: a paired Wilcoxon over n = 15 counts one near-duplicate pair as two independent observations. **Effective n ≤ 14**, and all nine published tests are affected.

### 1.5 The Zenodo DOIs resolve — my claim was a method error

Step 11B stated that two of four cited Zenodo DOIs do not resolve. **That was wrong. All four resolve.**

| DOI | Resolves to |
|---|---|
| `10.5281/zenodo.10047747` | `zenodo.org/records/10266248` |
| `10.5281/zenodo.11060671` | `zenodo.org/records/11060672` |
| `10.5281/zenodo.10047748` | `zenodo.org/records/10047748` |
| `10.5281/zenodo.10266248` | resolves |

The two I reported as broken are **concept DOIs**, which resolve to the latest version of a record and whose numeric part is deliberately *not* a record ID. I queried them against `/api/records/<id>`, which fails by construction. The generalisable lesson, and the reason the correction was warranted: **a single failed retrieval method is not evidence of a broken resource**, and Step 11B should not have asserted a defect in someone else's deposit from one failed lookup. The claim is withdrawn, not softened.

Note the useful by-product: `10047747` resolves to record **10266248**, a *newer* version than the `10047748` cited in Step 11B.

---

## 2. The archive

Downloaded with explicit permission; **not committed to git.**

| Property | Value |
|---|---|
| Source | `https://zenodo.org/records/10266248` (concept DOI `10.5281/zenodo.10047747`), MIT licence |
| File | `examples_CAGI5.zip` |
| Bytes | 502,881,712 (502.9 MB — matches the manifest) |
| **MD5 expected** | `34ff0b87cf93a9de654be6451602392a` |
| **MD5 actual** | `34ff0b87cf93a9de654be6451602392a` — **verified against the official Zenodo manifest** |
| Uncompressed | 1,299,581,804 B (1.30 GB), 1,247 entries |
| Real files (excl. `__MACOSX`, dirs) | 1,108 |
| Disk check before extraction | 556 GB free on `$WORK` — ample, though the project share is **92 % full** |
| Local path | `$WORK/strandxai/step11c/archive/` |

The identical file (same MD5) is in record `10047748`, so the two records agree on this archive.

### 2.1 What is inside

| Category | Files | Note |
|---|---|---|
| **Attribution maps** | **270** | = **180 unique** method × model × locus (ISM and Saliency stored as both `.npy` and `.csv`) |
| Figures (`.png`/`.pdf`) | 540 | ~49 % of all files |
| Surrogate models (`.pkl`/`.pickle`) | 90 | **Not loaded** — unpickling executes arbitrary code |
| `mave_preds_unwrapped.csv.gz` | 45 | in-silico MAVE predictions, 264 MB |
| `mavenn_model.h5` / `ridge_coef.npy` | 45 / 45 | surrogate parameters |
| Metadata / OS cruft / other | 48 / 22 / 3 | includes 22 `.DS_Store` |
| **Precomputed statistics** | **0** | — |

Directory shape: `examples_CAGI5/c_surrogate_outputs/model_{Basenji32_GELU_single, ResidualBind32_Exp_single, ENFORMER_agnostic_DNASE}/SQUID_CAGI5-{GOPHER,ENFORMER}_intra_mut0/rank{0..14}_seq{0..14}/`.

### 2.2 Coverage is complete

| Model | rank dirs | Saliency | ISM | SQUID-Ridge | SQUID-GE |
|---|---|---|---|---|---|
| `model_Basenji32_GELU_single` | 15 | 15/15 | 15/15 | 15/15 | 15/15 |
| `model_ResidualBind32_Exp_single` | 15 | 15/15 | 15/15 | 15/15 | 15/15 |
| `model_ENFORMER_agnostic_DNASE` | 15 | 15/15 | 15/15 | 15/15 | 15/15 |

**No missing values and no incomplete observations.** Arrays verified readable with `allow_pickle=False`: shape `(2048, 4)`, all finite — ISM `float64`, Saliency `float32`, Ridge/GE as CSV with `A,C,G,T` columns over 2,048 rows (the padded model input window; the locus region is sliced using the recognition-site table).

### 2.3 Ground truth is not in the archive — it is in the repo

`combined_<locus>.tsv` × 15, in `examples/examples_CAGI5/a_model_assets/CAGI5_info/saturation_scores/`: **18,330 measured variants** with `Chrom, Pos, Ref, Alt, Value, Confidence`.

Two things worth recording. There **is** a per-variant uncertainty estimate — the `Confidence [0-1]` column — and **3,646 of 18,330 variants (19.9 %) carry confidence exactly 0**, reaching 32 % for `MYCrs6983267`. And per-locus variant counts vary **3.1×** (HBB 564 → MSMB 1773) while Table 1 weights every locus equally.

---

## 3. What was saved, and what was only printed

This is the core of the audit. Full detail in `statistical_outputs_inventory.csv` (19 rows).

Across all 143 scripts in the repo: **78 `plt.savefig` calls, 76 numeric-save calls, 12 Wilcoxon calls, 46 Mann-Whitney calls.** The 76 numeric saves look reassuring and are not — they persist **attribution maps, i.e. the *inputs* to the statistics.** Exactly one saved artifact repo-wide has a statistics-like name (`PWM_pvalues_*.npy`, a different analysis).

For the Table 1 pipeline specifically, `calc_correlations.py` has **zero numeric saves and nine p-value prints**:

| Quantity | Persisted? | How exposed |
|---|---|---|
| Per-locus Pearson r (4 methods) | **No** | Python lists; the only `print` is disabled behind `if 0:` |
| Per-locus Spearman ρ | **No** | **gated off** by `spearman = False` (line 74) |
| The 12 Table 1 means | **No** | stdout only |
| All 5 Wilcoxon p-values | **No** | stdout only |
| Per-locus difference vectors | **No** | a pandas DataFrame built for a figure, never written |
| `pearson_barplots_<model>.pdf` | **Yes** | **the only persisted output of the entire pipeline — a figure** |

The per-locus Pearson values are not merely unsaved; **their print statement is switched off.** Running the script as deposited reproduces the means and the p-values on the terminal and nothing else.

---

## 4. The research question

> *Saliency favours ResidualBind-32, whereas the other three methods favour Basenji-32. Do the published numerical outputs support a statistically defensible comparison of these model rankings?*

The pattern is real in the published means:

| Method | Basenji-32 | ResidualBind-32 | ResBind − Basenji | Favours |
|---|---|---|---|---|
| Saliency | 0.2727 | 0.2846 | **+0.0119** | **ResidualBind-32** |
| ISM | 0.3575 | 0.3388 | −0.0187 | Basenji-32 |
| SQUID-Ridge | 0.3700 | 0.3567 | −0.0133 | Basenji-32 |
| SQUID-GE | 0.4036 | 0.3912 | −0.0124 | Basenji-32 |

Saliency disagrees with all three others; the method × model interaction is **+0.0267**.

**From published aggregates: NO.** Table 1 gives 8 means and **zero degrees of freedom**, and the paper performs **no cross-model test of any kind** — all 9 reported tests are within-model, between-method. The ranking disagreement is a description of four pairs of means, nothing more.

**After recomputation: YES, and the design is unusually clean.** Both models are evaluated on the **same 15 loci with identical per-locus window lengths** and the same ground truth, so a paired test of the interaction is valid rather than approximate.

**Do not expect this to reach significance, and do not treat failure as absence.** With ≤ 14 independent elements and an interaction of ~0.027 r, power is low. A practical-equivalence margin should be pre-specified before the test is run — the same discipline Step 6A-XAI applied — and a null result reported as inconclusive, not as evidence of no interaction. **I am not predicting the outcome.**

---

## 5. Feasibility decisions

Full matrix with required/available/paths/missing/effective-n/limitations in `availability_matrix.csv`. Summary:

| ID | Analysis | Decision |
|---|---|---|
| A1 | Reproduce Table 1 (12 means) | **GO** (recompute) |
| A2 | Per-locus correlations **with dispersion** | **GO** |
| A3 | Recover the 2 computed-but-unpublished Wilcoxon tests | **GO** |
| A4 | Test the 0.0012 ISM-vs-Ridge inversion (Enformer) | **GO** (low power) |
| A5 | **Method × model interaction — the research question** | **GO** (low power) |
| A6 | **Cross-metric: Pearson vs Spearman** | **GO** |
| A7 | Cross-metric using the paper's *attribution-variation* metric | **NO-GO** |
| A8 | Correct the TERT pseudo-replication | **GO** |
| A9 | Multiplicity-corrected two-sided re-analysis of all pairs | **GO** |
| A10 | Read per-locus values off published material | **NO-GO** |

**A6 deserves emphasis.** Spearman is implemented in the authors' own code and disabled by a single flag. Recomputing both metrics on an identical evaluation population gives a **genuine cross-metric ranking comparison** — the thing Step 11B concluded was impossible from published material, and the closest external analogue to StrandXAI's own P@8 → P@16 metric swap. It is our analysis, not a published result, and must always be labelled as such.

**A7 is a hard NO-GO.** The "attribution variation" metric is never applied to CAGI5; it belongs to the AP-1/TFChIP experiments. It cannot be combined with Table 1 — different sequences, different task, different population.

**A10 is a hard NO-GO.** The per-locus values exist only as plot geometry. Digitising them would fabricate precision.

---

## 6. Limitations and unresolved questions

**Reported honestly as unresolved — not as findings.**

1. **Recomputation is not yet validated.** Whether our recomputed means reproduce the published 4-dp values has **not been tested**. The gauge convention (`gauge = 'wildtype'`) and the exact variant-to-position mapping must be matched first. **If they do not agree, every GO above weakens**, and that is the first task of 11C.2.
2. **The authors' own p-values are gone.** Never written to disk. We can recompute, never recover.
3. **Effective n ≤ 14**, and the dependent pair is near-duplicate on the predictor side (§1.4).
4. **Power is the binding constraint** on A4 and A5. Absence of evidence will not be evidence of absence.
5. **Unequal per-locus sample sizes** (564–1773 variants) are given equal weight in Table 1; a weighted sensitivity analysis is available but would diverge from the published method.
6. **19.9 % of variants carry confidence 0.** The published analysis appears not to filter on this; a sensitivity analysis is possible and would, again, diverge from the published method.
7. **Why ENFORMER yields bitwise-identical TERT maps despite differing `class_idx`** (HEK293 vs glioblastoma) is consistent with the agnostic DNASE head but **not confirmed from documentation**.
8. **Whether the Version-of-Record supplementary differs** from the author-site PDF is still unknown; the VOR is paywalled and the PMC copy is bot-gated.
9. **Pickles were not opened.** 90 `.pkl`/`.pickle` files were inventoried by name only; unpickling executes arbitrary code.

---

## 7. Executive summary

**1. What exactly is inside the archive?**
1,108 files, 1.30 GB uncompressed, MD5-verified. **270 attribution-map files = 180 unique method × model × locus combinations**, covering Saliency, ISM, SQUID-Ridge and SQUID-GE across Basenji-32, ResidualBind-32 and Enformer on 15 CAGI5 loci. Also 540 figures, 45 gzipped MAVE prediction sets, 90 pickled surrogate models (not opened). **Zero precomputed statistics.** Roughly half the archive by file count is images.

**2. Are exact per-region statistics available?**
**No — and they do not exist anywhere.** Not in the archive, not in the paper, not in the supplementary, not in the repo. The per-locus correlations live in Python lists whose print statement is disabled, and the only persisted output of the Table 1 pipeline is a bar-plot PDF. They are, however, **exactly recomputable** from the deposited maps plus the repo's 15 ground-truth TSVs.

**3. Can we independently reproduce Table 1?**
**Yes in principle, by recomputation, with no DNN inference — but this is not yet demonstrated.** All inputs are present and complete. Agreement with the published 4-dp means is the validation criterion and the first task of 11C.2. I am not claiming reproduction until it runs.

**4. Can we statistically evaluate ranking disagreement?**
**Not from published aggregates** — 8 means, zero degrees of freedom, and the paper contains no cross-model test at all. **Yes after recomputation**, on an unusually clean fully-paired design (same loci, same windows, same ground truth). **Expect low power**: effective n ≤ 14 against an interaction of ~0.027 r.

**5. What additional evidence is missing?**
The authors' own p-values (unrecoverable); any published per-locus table (exists only as a plot); dispersion on any Table 1 cell; the two computed-but-unpublished Wilcoxon results; a cross-model test of any kind; and the attribution-variation metric on CAGI5 (never computed there).

**6. Can this strengthen StrandXAI's external validity?**
**Yes — more than Step 11B concluded, and for a better reason.** Step 11B could offer only descriptive ranking instability. Three stronger things are now available: (a) a **cross-metric** Pearson-vs-Spearman comparison on an identical population, the closest external analogue to our own P@8 → P@16 result, from a second metric the authors implemented and disabled; (b) a documented case of **five tests computed and three published**, which is evidence about reporting practice rather than about any one number; (c) a **quantified pseudo-replication** finding (effective n ≤ 14, near-duplicate predictor vectors) affecting all nine published tests.

Three constraints remain non-negotiable. It is a **method paper, not a benchmark**. Any value we produce is **our recomputation**, never a published result. And the 0.0012 inversion is of **undetermined** significance — not null.

**7. What should Step 11C.2 investigate?**
In order:
1. **Validate the recomputation first.** Reproduce the 12 Table 1 means to 4 dp. Everything downstream is contingent on this, and it may fail.
2. Recover the 15 per-locus values per method × model, **with dispersion** (A2).
3. Re-run all 18 within-model pairs **two-sided, Holm-corrected**, including the two computed but not reported (A3, A9).
4. Test the research question — the method × model interaction — with a **pre-specified equivalence margin** (A5), and the 0.0012 inversion likewise (A4).
5. Run the **Pearson vs Spearman** cross-metric comparison (A6).
6. Report everything at **effective n = 14**, with n = 15 as a sensitivity analysis (A8).
7. Sensitivity analyses: confidence-0 variants, unequal per-locus weighting.

Steps 2–7 need **no further downloads**; the 503 MB already verified is sufficient. `examples_GOPHER.zip` (12.2 GB) would be required only for A7, which is NO-GO on other grounds and should **not** be downloaded.

---

This work was supported in part by Advanced Micro Devices, Inc. under the AMD University Program's AI & HPC Cluster.
