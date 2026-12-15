# Step 11C.2 — Independent statistical reproduction of the published CAGI5 results

**Date:** 2026-12-15 · **Branch:** `step11c2-statistical-reproduction` (from `step11c-archive-feasibility`, commit `c9567aa`)
**Target:** Table 1 of Seitz, McCandlish, Kinney & Koo, *Nat Mach Intell* **6**:701–713 (2024), DOI `10.1038/s42256-024-00851-5`.

**Scope executed.** Reproduction only. **No training, no inference, no new biological predictions, no experimental sequence generation.** No code from the deposit was executed — the authors' script was read as a *specification* and re-implemented. **No pickle was loaded** (90 present, 0 opened); every `.npy` read used `allow_pickle=False`. The existing verified archive was reused; **nothing was re-downloaded**. The manuscript was not modified. Compute ran under Slurm (job 612967, `mi2101x`, 4 tasks, 29 s, `-q alloc_malser_04012026_03312027`).

**Per instruction, this step stops at reproduction.** No hypothesis testing and no model-ranking analysis were performed.

---

## 0. Verdict

## PASS — all 12 of 12 cells reproduced exactly

| Criterion | Result |
|---|---|
| Cells matching the published value at 4 dp | **12 / 12** |
| Maximum absolute difference (4 dp) | **0.0000** |
| Maximum absolute difference (full precision) | **4.88 × 10⁻⁵** |
| Observations preserved | **15 / 15** |
| Provenance mismatches | **0** |

The residual of 4.88 × 10⁻⁵ is **exactly the expected rounding error**: the paper prints four decimals, so the bound is 5 × 10⁻⁵, and every one of the 12 reproduced means falls inside it and rounds to the published figure.

**This is not identical-by-construction.** The reproduced means carry full floating-point precision (e.g. Enformer/ISM = `0.449833885930`, published as `0.4498`) and were computed from 180 independently recalculated per-locus correlations. The published values were never used as inputs — only as a comparison target.

**No convention was adjusted to make anything match** (requirement 6). Every convention was fixed by reading the deposited specification *before* any comparison, and nothing was changed afterwards. The first full run produced the final numbers.

---

## 1. Provenance and numerical alignment

### 1.1 Pinned revision — and three of my own citations were wrong

Every earlier line reference was to an unpinned `main`. Now pinned:

| Item | Value |
|---|---|
| Repository | `github.com/evanseitz/squid-manuscript` |
| **Commit** | **`e3cbd567448a0db8cef0877702594d7d8c20484b`** (2024-03-05, *"added K-LASSO as surrogate method"*) |
| File | `examples/examples_CAGI5/d_outputs_analysis/calc_correlations.py` |
| **sha256** | `02e7ffa37e9be46ce5c26f584b7e1f14c05b8129f3b359e488c8075d79d0f68f` |

**The file is byte-identical at the Zenodo-era commit `90fcd221` (2023-12-05) and at HEAD**, so references are stable across both. This matters because HEAD postdates the archive (files dated 2023-09-28), and the K-LASSO change could have touched the analysis — it did not touch this file.

Verifying each cited line exposed **three errors in Steps 11B / 11C.1**, now corrected:

| Cited | Claimed | Actually at that line | Correct line |
|---|---|---|---|
| 296–299 | per-locus Pearson appends | `axs[2].set_xlabel(...)`, `plt.show()` | **301–304** |
| 301–304 | Spearman appends | *Pearson* appends | **307–310** |
| 538 | GE vs Ridge Wilcoxon | `print('')` | **540** |
| 74, 524, 525, 532, 533 | — | **correct as cited** | — |

### 1.2 The specification as deposited

| Convention | Source | Applied |
|---|---|---|
| `gauge = 'wildtype'` | line 73 | Per position, subtract the wild-type base's value from Saliency, SQUID-GE, SQUID-Ridge. **ISM is deliberately excluded** (lines 153–164) — it is already a wild-type-referenced delta |
| `sense = np.ones(15)` | line 94 | **No sign flips.** The per-locus `sense_L_*` vectors at lines 97–99, commented *"(arbitrary) sense flip required"*, sit behind `if 0:` and are **inactive** in the deposited revision |
| `L = last Pos − first Pos` | line 118 | **No `+1`** |
| Window | lines 135–151 | `attribution[locus_start : locus_start + L]` |
| Inclusion rule | lines 193, 255–263 | A position contributes only when three consecutive TSV rows share its `Pos`; otherwise skipped |
| Statistic | lines 301–304 | Pearson over flattened (position, alt-base) vectors |

That ISM is left un-gauged is not an oversight on my part — it is what the branch does, and reproducing the published ISM column exactly confirms the reading.

### 1.3 Alignment verified — zero mismatches

Three independent sources of the wild-type base were cross-checked:

| Check | Rows | Mismatches |
|---|---|---|
| TSV `Ref` column vs one-hot/`locus_wt` argmax | **45 / 45** model × locus | **0** |
| h5 one-hot vs `locus_wt` string (GOPHER) | 30 | **0** |

| Quantity | Value |
|---|---|
| Per-locus correlations computed | **180** (4 methods × 3 models × 15 loci) |
| TSV variant rows available, per model | 18,330 |
| Variants used, per model | **18,285** |
| Variants excluded by the published inclusion rule | **45 (0.25 %)** |
| Positions skipped as incomplete, per model | 51 |
| SQUID-GE source file | `logo_additive.csv` ×30, `mavenn_additive.csv` ×15 |

---

## 2. The reproducibility table — all 12 cells

| Model | Method | Published | Reproduced (n=15) | \|Δ\| | Full precision | Δ (full) |
|---|---|---|---|---|---|---|
| Basenji-32 | Saliency | 0.2727 | **0.2727** | 0.0000 | 0.272738189452 | +3.82e−05 |
| Basenji-32 | ISM | 0.3575 | **0.3575** | 0.0000 | 0.357533869813 | +3.39e−05 |
| Basenji-32 | SQUID-Ridge | 0.3700 | **0.3700** | 0.0000 | 0.369994121177 | −5.88e−06 |
| Basenji-32 | SQUID-GE | 0.4036 | **0.4036** | 0.0000 | 0.403596116484 | −3.88e−06 |
| ResidualBind-32 | Saliency | 0.2846 | **0.2846** | 0.0000 | 0.284566097108 | −3.39e−05 |
| ResidualBind-32 | ISM | 0.3388 | **0.3388** | 0.0000 | 0.338814616095 | +1.46e−05 |
| ResidualBind-32 | SQUID-Ridge | 0.3567 | **0.3567** | 0.0000 | 0.356719122238 | +1.91e−05 |
| ResidualBind-32 | SQUID-GE | 0.3912 | **0.3912** | 0.0000 | 0.391208654698 | +8.65e−06 |
| Enformer | Saliency | 0.2977 | **0.2977** | 0.0000 | 0.297651191953 | −4.88e−05 |
| Enformer | ISM | 0.4498 | **0.4498** | 0.0000 | 0.449833885930 | +3.39e−05 |
| Enformer | SQUID-Ridge | 0.4486 | **0.4486** | 0.0000 | 0.448640529752 | +4.05e−05 |
| Enformer | SQUID-GE | 0.4801 | **0.4801** | 0.0000 | 0.480125334468 | +2.53e−05 |

Every cell: n = 15 observations, 14 distinct elements. Full table with all 17 columns in `results/step_11c2_statistical_reproduction/reproducibility_table.csv`.

---

## 3. Dispersion — recovered for the first time

The paper reports no standard deviation, standard error or interval for any Table 1 cell. The per-locus values now exist, so dispersion follows directly. **Descriptive only; no test is performed.**

| Model | Method | Mean | **SD** | Min locus r | Max locus r |
|---|---|---|---|---|---|
| Basenji-32 | Saliency | 0.2727 | 0.1392 | 0.0480 | 0.4777 |
| Basenji-32 | ISM | 0.3575 | 0.1664 | 0.1356 | 0.6501 |
| Basenji-32 | SQUID-Ridge | 0.3700 | 0.1571 | 0.1597 | 0.6436 |
| Basenji-32 | SQUID-GE | 0.4036 | 0.1639 | 0.1742 | 0.6510 |
| ResidualBind-32 | Saliency | 0.2846 | 0.1188 | 0.0663 | 0.5198 |
| ResidualBind-32 | ISM | 0.3388 | 0.1617 | 0.1209 | 0.6059 |
| ResidualBind-32 | SQUID-Ridge | 0.3567 | 0.1606 | 0.1395 | 0.6151 |
| ResidualBind-32 | SQUID-GE | 0.3912 | 0.1637 | 0.1493 | 0.6551 |
| Enformer | Saliency | 0.2977 | 0.1852 | **−0.1391** | 0.5679 |
| Enformer | ISM | 0.4498 | 0.2253 | **−0.1275** | 0.7164 |
| Enformer | SQUID-Ridge | 0.4486 | 0.2229 | **−0.1390** | 0.7140 |
| Enformer | SQUID-GE | 0.4801 | 0.2235 | **−0.1208** | 0.7381 |

Two observations, both descriptive:

**Between-locus SD (0.119–0.225) is several times larger than the between-method differences the paper tests** (GE−Ridge = 0.0345, GE−ISM = 0.0303). That does not make those differences non-significant — the published tests are *paired*, and pairing removes exactly this locus-to-locus variation. It does mean the raw spread behind each Table 1 cell is large, and that reporting a bare mean conceals it.

**Enformer produces negative correlations at one or more loci under all four methods** (−0.12 to −0.14). Under Enformer every method has a locus where attributions are anti-correlated with measured effects. These values are inside the published mean; no reader of Table 1 could see them.

---

## 4. The 14 distinct elements, handled separately

Per requirement, the reproduction preserves all **15** observations (that is the published definition). The independence-aware variant is reported **separately and is not the reproduction**: collapsing `TERT-HEK293T` and `TERT-GBM` to one element by averaging gives a mean over 14 elements.

| Model | Method | Mean (n=15, published) | Mean (14 elements) | Δ |
|---|---|---|---|---|
| Basenji-32 | Saliency | 0.2727 | 0.2628 | −0.0099 |
| Basenji-32 | ISM | 0.3575 | 0.3391 | **−0.0184** |
| Basenji-32 | SQUID-Ridge | 0.3700 | 0.3527 | −0.0173 |
| Basenji-32 | SQUID-GE | 0.4036 | 0.3883 | −0.0153 |
| ResidualBind-32 | Saliency | 0.2846 | 0.2843 | −0.0003 |
| ResidualBind-32 | ISM | 0.3388 | 0.3259 | −0.0129 |
| ResidualBind-32 | SQUID-Ridge | 0.3567 | 0.3415 | −0.0152 |
| ResidualBind-32 | SQUID-GE | 0.3912 | 0.3787 | −0.0125 |
| Enformer | Saliency | 0.2977 | 0.2873 | −0.0104 |
| Enformer | ISM | 0.4498 | 0.4358 | −0.0140 |
| Enformer | SQUID-Ridge | 0.4486 | 0.4344 | −0.0142 |
| Enformer | SQUID-GE | 0.4801 | 0.4677 | −0.0124 |

**All 12 shift downward**, by 0.0003 to 0.0184. The duplicated TERT observation is above-average for its cell in nearly every case, so counting it twice raises every published figure slightly.

For scale: the largest shift (**0.0184**) is **larger than the ISM-vs-Ridge gaps that define the cross-model rank inversion** (0.0012, 0.0125, 0.0179) and comparable to differences the paper resolves as significant (0.0303, 0.0345). This is an observation about magnitude, **not a test** — whether any ranking changes under element-level aggregation is a Step 11C.3 question and is deliberately not answered here.

---

## 5. Discrepancies, missing data, unresolved assumptions

### 5.1 Discrepancies

**There are none at 4 dp.** The only numerical differences are sub-rounding residuals ≤ 4.88 × 10⁻⁵, fully explained by the paper printing four decimals. No cell required explanation beyond rounding.

### 5.2 Missing data

1. **The Enformer wild-type reference is absent from the public repository.** Enformer operates in a 393,216-bp coordinate space and the specification loads `CAGI5_onehots_centered_393216.h5`; **only the 2,048-bp file is published.** Without a substitute, the Enformer column could not be reproduced at all.
2. **45 of 18,330 variants (0.25 %) are excluded per model** by the published inclusion rule (positions lacking three consecutive rows). This is the published method, applied unchanged.
3. **The authors' own printed values remain unrecoverable** — they were never written to disk. Agreement here is between our recomputation and the *printed table*, not between two saved artefacts.

### 5.3 Unresolved assumptions

1. **`locus_wt` substituted for the missing Enformer h5.** I used the `locus_wt` sequence column of `CAGI5-ENFORMER_positions.csv` as the wild-type reference. This is **validated, not assumed**: on the 30 GOPHER rows where both exist, h5 and `locus_wt` agree with **0 mismatches**, and the TSV `Ref` column agrees with both across all 45 rows. The Enformer column reproduces exactly, which is further corroboration. It remains a substitution, and it is flagged rather than buried.
2. **The dormant `sense` flips.** The deposited revision applies none. Whether the published figures were generated from this revision or from one with flips active cannot be determined from the deposit — though exact agreement across all 12 cells is strong evidence for the revision as deposited.
3. **The `Confidence` column is unused.** The published method ignores it; 3,646 of 18,330 variants carry confidence exactly 0. A sensitivity analysis is possible but would depart from the published definition, so it was not run.
4. **Equal weighting across loci** despite per-locus variant counts varying 3.1× (564–1,773). Published method, applied unchanged.
5. **ISM is not gauge-adjusted.** Taken from the specification; exact reproduction of all three ISM cells supports the reading.

---

## 6. What this establishes

The Step 11C.1 conditional is now **discharged**. That report said GO *conditional on a recomputation step that had not been validated*, and warned that if recomputation failed, every downstream GO would weaken. **It did not fail.** The deposited archive plus the public repo are demonstrably sufficient to regenerate the paper's headline table exactly.

Three things now exist that did not before:

1. **180 per-locus correlations** — preserved in `per_locus_correlations.csv` for subsequent independent analysis (requirement 7). This is the quantity that exists nowhere in the published record, in the deposit, or in the supplementary (where it appears only as a plot).
2. **Dispersion for all 12 cells** — SD, min and max, none of which the paper reports.
3. **A quantified element-level aggregation** showing all 12 published values shift down by up to 0.0184 when the duplicated element is collapsed.

**Deliberately not done, per instruction:** no hypothesis testing, no re-running of the five Wilcoxon tests, no Pearson-vs-Spearman comparison, no analysis of the method × model ranking disagreement, no multiplicity correction. Those are Step 11C.3. Nothing in this report should be read as a statistical claim about any ranking.

---

## 7. Reproduction record

| Item | Value |
|---|---|
| Archive | `examples_CAGI5.zip`, MD5 `34ff0b87cf93a9de654be6451602392a` — **re-verified inside the job before use** |
| Re-downloaded | **No** — existing Step 11C.1 archive reused |
| Extracted | data files only; **0 pickles extracted**, 0 loaded |
| Slurm job | 612967, `mi2101x`, `-N 1 -n 4 -t 02:00:00`, `-q alloc_malser_04012026_03312027` |
| Runtime | **29 s**, exit 0 |
| Implementation | `src/strandxai/step11c2/reproduce.py` (re-implementation), `analyze.py` (comparison) |
| Job script | `scripts/step11c2_reproduce.sbatch` |
| Input checksums | `results/step_11c2_statistical_reproduction/input_asset_checksums.txt` (18 files) |
| Outputs | `per_locus_correlations.csv` (180), `provenance_checks.csv` (45), `reproducibility_table.csv` (12 × 17), `reproduction_summary.json` |
| Large data | kept in `$WORK`; **not committed** |

---

This work was supported in part by Advanced Micro Devices, Inc. under the AMD University Program's AI & HPC Cluster.
