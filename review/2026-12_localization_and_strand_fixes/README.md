# Review, December 2026: localization scoring and strand fixes

Checks of the paper draft against `results/` at `2c08e4c`, one scoring fix in `src/`, and new experiments on the
V2-B relational task. All numbers here come from CPU reruns of the committed code. Treat them as checks at
seed-noise level: cluster GPU runs remain the reference.

| Section | What | Changes the paper? |
|---|---|---|
| 1 | Localization on V2-B was scored against motif A only (k=8), not both motifs (k=16). Fixed in `src/strandxai/xai/experiment.py` | Yes: §2.2, §3.3, Fig. 6, probably §3.4 |
| 2 | Four strand fixes compared, including a strand-symmetric-by-design model | New table/panel for §3.3 |
| 3 | Test-time RC averaging and dinucleotide-shuffled references | One sentence or table row each |
| 4 | Smaller reporting points | Wording |

![strand fix comparison](figures/strand_fix_comparison.png)

---

## 1. Localization scoring fix

**Problem.** §2.2, §3.3 and Fig. 6 describe localization as precision@16 against the combined evidence mask (motif A +
motif B). `xai/experiment.py` scored against `attribution_mask(record)`, the record's primary span. For V2-B that is
motif A only (8 bp), with `top_k: 8` from `configs/xai_step05.json`. A map that finds motif B was scored as a miss.
Evidence: precision equals recall on every row of `step_05/` and `step_06a/xai_localization.csv`, which only happens
when k equals the mask size. Recomputing with motif A and k=8 reproduces the committed numbers to 4 decimals.
The Step 5 quality-control ladder (`step05/pipeline.py::_evidence_masks`) already used the combined mask.

**Fix** (`src/strandxai/xai/experiment.py`):
- `localization_mask(record)` returns `synthetic_v2.evidence_mask(record)` (both motifs) for V2-B records, and
  `attribution_mask(record)` unchanged for every other benchmark.
- `localization_k(record, mask, top_k)` uses k = evidence size (16) for V2-B positives, so precision@k still equals
  recall@k. All other data keeps `top_k`.
- The random-ranking reference uses 16 evidence positions and k=16 for V2-B.
- The arrays also save `evidence_mask`. `motif_mask` is unchanged, so faithfulness and the report figures behave as before.
- Real-read records (Step 7) are tagged `benchmark: v2b`, so Step 7 localization now also scores both motifs with k=16.
  That matches the `top_k: 16` in `configs/real_reads_step07.json`.
- Single-motif data (v1, v2a) gives identical results.
- Tests: `tests/test_xai_localization_mask.py`. The fixed pipeline, run on a local 6A checkpoint, matches the
  independent rescoring script exactly (saliency 0.5175, IG-zero 0.6600 on `L150_standard_seed0`).

**Effect** (6A rerun, 6 methods, forward maps, mean over 12 checkpoints; `results/standard_loc_both_masks_6a_*.csv`):

| | 25 bp (B) motif A@8 | 25 bp (B) both@16 | 71 bp (C) motif A@8 | 71 bp (C) both@16 |
|---|---|---|---|---|
| Mean over methods | 0.356 | 0.701 | 0.333 | 0.636 |
| Spread (max − min) | 0.342 | 0.154 | 0.103 | 0.163 |

Method order changes too. For C, IG-uniform drops from third to last. The §3.3 claim "localization spread falls
from 0.2969 to 0.0874" does not hold under the combined mask.

**Still to do (needs the cluster arrays):** regenerate the localization outputs of Steps 5, 6A and 7.
`results/` in this repo still holds the old scoring. To rescore without recomputing attributions, run
`scripts/loc_both_masks.py <v2b data dir> <out.csv> <arrays>.npz...` on the saved arrays. ISM covers a 60-sequence
subset stored without its own ids, so that script skips it, while the fixed pipeline scores it. Also note the Step 5
quality ladder pairs the combined mask with `top_k` (8). Consider k=16 there too.

---

## 2. Four strand fixes compared

All four use the same 6A backbones (163,841 parameters), data, splits, seeds (0, 1, 2), lengths (150, 300) and
training config. Values are means over 3 seeds × 2 lengths.

| Model | Fix | Accuracy | AUROC | Prediction agreement | Explanation agreement (r) | Finds both motifs (p@16) |
|---|---|---|---|---|---|---|
| 25 bp (B) | none (one-strand training) | 0.748 | 0.802 | 0.778 | 0.653 | 0.696 |
| | RC augmentation | 0.783 | 0.822 | 0.911 | 0.719 | 0.707 |
| | test-time averaging | 0.775 | 0.821 | 1.000 | 1.000 | 0.742 |
| | strand-symmetric by design | 0.768 | 0.819 | 1.000 | 1.000 | 0.819 |
| 71 bp (C) | none (one-strand training) | 0.961 | 0.995 | 0.483 | 0.066 | 0.632 |
| | RC augmentation | 0.907 | 0.973 | 0.921 | 0.705 | 0.641 |
| | test-time averaging | 0.683 | 0.984 | 1.000 | 1.000 | 0.562 |
| | strand-symmetric by design | 0.929 | 0.979 | 1.000 | 1.000 | 0.648 |

- **Without a fix,** the 71 bp model is 96% accurate, but its explanations for the two strands of the same sequence
  are essentially uncorrelated (r = 0.07).
- **The strand-symmetric model** gives perfect agreement for predictions and explanations. Accuracy is close to the
  unfixed model, and localization is as good as or better than the other fixes.
- **Test-time averaging** also gives perfect agreement, but it breaks the decision threshold of the one-strand 71 bp
  model (0.96 → 0.68), and localization drops.
- **Augmentation** improves agreement, but explanations stay only partly consistent (r ≈ 0.7).

Suggested use: a table or panel in §3.3. It answers "doesn't an equivariant architecture remove the problem?" It
does for agreement, at little cost. Most published models are not built this way, which is why the audit is needed.

**Definitions**
- *Strand-symmetric by design* is a "conjoined" model (Zhou et al. 2021): f(x) = (g(x) + g(rc x)) / 2, in both
  training and evaluation, computed as one stacked forward pass so Captum DeepLIFT works.
  Verified: identical scores and identical DeepLIFT maps on both strands. See `scripts/rcdesign.py`.
- *Prediction agreement* is the share of test sequences with the same call on both strands.
- *Explanation agreement* is the mean per-sequence Pearson r between the forward map and the RC map aligned back.
- *Finds both motifs* is precision@16 against the combined mask.
- Map metrics are averaged over the 6 saliency/gradient/reference methods.
- Test-time averaging maps are the mean of the forward and RC-aligned maps. This is exact for saliency and an
  approximation for IG and DeepLIFT.

Not tested: RCPS weight sharing, Caduceus, and real reads.

---

## 3. Two more controls

**Test-time RC averaging** (`results/rc_average_6a_*.csv`). The table gives the forward / reverse / averaged
value for each measure.

| Model | Training | AUROC (fwd / rev / avg) | Accuracy (fwd / rev / avg) |
|---|---|---|---|
| C (71 bp) | one strand | 0.995 / 0.385 / 0.984 | 0.961 / 0.497 / 0.683 |
| C (71 bp) | both strands | 0.973 / 0.975 / 0.981 | 0.907 / 0.910 / 0.921 |
| B (25 bp) | one strand | 0.802 / 0.821 / 0.821 | 0.748 / 0.756 / 0.775 |
| B (25 bp) | both strands | 0.822 / 0.821 / 0.822 | 0.783 / 0.774 / 0.792 |

Averaging keeps the ranking but not the threshold when the reverse logits are shifted. Augmentation plus averaging
is the best setting. On v1 every model already agrees 0.95–0.99, so averaging changes nothing
(`results/rc_average_step02_v1.csv`).

**Dinucleotide-shuffled references** for DeepLIFT and IG (DeepSHAP style, 10 shuffles, 60 positives per length;
`results/shuffled_refs_6a_*.csv`). Under the combined mask, shuffled references change localization by 0.04 or
less compared with the zero reference. The uniform reference is the weak one on C: 0.54 vs about 0.70.
These come from a separate 6A rerun (2026-11-29) with the same code and seeds.

---

## 4. Reporting points

- **§3.2 NT:** the ± values are population SDs (ddof=0). Sample SDs over 3 seeds are 0.0357, 0.0198 and 0.0115.
- **§3.4:** the rank correlations 0.941–0.986 (`step_08/corrected_evaluator_disagreement.csv`) are over 22 entries,
  including the control-ladder rungs, not only the 7 real methods. Either say so, or recompute over the real methods only.
- **§2.2:** "training durations differ" is 70.9 s vs 505.5 s, a 7× difference (`step_06a/architecture_comparison.csv`).
- **§3.3:** "13–14 of 15 pairs" holds for `random_substitution` (13/15) and `composition_matched` (14/15).
  `all_a` gives 12/15 and `zero_mask` 0/15. `saliency_signed` is excluded from the 15 pairs.
- **Related evaluation work a reviewer may expect:**
  - Adebayo et al. 2018 (sanity checks)
  - Hooker et al. 2019 (ROAR)
  - Tomsett et al. 2020
  - Rong et al. 2022 (ROAD)
  - Majdandzic & Koo 2023 (gradient correction)
  - Bartoszewicz et al., DeePaC (RC-consistent explanations)

---

## Reproduction

```bash
WORK=/path/to/scratch bash review/2026-12_localization_and_strand_fixes/run_all.sh [out_dir]
```

- **Environment:** CPU only, 32 cores. torch 2.15.0+cpu, captum 0.9.0, numpy 2.5.5, scikit-learn 1.9.1.
- **Runtimes:**
  - plain 6A (train + counterfactuals + attribution, no faithfulness): 32 min
  - strand-symmetric 6A: 60 min
  - Step 1: under 2 s
  - Step 2: 53 s
- **Reproduction against the committed results:**
  - Step 1 output is byte-identical.
  - Step 2 reproduces (AUROC 0.999, agreement 0.96–0.98).
  - Step 6A reproduces: bad-spacing counterfactual accuracy (`motif_interaction_analysis.csv`) is B 0.119 vs
    0.145 committed, and C 0.554 vs 0.562.

| File | Content |
|---|---|
| `scripts/loc_both_masks.py` | rescore saved arrays: motif A@8 and combined@16 |
| `scripts/rcdesign.py` | strand-symmetric (conjoined) 6A model; `run` trains, `exec` loads a scoring script with it |
| `scripts/map_strand_agreement.py` | forward vs RC-aligned map correlation per array and method |
| `scripts/rc_average.py` | test-time RC averaging on checkpoints |
| `scripts/shuffled_refs.py` | DeepLIFT/IG with dinucleotide-shuffled references |
| `scripts/strand_fix_table.py`, `scripts/strand_fix_figure.py` | section 2 table and figure |
| `results/standard_*`, `results/symmetric_*` | 6A rerun as committed, and the strand-symmetric model |
| `results/strand_fix_table.csv` | section 2 table |
| `results/rc_average_*`, `results/shuffled_refs_*` | section 3 |
| `figures/strand_fix_comparison.png` | section 2 figure |
