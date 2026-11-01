# Step 7 — Real Sequencing-Read Validation

**Status.** Complete (Experiment A); Experiment B complete but **exploratory**.
**Commit described.** `7b09081`.
**Experiment.** SLURM job `491306`, `mi2101x`, 1x AMD Instinct MI210, 26 m 06 s.
**Results.** [`results/step_07/`](../results/step_07/)

---

## 1. Objectives

Do the Steps 3–6B findings — perturbation-dependent evaluator differences and
reverse-complement inconsistency — survive on real sequencing reads rather than
uniformly generated synthetic background?

Two settings, kept strictly apart:

**Experiment A** — the V2-B interacting-motif rule inserted into authentic
Illumina read backgrounds. Ground-truth evidence positions are exactly known
because we placed them. **The inserted motifs are computational edits, not
nucleotides observed to be functional during sequencing.** This validates
explanation behaviour on realistic sequence composition; it does **not**
validate native biological motif function.

**Experiment B** — native species classification from genuine read origins. No
nucleotide-level ground truth exists, so no motif-localization metric is
computed and none is fabricated.

## 2. Verified sequencing-data sources

Every accession in the brief was treated as a candidate and **verified against
ENA before any download**
([`accession_manifest.json`](../results/step_07/accession_manifest.json)):

| Run | BioSample | Organism | Platform | Layout | Reads |
|---|---|---|---|---|---|
| ERR2935850 | SAMEA5138297 | *Enterococcus faecalis* | Illumina HiSeq 1500 | PAIRED | 18,870,511 |
| ERR2935851 | SAMEA5138298 | *Bacillus subtilis* | Illumina HiSeq 1500 | PAIRED | 23,164,220 |
| ERR2935852 | SAMEA5138299 | *Escherichia coli* | Illumina HiSeq 1500 | PAIRED | 7,099,045 |
| ERR2935853 | SAMEA5138300 | *Pseudomonas aeruginosa* | Illumina HiSeq 1500 | PAIRED | 7,386,928 |

All four from BioProject **PRJEB29504**, a mock-microbial-community study.
(The study *title* mentions nanopore; it contains both platforms, and these
specific runs are Illumina — verified from run metadata, not the title.)

**Two deviations from the brief, both deliberate:**

1. **Reads are uniformly 101 bp, not 150 bp.** Using the genuine length was
   preferred over selecting worse-controlled accessions, and concatenating
   reads to manufacture length is explicitly disallowed. A **length-matched
   101 bp synthetic control** is generated alongside so the real-vs-synthetic
   contrast varies background realism only.
2. **One Illumina run per species** exists in this study, so species is
   confounded with run within it. 150 bp runs exist for these species, but each
   from a *different study and platform*, which would confound species with
   batch — a worse trade. Batch control was kept; independent runs from other
   studies serve as Experiment B's held-out test:

| Held-out run | Study | Organism | Platform |
|---|---|---|---|
| DRR058053 | PRJDB4712 | *B. subtilis* | Illumina MiSeq |
| DRR018435 | PRJDB2638 | *E. coli* | Illumina MiSeq |
| DRR021795 | PRJDB2736 | *P. aeruginosa* | Illumina MiSeq |
| DRR126419 | PRJDB6823 | *E. faecalis* | Illumina MiSeq |

Only read subsets were downloaded (~160 MB total), with SHA-256 digests
recorded. Raw FASTQ lives on `$WORK`, never in git.

## 3. FASTQ quality control

Per run, from
[`read_quality_statistics.json`](../results/step_07/read_quality_statistics.json):

| Run | Organism | GC | Mean Phred | Reads w/ N | Dups | Exact RC pairs |
|---|---|---|---|---|---|---|
| ERR2935850 | *E. faecalis* | 0.372 | 32.8 | 32 | 48 | 46 |
| ERR2935851 | *B. subtilis* | 0.422 | 29.7 | 25 | 9 | 6 |
| ERR2935852 | *E. coli* | 0.506 | 33.1 | 30 | 32 | 22 |
| ERR2935853 | *P. aeruginosa* | 0.540 | 26.6 | 36 | 2 | 10 |

Filters: length ≥ 101, mean Phred ≥ 20, zero ambiguous bases. Exclusions are
counted by cause in the manifest.

**Two synthetic-pipeline assumptions broke on real data**, each fixed
deliberately rather than worked around:

- Real reads contain **`N`**, which the project's strict-ACGT
  `reverse_complement` rejects. Reads use an N-tolerant table.
- **Reverse-complementing a read must reverse its quality string.**
  Complementing without reversing leaves the lengths equal and every base
  silently paired with another base's score — a failure that would corrupt the
  entire RC analysis invisibly. A test asserts the score travels with its base.

## 4. Datasets and leakage control

| Dataset | Records | Validation |
|---|---|---|
| `real_v1` — V2-B rule on real read backgrounds | 12,000 (6,000 pairs) | **12/12** |
| `synth101` — length-matched synthetic control | 4,000 | **12/12** |
| `species101` — native species | 38,284 reads | — |

Reads are not independent, so leakage control is stricter than the synthetic
benchmark needed: exact duplicates and **exact reverse-complement duplicates**
are removed, a background that already contains either motif is rejected, and a
positive and its matched negative always share a split because they are built
from the *same source read*. Every record stores its source read ID, run
accession, organism, mean Phred and GC.

**Two bugs caught by validation rather than inspection.** Negatives that
legitimately contain a motif by construction (`a_only`, `bad_spacing`) were not
recording `present_a_span`, failing the accidental-motif check on 4,000
records. And the first *E. coli* held-out run was 100 bp — one base below the
model input — which silently left that species with **zero** held-out test
reads. Both fixed; the second by swapping accession and recording why.

## 5–8. Classification on real versus synthetic backgrounds

Same rule, same 101 bp, same architecture, same seeds
([`classification_metrics.csv`](../results/step_07/classification_metrics.csv)):

| Background | Variant | Accuracy | ROC-AUC | **RC agreement** |
|---|---|---|---|---|
| **real_v1** | standard | 0.9935 ± 0.0044 | 1.0000 | **0.5228** |
| **real_v1** | RC-augmented | 0.9967 ± 0.0009 | 1.0000 | **0.9952** |
| synth101 | standard | 0.9856 ± 0.0077 | 0.9991 | **0.4867** |
| synth101 | RC-augmented | 0.9861 ± 0.0021 | 0.9991 | **0.9839** |

Negative subtypes — both backgrounds learn the spacing rule:

| Background | positive | a_only | b_only | bad_spacing |
|---|---|---|---|---|
| real_v1 | 0.9998 | 0.9908 | 0.9871 | **0.9937** |
| synth101 | 0.9972 | 0.9695 | 0.9846 | **0.9680** |

**The strand finding replicates on real reads. Supported.** Unaugmented models
agree with themselves across strands **52.3 %** of the time on real
backgrounds and **48.7 %** on synthetic — both chance — while classifying at
0.99 accuracy forward. This now holds across a dilated CNN, a pretrained
transformer (Step 6B) and authentic sequencing backgrounds.

**Real backgrounds are not harder here** — slightly easier, in fact (0.994 vs
0.986). At 101 bp with only 46 bp of evidence to find, the task is easier than
Step 6A's 150/300 bp version (0.948), and real read composition did not
impede it.

## 9–10. XAI localization

Precision@16 against known evidence
([`xai_localization.csv`](../results/step_07/xai_localization.csv)):

| Method | real_v1 | synth101 |
|---|---|---|
| integrated_gradients_uniform | **0.6199** | 0.4728 |
| integrated_gradients_zero | 0.6062 | 0.5444 |
| deeplift_zero | 0.4902 | 0.4350 |
| in_silico_mutagenesis | 0.4344 | **0.6000** |
| saliency_l2 | 0.3722 | 0.5303 |
| input_x_gradient / saliency_signed | 0.3544 | 0.5048 |
| **mean / spread** | 0.4617 / **0.2655** | 0.5132 / **0.1650** |

**Method advantage is background-dependent. Supported, and unexpected.**
In silico mutagenesis leads on synthetic background (0.600) and falls to
**0.434** — fourth of six — on real reads, while integrated gradients leads on
real (0.620). Real backgrounds also **widen** the spread between methods
(0.266 vs 0.165), i.e. they discriminate methods *better* than uniform
synthetic background does.

This qualifies a Step 5 conclusion: mutagenesis's superiority there was partly
a property of uniform synthetic background, not a general property of the
method.

## 11–12. Faithfulness and operator disagreement

| Background | Operator pair | Spearman | Reversal rate |
|---|---|---|---|
| real_v1 | composition vs random | +0.993 | **0.017** |
| real_v1 | all_a vs composition | +0.979 | 0.039 |
| real_v1 | all_a vs random | +0.970 | 0.056 |
| synth101 | composition vs random | +0.970 | 0.056 |
| synth101 | all_a vs composition | +0.982 | 0.035 |
| synth101 | all_a vs random | +0.973 | 0.048 |

**Operator disagreement is far smaller here than in Steps 4–6A** — reversal
rates 0.017–0.056 against up to 0.51 previously.

This is a **scope condition on the earlier result, not a contradiction**. In
Steps 4–6A the disagreement was largest where models were weak or explanations
near-tied. Here the classifier is near-perfect (AUC 1.000) and the evidence is
a compact 46 bp inside a 101 bp read, so all operators drive the model across
its decision boundary in much the same way. The honest statement is that
operator-induced ranking instability is **real but conditional** — it appears
when the task is hard or the methods are close, and largely vanishes when the
model is near-perfect.

**Primary contrast 1 — evaluator ranking stability, real vs synthetic:**

| Operator | Rank Spearman (real, synthetic) |
|---|---|
| random_substitution | **+0.9164** |
| all_a | +0.8837 |
| composition_matched | +0.8408 |

**Evaluator behaviour transfers from synthetic to real backgrounds.
Supported.** The Steps 3–6 evaluator findings are not an artifact of uniform
synthetic sequence.

Paired method separation
([`paired_comparisons.csv`](../results/step_07/paired_comparisons.csv)):

| Background | Operator | 95 % | Bonferroni |
|---|---|---|---|
| real_v1 | composition_matched | 8/15 | 8/15 |
| real_v1 | random_substitution | 7/15 | 7/15 |
| synth101 | composition_matched | 10/15 | 10/15 |
| synth101 | random_substitution | 10/15 | 8/15 |

## 6/13. Experiment B — native species classification

**Exploratory.** Trained on one run per species, tested on **independent runs
from different studies**.

| Split | Accuracy |
|---|---|
| validation (same runs) | 0.7695 ± 0.0020 |
| **held-out independent runs** | **0.7486 ± 0.0032** |
| held-out RC agreement | 0.8223 ± 0.0130 |

Per species on held-out: *P. aeruginosa* 0.865, *E. faecalis* 0.792,
*E. coli* 0.673, *B. subtilis* 0.665.

**Why this stays exploratory.** The held-out runs differ in **platform** as
well as run, so the modest drop (0.770 → 0.749) confounds the two. And the
per-species ordering tracks GC content almost exactly (*P. aeruginosa* 0.540 →
best; *B. subtilis* 0.422 → worst), so a GC-based shortcut is a plausible
explanation that this design cannot exclude. No nucleotide-level ground truth
is claimed and none is fabricated.

## 14. Statistical uncertainty

Per-seed first, then across seeds; sequence-level and seed-level variability
never pooled. Comparisons paired on `record_id`, bootstrapped over sequences.
Three pre-specified contrasts (Bonferroni α = 0.0167); everything else
exploratory. Three seeds do not support cross-seed significance testing and
none is claimed. Multiple explanations of one read are not treated as
independent.

## 15. Interpretation

1. **Strand inconsistency is not a synthetic-data artifact.** Chance-level
   self-agreement on authentic read backgrounds, at 0.99 forward accuracy.
   Across three architectures and two data regimes, RC augmentation is a
   requirement rather than an option.
2. **Evaluator behaviour transfers** from synthetic to real backgrounds
   (ρ ≈ 0.84–0.92).
3. **Operator-induced ranking instability is conditional**, not universal — it
   needs a hard task or near-tied methods.
4. **Which XAI method wins depends on the background.** Mutagenesis's lead is
   not general.
5. **Real backgrounds discriminate methods better** than uniform synthetic.

## 16. Limitations and alternative explanations

- **Experiment A's motifs are computational edits.** Nothing here speaks to
  native motif function.
- **101 bp, not 150 bp**, and the task is easier than Step 6A's — which likely
  drives the reduced operator disagreement (§12). A harder real-read variant
  would test this.
- **One study for the primary arm**; four species; bacterial WGS only.
- **Experiment B confounds run with platform** and may be exploiting GC.
- **Read subsets** (100k reads per run), not full runs.
- **No reference alignment**, so overlapping-read families sharing a genomic
  locus could still span splits. Exact and RC duplicates are removed; positional
  near-duplicates are not detectable without alignment. This is the weakest
  leakage control in the step.
- Three seeds; GPU non-determinism through max-pool backward, as before.

## 17. Reproduction

```bash
python - <<'PY'
import json; from strandxai.real_reads.prepare import prepare_all
prepare_all(json.load(open("configs/real_reads_step07.json")))
PY
mkdir -p "$WORK/strandxai/outputs/step_07/logs"
sbatch scripts/step07.sbatch        # mi2101x, ~26 min, 0.1x charge
python -m pytest -q
```

Read subsets, datasets, checkpoints and attribution arrays live on `$WORK` with
SHA-256 digests in the manifests.

## 18. Implications for paper preparation

1. **Lead with the strand result.** It is the most robust finding in the
   project: chance-level self-agreement without augmentation, replicated across
   a CNN, a pretrained transformer and real reads.
2. **State the operator result with its scope condition.** §12 shows it
   attenuates on easy tasks; claiming it unconditionally would be refuted by
   this step's own data.
3. **Report background-dependence of method ranking** (§10) — it qualifies the
   Step 5 mutagenesis claim.
4. **Keep the synthetic/real distinction explicit** everywhere: Experiment A is
   real *background*, synthetic *label*.
5. **Do not claim biological validation.** Experiment B is exploratory and
   possibly GC-driven; native functional validation remains future work.

---

### Summary of claims

| Claim | Status |
|---|---|
| Strand inconsistency persists on real read backgrounds | **Supported** — 0.523 agreement, chance |
| Evaluator rankings transfer synthetic → real | **Supported** — ρ +0.84 to +0.92 |
| Operator disagreement persists at Steps 4–6A magnitude | **Unsupported here** — 0.017–0.056; conditional on task difficulty |
| Real backgrounds make the task harder | **Unsupported** — slightly easier at 101 bp |
| Real backgrounds discriminate XAI methods better | **Supported** — spread 0.266 vs 0.165 |
| Mutagenesis is the best localizer generally | **Unsupported** — leads on synthetic, 4th on real |
| Species classification generalizes across runs | **Exploratory** — confounded with platform; possibly GC-driven |
| Native biological motif function validated | **Not claimed** |

*Generated from `results/step_07/`, job `491306`, commit `7b09081`.*
