# StrandXAI — Research Roadmap

**Central question.** Can commonly used XAI evaluation methods produce
misleading or inconsistent assessments of genomic explanation faithfulness under
biologically meaningful and artificial DNA sequence transformations?

| Step | Scope | Status |
|---|---|---|
| 1 | Synthetic DNA benchmark with known motif positions | **Complete** |
| 2 | CNN baselines (standard vs. RC-augmented) + RC prediction consistency | **Complete** |
| 3 | XAI attribution methods on the trained CNNs | **Complete** |
| 4 | Faithfulness metrics under perturbation baselines | **Complete** |
| 5 | Challenging synthetic benchmark and evaluator discrimination | **Complete** |
| 6A | Resolving the receptive-field confound | **Complete** |
| 6B | Genomic foundation models | **Complete** |
| 7 | Real sequencing-data validation | **Complete** |
| 8 | Final scientific validation and claim audit | **Complete** |

## Step 1 — Synthetic benchmark (Complete)

Commit `90e191a`. 4,000 sequences / 2,000 matched pairs at 150 and 300 bp, seed
42, 70/15/15 pair-level splits. Non-palindromic motif `ACGTTGCA`;
composition-matched negatives; precomputed reverse-complement pairs with
verified coordinate mapping. 50/50 pytest tests, 9/9 dataset validation checks.
→ [report](../reports/step_01_dataset_setup.md)

## Step 2 — CNN baseline (Complete)

Train a lightweight 1D CNN whose behaviour can later be interrogated by XAI.
Two configurations, identical architecture and splits:

- **Model A** — standard training on original sequences.
- **Model B** — training with reverse-complement augmentation.

Separate models per sequence length (150 bp, 300 bp) to avoid length
confounding; three seeds per configuration. Evaluation covers accuracy,
precision, recall, macro-F1, ROC-AUC and confusion matrices, plus
reverse-complement **prediction** consistency (agreement rate, probability
difference, flip fraction).

No XAI methods and no foundation models at this step.

Commit `3d65b2f`, job `486758` on `mi2101x` (1x MI210, 1 m 23 s). All 12 runs
converged in ~13 epochs; ROC-AUC ≥ 0.9977 everywhere and recall exactly 1.000
in all 24 evaluations, so every error is a false positive.

RC augmentation produced **no detectable change** in reverse-complement
prediction consistency — the standard model was marginally higher at both
lengths, within seed noise. Expected on a benchmark whose labels are already
strand-symmetric, and it makes Models A and B a controlled pair for Step 3:
indistinguishable as classifiers, so any divergence in their explanations
cannot be blamed on accuracy.

Carried into Step 3: prediction agreement is 96–99 %, but per-sequence
probability shifts under reverse complement reach 0.37–0.57. Decisions look
strand-stable while scores are not, and faithfulness metrics are computed from
the scores.

Running on the cluster first required working around broken hipBLASLt gfx90a
kernels in the `pytorch/2.10.0` module — see the report §5 and
`src/strandxai/nn/rocm_compat.py`.
→ [report](../reports/step_02_cnn_baseline.md)

## Step 3 — Attribution methods (Complete)

Commit `5bd2858`, job `486781` on `mi2101x` (1x MI210, 3 m 24 s). Seven
attribution variants over the 12 frozen Step 2 checkpoints: saliency (signed
and channel-L2), input×gradient, Integrated Gradients against zero and uniform
baselines, DeepLIFT (Captum), and in silico mutagenesis. 23,040 localization
rows, 22,320 consistency rows, both orientations.

**Every method finds the motif.** Precision@8 is 0.95–1.00 against a random
baseline of 0.053 (150 bp) / 0.027 (300 bp); mutagenesis reaches 1.000 and puts
74–79 % of attribution mass inside 8 positions.

**The headline is a metric artifact, not a method ranking.** Mutagenesis has
top-8 overlap 0.9993–1.0000 and cosine 0.985 across strands — perfect agreement
on the positions that matter — yet the *lowest* whole-map Spearman (0.166).
Whole-map rank correlation is dominated by the ~292 background positions whose
ordering is numerical noise. Two metrics rank mutagenesis first, one ranks it
last, with nothing but the summary statistic changing.

**Explanation disagreement does not track prediction shift.** Spearman is flat
(0.246–0.259) across strata whose mean |Δp| differs 55-fold; the sequence-level
correlation is 0.033. Parameter-randomization sanity check passes: trained vs
re-initialised attributions correlate −0.015 to +0.031.

No faithfulness claim is made — that is Step 4.
→ [report](../reports/step_03_xai_attribution.md)

## Step 4 — Metric bias experiments (Complete)

Commit `87bfbee`, job `486836` on `mi2101x` (1x MI210, 2 min). Five
perturbation operators over the 12 frozen CNNs and Step 3's stored
attributions: 37,440 faithfulness rows, 720 controlled interventions.

**The operator changes the ranking; the strand does not.** Changing only the
perturbation operator reverses up to 19.4 % of method pairs, with
`deeplift_zero` and `saliency_l2` each swinging 4 of 9 ranks — while the
oracle, random and reversed controls never move. Across orientations the
ranking is identical, so strand changes the noise, not the ordering.

**Out-of-distribution operators destroy the link to ground truth.** Spearman
between faithfulness ranking and Step 3's localization ranking is +0.54
(composition-matched) and +0.49 (random substitution) but −0.09 (zero-mask)
and −0.14 (all-A). The operators measurably are out of distribution: all-A
shifts composition L1 by 1.50, zero-mask is not DNA at all, and random
substitution creates a spurious motif in 0.46 % of sequences.

**The caveat that constrains the claim.** 95 % paired-bootstrap CIs for all six
real methods overlap each other and the oracle; only random and reversed
separate. The evaluator separates good explanations from bad ones reliably and
cannot order good ones among themselves — so the 4-rank swings are a reordering
of statistically indistinguishable scores.

Controlled intervention: replacing the planted motif with its exactly
composition-neutral matched negative drops the logit 7.44 ± 2.79 and flips
94.3 % of positives.
→ [report](../reports/step_04_faithfulness_bias.md)

## Roadmap change at Step 5

The original roadmap went straight from the metric-bias experiments to
foundation models. Step 4 made that unwise: on the `v1` benchmark every
attribution method localized the motif at 0.95–1.00 precision@8, so there was
no headroom to tell a good explanation from a slightly worse one, and any
foundation-model comparison would have inherited that ceiling. A benchmark step
was inserted and the later steps renumbered; nothing was removed.

- **Step 5** (new): challenging synthetic benchmark and evaluator discrimination.
- **Step 6** (was 5): genomic foundation models.
- **Step 7** (was 6): real sequencing-data validation.

## Step 5 — Challenging benchmark and evaluator discrimination (Complete)

Commit `f090fc2`, job `486996` on `mi2101x` (1x MI210, 9 m 47 s). Two new
benchmark conditions, 24 new CNNs, 126,720 faithfulness rows, 1,848 paired
comparisons. `v1` is untouched and still reproducible.

**V2-A (hard negatives) failed as a difficulty intervention** — accuracy 0.987
versus v1's 0.968. A two-position transposition at the motif span keeps the
nucleotide multiset identical but appears to *sharpen* the decision boundary
rather than blur it.

**V2-B (interacting motifs) worked.** Accuracy 0.774, AUC 0.808, and the
spread of XAI localization across methods widens nearly ninefold, 0.047 → 0.420.
The ranking inverts: in silico mutagenesis is the best localizer on v1 and the
worst on V2-B, because single-position perturbation is structurally blind to a
rule that needs both motifs.

**Evaluators do recognise explanation quality** when it genuinely varies:
against a ladder of synthetic explanations with mathematically known quality,
every operator recovers the ordering at Spearman +0.66 to +0.92.

**Step 4's central caveat was substantially a statistical artifact.** Step 4
asked whether methods' *individual* CIs overlapped; because methods share
sequences, the correct test is a bootstrap of the *paired* difference.
Re-analysing the same v1 data that way, 27–33 % of method pairs were
distinguishable all along. The harder benchmark still helps, mainly through
effect size: |d_z| reaches 0.80 on V2-B versus 0.32 on v1.

**Ground-truth localization and faithfulness come apart** on V2-B: mutagenesis
ranks 1st for faithfulness with the worst localization, and the label-rule
oracle ranks 15th–16th of 24 — because the global-max-pool CNN does not
implement the spacing rule. Whether V2-B's difficulty is intrinsic or an
artifact of that architecture is the open question Step 6 must settle first.
→ [report](../reports/step_05_challenging_benchmark.md)

## Step 6A — Resolving the receptive-field confound (Complete)

Commit `15c84ad`, job `488278` on `mi2101x` (1x MI210, 29 m 34 s). Step 5 left
open whether V2-B was intrinsically hard or merely hard for a global-max-pool
CNN reaching 21 bp against a rule spanning 46 bp. Three architectures on the
same data settle it; Step 5's CNN is reused, not retrained.

The design hinges on the control: B (4 layers, dilation 1, RF 25 bp) and C
(4 layers, dilations 1/2/4/8, RF 71 bp) have **identical parameter counts**, so
any gap is reach rather than capacity.

**Receptive field explains V2-B.** C reaches 0.948 accuracy (AUC 0.987) against
B's 0.768 and A's 0.774 — B, with C's parameter count, does not beat A at all.

**A and B never used spacing.** Their accuracy on `bad_spacing` negatives —
both motifs present, wrong distance — is 0.054 and 0.139, worse than guessing,
and their factorial spacing effect is −0.07, indistinguishable from zero. They
are motif *counters*; a 0.77 aggregate accuracy hid a total failure on the
rule. C reaches 0.904 and a spacing effect of +8.26.

**This revises a Step 5 headline.** V2-B's ninefold XAI localization spread
largely reflected the *model*, not the benchmark: on C the spread falls from
0.224 to 0.087. Mutagenesis's localization/faithfulness discrepancy largely
resolves, and the label-rule oracle rises from 15th–16th of 24 to 2nd of 22.

**But operator-dependence survives**, and the methods become *more*
distinguishable — 13–14 of 15 pairs separate on C versus 7–8 on B. Localization
agreement and faithfulness distinguishability moved in opposite directions on
the same models.

**A new warning for Step 6.** The stronger the model, the less strand-
equivariant it is without augmentation: RC agreement for the unaugmented
dilated model is 0.483, i.e. chance, against 0.930 when augmented.
→ [report](../reports/step_06a_architecture_confound.md)

## Step 6B — Foundation models (Complete)

Commit `e48b238`, job `488967` on `mi2101x` (1x MI210, 46 min). Nucleotide
Transformer v2 (50M, multi-species, revision `81b29e57`, CC-BY-NC-SA) on the
same V2-B data and splits, frozen-encoder and fine-tuned, 24 systems.

**A 164k-parameter CNN beats a 54M-parameter pretrained transformer here.**
Fine-tuned NT reaches 0.872 accuracy / 0.931 AUC against the dilated CNN's
0.948 / 0.987, and 0.779 vs 0.904 on spacing-violating negatives. Fine-tuning
is essential: the frozen encoder with a mean-pooled linear probe stays at
chance (0.501) after 40 epochs.

**The strand finding replicates on a second architecture.** Unaugmented, the
fine-tuned transformer agrees with itself across strands 47.4 % of the time —
chance — while classifying at 0.872 forward. Its augmentation gain (+0.427)
nearly matches the dilated CNN's (+0.447). Pretraining on multi-species
genomes did not confer strand invariance.

**Capability and explainability came apart.** The transformer classifies worse
than the CNN but its base-resolution mutagenesis localizes the motifs far
better (0.788 vs 0.444) — while ranking *last* for faithfulness under every
operator, the Step 5 dissociation re-appearing on a new architecture.

**A false negative was caught and withdrawn.** The first full run found both
systems at chance and would have concluded that foundation models cannot learn
V2-B. Its validation AUC was still rising at the epoch cap; a validation-only
pilot found lr 3e-5 over 40 epochs reaches val AUC 0.9643. The superseded run
is kept rather than deleted. Tokenization work (6-mers, an 8 bp motif always
straddling 2–3 tokens, a measured 0.80 token-resolution ceiling) means token
and base attributions are never pooled.
→ [report](../reports/step_06b_foundation_models.md)



## Step 7 — Real sequencing-read validation (Complete)

Commit `7b09081`, job `491306` on `mi2101x` (1x MI210, 26 min). Four Illumina
runs from PRJEB29504, verified against ENA before download. Two arms of the
dilated CNN differing in one thing — authentic read backgrounds versus a
length-matched 101 bp synthetic control — plus exploratory species
classification on held-out runs from independent studies.

**The strand finding replicates on real reads.** Unaugmented models agree with
themselves across strands 52.3 % of the time on real backgrounds and 48.7 % on
synthetic — both chance — while classifying at 0.99 forward. Across a CNN, a
pretrained transformer and real sequencing data, RC augmentation is a
requirement, not an option.

**Evaluator behaviour transfers from synthetic to real** (rank Spearman +0.84
to +0.92), so the Steps 3–6 results are not an artifact of uniform synthetic
background.

**But operator disagreement largely vanishes here** — reversal rates
0.017–0.056 against up to 0.51 in Steps 5–6A. Reported as a scope condition:
the instability needs a hard task or near-tied methods, and at 101 bp with
AUC 1.000 the operators agree. The report states this rather than repeating the
earlier headline unconditionally.

**Which method wins depends on the background.** In silico mutagenesis leads on
synthetic (0.600) and falls to 4th on real (0.434), while integrated gradients
leads on real (0.620) — qualifying a Step 5 claim. Real backgrounds also widen
the between-method spread (0.266 vs 0.165), discriminating methods better than
uniform synthetic sequence.

Two deviations from the brief, both deliberate and recorded: the verified runs
are 101 bp rather than 150, and the study has one run per species, so 150 bp
alternatives would have confounded species with study and platform. Batch
control was preferred, with a length-matched synthetic control added so the
real-vs-synthetic contrast varies background realism only.
→ [report](../reports/step_07_real_sequencing_validation.md)

## Step 8 — Final scientific validation (Complete)

Jobs `491346`, `492494`, `492514` on `mi2101x`. This step tried to break the
project's claims rather than extend them.

**The strand result survived falsification.** A model strand-invariant *by
construction* scores exactly 1.0000 agreement through the identical pipeline,
a deliberately asymmetric one 0.577, and the RC transform is an involution
preserving labels and masks. The chance-level agreement is a model property,
not a measurement artifact. It then replicated a fourth time after leakage
correction: CNN 0.5017, fine-tuned Nucleotide Transformer 0.4923 ± 0.0162.

**Two claims were withdrawn.** The Step 7 real-vs-synthetic XAI reversal does
not replicate under matched subsampling — and, more strongly, three analyses of
the same real backgrounds give three different winning methods, so no ranking
of XAI methods on real reads is supportable under this design.

**Genomic leakage was real and is now fixed by construction** — 4.7–20.6 % of
placed reads sat in split-spanning windows; 10 kb blocks with 200 bp buffers
give 1391 blocks and 0 spanning splits. Correcting it left classification and
strand results unchanged (planted-motif labels give no incentive to memorise
background) but moved XAI localization by up to 0.135. The guarantee covers
mapped, retained reads only (65.5 %), and retention is strongly species-biased
(*B. subtilis* 22.9 %).

**Mapping is specific but incomplete** (24–86 %). *B. subtilis* aligns at 0.950
identity — a divergent strain; the *spizizenii* hypothesis was tested and
refuted.
→ [report](../reports/step_08_final_scientific_validation.md)
 · [claims](paper_claims.md) · [manuscript outline](manuscript_outline.md)

## Next phase — StrandGuard (proposed; execution gated)

**Step 8 — Final scientific audit:** Experiments complete and reported ([report](../reports/step_08_final_scientific_validation.md)); **awaiting scientific review**. Covered dataset-size matching, reference-region leakage audit and correction, RC falsification, foundation-model real-read evaluation, and claim reconciliation ([claims](paper_claims.md)).

**Steps 9–14 — StrandGuard applied-methods research:** Proposed only, NOT started. Full scope, data/label safeguards, go/no-go criteria and deliverables: [StrandGuard application roadmap](strandguard_roadmap.md).

| Step | Focus | Status |
|---|---|---|
| 8 | Final StrandXAI scientific validation and audit | **Experiments complete; pending review** |
| 9 | TB drug-resistance application feasibility, phenotype and variant provenance | **Complete — CONDITIONAL GO** |
| 10 | Leakage-resistant resistance prediction and biological controls | Proposed |
| 11 | StrandGuard calibrated explanation-reliability algorithm | Proposed |
| 12 | Strong baseline comparisons, ablations, selective risk–coverage evaluation | Proposed |
| 13 | External-isolate validation, mutation rarity, triage utility | Proposed |
| 14 | Evidence-based venue decision and manuscript planning | Proposed |

**Execution rule:** Finish and scientifically review Step 8 first. Start each subsequent step only after explicit authorization; no new downloads, training jobs, or manuscript work are initiated by this roadmap change.

## Step 9 — Biomedical application feasibility (Complete)

Feasibility study only; no training and no StrandGuard implementation.
**Decision: CONDITIONAL GO** for *M. tuberculosis* rifampicin resistance on the
CRyPTIC compendium.
→ [report](../reports/step_09_application_feasibility.md)

Every source was probed live rather than taken from a publication. CRyPTIC is
openly retrievable from EMBL-EBI (HTTP 200): 12,287 isolates, of which
**10,310 are usable** for rifampicin (HIGH/MEDIUM phenotype quality, binary
R/S) at **41.2 % resistant** — 6,063 S / 4,247 R. Per-isolate masked VCFs are
~24 KB each (~258 MB for the cohort), and lineage joins at 100 % coverage.

**Conditional, because of confounding rather than availability.** Per-site
resistance ranges 0.097–0.935 across 11 sites — a **9.7-fold spread** — so the
primary evaluation must hold out entire sites; the proposed split does that
(test sites 03/10, n=2,159, rate 0.421 against an overall 0.412) with subjects
grouped within site. Lineage still shifts after site-holdout (test 46 % L2 /
45 % L4 vs train 31 % / 48 %) and is reported, not hidden. Clonality beyond
subject is listed as a condition, to be audited with the published pairwise
SNP-distance matrix rather than assumed benign. *[Superseded by Step 9A: no
such matrix is published; it must be computed from `VARIANTS.parquet`.]*

**The binding scientific constraint is explanation ground truth.** Of 1,599
rpoB × rifampicin catalogue entries, only **141** are graded "Associated with
resistance" while **825 (52 %) are "Uncertain significance"** — so catalogue
silence is not evidence of an explanation error, and overlap alone cannot be
the error target. WHO grades are used strictly as independent evidence and
never as training labels. *[Superseded by Step 9A: WHO grading is NOT
independent of CRyPTIC — CRyPTIC data are embedded in the catalogue's
evidence base. The grades remain usable as a reference annotation, but the
independence claim is withdrawn.]* No external cohort was established; site-holdout is
within-study independence only.

## Step 9A — Data and biological evidence reconciliation (Complete)

Re-verification of the data and evidence base Step 9 assumed. No training, no
Step 10, no StrandGuard implementation.
**Decision: CONDITIONAL GO** — verdict unchanged, binding conditions changed.
→ [report](../reports/step_09a_data_evidence_update.md)

Step 9's Step 9 findings are retained in full; this step corrects two of them
and withdraws one assumption.

**A newer data release and a newer catalogue both exist.** CRyPTIC **Release 3
v3.4.1** (Zenodo `10.5281/zenodo.22128395`, 12 Sep 2026, **CC-BY-4.0**) is
recommended over the June-2022 cohort — but on diversity, not size. Of 54,057
genomes only **48,081** carry a usable rifampicin label, and only **29,816**
carry a genuine site label (16,696 are pooled `ENA` reads, 1,569 are
`site.00` "Not CRyPTIC"). The headline record count overstates the
site-holdout-capable cohort ~1.8-fold. R3 raises real sites 11 → 21 and
countries 9 → 17, adding the low-prevalence settings R1 lacked. Identifier
continuity verified: **10,217 of the 10,310** Step 9 isolates appear verbatim
in R3. Note that **TMAS plate reading supersedes AMyGDA**, so Step 9 phenotype
numbers must be recomputed, not carried over.

**The WHO 3rd edition (30 Oct 2026) is the latest catalogue — the 2023 2nd
edition is not.** But its Graded Mutation List lives in Web Annex B, whose DOI
(`10.2471/B09960`), along with Annexes A and C, returns **HTTP 404**. The IRIS
record holds only the 86-page narrative report. TB-Profiler's `tbdb` has not
incorporated it (last substantive commit 2026-03-11; branches `who_v2`).
So the **141 / 825 rpoB figures are 2nd-edition values** and cannot be
recalculated. Recommendation: freeze on the 2nd edition with an explicit
version pin.

**WHO grading is not independent of CRyPTIC.** The 2nd edition states its pDST
Category 3 "consisted primarily of a very large genotypic and pDST data set
from the CRyPTIC Consortium", carries a `CRyPTIC_MIC` dataset code, and
adapted its association algorithm "from approaches developed by the CRyPTIC
Consortium"; the 1st edition was produced *by* CRyPTIC with >20 % CRyPTIC
phenotypes. Independent **document**: yes. Independent **study population**:
no. An explanation-error rate against WHO grades therefore measures agreement
with a **partially circular** reference, not biological correctness.
Catalogue-absent and "Uncertain" mutations must be scored **NOT EVALUABLE**
with their own denominator, never as errors.

**Cohort reconciled.** The 2,922 excluded samples are disjoint from the 10,310
— but only after parsing two *different* UNIQUEID schemas; a naive string join
returns zero overlap by construction and proves nothing. **Site 17 exists**
(n=70, prev 0.871) and was silently truncated from Step 9's top-10 table.
**86.5 % of all exclusions (2,527/2,922) come from site 04 alone**, so
exclusion is itself site-dependent. Sites 13 and 21 appear only among the
excluded. No SNP-distance matrix ships with R3.

**Evaluation design replaced.** Step 9 chose test sites whose prevalence
resembled the overall cohort — a selection bias. The replacement is
**prevalence-blind**: eligibility by site size only (n ≥ 250 after
one-isolate-per-subject dedup), grouping by **country** (so the three South
African and two UK sites cannot straddle partitions), then a **fixed-seed
(20260901)** draw until the test set reaches ≥25 % of isolates. Result: test =
China, India, Italy, Vietnam (n=8,051, prev 0.392); development = 11 countries
(n=20,773, prev 0.288) evaluated by **leave-one-country-out CV**, reporting the
distribution of per-fold performance. The test partition is touched once, after
everything is frozen. Prevalence and lineage both shift between partitions and
are reported, not corrected away.

**Blocking before Step 10:** do not describe WHO grading as independent
validation; do not cite the 3rd edition for specific grades until Annex B
resolves. **Required:** compute the SNP-distance matrix and verify no clonal
cluster straddles the dev/test boundary.

## Step 10 Phase A — Genomic preparation and leakage validation (Complete)

Data preparation, clonality audit and representation construction only. No
model trained, no StrandGuard code, no test labels used.
**Decision: CONDITIONAL GO for Phase B (prediction training).**
→ [report](../reports/step_10a_genomic_preparation.md)

**The cohort reproduces Step 9A exactly** from Release 3 phenotypes — 28,824
isolates, 16 sites, 15 countries, test 8,051 / development 20,773 — with every
excluded isolate accounted for and SHA-256 pinned for every source file. R1
labels are never read. Of 43.8M cohort variant rows, 74.4% are clean
homozygous SNPs, 10.8% heteroresistant, 7.3% uncallable and 7.5% indels.

**A blocking assumption was refuted by its own test.** The audit was first
built on sublineage blocking; the validation showed sublineage labels are
hierarchical, so **30.05% of isolates carry a parent-level label** and
near-identical genomes land in different blocks. Blocking would have missed
**55,561 of 149,451 close pairs (37.2%)** — under-counting clonality, the one
direction a leakage audit must never err. Blocking was removed, not replaced.

**The search is exact.** All **415,397,076** pairs compared, streamed so no
dense matrix is built, gated by the provable bound
`d ≥ |A xor B| − |skip_a| − |skip_b|`, which can only understate the distance.
82.4% discarded by the bound; 589 min single-core on `mi2101x` (~1 node-hour).

**A validity floor was needed.** 41,341 raw close pairs had *zero* comparable
positions, from 495 isolates with almost no usable calls — "no data" read as
"identical". A floor of 100 comparable positions retains 99,910 pairs.

**Cross-partition leakage exists.** At ≤12 SNPs: 2,164 clusters, 300 spanning
the development/test boundary, and **474 test isolates (5.9%) have a
development clone**. Country separation did not prevent genomic leakage.
Single-linkage chains inflate clusters (largest 2,284 across 14 countries), so
the correction operates on pairs: **drop the 912 development isolates within 12
SNPs of any test isolate**, phenotype never consulted, **test partition
preserved in full** (27,912 total; development 19,861 at prev 0.2754).

**rpoB coordinates validated against the reference** (`Rv0667`,
759,807–763,325): 3,519 bp, TTG…TAA, 1,173 codons, no internal stops, and
codons 435=D / 445=H / 450=S — tying annotation, reference and WHO codon
numbering together. Both representations built with missingness as an explicit
third state; RC involution verified.

**No non-circular explanation ground truth exists.** WHO v2 is frozen and
version-pinned (confirmed identical to what Release 3's `EFFECTS.parquet`
ships), but only **8 of 26** WHO-associated codons are rifampicin contacts in
PDB 5UHB — **S450 (7.49 Å) and H445 (11.70 Å) are not** — so structural
contact would score the most important explanation a model could give as
wrong. CARD is a strict superset of the WHO set, so it is broader curation,
not independent confirmation. Causality is reported **NOT MEASURABLE**.

**Conditions before Phase B:** apply the ≤12 SNP correction; never touch the
test partition until everything is frozen; report with and without the 293
non-*M. tuberculosis* isolates (incl. 80 BCG vaccine strains, near-
deterministically susceptible); never use WHO grades or `EFFECTS` predictions
as training labels; claim agreement, not explanation correctness.

## Step 10A Corrective Audit (Complete)

Review of commit `2514d7d` found four implementation defects. All four were
real, and two had produced **incorrect published numbers**. No model trained.
**Decision: CONDITIONAL GO for Phase B — verdict unchanged, conditions
strengthened.** → [report](../reports/step_10a_corrective_audit.md)

The superseded outputs are preserved in `results/step_10a_superseded/`.

1. **The pruning bound was unsafe.** The search used
   `d >= |A xor B| - |skip_a| - |skip_b|` over (position, allele) codes, with
   the justification that multi-allelic positions make it conservative. That
   reasoning was backwards: such a position contributes two code entries but
   one difference, so the expression can *exceed* the true distance. A
   constructed pair at true distance 20 with one multi-allelic position scored
   21 and **was discarded**. Fixed by defining the bound over positions, with
   a proof; 4,000 adversarial pairs in a collision-dense space show no
   violations.
2. **"Comparable positions" was not a measure of genomic information.** The
   100-position floor counted only shared *variant* positions, so two
   genuinely identical genomes would be scored uninformative. Replaced by
   genome-level callability (`TB_COVERAGE >= 95%`, `TB_DEPTH >= 15x`), which
   536 isolates fail.
3. **The 235 isolates with no `VARIANTS` rows are missing data, not
   reference-identical.** Coverage >=97.6% and median depth 77.8x; they span
   lineages 1-3, which cannot be zero SNPs from a lineage-4 reference; and 120
   carry `EFFECTS` rows regardless. Excluded from the search.
4. **Indels were discarded.** rpoB indels exist — 103 in the filtered cohort,
   278 raw records across 75 distinct variants — and five of the eight
   commonest sit inside the RRDR. The reported `indels_inside_rpoB = 0` is
   **withdrawn**, and the claim that indels were "carried as features" was
   false when written; both are now correct.
5. **Feature-frequency selection leaked.** The 1% threshold was fitted across
   the whole cohort, letting test genomes choose the feature vocabulary. Now
   partition-aware, with per-fold refitting as a binding Phase B rule.

**Recomputed (job `494853`, 11h09m, 408,651,166 pairs):** 104,331 raw pairs
(down from 149,451, almost all of the drop being the spurious distance-0
clique the 235 isolates used to form), **99,555 valid pairs**, and leakage
slightly *larger* than reported — **483 test isolates with a development clone
at <=12 SNPs, not 474**, and **926 development removals, not 912**. The
unsafe bound could only ever discard close pairs, so the superseded run
**under-reported** leakage. After correction: 27,898 isolates, development
19,847 (prev 0.2753), **test 8,051 unchanged**, and **zero residual valid
cross-partition pairs at <=12 SNPs**. 580 such pairs survive only because a
genome fails callability and are flagged as a sensitivity analysis.

One superseded headline was itself inflated: sublineage blocking would have
missed **13.0%** of close pairs, not the reported 37.2% — the original figure
was distorted by the same degenerate clique. The conclusion is unchanged.

**No scientific conclusion is reversed.**

## Step 10 Phase B — Real rifampicin resistance prediction (Complete)

Three model families on the leakage-purged CRyPTIC Release 3 cohort. The
sealed country-held-out test set was scored **once**, after the protocol was
frozen from development data alone. **StrandGuard is not implemented and Step
11 is not started.** → [report](../reports/step_10b_amr_prediction.md)

**Cohort.** 28,824 eligible − 926 leakage-purged (<=12 SNPs) − 235 with
missing variant data = **27,663**. Development **19,714** (prev 0.2770, 11
countries), test **7,949** (prev 0.3940, 4 countries). The 531 low-callability
isolates were retained and reported stratified. Feature selection was refitted
inside every fold, and **448 training isolates were purged across folds** as
cross-border clonal neighbours — country holdout alone was not sufficient.

**The headline StrandXAI finding replicates on a real clinical task.** A CNN
on authentic rpoB sequences predicting real rifampicin phenotypes agrees with
itself on a sequence and its reverse complement at **0.4574 in development and
0.3809 on test** — below chance — while classifying at **AUROC 0.97**. RC
augmentation lifts agreement to 0.8963 / 0.9760 at no discrimination cost
(test AUROC 0.9733 vs 0.9739).

**Why below chance, not at it.** A diagnostic on development data shows the
unaugmented model assigns probability **0.9999 to every reverse-complemented
sequence** — RC positive rate exactly 1.0000. It does not disagree randomly;
it collapses to one confident class, so agreement equals the forward positive
rate (0.2437 measured against 0.2437 predicted). Augmentation removes it
(RC positive rate 0.2843 vs forward 0.2930).

**Discrimination metrics hide it.** Unaugmented and augmented CNNs differ by
0.0006 test AUROC and by more than 0.59 in RC agreement. AUROC alone would
have concluded augmentation is unnecessary.

**The WHO catalogue adds almost nothing over a positional rule.** Catalogue
rule 0.8768 AUROC vs catalogue-free RRDR rule 0.8746 in CV — inside a ±0.13
fold spread — and the catalogue rule is *worse* on AUPRC. The comparison
already favours the catalogue, whose grades derive partly from CRyPTIC.

**A one-line rule is a strong baseline.** "Any SNV in rpoB codons 426-452",
untrained, reaches test AUROC 0.9324 (sens 0.9017, spec 0.9630). The best
learned model gains ~4 AUROC points. Genome-wide features *hurt* (AUPRC
0.9216 -> 0.8568); the dnaE1 control region changed nothing, a clean negative
control.

**Honest negatives.** Test AUROC (0.93-0.97) exceeds CV (0.87-0.93) only
because the test countries contain no near-degenerate fold — Sweden is 94%
resistant and Spain 2.4%, where every model collapses. Isotonic calibration
fitted on development **failed to transfer**, making the unaugmented CNN's ECE
eight times worse (0.0333 -> 0.2573). Lineage 1 is consistently weakest
(AUROC 0.9101 vs 0.9783 for lineage 4). Both prespecified sensitivity
scenarios changed test AUROC by <0.002.

## Step 10B claim audit (Complete)

Review found the headline reverse-complement statistic was compared against an
invalid baseline. No model was retrained, the frozen protocol was unchanged,
and the sealed test partition was not read again.
→ [report](../reports/step_10b_claim_audit.md)

**Withdrawn: the 0.5 "chance agreement" baseline.** Agreement between two
binary predictors has chance level `p_f*p_r + (1-p_f)(1-p_r)`, not 0.5.
**Cohen's kappa is exactly 0.000 in every seed** — the observed agreement
equals the marginal expectation, so the "below chance" number carried no
information beyond a degenerate reverse-orientation marginal. The same holds
on test: the published sensitivity, specificity and prevalence imply a forward
positive rate of 0.3809, and the published agreement is 0.3809.

**Retained and strengthened: the phenomenon itself.** Measured as
**reverse-orientation AUROC** — threshold-free and marginal-free, so no chance
baseline is needed — the unaugmented CNN falls from **0.9845 forward to 0.4834
reverse** (3 seeds: 0.6489 / 0.3568 / 0.4446) while the RC-augmented CNN holds
**0.9853** at identical forward performance (0.9844). The failure is not
mis-thresholding: the *ranking* is destroyed.

Agreement and kappa are **not reportable** headline statistics here at all:
one RC-augmented seed produced an all-positive marginal in both orientations,
giving a degenerate agreement of 1.0000 and undefined kappa despite AUROC
0.9843.

**Other fixes.** Non-standard `NaN` in `test_results.json` repaired in place
(`metrics.json_safe`, `allow_nan=False` on every write). Species sensitivity
supplied from saved out-of-fold development predictions: non-*M. tuberculosis*
is 1.32% of development and 0.38% of test, and excluding it moves AUROC by
**<=0.001 for every model** — the shortcut is not operating. Prediction
robustness and explanation faithfulness are separated explicitly; Step 10B
licenses no claim about attributions.

## Step 10C — Independent experimental ground-truth feasibility (Complete)

Searching for explanation-evaluation ground truth that is **not** circular with
CRyPTIC phenotypes or WHO grades. Feasibility only; Step 10D is not
implemented and Step 11 is not started.
→ [report](../reports/step_10c_independent_ground_truth.md)

| Family | Verdict |
|---|---|
| rpoB deep mutational scan (Choudhury 2023) | **CONDITIONAL GO** |
| Mycobacterial functional assays | **NO-GO** |
| Reg-Seq (Ireland 2020) | **GO — faithfulness only** |
| Step 10D benchmark | **CONDITIONAL GO** |

**rpoB DMS.** ENA `PRJEB59215`, Dryad `10.5061/dryad.n8pk0p30n` + `zw3r228c4`,
**CC0-1.0**, 52 GB, ~6,000 rpoB variants in *E. coli* K-12. Fully independent
of CRyPTIC and WHO. Overlap established by a verified coordinate chain: UniProt
`P9WGY9` carries six extra N-terminal residues (`MLEGCI`) so genome codon c =
UniProt c+6, and alignment to *E. coli* `P0A8V2` (56.8% identity) maps
RRDR 426-452 to **E. coli 507-533**, independently reproducing the textbook
definition. 93 of our 807 rpoB features (11.5%) and 26 of 27 RRDR codons fall
in that window. **Blocking condition:** the deposited per-condition files are
carbon sources and CBR703, with no rifampicin file; a rifampicin selection
score is described in the methods but must be confirmed inside the 3.7 GB
combined table. Fitness is also not MIC and not resistance.

**Mycobacterial functional assays: NO-GO.** 1,502 of 1,599 WHO v2 rpoB entries
have an empty comment, 91 say only "Mutation from literature", and CARD's rpoB
model has 0 PMID rows. No retrievable per-variant functional dataset exists;
what does exist is scattered paper tables drawing on the same literature the
catalogue does, so it would not be independent either.

**Reg-Seq: GO, for faithfulness only.** `RPGroup-PBoC/RegSeq` verified, 2,688
files, **1,279 energy matrices and 1,255 information footprints** — per-base,
experimentally measured regulatory importance, exactly the label shape the
project lacked. Zero overlap with rpoB, so it cannot validate the TB model;
it validates the *method*.

**A distinction Step 10D must not blur.** RC invariance is biologically
**valid** for the TB rpoB locus (double-stranded DNA, reads from both strands)
and **invalid** for Reg-Seq promoters (transcription is directional; the
reverse complement is a different regulatory object). Testing RC invariance on
Reg-Seq would manufacture a false negative.

**Step 10D proposal.** Error labels defined from measured information
footprints without reference to any model; bases below measurement noise are
NOT EVALUABLE with their own denominator; seven baselines including random
flagging at matched coverage; primary evaluation is the **risk-coverage curve
and AURC** with a cluster bootstrap, pre-registered.

## Step 10C follow-up — what the experimental data actually contains (Complete)

The first Step 10C pass judged availability from metadata. This pass opened the
files, and three verdicts moved. No model was trained or retrained; Step 10D is
not implemented. → [report](../reports/step_10c_followup_ground_truth.md)

**The rpoB DMS does not contain a rifampicin measurement.** The publisher's
Source Data is retrievable (Springer static, 499 KB, 17 sheets) and **no sheet
mentions rifampicin**. The measured quantities are Glucose fitness, Stringent
(relA/spoT) fitness and enrichment, CBR703 enrichment, conservation and
structural distances. Positional coverage is excellent — 1,067 E. coli residues
spanning 301-1367, including **all 27 RRDR positions** — but of the wrong
phenotype. Dryad now blocks programmatic access (401 on the API, 403 on
file_stream), so the CC0 bulk data is not machine-retrievable here either.
**Growth fitness is not resistance**, so this is **NO-GO** as a rifampicin
ground truth and CONDITIONAL only as a source of measured mutation effects.

**Zhao et al. 2024 exists and cannot be obtained.** PMID 38537722: an L5-swap
mass allelic-exchange method in mycobacteria producing a library of **all
single-amino-acid RRDR mutations** in *M. smegmatis*, naming Q513, D516, S522,
H525, R529 and S531 — all inside our RRDR window. Step 10C's claim that no such
mycobacterial experiment exists was **too strong and is corrected**. But Europe
PMC reports `isOpenAccess: N`, `hasSuppl: N`, one full-text URL marked
"Subscription required", no accession in the abstract and no ENA hit. (Unpaywall
reported hybrid OA with the DOI as best location; that is misleading — the DOI
resolves to a paywall.) It is also a **growth** screen. **NO-GO**: the obstacle
is publication practice, not scientific absence.

**Reg-Seq: the bulk artifacts are inferred, not measured.** The repository ships
1,277 energy matrices and 1,249 information footprints — both MCMC/mutual-
information **inferences** — while raw mutation-to-expression measurements
appear for exactly **one** promoter (ykgE). Raw data lives in SRA PRJNA599253 and
would require re-running the pipeline, so held-out *measurement*-level validation
is not available off the shelf.

**A negative pilot result: footprints are too sparse to threshold.** Mutual
information cannot be negative, so negative entries estimate noise. Over 40
sampled footprints (6,400 positions): **45.5% are negative**, only **1.8%**
exceed 2x the noise floor, the median 160-bp profile has **2** evaluable
positions, and 14 of 40 have none. The footprint-threshold error label proposed
by the first Step 10C pass is **withdrawn**.

**What replaces it: the annotated binding windows.** Energy-matrix filenames
encode the authors' own binding-site calls. All 1,277 parse and fall inside the
160-bp profile, giving **662 promoter x condition samples**, **24,949 labelled
positions** and a **23.6% positive rate** — a well-posed per-base target whose
random baseline is 0.236, not 0.5.

**Two targets, kept apart.** Target A (biological relevance: do attributions
land where mutations have measurable effects?) is **weak** — fitness only, wrong
organism, no rifampicin readout, and every statement must name phenotype and
organism together. Target B (model faithfulness: do attributions identify what
the trained model relies on, via held-out interventions?) is **strong**, because
the label is generated by construction.

**StrandGuard must not grade its own homework.** Occlusion is both a planned
reliability feature and a candidate faithfulness label. Three structural
separations are required and are enforced by test: a **mutation-level** split
into disjoint scoring and label position sets fixed by seed; a **promoter-level**
train/calibration/test split with no promoter in two splits; and a
**feature-definition ban** forbidding any reliability feature computed from the
label set or any label computed from the scoring set.

**Step 10D: CONDITIONAL GO (narrowed).** Binding-window labels, no footprint
thresholding, no RC reliability on Reg-Seq, Targets A and B never averaged, and
the Step 10B sealed test partition never reused.

## Step 10D — benchmark design and feasibility assessment (Complete; not implemented)

Design and assessment only. Step 11 is not started and StrandGuard is not
trained. → [report](../reports/step_10d_design.md)

**Bolourchi et al., PNAS 2025 (`10.1073/pnas.2424307122`, PMC12337354, open
access) supplies the first genuinely independent resistance labels.** Dataset
S1 holds 1,393 per-mutation records with an explicit **`Origin`** field:
**759 `Lab-generated`** (laboratory mutants) against **634 `Isolate`**
(clinical association). Distinct E. coli-numbered substitutions: 59 from lab
mutants, 77 from isolates, **26 lab-only**. **44 lab substitutions fall inside
the RRDR**, mapping (verified offset: E. coli position - 81) onto **15 of our
genome codons**, all inside our RRDR window, all covered by our feature space.

**The M. tuberculosis evidence is overwhelmingly circular**: 346 of 364 Mtb
rows are `Isolate`. The 18 lab-generated Mtb rows come from four references -
Ramaswamy1998, Billington1999, Morlock2000, Campbell2001 - **all predating
CRyPTIC (2017+) and the WHO catalogue (2021+)**, and all site-directed or
allelic-exchange work. Independence holds by construction of history.

**Reg-Seq binding windows are reclassified.** They are the authors' own
inferred calls, chosen during MCMC energy-matrix fitting: one inferential step
from the measurement and two from the biology. They are a **biological-
concordance proxy** - "agreement with a published analysis" - and may never be
called independent experimental ground truth.

**An independent faithfulness oracle via intervention families.** Interventions
are partitioned and the partition is enforced by test: scoring may use only
**F_rc** (reverse complement, TB only) and **F_var** (operator variation); the
oracle may use only **F_occ** (occlusion) and **F_sub** (base substitution).
No family appears on both sides, so StrandGuard cannot define the labels it is
graded against. The oracle is model-internal and biology-free: it answers only
"does this model rely on this position".

**The error target** is `1 - AveragePrecision(oracle_label, |attribution|)`
over label positions, with NOT-EVALUABLE positions (reliance within 2 SD of
zero) carrying their own denominator, tau sensitivity at three quantiles, and
a paired cluster bootstrap. Five leakage controls: position-level, unit-level,
family-level, threshold-level, and the spent Step 10B test partition.

**The candid assessment.** The evidence **strongly supports a robustness and
evaluation-methodology contribution** (forward AUROC 0.9845 vs reverse 0.4834,
restored to 0.9853 by augmentation, with a measured mechanism) and only
**weakly supports a new explanation-reliability algorithm**. Three reasons:
the independent label set is 15 codons / 44 substitutions; those labels are
**shared across isolates, so the effective sample size is ~15 clustered units,
not ~8,000**; and the hardest baseline (occlusion on scoring positions) is the
same measurement type as the oracle, so headroom may be small by construction.

**Therefore: run the headroom test first** - the correlation between reliance
on the scoring positions and on the label positions. If it is high, the
benchmark cannot demonstrate a method contribution and no algorithm design
will fix that. Frame the paper as robustness and evaluation methodology;
include StrandGuard only if the headroom test passes and it beats the
occlusion baseline by a pre-registered margin.

**Step 10D: CONDITIONAL GO, scope narrowed to evaluation methodology.**

## Step 10D audit and headroom pilot (Complete) — NO-GO for a novel algorithm

Critical design audit plus the pre-registered headroom test. Development data
only; the sealed Step 10B test partition was never read. StrandGuard is not
implemented or trained. → [report](../reports/step_10d_audit.md)

**Three design defects fixed.** (i) The PNAS S1 row count is **1,393**, not
1,392: the file has no trailing newline, so subtracting a header from `wc -l`
was wrong, and 759 + 634 = 1,393 exactly. The permissive test is now exact.
(ii) The intervention-family type ban is **withdrawn as incoherent** - `F_var`
contained zero-masking, which *is* occlusion, and random substitution, which
*is* substitution, so it forbade nothing while implying a guarantee. It is
replaced by **position disjointness**, asserted at construction. Global
transforms such as reverse complement are permitted because they do not differ
from the input *only* at label positions. **Leakage** (the score reads the
label, prevented structurally) is now distinguished from **trivial
predictability** (the score correlates with the label legitimately), which is
what the headroom test measures. (iii) Independence is split: these labels are
independent of **CRyPTIC** by date and method, but independence from the **WHO
catalogue is NOT ESTABLISHED** - no citation was found in tbdb or the WHO
narrative, and absence of a citation is not independence.

**The oracle is formalised.** Zero-positive and all-positive isolates are NOT
EVALUABLE with their own denominator. Average precision is corrected against
an **empirical random-ranking baseline computed per isolate**, because
subtracting the prevalence leaves a positive finite-sample bias: a random
explanation scores -0.012 +/- 0.082 after the correction and a perfect one
0.647. Attribution ties are broken by a seeded permutation, without which a
constant explanation inherited the label order and scored 0.25.

**The pre-registered headroom test failed.** Spearman correlation between
reliance on the scoring positions and reliance on the label positions:
**+0.9406, +0.9409, +0.9421** at the three thresholds. Occlusion on positions
the oracle never uses nearly determines the oracle. This is not leakage - the
position sets are disjoint - it is reliance being spatially smooth across one
short locus.

**Two further negatives.** Feature-error correlations **flip sign across
thresholds** (confidence: +0.699, -0.439, +0.653 as the label positive rate
moves 0.406 -> 0.212 -> 0.099), so the apparent signal tracks label prevalence
rather than explanation quality. And **occlusion on scoring positions is
indistinguishable from prediction confidence** (rho +0.707 vs +0.699; AURC
-0.1305 vs -0.1306), so the intervention machinery adds nothing over the free
feature.

**Pilot limitation, stated.** Holding out three countries gives a cluster-level
effective n of 3, so every confidence interval in the feature comparison is
uninterpretable; that conclusion is "not demonstrated", not "demonstrated
absent". The headroom finding is unaffected, being an isolate-level correlation
over 464 isolates.

**Effective sample size, separated.** Biological validation is capped at
**~15 codons** (44 lab substitutions, labels shared across isolates).
Faithfulness is capped at **<=11 countries** (3 in this pilot). Adding isolates
raises neither.

**Decision, following the pre-registration rather than relitigating it:**

| Component | Decision |
|---|---|
| Novel explanation-reliability algorithm (StrandGuard) | **NO-GO** |
| Step 10D as a method benchmark | **NO-GO** |
| Step 10D as a descriptive instrument | **CONDITIONAL GO** |
| Robustness and evaluation methodology | **GO** |

These are properties of the task, not of the scoring function: for a
convolutional model over one short locus, reliance is spatially smooth. A
different task would be needed - multiple distant loci or genuinely sparse
dependence, and more than 11 independent clusters - and neither exists in this
project's data. The reverse-complement result is untouched and remains the
contribution: forward AUROC 0.9845 against reverse 0.4834, restored to 0.9853
by augmentation.

## Step 10D independent audit (Complete) — the previous NO-GO reasoning is withdrawn

Independent audit of the headroom pilot in `3929136`, plus one fresh
exploratory experiment on disjoint held-out development countries. StrandGuard
is not implemented; the sealed Step 10B test partition was not read.
→ [report](../reports/step_10d_independent_audit.md)

**The previous NO-GO rested on the wrong statistic, and the pilot's own
numbers contradicted it.** The decisive quantity was reported as
rho(mean reliance on S, mean reliance on L) = 0.94, from which I concluded
that occlusion-on-S nearly determines the oracle. That correlation is between
two isolate-level *sensitivity summaries*; it does not measure whether a score
predicts explanation error. The pilot had already measured the latter:
**occlusion-on-S failed to beat a random ranking at two of three thresholds.**
Two further defects compounded it - score *direction* was never checked
(occlusion-on-S had rho +0.707 with error and was scored as if higher meant
more reliable), and intracluster correlation was *assumed* to be 1.0 rather
than estimated. **The reasoning is withdrawn as unsupported.**

**Implementing the position-level NOT-EVALUABLE rule stopped the benchmark
dead, and that is the real finding.** Per-position reliance has median
|dp| = 0.000975 against a measured instability SD of 0.002928. Every threshold
the original pilot used sat **below the noise floor** - 0.08x, 0.16x and 0.56x
the SD - and only **2.75%** of positions exceed 2x SD. With the rule enforced,
no threshold retained enough evaluable isolates. **The original oracle was
thresholding noise**, which explains the sign instability across tau and the
apparent tracking of label prevalence.

**The decisive result: the oracle is not reproducible across equally good
models.** Two CNNs trained on identical data with different seeds reach AUROC
0.9948 and 0.9951. Their per-position reliance has **Spearman +0.0006** -
zero. The median absolute disagreement (0.000923) equals the median signal
(0.000975). Positive-label Jaccard is 0.147 / 0.131 / 0.171 at the three
thresholds, against chance expectations of 0.176 / 0.111 / 0.053 - **at or
below chance at the loosest threshold**. The Pearson value of 0.40 comes
entirely from a heavy tail where a few genuinely large-reliance positions do
agree.

> "Which positions does this model rely on" is **not a stable property of the
> model** for this task. It is a property of the particular trained instance.

**Decisions.** The benchmark as constructed is **NO-GO** because the oracle is
not reproducible - not, as previously claimed, because a free baseline solves
it. A novel explanation-reliability algorithm on *this task* is **NO-GO**: the
target is unidentifiable at position level. An **ensemble-defined oracle
restricted to above-noise positions** is **EXPLORATORY** and untested; it is
the one route this project's data could support. The robustness and
evaluation-methodology contribution is **GO** and untouched.

**What would establish headroom:** a task that is not saturated (AUROC 0.995
makes reliance arbitrary), reliance above the noise floor, reliance defined
over a seed ensemble rather than one instance, sparse spatially separated
dependence across multiple loci, more than 11 independent clusters, and
multiple explanation methods spanning real quality differences. Only the
ensemble definition is achievable with this project's data.

**Protocol hygiene.** The original pre-registered pilot (held-out Spain,
Sweden, United Kingdom) is preserved unchanged. The audit is a separate
exploratory experiment with a new seed and disjoint held-out countries
(Australia, Brazil, Peru, South Africa, Switzerland). Any redesigned benchmark
needs a new frozen protocol and fresh evaluation data.

## Step 10D correctness audit (Complete) — previous negative conclusions withdrawn

Correctness repair of `4cff61e` plus three exploratory experiments. StrandGuard
is not implemented, the sealed Step 10B test partition was not read, and **no
protocol has been frozen and no readiness is claimed**.
→ [report](../reports/step_10d_correctness_audit.md)

**A BatchNorm defect invalidated the noise estimate.** Stochastic inference
used `model.train()`, but the CNN has four `BatchNorm1d` layers: train mode
switches them to batch statistics *and mutates* `running_mean`/`running_var`.
Verified - one forward pass in train mode changes the state-dict fingerprint.
In the audit script the attributions were therefore computed on a mutated
model. The fix enables only Dropout modules, keeps BatchNorm in eval, and a
state fingerprint makes the no-mutation claim checkable: **0 of 4 BatchNorm
modules in train mode, parameters and buffers unchanged**.

**The four noise sources are now separate**, and they are nothing alike:
numerical inference **0.000000** (deterministic evaluation is exactly
repeatable), MC dropout **0.0078**, across trained seeds **0.00064**, across
intervention operators **0.00043**, against a median reliance of 0.0010. MC
dropout is the largest perturbation by an order of magnitude and the least
relevant, since the oracle is defined on a deterministic model.

**The degeneracy was my choice of uncertainty, not a property of the task.** A
confident negative needs `reliance + k*SD < tau` and reliance is non-negative,
so whenever `k*SD >= tau` no negative can exist. Building the three-way labels
under each source separately:

| uncertainty | SD | positives | negatives | isolates | non-degenerate |
|---|---|---|---|---|---|
| numerical only | 0.000000 | 13,961 | 34,039 | 230 | **yes** |
| operator only | 0.000681 | 1,992 | 22,976 | 230 | **yes** |
| MC dropout only | 0.016236 | 490 | **0** | 0 | no |
| operator + MC | 0.016250 | 89 | **0** | 0 | no |

**ICC was never 1.** Measured at 0.000-0.495 depending on configuration, giving
effective n between 6 and **222** - not the 3 previously asserted. Explanation
error also has real spread under operator-only uncertainty (sd 0.13).

**Cross-seed agreement does not replicate** (+0.0006 previously, **+0.5952**
recomputed on a clean checkpoint) and was the wrong criterion anyway:
faithfulness is defined relative to a particular trained model, so two equally
accurate networks are entitled to rely on different features.

**Headroom: UNDETERMINED.** With direction frozen on calibration countries,
prediction confidence beats a random ranking in five of six configurations but
**every interval contains zero**, with effects <= 0.08 AURC over three
evaluation clusters. That is underpowering, not evidence of absence.

**Withdrawn:** the oracle-not-identifiable claim, the benchmark-is-degenerate
claim, the effective-n-of-3 figure, and the claim that explanation reliability
is unidentifiable on this task. All four were artifacts of the defects above.

**Status:** benchmark construction **FEASIBLE** (operator-only uncertainty);
headroom **UNDETERMINED**; StrandGuard **NOT AUTHORISED** (no frozen protocol);
robustness contribution **GO**, untouched. A decision needs a frozen protocol,
more than three evaluation clusters, fresh data, and a pre-registered minimum
effect size. Do not force StrandGuard and do not switch biological task - the
pessimism came from measurement error, not from rifampicin resistance.

## Step 10D final protocol (Complete) — NO-GO for StrandGuard, on substantive grounds

Protocol design plus one country-cross-fitted development experiment.
StrandGuard is not implemented, the sealed Step 10B test partition was not
read, and **no confirmatory protocol is frozen**.
→ [report](../reports/step_10d_protocol.md)

**Operator-only "uncertainty" was not an uncertainty.** `|r_mask - r_sub|/2`
was used as a standard deviation; it is the **half-range** of two values (the
sample SD of two values is `|a-b|/sqrt(2)`), and two hand-chosen operators are
not a random sample, so the interval had no coverage meaning. Replaced by an
explicit **consensus rule** - unanimous agreement across operators, otherwise
NOT EVALUABLE - with operator consensus, confidence intervals and ground truth
now named as three different things.

**The operator defines the estimand.** `reliance_F` is a different quantity for
each intervention family, so disagreement is not error to average away. And
masking with N is suspect: the N token occurs at frequency **6.03e-05** in the
sequence matrix, yet masking shifts predictions **1.79x** more than
substituting a real base. The two operators agree only moderately across folds
(rho **+0.419 to +0.866**, mean **+0.614**).

**Labels transfer badly between countries.** Leave-one-country-out over all 11
development countries with tau fitted on a calibration country: **3 of 11 folds
(Australia, Sweden, United Kingdom) yield fewer than 10 evaluable isolates**,
because tau lands almost entirely above or below the held-out country's
reliance distribution and no isolate retains both classes.

**The benchmark is valid.** The synthetic quality ladder is recovered
**monotonically with concordance 1.00** (very_strong -0.388 through anti
+0.051), and real attributions land at the informative end (input x gradient
**-0.4394**, saliency -0.3108). A null result under this benchmark is therefore
interpretable rather than vacuous.

**And a free baseline already takes the signal.** Paired across the 8 usable
folds:

| comparison | mean dAURC | 95% CI | folds | vs 0.05 gate |
|---|---|---|---|---|
| confidence - random | **-0.0568** | [-0.1044, -0.0091] | 6/8 | meets |
| occlusion_on_S - random | -0.0578 | [-0.1045, -0.0112] | 7/8 | meets |
| **occlusion_on_S - confidence** | **-0.0011** | [-0.0039, +0.0018] | **2/8** | **45x below** |

**Gates:** G1 validity PASS, G2 stability PASS (fragile, 8/11), G3 signal
exists PASS, **G4 headroom above a free baseline FAIL** (by a factor of 45.8),
**G5 confirmatory data FAIL**.

**Confirmatory data does not exist within reach.** Of 20,418 Release 3 isolates
never used by Step 10B, 18,265 are pooled ENA/site.00 with no country
structure and 1,952 are leftovers at already-used sites. **Ireland (site 35,
201 isolates) is the only genuinely unused country - one cluster**, which
cannot support a cluster-aware confirmatory test.

**Decision: NO-GO for StrandGuard**, and this negative is **substantive rather
than a measurement failure**. The three previous negatives were artifacts - a
BatchNorm-contaminated noise floor, a degenerate label rule, a statistic that
did not measure the target. This time the benchmark works, passes its own
positive control, and shows that the signal it measures is already captured by
`|p - 0.5|`. **Benchmark feasibility is not evidence of methodological
novelty.**

What survives is the paper: the reverse-complement collapse (forward AUROC
0.9845, reverse 0.4834, restored to 0.9853 by augmentation), the marginal-aware
analysis, the provenance audits, and now a clean negative result with a working
positive control - on a near-saturated single-locus genomic task,
intervention-based explanation-reliability scoring does not improve on
prediction confidence.

