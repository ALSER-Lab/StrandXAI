# Step 12 — Stage 1 novelty audit: predicting variant replication from read evidence

**Decision: STOP as scoped.** A narrow REVISE exists but I would bet against it.

No compute spent beyond literature verification. No data downloaded. No job submitted.
Per the brief — *"If the proposed contribution is already covered, explain the overlap
before spending compute"* — this is that explanation, delivered before Stage 2.

---

## 1. The blocking finding

**SeqQC-Former is already published, and it occupies architecture + task + dataset +
split strategy + scoping caveat.**

> Zubair M, Li J, Wang Z, Qian J. *SeqQC-former: A sequence-quality fusion framework for
> QC-aware review prioritization of candidate somatic SNVs in cancer genomics.*
> **Computational Biology and Chemistry**, 2026. DOI `10.1016/j.compbiolchem.2026.109348`.
> PMID 42648276. First published **2026-08-26** (≈10 weeks ago). Not open access.

| Proposal element | SeqQC-Former |
|---|---|
| sequence + quality fusion model | **yes** — "integrates the local nucleotide context with read-level quality-control (QC) covariates derived from matched tumor-normal sequencing data" |
| candidate somatic SNV prioritization | **yes** — that is the stated task |
| SEQC2 | **yes** — 89,447 candidate loci (1,378 positive / 88,069 negative) |
| chromosome-held-out splits | **yes** — "chromosome-held-out validation, which aims to reduce potential genomic-position leakage" |
| scoped to QC, not biological truth | **yes** — "designed not to infer biological truth but to support post-calling review and prioritization" |
| baseline ladder incl. tabular models | **yes** — beat "classical machine-learning baselines", DeLong p < 0.01 |
| external application | 53,164 glioblastoma variants |

Reported: AUROC 0.9479, AUPRC 0.9448.

**The sentence that matters most for us:**

> *"Ablation analyses revealed that structured QC covariates provided the dominant
> predictive signal under the current SEQC2-derived labeling regime."*

That is the proposed Stage-4 result — B2 (tabular QC) carrying the signal, the richer
sequence model adding little — **already published, by the closest prior work, from its
own ablation.** Running the B1/B2/B3 ladder on SEQC2 would reproduce their ablation.

This is the fourth time in this project that the elaborate mechanism's own evidence
points at the cheap baseline. Here we get it for free, before spending anything.

---

## 2. Verified prior work

| Work | Status | What it already does |
|---|---|---|
| **SeqQC-Former** (above) | verified, Comput Biol Chem 2026 | see §1 |
| **RePlow** — Kim et al., *Nature Communications* 2019, [10.1038/s41467-019-09026-y](https://link.springer.com/article/10.1038/s41467-019-09026-y) | verified | library-level **technical replicates** for low-VAF somatic detection; replication-as-evidence is established |
| **StratoMod** — NIST/Baylor, *Communications Biology* 2024, [PMC11471861](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11471861/) | verified | **interpretable** prediction of sequencing/variant-calling errors; quantifies FN as well as FP likelihood |
| **DeepSomatic** — Google, [bioRxiv 2024.08.16.608331](https://www.biorxiv.org/content/10.1101/2024.08.16.608331.full.pdf) | verified | DeepVariant-derived somatic caller; tumour+normal pileup tensors, CNN. *Name collision:* an unrelated 2018 Roche "DeepSomatic" exists |
| **SPLASH / SPLASH2 / SPLASH+** — Chaung et al., *Cell* | verified | reference-free anchor–target k-mer statistics on raw reads |
| **Invariant Rationalization** — Chang, Zhang, Yu, Jaakkola, ICML 2020, PMLR 119:1448–1458 | verified | environment-invariant rationale selection to exclude spurious correlation |
| **Towards Explaining Distribution Shifts** — Kulinski & Inouye, ICML 2023, PMLR 202:17931–17952 | verified | interpretable transport maps between source and shifted distributions |
| **Interpretable Distribution Features with Maximum Testing Power** — Jitkrittum, Szabó, Chwialkowski, Gretton, NIPS 2016 | verified | locations maximising two-sample test power as an interpretable summary of *where* distributions differ |

### Could not verify — recorded explicitly

- **Readformer.** Two searches (standard and extended) returned nothing under that name.
  Adjacent real work exists — DeepConsensus (gap-aware transformer for read correction),
  Lerna, MetaTransformer — but none is called Readformer. **Please supply a DOI or
  author list**; if it is a transformer over read sets it would be a second direct
  overlap and would change this assessment.
- **2-kupl.** Not found in either search. Please supply a reference.

---

## 3. What would actually remain, and why each piece is weak

Three things in the brief are genuinely *not* in SeqQC-Former:

**(a) The target is replication, not truth.** The brief's two-outcome separation —
replication in an independent library vs agreement with biological truth, with
unassessable sites excluded — is more careful than the prior work, which predicts
SEQC2-derived labels. This is the only real residue.

*The problem:* replication has a **closed-form analytical baseline**. Given `a` alt reads
of depth `n` at discovery and depth `m` in the replicate, the probability the replicate
shows ≥ k alt reads is a binomial (or beta-binomial, allowing overdispersion) tail in
`â = a/n`. That is parameter-free and costs nothing. This project has now hit four such
baselines — free confidence (10D), `|prediction|` (11), `d₂−d₁>2k` and MAPQ (11c),
`1/(1−ρ²)` (the explanation-identifiability audit) — and the elaborate method lost every
time. I would want that binomial baseline measured **before** anything else, and I expect
it to capture most of the achievable AUPRC.

**(b) Read- and base-level attribution.** This is the XAI contribution. *The problem:*
SeqQC-Former's ablation says the signal is dominated by structured QC covariates. An
attribution method would therefore be explaining a signal that is already tabular and
already interpretable — the StratoMod niche. Explaining depth and base quality with a
transformer is not an ICML contribution.

**(c) Read-set permutation invariance and RC consistency.** *The problem:* permutation
invariance over sets is Deep Sets / Set Transformer, standard since 2017–2019. RC
equivariance by construction is settled (Shrikumar 2017; Mallet & Vert NeurIPS 2021;
Caduceus 2024) — we established this in Step 11 and it closed StrandGuard-IC.

Classifying honestly, per the brief's own taxonomy: (a) is **application novelty**,
(b) and (c) are **architecture changes**. None is **methodological novelty** of the kind
NeurIPS/ICML main track requires.

---

## 4. A flag on the prior work's numbers

SeqQC-Former reports **AUPRC 0.9448 at 1.54% prevalence** (1,378 / 89,447), with
AUROC 0.9479. AUPRC ≈ AUROC at that prevalence is unusual — at 1.5% prevalence a random
classifier scores AUPRC 0.015, so this implies near-perfect separation.

The authors flag the likely reason themselves: *"the SEQC2-derived labels contain
QC-associated information; these results should be interpreted as an evaluation of
QC-aware prioritization capability rather than an independent validation of biological
variant correctness."*

Two consequences. First, it is a **weak target to beat** — beating a possibly
leakage-inflated number proves little. Second, **the same leakage would affect us**,
because it comes from how SEQC2 labels were constructed, not from their model. The
brief's instruction to *"audit whether truth construction used the same held-out reads"*
is exactly right and would have to be answered before any number on this dataset means
anything.

---

## 5. Decision

**STOP on the proposal as scoped.** The architecture–task–dataset–split combination is
published, ten weeks old, and its own ablation delivers the finding our baseline ladder
was designed to discover.

**The narrow REVISE, if you want one.** Two framings survive Stage 1, neither of which
is the proposed transformer:

- *A measurement/audit paper:* quantify how much of "will this site replicate?" is
  determined by the analytical binomial model, and audit QC-label leakage in SEQC2-derived
  benchmarks. This is squarely the thing this project has proven good at — five artifacts
  and leakage problems caught so far. It is a solid Bioinformatics/GigaScience paper. It
  is **not** NeurIPS.
- *Nothing else.* I do not see an ICML/NeurIPS-track contribution here.

**What would change my mind:** a verified Readformer reference that is *not* a transformer
over read sets (removing an overlap I currently assume), or evidence that the analytical
binomial baseline leaves substantial headroom on real replicate data.

**What I am not doing without your go-ahead:** downloading SEQC2 BAM/CRAM data. That is
hundreds of GB into shared lab `$WORK` (currently 1.4 TB free across the whole project,
79% used), and CLAUDE.md requires asking first. Given a STOP recommendation at Stage 1,
spending that budget would be premature.

---

## Appendix — environment checked before this audit

```
node              login1 (no SLURM allocation)
$HOME             24 G total, 22 G free
$WORK (project)   6.4 T total, 1.4 T free, 79% used   [shared with the lab]
$WORK (mine)      6.7 G
partitions        devel (30 min, 0.1x) has idle nodes; mi2101x fully allocated
```
