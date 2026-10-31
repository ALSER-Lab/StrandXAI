# Step 6B — Genomic Foundation Models

**Status.** Complete.
**Commit described.** `e48b238`.
**Experiments.** Compatibility `488715`, superseded run `488743`, budget pilot `488857`, final run `488967` (46 m 23 s). All on `mi2101x`, 1x AMD Instinct MI210.
**Results.** [`results/step_06b/`](../results/step_06b/)

---

## 1. Objectives

Do the Step 3–6A findings about explanation evaluation survive a pretrained
genomic foundation model? Step 6A showed V2-B is learnable (0.948) once the
receptive field covers the 46 bp evidence span, and left open whether a model
with long-range attention behaves differently.

**Only one foundation model was evaluated.** Nothing here generalises across
foundation-model architectures, and no such claim is made.

## 2. Model selection

| Property | Value |
|---|---|
| Model | `InstaDeepAI/nucleotide-transformer-v2-50m-multi-species` |
| Revision (pinned) | `81b29e5786726d891dbf929404ef20adca5b36f1` |
| Parameters | 53,798,083 |
| License | **CC-BY-NC-SA-4.0** — non-commercial, consistent with this cluster's academic terms |
| Weights | 223.6 MB, SHA-256 `17e75af2…`, cached under `$WORK` |
| Tokenizer | non-overlapping 6-mers, vocab 4,107 |

`DNABERT-2` was **not** downloaded: the brief instructs not to fetch a second
large model before the primary one is verified, and the primary one worked.

**`trust_remote_code` was reviewed, not assumed.** The repository ships
`esm_config.py` and `modeling_esm.py`; both were read before enabling it.
Imports are torch/transformers/stdlib only, with no `exec`, `eval`,
subprocess, network or filesystem writes.

## 3. Software and ROCm compatibility

Three version combinations failed before one worked, each diagnosed rather than
worked around: the newest `huggingface_hub` needs `httpx2`; pinning the hub back
broke `transformers`' import; pinning `transformers` broke `tokenizers`. Final
working set, installed `--no-deps` so the ROCm torch module is untouched:

| Package | Version |
|---|---|
| torch | 2.10.0+rocm7.1 (module, unchanged) |
| transformers | 4.46.3 |
| tokenizers | 0.20.3 |
| huggingface_hub | 0.34.4 |

GPU checks (job `488715`), all passing: forward, backward (175 finite parameter
gradients), embedding-gradient attribution (8×26×512, finite and non-zero),
throughput 0.0122 s per 32×300 bp batch, peak memory 510 MB.

**The hipBLASLt defect is not CNN-specific.** The transformer aborts with the
identical `hipErrorFileNotFound` on every GEMM, and `DISABLE_ADDMM_CUDA_LT=1`
alone is **not** sufficient — `preferred_blas_library("hipblas")` is also
required. A first compatibility run failed for exactly this reason, because the
script imported torch directly and so never ran `strandxai.nn`'s workaround.

## 4. Tokenization and attribution mapping

This determines what the XAI numbers mean, so it is established empirically:

- **Non-overlapping 6-mers.** 150 bp → exactly 25 body tokens plus `<cls>`;
  300 bp → 50.
- **An 8 bp motif never aligns to a token boundary**, always straddling two or
  three tokens — 12–18 nt of span for 8 nt of signal.
- **A single `N` shatters the tokenization**: `ACGNTT` becomes six single-base
  tokens, not one 6-mer.

Two resolutions are therefore kept strictly apart and never pooled:

| Family | Mechanism | Resolution |
|---|---|---|
| saliency, input×gradient, IG | gradients w.r.t. **token embeddings**, summed over the 512 embedding dims, projected **uniformly** over each token's nucleotide span | **token** |
| in silico mutagenesis | one nucleotide edited, **whole sequence retokenized**, rescored | **base** |

The uniform projection is an assumption the model cannot settle — it never
resolves within a 6-mer — and is labelled as such throughout.

**Token-resolution ceiling.** A token-level method selects whole tokens, so it
necessarily drags in non-evidence nucleotides. The best achievable precision@16
is **0.803 (150 bp) / 0.811 (300 bp)**, computed per sequence by ranking tokens
by evidence density. A first version of this bound ordered evidence tokens
*positionally* and was exceeded by real attributions; a bound that can be
exceeded is not a bound, so it was corrected and a test now checks the property
against 200 random token-level maps.

**`zero_mask` is not run on the transformer.** An all-zero one-hot column is
not a nucleotide, and mapping it to `N` would change representation granularity
rather than content. Reported as an exclusion with its reason, not substituted.

## 5. Fine-tuning methodology — and a false negative that was caught

**This is the most important methodological event in Step 6B.**

The first full run (job `488743`) used 10 epochs at lr 2e-5 and found **both**
foundation systems at chance: frozen 0.4986 (AUC 0.509), fine-tuned 0.5025
(AUC 0.559). That would have supported a striking headline — *a pretrained
genomic foundation model cannot learn the interacting-motif rule.*

It was wrong. The fine-tuned model's validation AUC was **still rising when the
epoch budget expired** (0.508 → 0.528 → 0.597). A budget pilot (job `488857`),
selecting on **validation AUC only** with the test split untouched, found:

| Learning rate | Epochs | Best validation AUC |
|---|---|---|
| 1e-4 | 40 | 0.8038 (epoch 36) |
| **3e-5** | **40** | **0.9643 (epoch 19)** |

The loss curve shows a characteristic late breakout — train loss 0.658 at
epoch 10, then 0.136 by epoch 15. A 10-epoch budget stops before the model
learns anything.

Both systems were then given the same 40-epoch budget and the experiment re-run
(job `488967`). The superseded run is preserved at
`results/step_06b_undertrained_superseded/` rather than deleted.

**This is an implementation problem, not a scientific finding**, and it is
reported because the distinction is exactly what the step was asked to police.

## 6. Classification results

V2-B test set, mean ± sd over 3 seeds, identical splits to Steps 5/6A
([`classification_metrics.csv`](../results/step_06b/classification_metrics.csv)):

| System | Accuracy | Macro-F1 | ROC-AUC |
|---|---|---|---|
| **C_dilated** (Step 6A CNN) | **0.9481 ± 0.0232** | 0.9480 | **0.9865** |
| **D_nt_finetune** | **0.8717 ± 0.0679** | 0.8699 | 0.9307 |
| A_step05_cnn | 0.7739 ± 0.0352 | 0.7674 | 0.8078 |
| B_undilated | 0.7678 ± 0.0447 | 0.7637 | 0.8053 |
| **C_nt_frozen** | **0.5014 ± 0.0107** | 0.4497 | 0.5073 |

**Q1 — does the foundation model learn the rule at least as reliably as the
dilated CNN? No.** 0.872 vs 0.948 accuracy, 0.931 vs 0.987 AUC. It clearly
learns the task — far above both 3-layer CNNs — but does not match a small
purpose-shaped CNN with an adequate receptive field.

**Q2 — does fine-tuning beat a frozen encoder? Overwhelmingly yes.** 0.872 vs
0.501. The frozen system is at chance after 40 epochs with training loss flat
at 0.696 and no breakout, so this is a genuine limit rather than another budget
artifact. **Scope:** it bounds *mean-pooled* frozen embeddings with a linear
head, not frozen representations in general; a different pooling or probe might
extract more.

## 7. Negative-subtype analysis

The decisive test of whether a model uses *spacing* rather than motif presence
([`negative_subtype_analysis.csv`](../results/step_06b/negative_subtype_analysis.csv)):

| System | positives | a_only | b_only | **bad_spacing** |
|---|---|---|---|---|
| C_dilated | 0.9628 | 0.9578 | 0.9433 | **0.9038** |
| **D_nt_finetune** | 0.9400 | 0.8526 | 0.7809 | **0.7789** |
| A_step05_cnn | 0.9250 | 0.9564 | 0.9378 | **0.0536** |
| B_undilated | 0.8617 | 0.9794 | 0.9785 | **0.1393** |
| C_nt_frozen | 0.4311 | 0.5795 | 0.5519 | 0.5815 |

The fine-tuned transformer **does** use spacing (0.779), unlike the 3-layer
CNNs which are motif counters (0.054, 0.139), but less reliably than the
dilated CNN (0.904). Its errors are also differently distributed: it is the
only system weaker on `b_only` (0.781) than on `a_only` (0.853).

## 8. Reverse-complement consistency

| System | standard | RC-augmented | **gain** |
|---|---|---|---|
| A_step05_cnn | 0.8550 | 0.9539 | +0.0989 |
| B_undilated | 0.7722 | 0.9333 | +0.1611 |
| **C_dilated** | **0.4828** | 0.9300 | **+0.4472** |
| **D_nt_finetune** | **0.4739** | 0.9006 | **+0.4267** |
| C_nt_frozen | 0.7378 | 0.6439 | −0.0939 *(at chance; not interpretable)* |

**Q3 — yes, and Step 6A's pattern replicates on a transformer.** The
unaugmented fine-tuned transformer agrees with itself across strands **47.4 %
of the time — chance** — while classifying at 0.872 accuracy forward. Its
augmentation gain (+0.427) is nearly identical to the dilated CNN's (+0.447).

The finding that *the stronger the model, the less strand-equivariant it is
without augmentation* now holds across two unrelated architectures. Pretraining
on multi-species genomes did not confer strand invariance.

## 9. Motif-interaction results

Factorial decomposition, logit units
([`motif_interaction.csv`](../results/step_06b/motif_interaction.csv)):

| System | effect A | effect B | interaction | spacing effect |
|---|---|---|---|---|
| C_dilated | 12.982 | 12.855 | 10.289 | **8.262** |
| D_nt_finetune | 7.516 | 8.458 | 6.521 | **3.177** |
| A_step05_cnn | 3.637 | 3.645 | 1.874 | **−0.073** |
| B_undilated | 4.157 | 3.785 | 2.620 | **−0.072** |
| C_nt_frozen | 0.007 | 0.005 | 0.003 | 0.004 |

**Logit scales are not comparable across models**, so these magnitudes are read
as signs and within-model ratios, not across-model differences. On that basis:
the fine-tuned transformer has a clear positive spacing effect and a large
interaction term, the 3-layer CNNs have none, and the frozen system responds to
nothing at all — consistent with its chance accuracy.

## 10. XAI localization

Precision@16 against the combined evidence mask, with the token ceiling
([`xai_localization.csv`](../results/step_06b/xai_localization.csv)):

| System | Method | Resolution | Precision@16 | Ceiling |
|---|---|---|---|---|
| **D_nt_finetune** | **in_silico_mutagenesis** | **base** | **0.7883** | n/a |
| D_nt_finetune | integrated_gradients_zero | token | 0.6655 | 0.803 |
| D_nt_finetune | input_x_gradient | token | 0.4727 | 0.803 |
| D_nt_finetune | saliency_signed | token | 0.4723 | 0.803 |
| C_dilated | integrated_gradients_zero | base | 0.4438 | n/a |
| C_dilated | in_silico_mutagenesis | base | 0.4420 | n/a |
| C_nt_frozen | all methods | both | 0.060–0.072 | 0.803 |

**Base-resolution mutagenesis on the fine-tuned transformer localizes the
motifs better than any method on any CNN** — 0.788 against the best CNN value
of 0.575 (Step 5's A) and 0.444 on the dilated CNN. **Q6 — yes, the
localization/faithfulness relationship depends on architecture**, and markedly.

Two cautions. Token-resolution methods are **not** comparable to these numbers:
IG-zero's 0.666 is 83 % of its 0.803 ceiling, which is strong *for a token
method*, while the base-resolution 0.788 is unbounded by it. And the frozen
system's ~0.07 is an explanation of a chance-level classifier, i.e. of nothing.

Reverse-complement attribution consistency is **low for the transformer**:
mutagenesis Spearman +0.264 with top-16 overlap 0.599; gradient methods
−0.011 to +0.260 with overlap 0.295–0.555.

**Q4 — yes, emphatically.** The fine-tuned transformer classifies at 0.872 while
agreeing with itself across strands only 47 % of the time and producing
attributions whose rank correlation across strands is ~0.26. Accurate
prediction and strand-consistent explanation are independent properties.

## 11. Faithfulness and 12. operator disagreement

Method ranks under each operator
([`evaluator_rankings.csv`](../results/step_06b/evaluator_rankings.csv)):

| System | Operator | Ranking (1 = most faithful) |
|---|---|---|
| D_nt_finetune | composition_matched | IG-zero=1, input×grad=2, saliency=3, **ISM=4** |
| D_nt_finetune | all_a | IG-zero=1, input×grad=2, saliency=3, **ISM=4** |
| D_nt_finetune | random_substitution | **saliency=1**, IG-zero=2, input×grad=3, ISM=4 |
| C_nt_frozen | composition_matched | ISM=1, IG-zero=2, saliency=3, input×grad=4 |
| C_nt_frozen | random_substitution | input×grad=1, IG-zero=2, ISM=3, saliency=4 |
| C_nt_frozen | all_a | input×grad=1, ISM=2, IG-zero=3, saliency=4 |

Operator disagreement
([`evaluator_disagreement.csv`](../results/step_06b/evaluator_disagreement.csv)):

| System | Spearman range | Reversal-rate range |
|---|---|---|
| D_nt_finetune | +0.400 … +1.000 | 0.000 – 0.333 |
| C_nt_frozen | **−0.400** … +0.800 | 0.167 – **0.667** |

**Q5 — yes, operators still reorder methods on a transformer**, with up to 33 %
of pairs reversing on the fine-tuned system. The frozen system shows far worse
disagreement (reversals up to 67 %, Spearman as low as −0.40), which is what
evaluating explanations of a chance-level model should look like and is
reported as a null-model reference rather than a finding about evaluators.

**A striking dissociation.** ISM ranks **last for faithfulness** on the
fine-tuned transformer under all three operators while having **by far the best
ground-truth localization** (0.788). This is the Step 5 pattern re-appearing on
a different architecture, in the same direction: the method that best finds the
*label rule* is not the one that best describes the *model*.

Paired differences
([`paired_comparisons.csv`](../results/step_06b/paired_comparisons.csv)):

| System | Operator | 95 % | Bonferroni |
|---|---|---|---|
| D_nt_finetune | composition_matched | 2/6 | 2/6 |
| D_nt_finetune | random_substitution | 2/6 | 1/6 |
| C_nt_frozen | either | 0/6 | 0/6 |

**Q7 — partly.** On the fine-tuned transformer only 2 of 6 method pairs separate
under the paired bootstrap, against 13–14 of 15 on the dilated CNN (Step 6A).
With four methods and 40 sequences the comparison is underpowered relative to
Step 6A's six methods and 60 sequences, so this is **inconclusive** as evidence
that evaluator disagreement weakens on transformers; the disagreement is
visible in the rankings but not well resolved by the available statistics.

## 13. Comparison with the dilated CNN

| Property | C_dilated | D_nt_finetune |
|---|---|---|
| Accuracy / AUC | **0.948 / 0.987** | 0.872 / 0.931 |
| Spacing-violation accuracy | **0.904** | 0.779 |
| RC agreement, unaugmented | 0.483 | 0.474 |
| RC augmentation gain | +0.447 | +0.427 |
| Best localization (base resolution) | 0.444 | **0.788** |
| Distinguishable method pairs | **13–14/15** | 2/6 |
| Parameters | 163,841 | 53,798,083 |

A 164k-parameter CNN beats a 54M-parameter pretrained transformer on this task,
by 7.6 accuracy points, while the transformer's explanations localize the
ground-truth motifs far better. Capability and explainability do not move
together here.

## 14. Statistical uncertainty

Per-seed results are summarised within seed before averaging across seeds;
sequence-level and seed-level variability are never pooled. All method
comparisons are paired on `record_id` with a bootstrap over sequences, as
established in Step 5. Three contrasts were pre-specified (Bonferroni
α = 0.0167); everything else is exploratory and labelled so. Three seeds do not
support significance testing across seeds and none is claimed.

The XAI subset is 40 sequences per cell, smaller than Step 6A's 60, because
base-resolution ISM retokenizes all 3L mutants of every sequence. The same
deterministic rule and the same IDs are used across methods and systems.

## 15. Alternative explanations and limitations

1. **One model, one size.** A 50M checkpoint. Nothing generalises to larger NT
   variants, DNABERT-2, or other families.
2. **The frozen result is bounded by the probe**, not shown for frozen
   representations in general (§6).
3. **The fine-tuned model may still be undertrained.** It was given 40 epochs
   on the basis of a single-cell pilot; §5 shows this model's behaviour is
   budget-sensitive, so 0.872 is a lower bound on what it could reach.
4. **Token vs base resolution confounds every gradient comparison.** The
   transformer's gradient methods are structurally disadvantaged against the
   CNN's; only the ISM rows are a like-for-like comparison.
5. **Logit scales differ across models**, so §9 magnitudes are not comparable
   across rows.
6. **The faithfulness comparison is underpowered** (§12, Q7).
7. **`zero_mask` is absent for the transformer** by design (§4), so the
   operator set is not identical to Step 6A's.
8. GPU non-determinism through max-pool backward persists, as in Steps 3–6A.

## 16. Reproduction

```bash
pip install --no-deps huggingface_hub==0.34.4 tokenizers==0.20.3 transformers==4.46.3
mkdir -p "$WORK/strandxai/outputs/step_06b/logs"
sbatch scripts/step06b.sbatch          # mi2101x, ~46 min, 0.1x charge

python -m strandxai.foundation.cli run --out-dir results/step_06b --device auto
python -m pytest -q
```

`HF_HOME` points at `$WORK`; weights are cached and `HF_HUB_OFFLINE=1` on
compute nodes. 24 checkpoints with SHA-256 digests are listed in
[`model_manifest.json`](../results/step_06b/model_manifest.json); compatibility
evidence is in
[`model_compatibility.json`](../results/step_06b/model_compatibility.json).

## 17. Readiness for real sequencing data (Step 7)

1. **The benchmark is now discriminative and the stack is architecture-agnostic.**
   The same pipeline ran a 164k CNN and a 54M transformer on identical splits.
2. **Carry the strand finding forward as a hard requirement.** Two unrelated
   architectures were at chance across strands without augmentation. On real
   data, where both strands are biologically equivalent, this must be measured
   before any explanation is trusted.
3. **Use base-resolution probes for cross-architecture claims.** Token-level
   gradients are not comparable to nucleotide-level ones; the ceiling must
   accompany any token number.
4. **Budget-check every new model before concluding anything.** §5 nearly
   produced a confident false negative about foundation models.
5. **Expect to need more methods and sequences** than Step 6B used, given §12.
6. **Do not assume pretraining helps.** It did not beat a small purpose-shaped
   CNN here, though it did produce better-localizing explanations.

---

## Summary of claims

| Claim | Status |
|---|---|
| The foundation model learns V2-B's spacing rule as reliably as the dilated CNN | **Unsupported** — 0.779 vs 0.904, 0.872 vs 0.948 |
| The foundation model learns the rule substantially | **Supported** — far above both 3-layer CNNs |
| Fine-tuning beats a frozen encoder | **Supported** — 0.872 vs 0.501 |
| Frozen mean-pooled embeddings suffice for this task | **Unsupported** — at chance after 40 epochs |
| A model can predict well and explain inconsistently across strands | **Supported** — 0.872 accuracy, 47 % strand agreement |
| RC augmentation matters more for stronger models | **Supported, and replicated on a second architecture** |
| Operators still reorder XAI methods on a transformer | **Supported** — up to 33 % reversals |
| Evaluator disagreement persists after controlling for accuracy and quality | **Inconclusive** — underpowered (§12) |
| "Foundation models cannot learn V2-B" (first run) | **Withdrawn** — an undertraining artifact (§5) |
| Findings generalise across foundation models | **Not claimed** — one model evaluated |

*Generated from `results/step_06b/`, job `488967`, commit `e48b238`. Every
number above is copied from those machine-readable files.*
