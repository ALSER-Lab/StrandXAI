# Correction notice — Step 12, Limitation 1 ("pooling erased the position")

**Step 12's report and results are deliberately NOT modified** (instruction: preserve all
Step 12 results). This notice and `reports/step_12b_positional_readout.md` carry the revision.

## What Step 12 says

`reports/step_12_synthetic_foundation_models.md` §9, Limitation 1:

> **The readout, not the encoder, is almost certainly what failed on spacing.** A masked
> mean over content tokens is **permutation-invariant across token positions**, so it can
> erase exactly the positional information the spacing rule needs. [...] the data are
> consistent with it: motif *presence* survives pooling, motif *arrangement* does not.

That was offered as the leading explanation, flagged as declared-in-advance, and the §10
recommendation followed from it: a positionally-resolved readout as the next action.

## What Step 12B found (job 615024, pre-registered at 75b2745)

The explanation **fails both of its pre-registered conditions**:

| Test | Result |
|---|---|
| Does any positional arm beat the Step 12 mean baseline? | 1 of 12 with a CI excluding 0 — does not survive the declared Holm correction over that family of 12 |
| Does any positional arm beat the shuffled-position **capacity control** (identical feature count, identical classifier)? | **None.** Two DNABERT-2 arms are significantly *worse*. |
| Is there a monotone trend with positional resolution? | No — non-monotone in 2 of 3 models |
| Can a readout with **perfect position and no encoder** do the task? | **No: `onehot_full` = 0.489, chance** |

## Corrected statement

> The **linear readout class**, not the pooling, is what failed on spacing. The rule is a
> conjunction over a **relative distance** (`both motifs present AND gap ∈ [10,30]`), which no
> linear function of position-indexed features can express without an interaction term. An
> encoder-free readout handed perfect positional information scores 0.489 — chance — so
> position was never the bottleneck. Consequently **neither Step 12 nor Step 12B bounds what
> these encoders represent about spacing.**

The first clause of Step 12's limitation — *the readout, not the encoder, is what failed* —
**survives and is strengthened**. Only the proposed mechanism (permutation-invariance of the
mean) and the prediction that followed from it are withdrawn.

## What does NOT change

No Step 12 **measurement** changes. The spacing endpoints (AUROC pos-vs-bad 0.447–0.490),
the localization results (DNABERT-2 P@16 0.535, NT-500M 0.415, HyenaDNA 0.169) and the paired
diagnostic (both motifs detected on the positive while the matched invalid partner is
accepted: DNABERT-2 35 %, NT-500M 20 % of pairs) all stand. Step 12's headline result never
rested on the pooling account, so Step 12B leaves it **more** secure, not less.

Step 12 §10's suggested next action — "a probe over positionally-resolved token
representations" — has now been **run and answered in the negative**. The remaining open
question needs a readout that can represent *interactions*, which was deliberately not run
here: a hand-built distance feature would build the answer into the probe, and a non-linear
probe would change the classifier class this design holds fixed. Either needs its own
pre-registration.

## Suggested handling for the manuscript

- Replace the mechanism sentence in Limitation 1 with the corrected statement above.
- Keep the first clause; cite Step 12B as the test that distinguishes "pooling" from
  "linearity".
- Report `onehot_full` = 0.489 whenever the frozen-readout nulls are discussed: it is what
  makes them interpretable.
- `docs/paper_claims.md` carries no pooling claim, so **no paper claim is withdrawn and the
  paper was not edited.**
