# Correction notice — Step 6B §6, "frozen mean-pooled embeddings"

**Prepared for the manuscript. Nothing historical is modified.** Step 6B's report,
results files and branch are unchanged; its numbers stand. Only the *description* of
what the frozen system was is wrong, and only that needs correcting.

## What Step 6B says

`reports/step_06b_foundation_models.md` §6:

> **Scope:** it bounds *mean-pooled* frozen embeddings with a linear head, not frozen
> representations in general; a different pooling or probe might extract more.

and in the claims table:

> | Frozen mean-pooled embeddings suffice for this task | **Unsupported** — at chance after 40 epochs |

## What the code did

`src/strandxai/foundation/model.py:165-172` loads the checkpoint with
`AutoModelForSequenceClassification`. For this checkpoint that resolves, via `auto_map`,
to `modeling_esm.EsmForSequenceClassification`, whose head is `EsmClassificationHead`
(cached `modeling_esm.py:1407-1423`):

```python
class EsmClassificationHead(nn.Module):
    """Head for sentence-level classification tasks."""
    def __init__(self, config):
        self.dense    = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout  = nn.Dropout(config.hidden_dropout_prob)
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

    def forward(self, features, **kwargs):
        x = features[:, 0, :]   # take <s> token (equiv. to [CLS])
        x = self.dropout(x); x = self.dense(x); x = torch.tanh(x)
        x = self.dropout(x);  return self.out_proj(x)
```

So the frozen system was **CLS-token pooled**, through a **two-layer tanh MLP with
dropout** — not mean-pooled, and not a linear head.

## Corrected wording

> **Scope:** it bounds a **CLS-token-pooled** frozen representation read out by the
> checkpoint's own two-layer tanh classification head, not frozen representations in
> general, and not mean pooling. A different pooling or probe might extract more.

and in the claims table:

> | Frozen **CLS-pooled** embeddings with the checkpoint's own tanh head suffice for this task | **Unsupported** — at chance after 40 epochs |

## Does the correction change Step 6B's conclusion?

**No.** Step 12 tested this directly on the same cached NT-50M encoder and the same split,
with three readouts ([`bridge_nt50m_pooling_vs_head.csv`](bridge_nt50m_pooling_vs_head.csv)):

| Readout | Pooling | Head | AUROC positives vs `bad_spacing` | AUROC overall |
|---|---|---|---|---|
| `mean_logistic` | mean | linear logistic | 0.495 | 0.548 |
| `cls_logistic` | CLS | linear logistic | 0.512 | 0.528 |
| `orig_head_cls_tanh_mlp_sgd` | CLS | EsmClassificationHead, AdamW 40 ep | 0.491 | 0.518 |

All three are at chance on the relational endpoint. Changing the pooling moves the
two-class AUROC by 0.017; changing the head moves it by 0.021. **Step 6B's frozen result
survives the correction** — it was simply bounding a different probe than it said.

## What is NOT claimed

This is **not a reproduction of Step 6B**. Step 6B trained through the full stack's own
forward path and recomputed the encoder every epoch; the bridge fits a head on cached CLS
features. Step 6B's reported frozen accuracy **0.5014** / AUC **0.5073** is *quoted*, not
reproduced; the nearest Step 12 figure is accuracy 0.527 / AUROC 0.518. The original
training protocol was not matched, so no equivalence is asserted.

## Suggested handling

- Amend the §6 scope sentence and the claims-table row as above.
- Add a one-line footnote: the frozen system's pooling was CLS, not mean; this was
  identified in Step 12 and does not change Step 6B's conclusion.
- `docs/paper_claims.md` does not currently carry a mean-pooling claim, so no paper claim
  is withdrawn. **No edit to the paper was made by this step.**
