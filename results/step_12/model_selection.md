# Step 12 — checkpoint selection, decided before any scoring

Selection rule, fixed in advance: choose on **license compatibility, tokenizer/context
compatibility with the 150 bp benchmark, and cost** — never on observed results.
Revisions below were resolved from the Hugging Face API on 2026-12-15 and are pinned.

| Family | Repo id | Pinned revision | Params (card) | License | Context | Tokenizer | Remote code | Weights |
|---|---|---|---|---|---|---|---|---|
| NT 500M | `InstaDeepAI/nucleotide-transformer-v2-500m-multi-species` | `06615c1660c892fc199840c18123f8385b3542a8` | 0.5B | CC-BY-NC-SA-4.0 (non-commercial) | 2048 tok | non-overlapping 6-mer, single-nt fallback, vocab 4105 | yes (`esm_config.py`, `modeling_esm.py`) | `model.safetensors` 1.99 GB |
| DNABERT-2 | `zhihan1996/DNABERT-2-117M` | `7bce263b15377fc15361f52cfab88f8b586abda0` | 117M (name only; not stated on card) | Apache-2.0 (LICENSE file; **no hub license tag**) | 512 tok (card does not state; from discussion #3) | BPE | yes (`bert_layers.py`, `bert_padding.py`, `configuration_bert.py`, `flash_attn_triton.py`) | `pytorch_model.bin` 468 MB, **no safetensors** |
| HyenaDNA | `LongSafari/hyenadna-small-32k-seqlen-hf` | `8fe770c78eb13fe33bf81501612faeddf4d6f331` | 4.07M | BSD-3-Clause | 32k | single-nucleotide | yes (`configuration_hyena.py`, `modeling_hyena.py`, `tokenization_hyena.py`) | `model.safetensors` 16.3 MB |

## Ambiguous variants, and why each was resolved this way

**"Nucleotide Transformer 500M" is ambiguous.** Two checkpoints carry the name:
`nucleotide-transformer-v2-500m-multi-species` (v2, 2048-token context) and
`nucleotide-transformer-500m-human-ref` (v1, 1000-token context, no remote-code files).
**Chosen: v2-500m-multi-species**, on compatibility and cost, not results — Step 6B already
verified that exact v2 remote-code path (`esm_config.py` + `modeling_esm.py`) loads and runs
on this cluster's pinned `transformers==4.46.3` / `torch 2.10.0+rocm7.1` stack with the 50M
sibling. The v1 human-ref checkpoint is an unverified second code path, ships `pytorch_model.bin`
only, and is trained on human reference alone, which is a poorer match to a multi-species-agnostic
synthetic benchmark. Recorded as a departure if v2 later fails.

**HyenaDNA has five sizes.** `tiny-1k`, `small-32k`, `medium-160k`, `medium-450k`, `large-1m`.
Only `small-32k-hf` and `medium-160k-hf` are confirmed to have transformers-native `-hf` variants.
**Chosen: `small-32k-seqlen-hf`** — the smallest confirmed `-hf` checkpoint whose context
comfortably covers 150 bp. Larger context buys nothing on a 150 bp input and costs more.
`tiny-1k-hf` also exists (`e8c1effa8673814e257e627d2e1eda9ea5a373f6`) and is the documented
fallback if `small-32k` fails to load.

## Known compatibility risks, recorded before running

1. **DNABERT-2 is the highest-risk checkpoint.** It ships `flash_attn_triton.py` and its public
   discussion threads (#23 "Triton version", #32 "Make compatible with recent versions of triton",
   #42 device-meta error) show repeated triton-version breakage. `triton`, `einops` and `flash_attn`
   are all **absent** from the project venv. Whether the triton path is reached on the default
   import path is unverified; this is exactly what the smoke test must settle. It is also the only
   model with no safetensors file, so it loads via `torch.load` on a `.bin`.
2. **Both InstaDeep cards say transformers must be installed from source.** That conflicts with the
   pinned `transformers==4.46.3`. Step 6B's working evidence for the 50M sibling is the reason to
   expect 4.46.3 is nonetheless sufficient; it is not a guarantee for the 500M checkpoint.
3. **All three need `trust_remote_code=True`.** Each repo's `.py` files will be read before
   execution is enabled, as in Step 6B, and the review recorded. No unreviewed remote code runs.
4. **Offline compute nodes need the `.py` files cached too**, not just the weights.

## Cost and storage

Total download is **~2.5 GB** into the existing `HF_HOME=$WORK/hf_cache`. The project filesystem
is at **96 % (311 GB free of 6.4 TB, shared with the lab)**, so this is affordable but is recorded
because the margin belongs to the whole project group. Only `InstaDeepAI/nucleotide-transformer-v2-50m-multi-species`
is currently cached; none of the three Step 12 checkpoints is.
