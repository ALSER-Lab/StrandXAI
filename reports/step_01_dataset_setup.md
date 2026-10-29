# Step 1 — Synthetic DNA Benchmark with Known Motif Positions

**Status:** Complete
**Commit:** `90e191a0e037f50a4bc8c07eb0c3e710094fd796` (`90e191a`)
**Date:** 2026-10-29
**Artifacts:** `results/dataset_summary.json`, `results/dataset_summary.md`,
`$WORK/strandxai/data/v1/validation_report.json`

## 1. Objective

Build a reproducible binary DNA classification benchmark in which the causal
feature is known exactly — its sequence, coordinates and orientation — so that
later steps can separate *what actually determines the label* from *what a
trained model learns* and from *what an explanation claims*.

No models were trained and no XAI methods were implemented in Step 1.

## 2. Dataset-generation methodology

| Parameter | Value |
|---|---|
| Discriminative motif | `ACGTTGCA` (reverse complement `TGCAACGT`) |
| Label rule | positive iff the sequence contains the motif **or** its reverse complement |
| Sequence lengths | 150 bp and 300 bp |
| Examples per length | 2,000 (1,000 matched pairs) |
| Background model | i.i.d. uniform over {A, C, G, T} |
| Random seed | 42 |
| Splits | 70 % train / 15 % validation / 15 % test, assigned per matched pair |

The motif is **non-palindromic**: it is not equal to its own reverse
complement, so orientation is a real observable variable. `SyntheticConfig`
rejects a palindromic motif at construction time. Its composition is balanced
(two of each base), so planting it does not by itself shift GC content.

**Per-pair construction** (`src/strandxai/data/synthetic.py`), by rejection
sampling rather than post-hoc filtering:

1. Draw a uniform background; **reject** it if it already contains the motif in
   either orientation.
2. Draw an insertion offset uniformly over valid positions and an orientation by
   a fair coin; write the motif over that span.
3. **Reject** unless the planted occurrence is the *only* occurrence. Insertion
   creates two junctions, and a junction can spawn an accidental second match;
   if the stored coordinates were not the complete ground truth, every
   downstream attribution metric built on them would be subtly wrong.
4. Build the matched negative (§4) from the same background.
5. **Reject** the pair if either sequence duplicates one already generated.

Rejections actually incurred: 14 contaminated backgrounds, 9 junction
collisions, 3 inadmissible shuffles, 0 duplicates.

## 3. Sequence and pair counts

- **4,000 sequences** in **2,000 matched pairs** (1,000 pairs per length).
- Dataset digest (SHA-256): `e5c47604ed1b04b388ef4516d2b6c7f76300c41578ec1989f473a313946cc21a`

### Class and split distribution

| Split | Sequences | Positive | Negative | Fraction |
|---|---|---|---|---|
| train | 2,800 | 1,400 | 1,400 | 0.70 |
| val | 600 | 300 | 300 | 0.15 |
| test | 600 | 300 | 300 | 0.15 |
| **total** | **4,000** | **2,000** | **2,000** | 1.00 |

Splits are 70/15/15 **within each length**, so both lengths and both classes are
proportionally represented in every split.

| Length (bp) | Sequences | Train | Val | Test |
|---|---|---|---|---|
| 150 | 2,000 | 1,400 | 300 | 300 |
| 300 | 2,000 | 1,400 | 300 | 300 |

### Motif placement (positives only)

| Length (bp) | n | min start | median | max start |
|---|---|---|---|---|
| 150 | 1,000 | 0 | 71 | 142 |
| 300 | 1,000 | 0 | 142 | 292 |

Orientation counts across all positives: **961 forward (`+`), 1,039 reverse
(`-`)** — consistent with a fair coin.

## 4. Matched negative construction

Each negative is built from the **same background** as its positive, with the
planted motif span overwritten by a **random permutation of its own eight
bases**, rejecting any permutation that reconstitutes the motif or its reverse
complement anywhere in the sequence.

Verified consequences:

- Matched pairs have **byte-identical nucleotide composition**, hence identical
  GC content.
- They are **identical outside the 8 bp span** — a pair differs only in the
  ordering of eight bases.
- Aggregated, the two classes have indistinguishable GC distributions:

| Label | n | min GC | mean GC | max GC |
|---|---|---|---|---|
| 0 | 2,000 | 0.3667 | 0.5001 | 0.6133 |
| 1 | 2,000 | 0.3667 | 0.5001 | 0.6133 |

The task therefore depends on **motif identity**, not composition. A classifier
cannot exceed chance by counting bases.

Both members of a pair are always assigned to the **same split**.

## 5. Reverse-complement generation

Every record stores its reverse complement and the mapped coordinates.

A zero-based half-open interval `[s, s + k)` in a sequence of length `L` maps to
`[L - s - k, L - s)` in the reverse complement, with the orientation flipped
(`+` ↔ `-`). The mapping is its own inverse.

Worked example — record `L150-p00000-pos` (L = 150, k = 8):

```
forward : motif_start = 26,   sequence[26:34]      = ACGTTGCA   strand +
reverse : rc_start = 150 - 26 - 8 = 116
          rc_sequence[116:124] = TGCAACGT   strand -   = revcomp(ACGTTGCA)
```

Minus-strand example — `L300-p00002-pos` (L = 300): `sequence[276:284] =
TGCAACGT` (strand `-`) maps to `rc_sequence[16:24] = ACGTTGCA` (strand `+`),
with 300 − 276 − 8 = 16.

**Label preservation is structural, not empirical.** Because the label is
defined as "contains the motif *or* its reverse complement", and reverse
complementation maps one orientation onto the other, `label(rc(s)) == label(s)`
identically. It is nonetheless re-checked on every record.

## 6. Dataset validation and test results

All nine guarantees are checked **programmatically on the generated data**, by
both the CLI and the test suite. Each check re-derives its expectation from the
sequences rather than trusting the generator's bookkeeping.

| # | Check | Result | Failures |
|---|---|---|---|
| 1 | `reverse_complement_correct_and_involutive` | PASS | 0 |
| 2 | `exact_sequence_lengths` | PASS | 0 |
| 3 | `labels_correct_and_rc_invariant` | PASS | 0 |
| 4 | `class_balance` | PASS | 0 |
| 5 | `motif_coordinates_and_rc_mapping` | PASS | 0 |
| 6 | `no_matched_pair_leakage` | PASS | 0 |
| 7 | `no_duplicate_sequences_across_splits` | PASS | 0 |
| 8 | `matched_pair_identical_composition` | PASS | 0 |
| 9 | `reproducible_with_same_seed` | PASS | 0 |

**9/9 validation checks passed.**

```
$ python -m pytest
50 passed in 1.48s
```

**50/50 pytest tests passed**, covering the DNA primitives, the coordinate
algebra (300 randomized involution cases), the generator, and the nine dataset
guarantees.

## 7. Reproducibility checks

- Generation is driven by seed **42**, with a per-length RNG stream
  (`default_rng([seed, length])`) so that regenerating a single length
  reproduces it bit for bit — asserted in
  `tests/test_reproducibility.py::test_each_length_is_generated_independently`.
- `check_reproducibility` regenerates the entire dataset and compares SHA-256
  digests.
- The dataset directory was **deleted and regenerated from scratch**, returning
  the identical digest `e5c47604ed1b04b3…`.
- A different seed produces a different digest (negative control).
- JSONL and NPZ round trips restore records exactly.

## 8. Scientific limitations

- **Negatives carry no positive evidence.** A negative's label follows from an
  *absence*, so its ground-truth attribution mask is empty and
  mask-agreement metrics are only defined on positives.
- **Uniform i.i.d. background** — no dinucleotide structure, repeats or
  isochores. This makes the task and the perturbation baselines better behaved
  than real genomic sequence. A dinucleotide-preserving variant is a planned
  ablation.
- **One motif, one occurrence per sequence, exact match only.** No PWM
  degeneracy, no co-operating sites, no spacing or grammar effects.
- **Entirely synthetic.** Conclusions about metric behaviour transfer to real
  data only as far as the mechanisms generalize.
- The motif `ACGTTGCA` is incidentally a plain string palindrome (it reads the
  same backwards). That is irrelevant for DNA; what matters is that it is not
  its own *reverse complement*.

## 9. Exact reproduction commands

```bash
python3.12 -m venv "$WORK/venvs/strandxai"      # never the 3.9 default python
source "$WORK/venvs/strandxai/bin/activate"
cd ~/strandxai
pip install -e ".[dev]"

python -m strandxai.cli generate                # ~1.5 s CPU, non-zero exit on failure
python -m pytest                                # 50 tests
```

Outputs: bulk data under `$WORK/strandxai/data/v1/` (`sequences.jsonl`,
`dataset.npz`, `metadata.json`, `summary.json`, `validation_report.json`);
summaries kept with the code in `results/dataset_summary.{json,md}`; 12 example
records in `data/examples/examples.jsonl`.

## 10. Reference

Full construction rationale, hypotheses and planned downstream metrics:
[`docs/experiment_protocol.md`](../docs/experiment_protocol.md).
