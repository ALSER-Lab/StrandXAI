# StrandXAI synthetic benchmark — dataset summary

- Generated (UTC): `2026-10-29T19:52:14+00:00`
- Generator: `strandxai 0.1.0`, config version `v1`
- Motif: `ACGTTGCA` (reverse complement `TGCAACGT`)
- Seed: `42`
- Records: 4000 in 2000 matched pairs
- Dataset digest (SHA-256): `e5c47604ed1b04b388ef4516d2b6c7f76300c41578ec1989f473a313946cc21a`

## Splits

| Split | Sequences | Positive | Negative | Fraction |
|---|---|---|---|---|
| train | 2800 | 1400 | 1400 | 0.70 |
| val | 600 | 300 | 300 | 0.15 |
| test | 600 | 300 | 300 | 0.15 |

## Lengths

| Length (bp) | Sequences |
|---|---|
| 150 | 2000 |
| 300 | 2000 |

## Motif placement (positives only)

- Orientation counts: {'+': 961, '-': 1039}

| Length (bp) | n | min start | median | max start |
|---|---|---|---|---|
| 150 | 1000 | 0 | 71 | 142 |
| 300 | 1000 | 0 | 142 | 292 |

## GC content by label

Matched construction makes these distributions identical, so GC content
carries no label information.

| Label | n | min | mean | max |
|---|---|---|---|---|
| 0 | 2000 | 0.3667 | 0.5001 | 0.6133 |
| 1 | 2000 | 0.3667 | 0.5001 | 0.6133 |

## Generation statistics

| Length | Pairs | Rejected backgrounds | Junction collisions | Rejected shuffles | Duplicates |
|---|---|---|---|---|---|
| 150 | 1000 | 7 | 5 | 3 | 0 |
| 300 | 1000 | 7 | 4 | 0 | 0 |

## Validation

**9/9 checks passed.**

| Check | Result | Failures |
|---|---|---|
| `reverse_complement_correct_and_involutive` | PASS | 0 |
| `exact_sequence_lengths` | PASS | 0 |
| `labels_correct_and_rc_invariant` | PASS | 0 |
| `class_balance` | PASS | 0 |
| `motif_coordinates_and_rc_mapping` | PASS | 0 |
| `no_matched_pair_leakage` | PASS | 0 |
| `no_duplicate_sequences_across_splits` | PASS | 0 |
| `matched_pair_identical_composition` | PASS | 0 |
| `reproducible_with_same_seed` | PASS | 0 |
