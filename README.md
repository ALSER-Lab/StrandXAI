# StrandXAI

Investigating whether DNA sequence perturbations introduce bias or artifacts
into the evaluation of genomic XAI explanations.

> **Research question.** Can commonly used XAI evaluation methods produce
> misleading or inconsistent assessments of genomic explanation faithfulness
> under biologically meaningful and artificial DNA sequence transformations?

This project is self-contained and independent of any other work.

**Status: Step 1 complete** — the synthetic benchmark exists and is validated.
No models are trained and no XAI methods are implemented yet.

## The benchmark

A binary DNA classification task in which the causal feature is known exactly,
including its coordinates and orientation.

| | |
|---|---|
| Motif | `ACGTTGCA` (reverse complement `TGCAACGT`, non-palindromic) |
| Label | positive iff the sequence contains the motif **or** its reverse complement |
| Lengths | 150 bp and 300 bp |
| Size | 2,000 sequences per length — 4,000 total, 2,000 matched pairs |
| Balance | exactly 50/50, by construction |
| Splits | 70 / 15 / 15, assigned per matched pair |
| Seed | 42 |

Every positive is paired with a **matched negative** built from the same
background, with the motif replaced by a permutation of its own bases. The two
differ only in the ordering of eight bases, so nucleotide composition and GC
content are identical — the task cannot be solved by composition.

Every sequence is stored with its reverse complement and the coordinate mapping
`[s, s+k) -> [L-s-k, L-s)`, which is label-preserving by construction. That
pairing is the instrument for the strand-consistency experiments.

See [`docs/experiment_protocol.md`](docs/experiment_protocol.md) for the
hypotheses, the full construction, and the planned evaluation.

## Install

Dependencies are minimal: NumPy to build and store the arrays, pytest to check
them.

```bash
python3.12 -m venv "$WORK/venvs/strandxai"      # never the 3.9 default python
source "$WORK/venvs/strandxai/bin/activate"
pip install -e ".[dev]"
```

## Generate and validate the dataset

```bash
python -m strandxai.cli generate
```

The generator runs in about 1.5 s on CPU, validates what it produced, and exits
non-zero if any check fails. Outputs:

| Path | Contents |
|---|---|
| `$WORK/strandxai/data/v1/sequences.jsonl` | all 4,000 records, one JSON object per line |
| `$WORK/strandxai/data/v1/dataset.npz` | the same records as parallel arrays |
| `$WORK/strandxai/data/v1/metadata.json` | config, seed, generation statistics |
| `$WORK/strandxai/data/v1/summary.json` | class counts, lengths, split sizes, GC stats |
| `$WORK/strandxai/data/v1/validation_report.json` | per-check validation results |
| `results/dataset_summary.{json,md}` | the compact summary kept with the code |
| `data/examples/examples.jsonl` | 12 example records for inspection |

Bulk data is written under `$WORK` because `$HOME` is a 24 GB quota; the repo
keeps only the small example and summary files. `data/generated` is a symlink to
the `$WORK` output directory.

## Run the tests

```bash
python -m pytest
```

50 tests covering the DNA primitives, the coordinate algebra, the generator, and
the nine dataset guarantees listed below.

## Record schema

One JSON object per sequence. All coordinates are **zero-based, half-open**.

| Field | Meaning |
|---|---|
| `record_id`, `pair_id` | identity, and the matched pair it belongs to |
| `role` | `positive` or `matched_negative` |
| `split` | `train`, `val`, or `test` |
| `label`, `length` | 1/0, and 150 or 300 |
| `sequence`, `rc_sequence` | the sequence and its reverse complement |
| `motif_start`, `motif_end`, `motif_strand` | motif span and orientation; `null` for negatives |
| `rc_motif_start`, `rc_motif_end`, `rc_motif_strand` | the same span mapped onto `rc_sequence` |
| `segment_start`, `segment_end` (+ `rc_*`) | the planted span, present for both members of a pair |
| `generation` | seed, version, generator, background model |

```python
from strandxai.data import attribution_mask, read_jsonl  # ground-truth masks
```

## Validated guarantees

All nine are checked programmatically on the generated data, both by the CLI and
by the test suite — nothing is assumed correct:

1. Reverse-complement correctness and involution.
2. Exact sequence lengths.
3. Labels recomputed from the sequences, and invariant under reverse complement.
4. Balanced classes overall and within every (length, split) cell.
5. Motif coordinates locate the motif, and the RC mapping is exact and involutive.
6. No matched pair split across train/val/test.
7. No duplicate sequence, in either orientation, anywhere.
8. Identical nucleotide composition within every matched pair.
9. Byte-identical regeneration from the same seed.

## Layout

```
src/strandxai/data/   alphabet, motifs, records, splits, synthetic, validation, io
src/strandxai/cli.py  python -m strandxai.cli generate
configs/              synthetic_v1.json — the generation config
tests/                50 tests
docs/                 experiment_protocol.md
data/examples/        small checked-in examples
results/              dataset summary and validation report
```

## Cluster notes

Generation and testing are CPU-only and take seconds, so they run fine on the
login node. Later steps that train models must go through Slurm — see the
project `CLAUDE.md`.

## Acknowledgement

> This work was supported in part by Advanced Micro Devices, Inc. under the AMD
> University Program's AI & HPC Cluster
