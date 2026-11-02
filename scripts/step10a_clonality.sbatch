#!/bin/bash
#SBATCH -J strandxai-step10a
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_10a/logs/job.%j.out
#SBATCH -e /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_10a/logs/job.%j.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 12:00:00
#SBATCH -p mi2101x
#SBATCH -q alloc_malser_04012026_03312027
#
# StrandXAI Step 10A — genomic clonality audit and representation build.
#
# CPU-only work. Per the cluster working agreement, CPU-only jobs go to devel,
# then mi2101x, then mi2104x; devel's 30-minute cap is too short for the
# core-genome pass over 28,824 isolates, so mi2101x (0.1x charge, 12 h cap) is
# the correct and cheapest choice. No GPU is requested or used.
#
# The -o/-e directories must already exist at submission time: Slurm opens
# those files before the script body runs, so a mkdir here is too late.
#
# Submit:
#   mkdir -p "$WORK/strandxai/outputs/step_10a/logs" && sbatch scripts/step10a_clonality.sbatch

set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$HOME/strandxai}"
OUT_BASE="$WORK/strandxai/outputs/step_10a"
mkdir -p "$OUT_BASE/logs"

echo "=== StrandXAI Step 10A (Phase A) ==="
echo "job id      : ${SLURM_JOB_ID:-none}"
echo "node        : $(hostname -s)"
echo "partition   : ${SLURM_JOB_PARTITION:-none}"
echo "cores       : $(nproc)"
echo "TMPDIR      : ${TMPDIR:-unset}"
echo "started     : $(date -Is)"

module load pytorch/2.10.0
source "$WORK/venvs/strandxai/bin/activate"
cd "$REPO"

echo "--- 1. cohort reconstruction ---"
python -m strandxai.step10a.cli cohort --out-dir results/step_10a --work-dir "$OUT_BASE"

echo "--- 2. clonality audit (exact all-pairs, no blocking) ---"
python -m strandxai.step10a.cli clonality \
  --out-dir results/step_10a \
  --work-dir "$OUT_BASE" \
  --threads "$(nproc)"

echo "--- 3. input representations ---"
python -m strandxai.step10a.cli representations \
  --out-dir results/step_10a \
  --work-dir "$OUT_BASE"

echo "--- 4. tests ---"
python -m pytest -q tests/test_step10a_genomic_preparation.py

echo "finished    : $(date -Is)"
