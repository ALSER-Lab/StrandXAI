#!/bin/bash
#SBATCH -J strandxai-12-pilot
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_12/logs/job.%j.out
#SBATCH -e /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_12/logs/job.%j.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 02:00:00
#SBATCH -p mi2101x
#SBATCH -q alloc_malser_04012026_03312027
#
# Step 12 150 bp pilot. Frozen encoders + standardised linear logistic readout.
# Caches pooled features once per (checkpoint, orientation, pooling), then
# fits every declared regime, evaluates forward and RC at a FIXED threshold,
# and runs base-level ISM localization on the Step 6A 60-positive manifest.
#
#   mkdir -p "$WORK/strandxai/outputs/step_12/logs"
#   sbatch scripts/step12_pilot.sbatch

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
echo "job ${SLURM_JOB_ID:-none} on $(hostname -s) (${SLURM_JOB_PARTITION:-?}) at $(date -Is)"
module load pytorch/2.10.0
source "$WORK/venvs/strandxai/bin/activate"
cd "$REPO"
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$WORK/hf_cache"
export HF_HUB_OFFLINE=1
export DISABLE_ADDMM_CUDA_LT=1
export TOKENIZERS_PARALLELISM=false
echo "commit $(git rev-parse HEAD)  dirty: $(git status --porcelain | wc -l) files"

SECONDS=0
python -m pytest -q -p no:cacheprovider tests/test_step12.py
echo "unit tests: ${SECONDS}s"

python -m strandxai.step12.cli features --models nt500m dnabert2 hyenadna nt50m \
    --out results/step_12 --device cuda --batch-size 64
echo "features: ${SECONDS}s"

python -m strandxai.step12.cli pilot --models nt500m dnabert2 hyenadna \
    --out results/step_12 --device cuda --batch-size 256 --bridge
echo "pilot: ${SECONDS}s"
echo "finished $(date -Is)"
