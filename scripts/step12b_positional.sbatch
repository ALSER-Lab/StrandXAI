#!/bin/bash
#SBATCH -J strandxai-12b-pos
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_12/logs/job.%j.out
#SBATCH -e /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_12/logs/job.%j.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 01:00:00
#SBATCH -p mi2101x
#SBATCH -q alloc_malser_04012026_03312027
#
# Step 12B: declared secondary experiment. Regenerates POSITIONAL (binned)
# representations -- Step 12 cached pooled vectors only -- and tests whether a
# position-preserving readout recovers spacing, against a per-sequence shuffle
# capacity control and an encoder-free positional upper bound.
#
#   sbatch scripts/step12b_positional.sbatch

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
python -m pytest -q -p no:cacheprovider tests/test_step12.py tests/test_step12b.py
echo "unit tests: ${SECONDS}s"

python -m strandxai.step12b.cli --models nt500m dnabert2 hyenadna \
    --out results/step_12b --device cuda --batch-size 64
echo "step12b: ${SECONDS}s"
echo "finished $(date -Is)"
