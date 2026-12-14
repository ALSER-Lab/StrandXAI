#!/bin/bash
#SBATCH -J strandxai-6a-matched-xai
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_06a_matched_xai/logs/job.%j.out
#SBATCH -e /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_06a_matched_xai/logs/job.%j.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 02:00:00
#SBATCH -p mi2101x
#SBATCH -q alloc_malser_04012026_03312027
#
# Step 6A Matched XAI Localization. NO TRAINING: attributes the 48 epoch-60
# checkpoints of Step 6A-FixedEpoch (2 replicates x B/C x 12), verifies hashes,
# configs and classification reproduction, then scores and analyzes.
# Arrays: $WORK/strandxai/outputs/step_06a_matched_xai ; tables/figures: results/step_06a_matched_xai
#
#   mkdir -p "$WORK/strandxai/outputs/step_06a_matched_xai/logs"
#   sbatch scripts/step06a_matched_xai.sbatch

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$HOME/strandxai}"
echo "job $SLURM_JOB_ID on $(hostname -s) ($SLURM_JOB_PARTITION) at $(date -Is)"
module load pytorch/2.10.0
source "$WORK/venvs/strandxai/bin/activate"
cd "$REPO"
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export DISABLE_ADDMM_CUDA_LT=1
echo "commit $(git rev-parse HEAD)  dirty: $(git status --porcelain | wc -l) files"

SECONDS=0
python -m strandxai.step06a_matched_xai.cli attribute --replicates 1 2 --device cuda
echo "attribution: ${SECONDS}s"
python -m strandxai.step06a_matched_xai.cli analyze
echo "analysis done: ${SECONDS}s"
python -m pytest -q -p no:cacheprovider tests/test_step06a_matched_xai.py tests/test_xai_localization_mask.py tests/test_xai_models.py
echo "finished $(date -Is)"
