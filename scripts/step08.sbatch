#!/bin/bash
#SBATCH -J strandxai-step08
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_08/logs/job.%j.out
#SBATCH -e /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_08/logs/job.%j.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 06:00:00
#SBATCH -p mi2101x
#SBATCH -q alloc_malser_04012026_03312027
set -euo pipefail
mkdir -p "$WORK/strandxai/outputs/step_08/logs"
cd "${SLURM_SUBMIT_DIR:-$HOME/strandxai}"
echo "=== StrandXAI Step 8 ==="; echo "job ${SLURM_JOB_ID:-none} on $(hostname -s)"; date -Is
module load pytorch/2.10.0
source "$WORK/venvs/strandxai/bin/activate"
export HF_HOME="$WORK/hf_cache"; export HF_HUB_OFFLINE=1
export DISABLE_ADDMM_CUDA_LT=1   # see src/strandxai/nn/rocm_compat.py
python -m strandxai.step08.cli run --out-dir results/step_08 --device auto
echo "--- tests ---"
python -m pytest -q
date -Is
