#!/bin/bash
#SBATCH -J strandxai-10d-ident
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_10d/logs/ident.%j.out
#SBATCH -e /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_10d/logs/ident.%j.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 03:00:00
#SBATCH -p mi2101x
#SBATCH -q alloc_malser_04012026_03312027
#
# Step 10D headroom pilot. Development data only; the Step 10B sealed test
# partition is never read. StrandGuard is not implemented or trained.
set -euo pipefail
mkdir -p "$WORK/strandxai/outputs/step_10d/logs"
echo "node $(hostname -s)  started $(date -Is)"
module load pytorch/2.10.0
source "$WORK/venvs/strandxai/bin/activate"
cd "${SLURM_SUBMIT_DIR:-$HOME/strandxai}"
export DISABLE_ADDMM_CUDA_LT=1
python scripts/step10d_identifiability.py
echo "finished $(date -Is)"
