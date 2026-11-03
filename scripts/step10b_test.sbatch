#!/bin/bash
#SBATCH -J strandxai-10b-test
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_10b/logs/test.%j.out
#SBATCH -e /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_10b/logs/test.%j.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 02:00:00
#SBATCH -p mi2101x
#SBATCH -q alloc_malser_04012026_03312027
#
# Step 10B sealed-test evaluation. Run ONCE, after the protocol is frozen.
# The CLI refuses to start without results/step_10b/frozen_protocol.json.
set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$HOME/strandxai}"
mkdir -p "$WORK/strandxai/outputs/step_10b/logs"
echo "node $(hostname -s)  started $(date -Is)"
module load pytorch/2.10.0
source "$WORK/venvs/strandxai/bin/activate"
cd "$REPO"
export DISABLE_ADDMM_CUDA_LT=1
python -m strandxai.step10b.cli test --out-dir results/step_10b --epochs 12
echo "finished $(date -Is)"
