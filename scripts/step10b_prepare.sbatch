#!/bin/bash
#SBATCH -J strandxai-10b-prep
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_10b/logs/prep.%j.out
#SBATCH -e /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_10b/logs/prep.%j.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 00:25:00
#SBATCH -p devel
#SBATCH -q alloc_malser_04012026_03312027
#
# Step 10B preparation: build the analysis cohort, rpoB sequences and raw
# variant records. CPU-only and short, so devel (30 min cap, 0.1x) is the
# cheapest partition that fits.
set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$HOME/strandxai}"
mkdir -p "$WORK/strandxai/outputs/step_10b/logs"
echo "node $(hostname -s)  cores $(nproc)  started $(date -Is)"
module load pytorch/2.10.0
source "$WORK/venvs/strandxai/bin/activate"
cd "$REPO"
python -m strandxai.step10b.cli prepare --out-dir results/step_10b
echo "finished $(date -Is)"
