#!/bin/bash
#SBATCH -J s11d2_fig
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/step11d2/logs/fig.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 00:20:00
#SBATCH -p mi2101x
#SBATCH -q alloc_malser_04012026_03312027
set -euo pipefail
REPO=/home1/ssalemghahfarokhi1/strandxai/.claude/worktrees/step11d2-mpra-reliability
D=/work1/malser/ssalemghahfarokhi1/strandxai
source /work1/malser/ssalemghahfarokhi1/venvs/strandxai/bin/activate
echo "host=$(hostname -s) job=$SLURM_JOB_ID"
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
python3 -I "$REPO/src/strandxai/step11d2/figures.py" \
  "$D/step11d1/GSE188403_count_matrix.csv.gz" "$D/step11d2/out" \
  "$D/step11d2/out/figures" "$REPO/configs/step11d2.json"
echo "--- done ---"
