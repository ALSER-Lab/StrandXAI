#!/bin/bash
#SBATCH -J s11d4_fig
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/step11d4/logs/fig.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 00:15:00
#SBATCH -p devel
#SBATCH -q alloc_malser_04012026_03312027
set -euo pipefail
REPO=/home1/ssalemghahfarokhi1/strandxai/.claude/worktrees/step11d4-individual-effects
D=/work1/malser/ssalemghahfarokhi1/strandxai
source /work1/malser/ssalemghahfarokhi1/venvs/strandxai/bin/activate
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
python3 -I "$REPO/src/strandxai/step11d4/figures.py" \
  "$D/step11d4/out/full" "$REPO/results/step_11d4/figures" "$REPO/results/step_11d4"
