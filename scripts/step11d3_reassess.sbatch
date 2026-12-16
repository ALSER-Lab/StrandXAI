#!/bin/bash
#SBATCH -J s11d3
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/step11d3/logs/reassess.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 03:00:00
#SBATCH -p mi2101x
#SBATCH -q alloc_malser_04012026_03312027
set -euo pipefail
REPO=/home1/ssalemghahfarokhi1/strandxai/.claude/worktrees/step11d3-mpra-reassessment
D=/work1/malser/ssalemghahfarokhi1/strandxai
source /work1/malser/ssalemghahfarokhi1/venvs/strandxai/bin/activate
echo "host=$(hostname -s) job=$SLURM_JOB_ID scale=${S11D3_SCALE:-1}"
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
echo "=== validation tests (must pass before the analysis runs) ==="
python3 "$REPO/tests/test_step11d3.py" | tail -2
echo "=== reassessment ==="
python3 -I "$REPO/src/strandxai/step11d3/main.py" \
  "$D/step11d1/GSE188403_count_matrix.csv.gz" "$OUT"
echo "--- done ---"
