#!/bin/bash
#SBATCH -J s11d4
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/step11d4/logs/eff.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 00:29:00
#SBATCH -p devel
#SBATCH -q alloc_malser_04012026_03312027
set -euo pipefail
REPO=/home1/ssalemghahfarokhi1/strandxai/.claude/worktrees/step11d4-individual-effects
D=/work1/malser/ssalemghahfarokhi1/strandxai
source /work1/malser/ssalemghahfarokhi1/venvs/strandxai/bin/activate
echo "host=$(hostname -s) job=$SLURM_JOB_ID scale=${S11D4_SCALE:-1}"
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
echo "=== validation tests (must pass before the analysis runs) ==="
python3 "$REPO/tests/test_step11d4.py" | tail -2
echo "=== analysis ==="
python3 -I "$REPO/src/strandxai/step11d4/main.py" \
  "$D/step11d1/GSE188403_count_matrix.csv.gz" \
  "$REPO/results/step_11d1/motif_recovery.csv" "$OUT"
echo "--- done ---"
