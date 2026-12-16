#!/bin/bash
#SBATCH -J s11c3_stats
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/step11c3/job.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 00:25:00
#SBATCH -p devel
#SBATCH -q alloc_malser_04012026_03312027
set -euo pipefail
echo "host=$(hostname -s) job=$SLURM_JOB_ID nproc=$(nproc) start=$(date -Is)"
REPO=/home1/ssalemghahfarokhi1/strandxai/.claude/worktrees/step06a-fixed-epoch
OUT=/work1/malser/ssalemghahfarokhi1/strandxai/step11c3/out
SRC="$REPO/results/step_11c2_statistical_reproduction/per_locus_correlations.csv"

source /work1/malser/ssalemghahfarokhi1/venvs/strandxai/bin/activate
python3 -c "import numpy,scipy,matplotlib;print('numpy',numpy.__version__,'scipy',scipy.__version__,'mpl',matplotlib.__version__)"

echo "--- input provenance ---"
sha256sum "$SRC"
wc -l "$SRC"

rm -rf "$OUT"; mkdir -p "$OUT"
export OMP_NUM_THREADS=4 PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"

echo "--- tests ---"
cd "$REPO" && python3 -m pytest tests/test_step11c3.py -q

echo "--- analysis ---"
python3 -I "$REPO/src/strandxai/step11c3/analysis.py" "$SRC" "$OUT"

echo "--- figures ---"
python3 "$REPO/src/strandxai/step11c3/figures.py" "$OUT/statistics.json" "$OUT/figures"

ls -la "$OUT" "$OUT/figures"
echo "end=$(date -Is)"
