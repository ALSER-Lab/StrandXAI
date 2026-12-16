#!/bin/bash
#SBATCH -J s11d2_rel
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/step11d2/logs/rel.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 01:00:00
#SBATCH -p mi2101x
#SBATCH -q alloc_malser_04012026_03312027
set -euo pipefail
REPO=/home1/ssalemghahfarokhi1/strandxai/.claude/worktrees/step11d2-mpra-reliability
D=/work1/malser/ssalemghahfarokhi1/strandxai
source /work1/malser/ssalemghahfarokhi1/venvs/strandxai/bin/activate
echo "host=$(hostname -s) job=$SLURM_JOB_ID cores=$(nproc) mode=${S11D2_SCALE:-FULL}"
sha256sum "$D/step11d1/GSE188403_count_matrix.csv.gz"
python3 -c "import numpy,matplotlib;print('numpy',numpy.__version__,'matplotlib',matplotlib.__version__)"
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$REPO" && python3 -m pytest tests/test_step11d2.py -q 2>&1 | tail -3
OUT="$D/step11d2/out${S11D2_SUFFIX:-}"
/usr/bin/time -v python3 -I "$REPO/src/strandxai/step11d2/reliability.py" \
    "$D/step11d1/GSE188403_count_matrix.csv.gz" \
    "$REPO/results/step_11d1/motif_recovery.csv" \
    "$OUT" "$REPO/configs/step11d2.json" 2>&1 | grep -vE "^\s+(Average|Maximum resident|Voluntary|Involuntary|Swaps|File system|Socket|Signals|Page size|Exit status|Minor|Major)" | tail -5
echo "--- done ---"
