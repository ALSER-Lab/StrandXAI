#!/bin/bash
#SBATCH -J s11d2_recon
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/step11d2/logs/recon.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 00:20:00
#SBATCH -p mi2101x
#SBATCH -q alloc_malser_04012026_03312027
set -euo pipefail
REPO=/home1/ssalemghahfarokhi1/strandxai/.claude/worktrees/step11d2-mpra-reliability
D=/work1/malser/ssalemghahfarokhi1/strandxai
source /work1/malser/ssalemghahfarokhi1/venvs/strandxai/bin/activate
echo "host=$(hostname -s) job=$SLURM_JOB_ID cores=$(nproc) python=$(python3 -V 2>&1)"
echo "--- input checksum (cached from 11D.1, not re-downloaded) ---"
sha256sum "$D/step11d1/GSE188403_count_matrix.csv.gz"
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
python3 -I "$REPO/src/strandxai/step11d2/reconcile.py" \
    "$D/step11d1/GSE188403_count_matrix.csv.gz" "$D/step11d2/out" 10
echo "--- done ---"
