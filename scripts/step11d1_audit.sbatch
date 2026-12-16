#!/bin/bash
#SBATCH -J s11d1_audit
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/step11d1/logs/audit.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 00:20:00
#SBATCH -p mi2101x
#SBATCH -q alloc_malser_04012026_03312027
set -euo pipefail
REPO=/home1/ssalemghahfarokhi1/strandxai/.claude/worktrees/step06a-fixed-epoch
D=/work1/malser/ssalemghahfarokhi1/strandxai/step11d1
source /work1/malser/ssalemghahfarokhi1/venvs/strandxai/bin/activate
echo "host=$(hostname -s) job=$SLURM_JOB_ID cores=$(nproc)"
echo "--- input checksums ---"
sha256sum "$D/GSE188403_count_matrix.csv.gz" "$D/suppl/mmc2.xlsx"
echo "--- audit ---"
python3 -I "$REPO/src/strandxai/step11d1/audit.py" \
    "$D/GSE188403_count_matrix.csv.gz" "$D/suppl/mmc2.xlsx" "$D/out"
echo "--- done ---"
