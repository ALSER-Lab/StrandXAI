#!/bin/bash
#SBATCH -J s11d3_repro
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/step11d3/logs/repro.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 01:00:00
#SBATCH -p mi2101x
#SBATCH -q alloc_malser_04012026_03312027
set -euo pipefail
REPO=/home1/ssalemghahfarokhi1/strandxai/.claude/worktrees/step11d3-mpra-reassessment
D=/work1/malser/ssalemghahfarokhi1/strandxai
source /work1/malser/ssalemghahfarokhi1/venvs/strandxai/bin/activate
echo "host=$(hostname -s) job=$SLURM_JOB_ID"
echo "--- code identity: 11D.2 reliability.py as committed at 3d1e16c ---"
sha256sum "$REPO/src/strandxai/step11d2/reliability.py" "$REPO/src/strandxai/step11d2/common.py"
sha256sum "$D/step11d1/GSE188403_count_matrix.csv.gz"
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
echo "=== 1. verbatim rerun of the ORIGINAL 11D.2 analysis ==="
python3 -I "$REPO/src/strandxai/step11d2/reliability.py" \
  "$D/step11d1/GSE188403_count_matrix.csv.gz" \
  "$REPO/results/step_11d1/motif_recovery.csv" \
  "$D/step11d3/out/repro_11d2" "$REPO/configs/step11d2.json" > /dev/null
echo "    done"
echo "=== 2. partition-size audit (criticism D) ==="
python3 -I "$REPO/src/strandxai/step11d3/audit_partitions.py" \
  "$D/step11d1/GSE188403_count_matrix.csv.gz" "$D/step11d3/out/partition_audit.json"
echo "--- done ---"
