#!/bin/bash
#SBATCH -J s11c2_repro
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/step11c2/job.%j.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 02:00:00
#SBATCH -p mi2101x
#SBATCH -q alloc_malser_04012026_03312027
set -euo pipefail
echo "host=$(hostname -s) job=$SLURM_JOB_ID nproc=$(nproc) start=$(date -Is)"

WORKDIR=/work1/malser/ssalemghahfarokhi1/strandxai
ARCH="$WORKDIR/step11c/archive/examples_CAGI5.zip"
EXDIR="$WORKDIR/step11c2/archive_extracted"
ASSETS="$WORKDIR/step11c2/assets/examples"
OUT="$WORKDIR/step11c2/out"
REPOSRC=/home1/ssalemghahfarokhi1/strandxai/.claude/worktrees/step06a-fixed-epoch

echo "--- re-verify archive checksum before use ---"
echo "34ff0b87cf93a9de654be6451602392a  $ARCH" | md5sum -c -

echo "--- extract (data only; no code, no pickles) ---"
rm -rf "$EXDIR"; mkdir -p "$EXDIR"
unzip -q "$ARCH" \
  "examples_CAGI5/c_surrogate_outputs/*/attributions_ISM_single.npy" \
  "examples_CAGI5/c_surrogate_outputs/*/attributions_saliency.npy" \
  "examples_CAGI5/c_surrogate_outputs/*/ridge_additive.csv" \
  "examples_CAGI5/c_surrogate_outputs/*/logo_additive.csv" \
  "examples_CAGI5/c_surrogate_outputs/*/mavenn_additive.csv" \
  -d "$EXDIR"
echo "extracted files: $(find "$EXDIR" -type f | wc -l)  size: $(du -sh "$EXDIR" | cut -f1)"
echo "pickles extracted (must be 0): $(find "$EXDIR" -name '*.pkl' -o -name '*.pickle' | wc -l)"

echo "--- environment ---"
source /work1/malser/ssalemghahfarokhi1/venvs/strandxai/bin/activate
python3 -c "import numpy,h5py;print('numpy',numpy.__version__,'h5py',h5py.__version__)"

echo "--- reproduction ---"
rm -rf "$OUT"; mkdir -p "$OUT"
export OMP_NUM_THREADS=4
python3 -I "$REPOSRC/src/strandxai/step11c2/reproduce.py" \
  --repo "/work1/malser/ssalemghahfarokhi1/strandxai/step11c2/assets" \
  --archive "$EXDIR" \
  --out "$OUT" \
  --h5 "$ASSETS/examples_CAGI5/a_model_assets/CAGI5_onehots_centered_2048.h5"

echo "--- outputs ---"
ls -la "$OUT"
wc -l "$OUT"/*.csv
echo "end=$(date -Is)"
