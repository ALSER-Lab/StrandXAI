#!/bin/bash
#SBATCH -J strandxai-10b-cv
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_10b/logs/cv.%j.out
#SBATCH -e /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_10b/logs/cv.%j.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 12:00:00
#SBATCH -p mi2101x
#SBATCH -q alloc_malser_04012026_03312027
#
# Step 10B cross-validation: leave-one-country-out over the 11 development
# countries, for all three model families. The CNN family needs a GPU; the
# variant and rule families are CPU-only and ride along in the same
# allocation rather than paying for a second one.
#
# The test partition is never read here: cmd_cv asserts that no test row
# appears in any training or validation fold before any model is fitted.
set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$HOME/strandxai}"
mkdir -p "$WORK/strandxai/outputs/step_10b/logs"
echo "=== Step 10B cross-validation ==="
echo "node $(hostname -s)  cores $(nproc)  started $(date -Is)"
module load pytorch/2.10.0
source "$WORK/venvs/strandxai/bin/activate"
cd "$REPO"

# hipBLASLt gfx90a kernels cannot be mapped by the HIP runtime on this module,
# so every GEMM would abort; see src/strandxai/nn/rocm_compat.py.
export DISABLE_ADDMM_CUDA_LT=1
python - <<'PY'
import torch
print("torch", torch.__version__, "| gpu", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
PY

python -m strandxai.step10b.cli cv \
  --out-dir results/step_10b \
  --families variant,cnn \
  --seeds 3 \
  --epochs 12

echo "finished $(date -Is)"
