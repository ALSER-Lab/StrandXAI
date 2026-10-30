#!/bin/bash
#SBATCH -J strandxai-step02
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_02/logs/job.%j.out
#SBATCH -e /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_02/logs/job.%j.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 01:00:00
#SBATCH -p mi2101x
#SBATCH -q alloc_malser_04012026_03312027
#
# StrandXAI Step 2 — train the CNN baselines (Model A and Model B) for both
# sequence lengths across three seeds, then write results and figures.
#
# Single-GPU job on the cheapest partition that fits (mi2101x: 1x MI210, 0.1x
# charge, 12 h limit). The grid is 12 short runs of a ~130k-parameter CNN over
# 1,400 training sequences, so one GPU is the right size — there is no second
# device to keep busy.
#
# Submit:  sbatch scripts/train_step02.sbatch
# Faster start for a short run (30 min cap, same 0.1x charge):
#          sbatch -p devel -t 00:30:00 scripts/train_step02.sbatch

set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$HOME/strandxai}"
OUT_BASE="$WORK/strandxai/outputs/step_02"
mkdir -p "$OUT_BASE/logs" "$OUT_BASE/checkpoints"

echo "=== StrandXAI Step 2 ==="
echo "job id      : ${SLURM_JOB_ID:-none}"
echo "node        : $(hostname -s)"
echo "partition   : ${SLURM_JOB_PARTITION:-none}"
echo "cores       : $(nproc)"
echo "started     : $(date -Is)"

module load pytorch/2.10.0
source "$WORK/venvs/strandxai/bin/activate"
cd "$REPO"

# The module's hipBLASLt gfx90a kernels cannot be mapped by the HIP runtime, so
# every GEMM would abort with hipErrorFileNotFound. strandxai.nn sets this on
# import as well; exporting it here keeps the job log self-documenting.
# See src/strandxai/nn/rocm_compat.py.
export DISABLE_ADDMM_CUDA_LT=1

echo "--- GPU ---"
rocm-smi --showproductname 2>/dev/null | head -20 || echo "rocm-smi unavailable"
python - <<'PY'
import torch
print("torch", torch.__version__, "| hip", torch.version.hip)
print("gpu available:", torch.cuda.is_available(), "| count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("device 0:", torch.cuda.get_device_name(0))
PY

echo "--- training ---"
python -m strandxai.nn.cli train \
  --config configs/cnn_step02.json \
  --out-dir results/step_02 \
  --checkpoint-dir "$OUT_BASE/checkpoints" \
  --device auto

echo "--- tests ---"
python -m pytest -q

echo "finished    : $(date -Is)"
