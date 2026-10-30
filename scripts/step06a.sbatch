#!/bin/bash
#SBATCH -J strandxai-step06a
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_06a/logs/job.%j.out
#SBATCH -e /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_06a/logs/job.%j.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 06:00:00
#SBATCH -p mi2101x
#SBATCH -q alloc_malser_04012026_03312027
#
# StrandXAI Step 6A — does receptive field explain V2-B?
#
# Trains two new architectures (24 models) on the SAME V2-B data and splits
# Step 5 used, reuses Step 5's CNN rather than retraining it, then re-runs the
# counterfactual, attribution and faithfulness stack on all three.
#
# B and C differ only in dilation, so they have identical parameter counts and
# the contrast isolates receptive field (25 bp vs 71 bp) from capacity.
#
# The -o/-e directories must exist at submission time.
# Submit: mkdir -p "$WORK/strandxai/outputs/step_06a/logs" && sbatch scripts/step06a.sbatch

set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$HOME/strandxai}"
mkdir -p "$WORK/strandxai/outputs/step_06a/logs"

echo "=== StrandXAI Step 6A ==="
echo "job id      : ${SLURM_JOB_ID:-none}"
echo "node        : $(hostname -s)"
echo "partition   : ${SLURM_JOB_PARTITION:-none}"
echo "started     : $(date -Is)"

module load pytorch/2.10.0
source "$WORK/venvs/strandxai/bin/activate"
cd "$REPO"

# See src/strandxai/nn/rocm_compat.py: the module's hipBLASLt gfx90a kernels
# cannot be mapped, so every GEMM would abort with hipErrorFileNotFound.
export DISABLE_ADDMM_CUDA_LT=1

echo "--- GPU ---"
python - <<'PY'
import torch
print("torch", torch.__version__, "| hip", torch.version.hip)
print("gpu:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
PY

echo "--- receptive fields ---"
python - <<'PY'
from strandxai.nn.dilated import receptive_field, build_dilated_model, build_undilated_control
print("A (Step 5 CNN) RF =", receptive_field((11,7,5),(1,1,1)), "bp")
print("B (undilated)  RF =", build_undilated_control().receptive_field, "bp",
      "| params", f"{build_undilated_control().n_parameters():,}")
print("C (dilated)    RF =", build_dilated_model().receptive_field, "bp",
      "| params", f"{build_dilated_model().n_parameters():,}")
print("V2-B evidence span = 46 bp")
PY

echo "--- step 6A pipeline ---"
python -m strandxai.step06a.cli run --out-dir results/step_06a --device auto

echo "--- tests ---"
python -m pytest -q

echo "finished    : $(date -Is)"
