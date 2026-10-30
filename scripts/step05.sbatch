#!/bin/bash
#SBATCH -J strandxai-step05
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_05/logs/job.%j.out
#SBATCH -e /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_05/logs/job.%j.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 04:00:00
#SBATCH -p mi2101x
#SBATCH -q alloc_malser_04012026_03312027
#
# StrandXAI Step 5 — harder benchmarks and evaluator discrimination.
#
# Trains 24 CNNs (2 benchmarks x 2 lengths x 2 configs x 3 seeds), attributes
# them, builds the known-quality explanation ladder, and runs the Step 4
# perturbation framework over the result. Single GPU on the cheapest partition
# that fits (mi2101x: 1x MI210, 0.1x charge).
#
# The -o/-e directories must exist at submission time: Slurm opens them before
# the script body runs.
#
# Submit:  mkdir -p "$WORK/strandxai/outputs/step_05/logs" && sbatch scripts/step05.sbatch

set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$HOME/strandxai}"
mkdir -p "$WORK/strandxai/outputs/step_05/logs"

echo "=== StrandXAI Step 5 ==="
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

echo "--- regenerate + validate v2 benchmarks (reproducibility check) ---"
python -m strandxai.data.cli_v2 generate --report results/step_05/benchmark_validation.json

echo "--- step 5 pipeline ---"
python -m strandxai.step05.cli run --out-dir results/step_05 --device auto

echo "--- tests ---"
python -m pytest -q

echo "finished    : $(date -Is)"
