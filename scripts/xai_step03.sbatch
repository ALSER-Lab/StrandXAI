#!/bin/bash
#SBATCH -J strandxai-step03
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_03/logs/job.%j.out
#SBATCH -e /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_03/logs/job.%j.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 02:00:00
#SBATCH -p mi2101x
#SBATCH -q alloc_malser_04012026_03312027
#
# StrandXAI Step 3 — attribute the 12 Step 2 CNNs and compare explanations
# across strands.
#
# Single GPU on the cheapest partition that fits (mi2101x: 1x MI210, 0.1x
# charge). The work is inference and input gradients over 300 test sequences
# per length, so one device is the right size.
#
# The -o/-e directories must already exist at submission time: Slurm opens
# those files before the script body runs, so the mkdir below is too late and
# the job dies instantly with no log. scripts/ creates them on submit.
#
# Submit:  mkdir -p "$WORK/strandxai/outputs/step_03/logs" && sbatch scripts/xai_step03.sbatch

set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$HOME/strandxai}"
OUT_BASE="$WORK/strandxai/outputs/step_03"
mkdir -p "$OUT_BASE/logs" "$OUT_BASE/attributions"

echo "=== StrandXAI Step 3 ==="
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
python - <<'PY'
import torch
print("torch", torch.__version__, "| hip", torch.version.hip)
print("gpu available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device 0:", torch.cuda.get_device_name(0))
PY

echo "--- attribution ---"
python -m strandxai.xai.cli attribute \
  --config configs/xai_step03.json \
  --out-dir results/step_03 \
  --array-dir "$OUT_BASE/attributions" \
  --device auto

echo "--- tests ---"
python -m pytest -q

echo "finished    : $(date -Is)"
