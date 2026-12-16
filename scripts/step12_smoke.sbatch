#!/bin/bash
#SBATCH -J strandxai-12-smoke
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_12/logs/job.%j.out
#SBATCH -e /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_12/logs/job.%j.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 00:30:00
#SBATCH -p devel
#SBATCH -q alloc_malser_04012026_03312027
#
# Step 12 bounded smoke test. TRAIN/VAL EXAMPLES ONLY -- no test prediction is
# scored here, so this does not consume the benchmark.
#
#   mkdir -p "$WORK/strandxai/outputs/step_12/logs"
#   sbatch scripts/step12_smoke.sbatch

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
echo "job ${SLURM_JOB_ID:-none} on $(hostname -s) (${SLURM_JOB_PARTITION:-?}) at $(date -Is)"
module load pytorch/2.10.0
source "$WORK/venvs/strandxai/bin/activate"
cd "$REPO"
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$WORK/hf_cache"
export HF_HUB_OFFLINE=1          # weights are pre-cached; compute nodes need no network
export DISABLE_ADDMM_CUDA_LT=1   # see src/strandxai/nn/rocm_compat.py
export TOKENIZERS_PARALLELISM=false
echo "commit $(git rev-parse HEAD)  dirty: $(git status --porcelain | wc -l) files"

python - <<'PY'
import torch, transformers
print("torch", torch.__version__, "| hip", torch.version.hip)
print("transformers", transformers.__version__)
print("gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
PY

SECONDS=0
python -m pytest -q -p no:cacheprovider tests/test_step12.py
echo "unit tests: ${SECONDS}s"

python -m strandxai.step12.cli smoke --models nt500m dnabert2 hyenadna nt50m \
    --out results/step_12 --device cuda --batch-size 64
echo "smoke: ${SECONDS}s"
echo "finished $(date -Is)"
