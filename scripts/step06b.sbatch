#!/bin/bash
#SBATCH -J strandxai-step06b
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_06b/logs/job.%j.out
#SBATCH -e /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_06b/logs/job.%j.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 06:00:00
#SBATCH -p mi2101x
#SBATCH -q alloc_malser_04012026_03312027
#
# StrandXAI Step 6B — Nucleotide Transformer v2 on V2-B.
#
# Trains 24 foundation-model systems (frozen encoder and fine-tuned, 2 lengths
# x 2 augmentation variants x 3 seeds) on the SAME V2-B data and splits as
# Steps 5 and 6A, then runs counterfactuals, attribution at two resolutions,
# and the perturbation-faithfulness stack.
#
# The -o/-e directories must exist at submission time.
# Submit: mkdir -p "$WORK/strandxai/outputs/step_06b/logs" && sbatch scripts/step06b.sbatch

set -euo pipefail
mkdir -p "$WORK/strandxai/outputs/step_06b/logs"
cd "${SLURM_SUBMIT_DIR:-$HOME/strandxai}"

echo "=== StrandXAI Step 6B ==="
echo "job id      : ${SLURM_JOB_ID:-none}"
echo "node        : $(hostname -s)"
echo "started     : $(date -Is)"

module load pytorch/2.10.0
source "$WORK/venvs/strandxai/bin/activate"

export HF_HOME="$WORK/hf_cache"
# Weights are already cached and checksummed; compute nodes need no network.
export HF_HUB_OFFLINE=1
# See src/strandxai/nn/rocm_compat.py. This defect is NOT CNN-specific: the
# transformer fails identically without it, and the env var alone is not
# enough -- preferred_blas_library("hipblas") is applied on importing
# strandxai.nn, which every entry point below does.
export DISABLE_ADDMM_CUDA_LT=1

echo "--- versions ---"
python - <<'PY'
import torch, transformers, tokenizers, huggingface_hub
print("torch", torch.__version__, "| hip", torch.version.hip)
print("transformers", transformers.__version__, "| tokenizers", tokenizers.__version__,
      "| hub", huggingface_hub.__version__)
print("gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
PY

echo "--- step 6B ---"
python -m strandxai.foundation.cli run --out-dir results/step_06b --device auto

echo "--- tests ---"
python -m pytest -q

echo "finished    : $(date -Is)"
