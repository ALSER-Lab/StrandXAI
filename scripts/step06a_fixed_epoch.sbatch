#!/bin/bash
#SBATCH -J strandxai-6a-fixed
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_06a_fixed_epoch/logs/job.%j.out
#SBATCH -e /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_06a_fixed_epoch/logs/job.%j.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 02:30:00
#SBATCH -p mi2101x
#SBATCH -q alloc_malser_04012026_03312027
#
# StrandXAI Step 6A-FixedEpoch — matched training budget for Models B and C.
#
# Answers the co-author concern that Step 6A's B-vs-C contrast was confounded
# by early stopping (B stopped after 17-37 epochs, C after 29-60). All 24 runs
# (B/C x 150/300 bp x standard/RC-augmented x seeds 0-2) train for exactly 60
# epochs, no early stopping, no best-checkpoint restoration; checkpoints at
# epochs 10-60; primary endpoint = test bad_spacing accuracy at epoch 60.
#
# Same environment as scripts/step06a.sbatch (pytorch/2.10.0 module + venv,
# hipBLASLt workaround). Step 6A outputs are only read, never written.
#
# Resumable: completed runs (results/step_06a_fixed_epoch/runs/*.json) are
# skipped, so after a failure just resubmit.
#
# Submit from the repo root:
#   mkdir -p "$WORK/strandxai/outputs/step_06a_fixed_epoch/logs"
#   sbatch scripts/step06a_fixed_epoch.sbatch

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$HOME/strandxai}"
OUT="$WORK/strandxai/outputs/step_06a_fixed_epoch"
RES="$REPO/results/step_06a_fixed_epoch"
mkdir -p "$OUT/logs" "$RES"

echo "=== StrandXAI Step 6A-FixedEpoch ==="
echo "job ${SLURM_JOB_ID:-none} on $(hostname -s) (${SLURM_JOB_PARTITION:-none}) at $(date -Is)"

module load pytorch/2.10.0
source "$WORK/venvs/strandxai/bin/activate"
cd "$REPO"
# Prepend, never replace: the module puts torch on PYTHONPATH.
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export DISABLE_ADDMM_CUDA_LT=1
echo "ROCM_PATH=${ROCM_PATH:-unset}"
echo "commit $(git rev-parse HEAD)  dirty: $(git status --porcelain | wc -l) files"

python - <<'PY'
import strandxai, torch
from strandxai.nn.dilated import build_dilated_model, build_undilated_control
print("strandxai from", strandxai.__file__)
print("torch", torch.__version__, "| hip", torch.version.hip, "| gpu", torch.cuda.get_device_name(0))
for n, m in (("B", build_undilated_control()), ("C", build_dilated_model())):
    print(n, "RF", m.receptive_field, "bp | params", m.n_parameters())
PY

echo "--- audit of original Step 6A runs ---"
python -m strandxai.step06a_fixed_epoch.cli audit --results-dir "$RES" --device cuda

echo "--- 24 fixed-epoch runs ---"
python -m strandxai.step06a_fixed_epoch.cli train --results-dir "$RES" --work-dir "$OUT"

echo "--- replicate 2 (GPU numerical-nondeterminism robustness check) ---"
# The smoke test (job 610979) showed GPU training is not bitwise reproducible
# (adaptive_max_pool backward has no deterministic kernel): identical seed,
# data order and augmentation, different floating-point accumulation. The
# whole grid is therefore run a second time. Replicate 1 is PRIMARY by
# pre-specification; replicate 2 is reported only as a robustness check.
python -m strandxai.step06a_fixed_epoch.cli train --results-dir "$RES/replicate_2" --work-dir "$OUT/replicate_2"

echo "--- analysis and figures ---"
python -m strandxai.step06a_fixed_epoch.cli analyze --results-dir "$RES"
cp "$RES/original_audit.csv" "$RES/replicate_2/original_audit.csv"
python -m strandxai.step06a_fixed_epoch.cli analyze --results-dir "$RES/replicate_2"

echo "--- tests ---"
python -m pytest -q tests/test_step06a_fixed_epoch.py tests/test_dilated_architecture.py tests/test_nn_training.py -p no:cacheprovider

echo "finished $(date -Is)"
