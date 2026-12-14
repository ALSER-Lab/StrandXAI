#!/bin/bash
#SBATCH -J strandxai-6a-fixed-smoke
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_06a_fixed_epoch_smoke/logs/job.%j.out
#SBATCH -e /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_06a_fixed_epoch_smoke/logs/job.%j.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 00:30:00
#SBATCH -p devel
#SBATCH -q alloc_malser_04012026_03312027
#
# Smoke test for Step 6A-FixedEpoch. Writes ONLY under
# $WORK/strandxai/outputs/step_06a_fixed_epoch_smoke — never to results/.
#   1. environment still works after the 2026-12-08 ROCm 10.2 default change
#   2. audit of the original Step 6A runs (re-scores original checkpoints on GPU)
#   3. two complete B/C pairs at the real 60-epoch budget
#      (L150 standard seed 0, L300 rc_augmented seed 0), incl. replay check
#   4. GPU run-to-run determinism: repeat B L150 standard seed 0 and diff
#
# Submit from the repo root:
#   mkdir -p "$WORK/strandxai/outputs/step_06a_fixed_epoch_smoke/logs"
#   sbatch scripts/step06a_fixed_epoch_smoke.sbatch

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$HOME/strandxai}"
SMOKE="$WORK/strandxai/outputs/step_06a_fixed_epoch_smoke"
mkdir -p "$SMOKE/logs"

echo "=== StrandXAI Step 6A-FixedEpoch SMOKE ==="
echo "job $SLURM_JOB_ID on $(hostname -s) ($SLURM_JOB_PARTITION) at $(date -Is)"

module load pytorch/2.10.0
source "$WORK/venvs/strandxai/bin/activate"
cd "$REPO"
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export DISABLE_ADDMM_CUDA_LT=1
module list 2>&1 | tail -n +1
echo "ROCM_PATH=${ROCM_PATH:-unset}"
echo "commit $(git rev-parse HEAD)  dirty: $(git status --porcelain | wc -l) files"

python - <<'PY'
import strandxai, torch
from strandxai.nn.dilated import build_dilated_model, build_undilated_control
print("strandxai from", strandxai.__file__)
print("torch", torch.__version__, "| hip", torch.version.hip, "| gpu", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
x = torch.randn(64, 4, 300, device="cuda")
for name, m in (("B", build_undilated_control()), ("C", build_dilated_model())):
    m = m.cuda()
    print(name, "RF", m.receptive_field, "params", m.n_parameters(), "fwd ok", tuple(m(x).shape))
PY

echo "--- audit ---"
python -m strandxai.step06a_fixed_epoch.cli audit --results-dir "$SMOKE/results" --device cuda

echo "--- two full pairs ---"
python -m strandxai.step06a_fixed_epoch.cli train --results-dir "$SMOKE/results" \
  --work-dir "$SMOKE/work" --only L150_standard_seed0 L300_rc_augmented_seed0 --force

echo "--- determinism repeat ---"
python -m strandxai.step06a_fixed_epoch.cli train --results-dir "$SMOKE/repeat" \
  --work-dir "$SMOKE/work_repeat" --only B_undilated_L150_standard_seed0 --force
python - "$SMOKE" <<'PY'
import json, sys
s = sys.argv[1]
a = json.load(open(f"{s}/results/runs/B_undilated_L150_standard_seed0.json"))
b = json.load(open(f"{s}/repeat/runs/B_undilated_L150_standard_seed0.json"))
d = max(abs(x[k] - y[k]) for x, y in zip(a["history"], b["history"]) for k in ("train_loss", "val_loss", "val_roc_auc"))
print("repeat max |history diff|:", d)
print("repeat epoch-60 fingerprints equal:", a["checkpoints"]["60"]["state_fingerprint"] == b["checkpoints"]["60"]["state_fingerprint"])
for pair in ("L150_standard_seed0", "L300_rc_augmented_seed0"):
    B = json.load(open(f"{s}/results/runs/B_undilated_{pair}.json"))
    C = json.load(open(f"{s}/results/runs/C_dilated_{pair}.json"))
    print(pair, "| init equal", B["initial_fingerprint"] == C["initial_fingerprint"],
          "| batch order equal", B["batch_order_digests"] == C["batch_order_digests"],
          "| aug inputs equal", B["batch_input_digests"] == C["batch_input_digests"],
          "| updates", B["n_updates"], C["n_updates"])
    for R in (B, C):
        print("  ", R["run_id"], "replay", {k: R["replay"].get(k) for k in
              ("original_best_epoch", "bitwise_identical", "max_abs_weight_diff",
               "max_abs_test_prob_diff", "original_test_accuracy", "replayed_test_accuracy")})
PY

echo "--- new tests ---"
python -m pytest -q tests/test_step06a_fixed_epoch.py -p no:cacheprovider
echo "finished $(date -Is)"
