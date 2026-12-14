#!/bin/bash
#SBATCH -J strandxai-6a-xai-smoke
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_06a_matched_xai_smoke/logs/job.%j.out
#SBATCH -e /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_06a_matched_xai_smoke/logs/job.%j.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 00:30:00
#SBATCH -p devel
#SBATCH -q alloc_malser_04012026_03312027
#
# Smoke test for Step 6A Matched XAI (no training). Writes ONLY under
# $WORK/strandxai/outputs/step_06a_matched_xai_smoke.
#   1. checkpoint verification + attribution of 2 checkpoints per architecture
#   2. classification reproduction vs the fixed-epoch predictions
#   3. GPU attribution determinism (repeat one checkpoint, diff arrays)
#   4. independent scorer vs pipeline P@16; signed saliency vs Input x Gradient
#   5. legacy motif-A P@8 reproduced on the ORIGINAL Step 6A arrays
#
#   mkdir -p "$WORK/strandxai/outputs/step_06a_matched_xai_smoke/logs"
#   sbatch scripts/step06a_matched_xai_smoke.sbatch

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$HOME/strandxai}"
SMOKE="$WORK/strandxai/outputs/step_06a_matched_xai_smoke"
mkdir -p "$SMOKE/logs"
echo "job $SLURM_JOB_ID on $(hostname -s) ($SLURM_JOB_PARTITION) at $(date -Is)"
module load pytorch/2.10.0
source "$WORK/venvs/strandxai/bin/activate"
cd "$REPO"
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export DISABLE_ADDMM_CUDA_LT=1
echo "commit $(git rev-parse HEAD)  dirty: $(git status --porcelain | wc -l) files"

SECONDS=0
python -m strandxai.step06a_matched_xai.cli attribute --replicates 1 --limit-models 2 --device cuda --work-dir "$SMOKE/a"
echo "attribution of 4 checkpoints: ${SECONDS}s"
python -m strandxai.step06a_matched_xai.cli attribute --replicates 1 --limit-models 1 --device cuda --work-dir "$SMOKE/b"

python - "$SMOKE" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
from strandxai.nn.dataset import load_records
from strandxai.step05.pipeline import data_dir_for
from strandxai.step06a_matched_xai.scoring import score_array_file
from strandxai.step06a_matched_xai.analysis import legacy_reproduction
s = Path(sys.argv[1])
by_id = {r.record_id: r for r in load_records(data_dir_for("v2b"))}
for arch in ("B_undilated", "C_dilated"):
    summ = json.loads((s / "a/replicate_1" / arch / "attribution_summary.json").read_text())
    print(arch, "checks ok:", all(c["all_ok"] for c in summ["checkpoint_checks"]),
          "| methods:", sorted(k for k, v in summ["method_availability"].items() if v.get("available")))
    for r in summ["classification_reproduction"]:
        print("  repro", r["run_id"], r["reproduces"], f"max|dp|={r['max_abs_prob_diff']:.2e}", r["accuracy_recomputed"], r["accuracy_recorded"])
    # determinism: same checkpoint attributed twice
    f = sorted((s / "a/replicate_1" / arch / "arrays").glob("*.npz"))[0]
    a, b = np.load(f), np.load(s / "b/replicate_1" / arch / "arrays" / f.name)
    print("  repeat", f.name, {k.split("__")[0]: float(np.abs(a[k].astype(float) - b[k].astype(float)).max())
                               for k in a.files if k.endswith("__forward")})
    # independent scorer vs pipeline
    rows = score_array_file(f, by_id)
    stem = f.stem; L = int(stem[1:].split("_")[0])
    for p in summ["pipeline_localization_means"]:
        if p["orientation"] == "forward" and f"L{p['length_bp']}_{p['model']}_seed{p['seed']}" == stem:
            sel = [r for r in rows if r["method"] == p["method"]]
            subset = set(summ["sampling"]["positive_subset_ids"][str(L)])
            mine = np.mean([r["p16"] for r in sel if (r["record_id"] in subset) == p["in_paired_subset"]])
            print(f"  scorer {p['method']:30s} subset={p['in_paired_subset']!s:5s} pipeline {p['precision_at_k_mean']:.4f} independent {mine:.4f}")
    x = np.load(f)
    print("  signed saliency vs IxG max|diff|:", float(np.abs(x["saliency_signed__forward"] - x["input_x_gradient__forward"]).max()))
leg = legacy_reproduction(by_id)
d = [r["abs_diff"] for r in leg if r["abs_diff"] is not None]
print("legacy P@8 reproduction:", len(leg), "cells, matched", len(d), "max |diff|", max(d))
for r in leg[:6]:
    print("  ", r)
PY
python -m pytest -q -p no:cacheprovider tests/test_step06a_matched_xai.py tests/test_xai_localization_mask.py tests/test_xai_models.py
echo "finished $(date -Is) total ${SECONDS}s"
