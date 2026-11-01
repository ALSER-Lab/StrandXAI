#!/bin/bash
#SBATCH -J strandxai-step07
#SBATCH -o /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_07/logs/job.%j.out
#SBATCH -e /work1/malser/ssalemghahfarokhi1/strandxai/outputs/step_07/logs/job.%j.err
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 06:00:00
#SBATCH -p mi2101x
#SBATCH -q alloc_malser_04012026_03312027
#
# StrandXAI Step 7 — real sequencing reads.
#
# Two arms of the dilated CNN on the SAME rule at the SAME 101 bp length,
# differing only in background realism (authentic Illumina reads vs synthetic),
# plus native species classification with a run-independent test set.
#
# Raw FASTQ subsets and datasets are prepared beforehand on the login node
# (network I/O only) and live on $WORK.
#
# Submit: mkdir -p "$WORK/strandxai/outputs/step_07/logs" && sbatch scripts/step07.sbatch

set -euo pipefail
mkdir -p "$WORK/strandxai/outputs/step_07/logs"
cd "${SLURM_SUBMIT_DIR:-$HOME/strandxai}"

echo "=== StrandXAI Step 7 ==="
echo "job id      : ${SLURM_JOB_ID:-none}"
echo "node        : $(hostname -s)"
echo "started     : $(date -Is)"

module load pytorch/2.10.0
source "$WORK/venvs/strandxai/bin/activate"
export HF_HOME="$WORK/hf_cache"
export HF_HUB_OFFLINE=1
# See src/strandxai/nn/rocm_compat.py.
export DISABLE_ADDMM_CUDA_LT=1

echo "--- dataset integrity ---"
python - <<'PY'
import json, hashlib, pathlib
for name in ("real_v1", "synth101"):
    d = pathlib.Path("/work1/malser/ssalemghahfarokhi1/strandxai/data") / name
    rep = json.loads((d / "validation_report.json").read_text())
    print(f"{name}: {rep['n_passed']}/{rep['n_checks']} checks, passed={rep['all_passed']}")
PY

echo "--- step 7 ---"
python -m strandxai.real_reads.cli run --out-dir results/step_07 --device auto

echo "--- tests ---"
python -m pytest -q

echo "finished    : $(date -Is)"
