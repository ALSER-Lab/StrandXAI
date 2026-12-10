#!/usr/bin/env bash
# Reproduce everything in this folder on CPU (about 2 h on 32 cores; a GPU is much faster).
# Run from the repo root:  bash review/2026-12_localization_and_strand_fixes/run_all.sh [out_dir]
# Needs: torch, captum, scikit-learn, matplotlib, numpy. WORK must point at a writable directory.
set -euo pipefail
HERE=review/2026-12_localization_and_strand_fixes
OUT=${1:-$HERE/rerun}
: "${WORK:?set WORK to a writable directory}"
export PYTHONPATH=src:$HERE/scripts
PY=${PYTHON:-python}
O=$WORK/strandxai/outputs
V2B=$WORK/strandxai/data/v2b
mkdir -p "$OUT"

# 1. Data (Step 1 and the V2 benchmarks)
$PY -m strandxai.cli generate
$PY -m strandxai.data.cli_v2 generate

# 2. Step 6A as committed (standard and RC-augmented training), CPU
$PY -m strandxai.step06a.cli run --device cpu --architectures B_undilated C_dilated \
    --stages train counterfactuals attribute --skip-reference --out-dir "$OUT/step_06a" --quiet

# 3. Same architectures, strand-symmetric by design
$PY $HERE/scripts/rcdesign.py run --device cpu --architectures B_undilated C_dilated \
    --stages train counterfactuals attribute --skip-reference --out-dir "$OUT/step_06a_symmetric" --quiet

# 4. Scoring
for a in B_undilated C_dilated; do s=${a:0:1}
  $PY $HERE/scripts/loc_both_masks.py "$V2B" "$OUT/standard_loc_both_masks_6a_$s.csv" $O/step_06a/$a/attributions/*.npz
  $PY $HERE/scripts/rcdesign.py exec $HERE/scripts/loc_both_masks.py "$V2B" "$OUT/symmetric_loc_both_masks_6a_$s.csv" \
      $O/step_06a_conjoined/$a/attributions/*.npz
  $PY $HERE/scripts/map_strand_agreement.py "$OUT/standard_map_agreement_6a_$s.csv" $O/step_06a/$a/attributions/*.npz
  $PY $HERE/scripts/map_strand_agreement.py "$OUT/symmetric_map_agreement_6a_$s.csv" $O/step_06a_conjoined/$a/attributions/*.npz
  $PY $HERE/scripts/rc_average.py $O/step_06a/$a/training/checkpoint_manifest.json "$V2B" "$OUT/rc_average_6a_$a.csv"
  $PY -W ignore $HERE/scripts/shuffled_refs.py $O/step_06a/$a/training/checkpoint_manifest.json "$V2B" \
      "$OUT/shuffled_refs_6a_$s.csv" 10 60
  $PY -W ignore $HERE/scripts/gradient_correction.py $O/step_06a/$a/training/checkpoint_manifest.json "$V2B" \
      "$OUT/gradient_correction_6a_$s.csv"
done
cp "$OUT/step_06a/classification_metrics.csv" "$OUT/standard_classification_metrics.csv"
cp "$OUT/step_06a_symmetric/classification_metrics.csv" "$OUT/symmetric_classification_metrics.csv"

# 5. Table and figure
$PY $HERE/scripts/strand_fix_table.py $O/step_06a $O/step_06a_conjoined "$V2B" "$OUT/strand_fix_table.csv" "$OUT"
$PY $HERE/scripts/strand_fix_figure.py "$OUT/strand_fix_table.csv" "$OUT/strand_fix_comparison.png"

# 6. Step 7 real reads (needs network access to ENA; first 100k reads per run, whole FASTQ records only)
RAW=$WORK/strandxai/real_reads/raw; mkdir -p "$RAW"
for u in ERR293/000/ERR2935850/ERR2935850 ERR293/001/ERR2935851/ERR2935851 ERR293/002/ERR2935852/ERR2935852 \
         ERR293/003/ERR2935853/ERR2935853 DRR058/DRR058053/DRR058053 DRR018/DRR018435/DRR018435 \
         DRR021/DRR021795/DRR021795 DRR126/DRR126419/DRR126419; do
  f=$RAW/$(basename $u)_1.subset.fastq
  for try in 1 2 3 4 5 6; do
    [ -s "$f" ] && break
    curl -s --max-time 600 "https://ftp.sra.ebi.ac.uk/vol1/fastq/${u}_1.fastq.gz" | gunzip -c 2>/dev/null | head -n 400000 > "$f.tmp" || true
    n=$(( $(wc -l < "$f.tmp") / 4 * 4 )); head -n $n "$f.tmp" > "$f"; rm -f "$f.tmp"; [ -s "$f" ] || sleep 20
  done
done
$PY -c "import json; from strandxai.real_reads.prepare import prepare_all; prepare_all(json.load(open('configs/real_reads_step07.json')))"
$PY -m strandxai.real_reads.cli run --device cpu --skip-species --out-dir "$OUT/step_07" --quiet
for b in real_v1 synth101; do
  $PY $HERE/scripts/loc_both_masks.py "$WORK/strandxai/data/$b" "$OUT/step07_loc_both_masks_$b.csv" $O/step_07/$b/attributions/*.npz
done
