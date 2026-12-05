#!/usr/bin/env bash
# E267: volume proxies under CS / TS->CS / TS bins, each with and without asset FE.
# Build crypto/v2.0-e267-volume, prefix-audit it, fit 6 ridge arms (run_forecast,
# expanding walk-forward, ridge tuned from scratch), then report. Resumable: a stage
# whose output exists is skipped. See experiments/EXPERIMENTS.md "### E267".
#
#   systemd-run --user --unit nmr-e267 --same-dir bash experiments/e267_volume_standardization.sh
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/danielco/miniconda3/bin/python3
DATA=crypto/v2.0-e267-volume
REP=results/reports/crypto/e267_volume_standardization
LOG=logs/e267
mkdir -p "$LOG" "$REP"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
WORKERS=${WORKERS:-8}
BASE=${BASE:-16}   # first pinned cpu; job uses BASE..BASE+7 (<= 30% of a 32-core box)
stamp() { date '+%F %T'; }

echo "[$(stamp)] E267 start on $(hostname)"
if [ ! -f data/$DATA/manifest.json ]; then
  echo "[$(stamp)] build"
  taskset -c $BASE-$((BASE+WORKERS-1)) "$PY" -u -m src.data_mani.build_e267_volume build --workers "$WORKERS" \
    > "$LOG/build.log" 2>&1 || { echo "build FAILED, see $LOG/build.log"; exit 1; }
fi
if [ ! -f $REP/prefix_audit.json ] || ! grep -q '"pass": true' $REP/prefix_audit.json; then
  echo "[$(stamp)] prefix audit"
  taskset -c $BASE-$((BASE+WORKERS-1)) "$PY" -u -m src.data_mani.build_e267_volume audit --workers "$WORKERS" \
    > "$LOG/audit.log" 2>&1 || { echo "prefix audit FAILED, see $LOG/audit.log -- no fits run"; exit 1; }
fi

COMMON=(--task regression --metric corr --bmc-reference benchmark
        --cv-scheme expanding --refit-every 130 --embargo auto --n-splits 5
        --n-iter 100 --val-frac 0.3 --seed 42 --search-jobs 1 --n-jobs 1
        --data-version "$DATA" --target target_binned_return_20)
pids=(); cpu=$BASE
for std in cs tscs ts; do
  for kind in ridge fe; do
    if [ "$kind" = ridge ]; then model=ridge; inc="^feature_vlm_.*_${std}_"
    else model=fe_ridge; inc="(^feature_vlm_.*_${std}_|^feature_asset_id$)"; fi
    run=e267_${std}_${kind}
    if [ -f results/metrics/crypto/$model/$run.json ]; then echo "skip $model/$run"; continue; fi
    echo "[$(stamp)] launch $model/$run on cpu $cpu"
    taskset -c $cpu "$PY" -u -m src.run_forecast crypto "$model" "${COMMON[@]}" \
      --feature-include "$inc" --run-name "$run" > "$LOG/$run.log" 2>&1 &
    pids+=($!); cpu=$((cpu+1))
  done
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=$((fail+1)); done
echo "[$(stamp)] fits done, $fail failed"
n=$(ls results/metrics/crypto/ridge/e267_*.json results/metrics/crypto/fe_ridge/e267_*.json 2>/dev/null | wc -l)
[ "$n" -eq 6 ] || { echo "only $n of 6 arms have metrics -- report skipped"; exit 1; }

RUNS=(ridge/e267_cs_ridge ridge/e267_tscs_ridge ridge/e267_ts_ridge
      fe_ridge/e267_cs_fe fe_ridge/e267_tscs_fe fe_ridge/e267_ts_fe)
"$PY" -m src.analysis.results_table --model ridge --runs "${RUNS[@]}" --sort-by payout | tee "$REP/table.txt"
"$PY" -m src.analysis.report_html --model ridge --runs "${RUNS[@]}" --submitted none \
  --baseline ridge/e267_cs_ridge --title "E267 volume proxies: CS / TS->CS / TS bins, +/- asset FE" \
  > "$LOG/report_html.log" 2>&1 || echo "report_html failed"
"$PY" -m src.analysis.report_pdf --model ridge --runs "${RUNS[@]}" --submitted none \
  --baseline ridge/e267_cs_ridge --title "E267 volume proxies: CS / TS->CS / TS bins, +/- asset FE" \
  > "$LOG/report_pdf.log" 2>&1 || echo "report_pdf failed"
echo "[$(stamp)] E267 done"
