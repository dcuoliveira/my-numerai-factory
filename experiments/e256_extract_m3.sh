#!/usr/bin/env bash
# E256 GPU worker (momentum3 panel): forward-origin TSFM states (origins >= 2026-02-02) on E256's panel, one model after another.
# Claim-based per asset (the extractor's own lock files), so a worker per GPU shares each model.
#   systemd-run --user --unit nmr-e256_m3_extract_<host> bash experiments/e256_extract.sh cuda:1 chronos2,t0,timestral,tabpfnts
set -uo pipefail
REPO=/home/danielco/Downloads/my-numerai-agent
cd "$REPO" || exit 1
DEVICE=$1; MODELS=$2
ROOT=$REPO/results/reports/crypto/e256_v20_tsfm_forward/momentum3
declare -A VENV=([timestral]=/scratch/danielco/tsfm2/venv_tt/bin/python [t0]=/scratch/danielco/tsfm2/venv_tt/bin/python
                 [chronos2]=/scratch/danielco/chronos2/venv/bin/python [tabpfnts]=/scratch/danielco/tsfm/envs/tabpfnts/bin/python)
export TSFM_EMBED_ROOT=$ROOT TSFM_EMBED_SCR=$ROOT/cache_forward TSFM_EMBED_TARGET=target_binned_return_20 TSFM_EMBED_WALL=35
export TSFM_EMBED_ORIGIN_FROM=2026-02-02
mkdir -p "$ROOT/logs"
for m in ${MODELS//,/ }; do
  echo "$(date -Is) $(hostname) $DEVICE start $m"
  "${VENV[$m]}" -u -m src.data_mani.e206_tsfm_embeddings --model "$m" --device "$DEVICE" || echo "$(date -Is) $m exited $?"
done
echo "$(date -Is) WORKER_DONE $(hostname) $DEVICE"
