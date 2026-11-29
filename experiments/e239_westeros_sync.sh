#!/bin/bash
# E239: two-way sync of finished per-asset units between the Vision NFS tree and westeros.
# westeros sits outside the shared /home, so its worker cannot see the NFS lock queue or
# the Vision workers' outputs.  Every 5 minutes: copy finished units each way with
# --ignore-existing (parquet before json, so a json never lands without its predictions,
# because the json is what marks a unit done).  Stops itself once every unit exists here.
#   systemd-run --user --unit nmr-e239_sync bash experiments/e239_westeros_sync.sh
set -u
REPO=/home/danielco/Downloads/my-numerai-agent
LOCAL=$REPO/results/reports/crypto/e239_asset_seq_sigmoid/fits/
REMOTE=westeros:Downloads/my-numerai-factory/results/reports/crypto/e239_asset_seq_sigmoid/fits/
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
TOTAL=2520
mkdir -p "$LOCAL"
while true; do
  for ext in parquet json; do
    rsync -am --ignore-existing -e "$SSH" --include='*/' --include="assets/*.$ext" --exclude='*' "$REMOTE" "$LOCAL" \
      || echo "$(date -Is) pull $ext failed"
  done
  $SSH westeros "mkdir -p Downloads/my-numerai-factory/results/reports/crypto/e239_asset_seq_sigmoid/fits" || true
  for ext in parquet json; do
    rsync -am --ignore-existing -e "$SSH" --include='*/' --include="assets/*.$ext" --exclude='*' "$LOCAL" "$REMOTE" \
      || echo "$(date -Is) push $ext failed"
  done
  here=$(find "$LOCAL" -path '*/assets/*.json' | wc -l)
  echo "$(date -Is) local units $here/$TOTAL"
  [ "$here" -ge "$TOTAL" ] && { echo done; exit 0; }
  sleep 300
done
