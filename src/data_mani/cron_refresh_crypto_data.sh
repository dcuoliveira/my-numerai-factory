#!/usr/bin/env bash
#
# Cron entry point for the research-data refresh (src/data_mani/refresh_crypto_data.py), run on deepsix
# daily at 10:50 local (13:50 UTC), after the 09:05/09:25/09:45 crypto round has saved the day's
# historical_meta_models.parquet to data/crypto/live/ and its train.parquet to data/crypto/v2.0/.
#
#   bash src/data_mani/cron_refresh_crypto_data.sh
#
# It keeps data/crypto/v2.0/{train,historical_meta_models}.parquet current for research, refusing any
# download that is shorter than the copy on disk or rewrites history. The crontab carries MAILTO="", so
# failures are visible in logs/data_refresh/ (cron.log, refresh.jsonl) and data/crypto/v2.0/REFRESH.json
# ("ok": false), never by mail. Cron supplies no conda, PATH=/usr/bin:/bin and no cwd: all named here.
set -uo pipefail

REPO="/home/danielco/Downloads/my-numerai-agent"
PYTHON="/home/danielco/miniconda3/bin/python3"
LOCK="/tmp/numerai_refresh_crypto_data.lock"
LOG_DIR="${REPO}/logs/data_refresh"
LOG="${LOG_DIR}/cron.log"

cd "${REPO}" || { echo "$(date -Is) FATAL: cannot cd to ${REPO}" >&2; exit 1; }
mkdir -p "${LOG_DIR}"

echo "$(date -Is) START data refresh on $(hostname)" >> "${LOG}"
flock -n -E 99 "${LOCK}" timeout 30m "${PYTHON}" -u -m src.data_mani.refresh_crypto_data 2>&1 | grep -v '%|' >> "${LOG}"
STATUS=${PIPESTATUS[0]}
if [ "${STATUS}" -eq 99 ]; then
    echo "$(date -Is) SKIPPED: a previous refresh is still running" >> "${LOG}"
else
    echo "$(date -Is) END data refresh (exit ${STATUS})" >> "${LOG}"
fi
exit "${STATUS}"
