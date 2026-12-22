#!/usr/bin/env bash
# Door 01 rebuild — one-command rerun.
# Uses the committed offline baseline cache and live prediction cache, so a
# normal rerun makes 0 new TabPFN API calls. On a fresh clone the gitignored
# processed parquet is absent, so the script first downloads the public Binance
# Vision zips once and rebuilds offline baselines; live predictions still come
# from the committed cache. LSE is optional: without LSE_API_KEY the arm is
# skipped cleanly.
set -euo pipefail

DOOR_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${DOOR_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

if [ -x "${REPO_ROOT}/.venv/bin/python" ]; then
  PY="${PYTHON:-${REPO_ROOT}/.venv/bin/python}"
else
  PY="${PYTHON:-python3}"
fi

REFRESH=0
for arg in "$@"; do
  case "${arg}" in
    --refresh) REFRESH=1 ;;
    -h|--help)
      echo "Usage: ./run.sh [--refresh]"
      echo "  --refresh  force re-download and feature rebuild from Binance Vision"
      exit 0
      ;;
    *)
      echo "Unknown argument: ${arg}" >&2
      exit 2
      ;;
  esac
done

if [ "${REFRESH}" = "1" ] || [ ! -f "${DOOR_DIR}/results/offline_baselines.json" ] || [ ! -f "${DOOR_DIR}/data/processed/BTCUSDT_features.parquet" ]; then
  echo "[run.sh] preparing data + offline baselines (downloads/verification + HistGB/LogReg/climatology)"
  "${PY}" "${DOOR_DIR}/src/build_metrics.py" --prepare
  "${PY}" "${DOOR_DIR}/src/build_metrics.py" --offline
fi

echo "[run.sh] assembling metrics from committed caches (0 new TabPFN API calls)"
"${PY}" "${DOOR_DIR}/src/build_metrics.py" --assemble

echo "[run.sh] optional LSE arm (skipped cleanly without LSE_API_KEY)"
"${PY}" "${DOOR_DIR}/src/lse.py"

echo "[run.sh] rendering KC ECharts charts"
"${PY}" "${DOOR_DIR}/src/plot_results.py"

echo "[run.sh] regenerating README + platform description from results/metrics.json"
"${PY}" "${DOOR_DIR}/src/make_readme.py"

echo "[run.sh] done"
