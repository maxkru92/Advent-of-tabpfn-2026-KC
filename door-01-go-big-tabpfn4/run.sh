#!/usr/bin/env bash
set -euo pipefail
# Binance primary (public, key-free). LSE arm optional: skips without key.
python3 src/prepare_binance.py --symbol BTCUSDT --start 2024-01 --end 2026-11 --verify-sha256 --out data/btcusdt_1m.parquet
python3 src/prepare_binance.py --symbol ETHUSDT --start 2024-01 --end 2026-11 --verify-sha256 --out data/ethusdt_1m.parquet
python3 src/benchmark_scaling.py --offline-demo --dataset data/btcusdt_1m.parquet
if [ -n "${LSE_API_KEY:-}" ]; then
  python3 src/lse_validation.py --symbol SPY
else
  echo "LSE arm skipped (no LSE_API_KEY) — Binance deliverable unaffected."
fi
