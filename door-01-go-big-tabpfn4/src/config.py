#!/usr/bin/env python3
"""Shared constants for the Door 01 Binance Vision rebuild."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Tuple

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent

DATA_DIR = DOOR_DIR / "data"
RAW_DIR = DATA_DIR / "raw_binance"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = DOOR_DIR / "results"
ARCHIVE_DIR = DOOR_DIR / "archive" / "es-2026-12"

BINANCE_BASE = "https://data.binance.vision/data/spot/monthly/klines"
BINANCE_LICENCE = "CC BY-NC-SA 4.0"
BINANCE_ATTRIBUTION = (
    "Data source: Binance Vision Spot monthly klines (data.binance.vision), "
    "licence CC BY-NC-SA 4.0. No endorsement by Binance. Derived artefacts carry the same licence."
)

START_MONTH = "2024-01"
END_MONTH = "2026-11"

# Primary symbol uses the full ladder; ETH uses the reduced ladder.
SYMBOL_LADDERS: Dict[str, Tuple[object, ...]] = {
    "BTCUSDT": (10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, "full"),
    "ETHUSDT": (100_000, 1_000_000, "full"),
}
PRIMARY_SYMBOL = "BTCUSDT"

HORIZON_BARS = 15
EMBARGO_BARS = 15
WARMUP_BARS = 120
TAIL_PURGE_BARS = 15
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)
SPLIT_NAMES = ("train", "validation", "test")

SEED = 20261221
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 20261221
ECE_BINS = 10
DISJOINT_STEP = 15

V4_MODEL_PATH = "v4_default"
V35_MODEL_PATH = "v3.5_default"
N_ESTIMATORS = 4
MAX_RETRIES = 2

# Hard credit cap for one live run (tokens/credits as reported by estimate_cost).
LIVE_CREDIT_CAP = 16_000_000
# Daily token limit observed from the hosted API (HTTP 429); resets 00:00 UTC.
# Override with TABPFN_DAILY_CREDIT_LIMIT only if Prior Labs raises the limit.
DAILY_CREDIT_LIMIT = int(os.environ.get("TABPFN_DAILY_CREDIT_LIMIT", "5000000"))

FEATURE_COLUMNS = (
    "ret_1m",
    "ret_5m",
    "ret_15m",
    "ret_30m",
    "ret_60m",
    "ret_120m",
    "rv_5m",
    "rv_15m",
    "rv_60m",
    "range_pct",
    "range_15m",
    "close_loc",
    "log_volume",
    "log_quote_volume",
    "log_trades",
    "volume_z_60",
    "taker_buy_ratio",
    "taker_buy_ratio_15m",
    "taker_imbalance",
    "taker_imbalance_15m",
    "tod_sin",
    "tod_cos",
    "dow_sin",
    "dow_cos",
)

TARGET_COLUMN = "target"
TARGET_DEFINITION = (
    "y = 1[close(t+15) > close(t)] on the symbol's continuous 1-minute grid; "
    "rows without all 15 forward 1-minute closes are purged."
)

# LSE optional arm settings (code-only; data is never committed or published).
LSE_SYMBOLS = ("ES", "SPY")
LSE_API_BASE = "https://download.londonstrategicedge.com/v3"
LSE_CREDIT = "Data: London Strategic Edge"
LSE_RTH_MINUTES_ET = (570, 960)  # 09:30 <= minute < 16:00 America/New_York
