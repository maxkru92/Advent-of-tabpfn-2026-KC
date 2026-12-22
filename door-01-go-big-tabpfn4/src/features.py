#!/usr/bin/env python3
"""24 point-in-time features, forward target and chronological splits.

All features use only information available at or before bar close t. The
series is placed on a continuous 1-minute UTC grid so that returns and rolling
windows span exact clock time; missing bars stay NaN and are never imputed.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

try:
    from . import config
except ImportError:  # direct script execution
    import config  # type: ignore


def to_minute_grid(klines: pd.DataFrame) -> pd.DataFrame:
    """Index klines on a continuous 1-minute UTC grid (missing bars = NaN)."""
    ts = pd.to_datetime(klines["open_time"].astype("int64"), unit="ms", utc=True)
    frame = klines.copy()
    frame.index = ts
    frame = frame.drop(columns=[c for c in ("open_time", "month") if c in frame.columns])
    full_index = pd.date_range(frame.index.min(), frame.index.max(), freq="1min", tz="UTC")
    return frame.reindex(full_index)


def compute_features(grid: pd.DataFrame) -> pd.DataFrame:
    """Build the 24 PIT features on the 1-minute grid."""
    close = grid["close"].astype("float64")
    open_ = grid["open"].astype("float64")
    high = grid["high"].astype("float64")
    low = grid["low"].astype("float64")
    volume = grid["volume"].astype("float64")
    quote_volume = grid["quote_volume"].astype("float64")
    trades = grid["trades"].astype("float64")
    taker_buy = grid["taker_buy_base"].astype("float64")

    log_ret = np.log(close / close.shift(1))
    out = pd.DataFrame(index=grid.index)
    for window in (1, 5, 15, 30, 60, 120):
        out["ret_%dm" % window] = np.log(close / close.shift(window))
    for window in (5, 15, 60):
        out["rv_%dm" % window] = log_ret.rolling(window, min_periods=window).std(ddof=0)

    bar_range = (high - low) / open_
    out["range_pct"] = bar_range
    out["range_15m"] = bar_range.rolling(15, min_periods=15).mean()
    hl = high - low
    out["close_loc"] = ((close - low) / hl).where(hl > 0, 0.5)

    out["log_volume"] = np.log1p(volume)
    out["log_quote_volume"] = np.log1p(quote_volume)
    out["log_trades"] = np.log1p(trades)
    vol_roll = out["log_volume"].rolling(60, min_periods=60)
    vol_mean = vol_roll.mean()
    vol_std = vol_roll.std(ddof=0)
    out["volume_z_60"] = (out["log_volume"] - vol_mean) / vol_std.where(vol_std > 0)

    taker_ratio = (taker_buy / volume).where(volume > 0)
    out["taker_buy_ratio"] = taker_ratio
    out["taker_buy_ratio_15m"] = taker_ratio.rolling(15, min_periods=15).mean()
    out["taker_imbalance"] = 2.0 * taker_ratio - 1.0
    out["taker_imbalance_15m"] = 2.0 * out["taker_buy_ratio_15m"] - 1.0

    minute_of_day = (grid.index.hour * 60 + grid.index.minute).astype("float64")
    out["tod_sin"] = np.sin(2.0 * np.pi * minute_of_day / 1440.0)
    out["tod_cos"] = np.cos(2.0 * np.pi * minute_of_day / 1440.0)
    dow = grid.index.dayofweek.astype("float64")
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

    out = out[list(config.FEATURE_COLUMNS)].astype("float64")
    return out


def compute_target(grid: pd.DataFrame, horizon: int = config.HORIZON_BARS) -> pd.DataFrame:
    """Forward label and validity mask.

    y = 1[close(t+horizon) > close(t)]; defined only when the current close and
    all ``horizon`` forward closes exist (no labels across a gap).
    """
    close = grid["close"].astype("float64")
    future = close.shift(-horizon)
    forward_complete = pd.Series(True, index=grid.index)
    for lag in range(1, horizon + 1):
        forward_complete &= close.shift(-lag).notna()
    valid = close.notna() & future.notna() & forward_complete
    target = (future > close).astype("float64")
    target = target.where(valid)
    return pd.DataFrame({"target_future_close": future, "forward_complete": forward_complete, "target_float": target})


def apply_splits_and_embargo(
    dataset: pd.DataFrame,
    embargo_bars: int = config.EMBARGO_BARS,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Chronological 70/15/15 split with a 15-bar embargo at both boundaries.

    The cleaned dataset is sorted by timestamp. Split cut points are 70% and
    85% of rows. At each boundary (train->validation and validation->test) the
    last ``embargo_bars`` rows of the earlier split are removed because their
    forward label horizon would reach into the next split.
    """
    ordered = dataset.sort_values("ts_utc", kind="mergesort").reset_index(drop=True)
    n = len(ordered)
    if n == 0:
        raise ValueError("empty dataset")
    first_cut = int(n * config.SPLIT_FRACTIONS[0])
    second_cut = first_cut + int(n * config.SPLIT_FRACTIONS[1])
    split = np.empty(n, dtype=object)
    split[:first_cut] = "train"
    split[first_cut:second_cut] = "validation"
    split[second_cut:] = "test"
    ordered["split"] = split
    counts_before = {name: int((ordered["split"] == name).sum()) for name in config.SPLIT_NAMES}

    train_end = first_cut
    val_start = first_cut
    val_end = second_cut
    test_start = second_cut
    drop_idx = set(range(max(0, train_end - embargo_bars), train_end)) | set(range(max(0, val_end - embargo_bars), val_end))
    eligible = ordered.drop(index=sorted(drop_idx)).reset_index(drop=True)
    counts_after = {name: int((eligible["split"] == name).sum()) for name in config.SPLIT_NAMES}

    meta = {
        "policy": "chronological 70/15/15 on rows; 15-bar embargo at both split boundaries",
        "fractions": list(config.SPLIT_FRACTIONS),
        "rows_total_cleaned": int(n),
        "counts_before_embargo": counts_before,
        "embargo_bars": int(embargo_bars),
        "embargo_rows_removed": int(len(drop_idx)),
        "counts_after_embargo": counts_after,
        "train_last_ts_utc": _iso(eligible.loc[eligible["split"] == "train", "ts_utc"].max()),
        "validation_first_ts_utc": _iso(eligible.loc[eligible["split"] == "validation", "ts_utc"].min()),
        "validation_last_ts_utc": _iso(eligible.loc[eligible["split"] == "validation", "ts_utc"].max()),
        "test_first_ts_utc": _iso(eligible.loc[eligible["split"] == "test", "ts_utc"].min()),
        "test_last_ts_utc": _iso(eligible.loc[eligible["split"] == "test", "ts_utc"].max()),
    }
    return eligible, meta


def _iso(value: Any) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return ""
    return pd.Timestamp(value).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def build_symbol_dataset(
    klines: pd.DataFrame,
    symbol: str,
    warmup_bars: int = config.WARMUP_BARS,
    tail_purge_bars: int = config.TAIL_PURGE_BARS,
    embargo_bars: int = config.EMBARGO_BARS,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Full feature + target + split pipeline for one symbol."""
    grid = to_minute_grid(klines)
    features = compute_features(grid)
    target_frame = compute_target(grid)
    frame = features.copy()
    frame.insert(0, "ts_utc", grid.index)
    frame["symbol"] = symbol
    frame[config.TARGET_COLUMN] = target_frame["target_float"]

    grid_rows = int(len(grid))
    # Warm-up: drop the first warm-up bars (history needed by 120-bar return).
    warmup_mask = np.zeros(grid_rows, dtype=bool)
    warmup_mask[:warmup_bars] = True
    # Tail purge: drop the final tail_purge_bars rows of the grid.
    tail_mask = np.zeros(grid_rows, dtype=bool)
    if tail_purge_bars > 0:
        tail_mask[-tail_purge_bars:] = True
    target_defined = frame[config.TARGET_COLUMN].notna().to_numpy()
    bar_present = grid["close"].notna().to_numpy()
    keep = bar_present & target_defined & ~warmup_mask & ~tail_mask
    cleaned = frame.loc[keep].copy()
    cleaned[config.TARGET_COLUMN] = cleaned[config.TARGET_COLUMN].astype("int8")
    cleaned = cleaned[["ts_utc", "symbol"] + list(config.FEATURE_COLUMNS) + [config.TARGET_COLUMN]]
    cleaned[list(config.FEATURE_COLUMNS)] = cleaned[list(config.FEATURE_COLUMNS)].astype("float32")

    report = {
        "symbol": symbol,
        "grid_rows": grid_rows,
        "grid_first_utc": _iso(grid.index.min()),
        "grid_last_utc": _iso(grid.index.max()),
        "bars_present": int(bar_present.sum()),
        "rows_after_warmup": int((bar_present & ~warmup_mask).sum()),
        "warmup_bars": int(warmup_bars),
        "tail_purge_bars": int(tail_purge_bars),
        "rows_dropped_warmup": int(warmup_mask.sum()),
        "rows_dropped_tail": int((bar_present & tail_mask).sum()),
        "rows_dropped_no_target": int((bar_present & ~warmup_mask & ~tail_mask & ~target_defined).sum()),
        "rows_cleaned": int(len(cleaned)),
        "positive_rate_cleaned": round(float(cleaned[config.TARGET_COLUMN].mean()), 6),
        "feature_nan_fraction": {c: round(float(cleaned[c].isna().mean()), 8) for c in config.FEATURE_COLUMNS},
    }
    split_dataset, split_meta = apply_splits_and_embargo(cleaned, embargo_bars=embargo_bars)
    split_meta["positive_rate_by_split"] = {
        name: round(float(split_dataset.loc[split_dataset["split"] == name, config.TARGET_COLUMN].mean()), 6)
        for name in config.SPLIT_NAMES
    }
    report["split"] = split_meta
    return split_dataset, report


def context_rows(train: pd.DataFrame, requested: object) -> pd.DataFrame:
    """Most recent eligible train rows in chronological order (no shuffle)."""
    if requested == "full":
        actual = len(train)
    else:
        actual = min(int(requested), len(train))
    if actual <= 0:
        raise ValueError("requested context must be positive")
    return train.tail(actual).reset_index(drop=True)
