"""Baseline B: manual SQL/Pandas flattening + 18 handcrafted features.

This module is deliberately written as the "manual" baseline: explicit merges
on primary/foreign keys, then 18 handcrafted rolling/join features computed
strictly from current-row or backward-looking data (point-in-time). Its
token-bearing physical lines are counted by ``glue_loc.count_glue_loc`` as the
"Lines of Glue Code" complexity measure for the manual-flattening arm.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

MANUAL_FEATURE_NAMES: List[str] = [
    "vix_slope_3m_9d",
    "vix9d_rel_spread",
    "vix3m_rel_spread",
    "term_spread_abs",
    "vrp_ratio_vs_mean_120",
    "rv_ratio_24_72",
    "rv_ratio_4_24",
    "range_volume_interaction",
    "abs_ret_4h",
    "abs_ret_24h",
    "ret_abs_momentum_24_4",
    "vix_chg_contango_interaction",
    "volume_roll_std_24",
    "rv24_roll_mean_24",
    "rv24_roll_std_24",
    "vix_range_pos_120",
    "hour_sin",
    "hour_cos",
]

MANUAL_SETUP_STEPS: List[str] = [
    "read four parquet tables",
    "manual many-to-one merge market_sessions on session_id",
    "manual one-to-one merge vix_term_structure on session_id + ts_utc",
    "manual one-to-one merge gex_microstructure on session_id + ts_utc",
    "handcraft 18 rolling/join features with PIT-safe windows",
    "fit HistGradientBoosting on the flattened matrix",
]

BASE_ES_FEATURES: List[str] = [
    "ret_1h",
    "ret_4h",
    "ret_24h",
    "rv_4h",
    "rv_24h",
    "rv_72h",
    "range_pct",
    "log_volume",
    "volume_z_120",
    "hour_utc",
    "dow",
]

RAW_JOINED_FEATURES: List[str] = [
    "vix",
    "vix9d",
    "vix3m",
    "vix_chg_1h",
    "vix_chg_24h",
    "vix_term_9d",
    "vix_term_3m",
    "vix_contango",
    "vix_z_120",
    "iv_rv_ratio",
    "vix_regime_code",
    "n_hours",
    "gamma_exposure_proxy",
    "flip_distance_proxy",
    "flow_imbalance_proxy",
]


def _rolling(series: pd.Series, window: int, min_periods: int, how: str) -> pd.Series:
    roll = series.rolling(window=window, min_periods=min_periods)
    if how == "mean":
        return roll.mean()
    if how == "std":
        return roll.std(ddof=0)
    if how == "min":
        return roll.min()
    if how == "max":
        return roll.max()
    raise ValueError("Unsupported rolling aggregation: %s" % how)


def build_manual_flattened(
    tables: Dict[str, pd.DataFrame],
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Return ``(frame, feature_columns, engineered_feature_names)``.

    Manual explicit merges + 18 handcrafted features. Rolling windows look
    backward only; no train-fit scalers are needed because tree models are
    scale-invariant and NaN are passed through unchanged.
    """
    es = tables["es_hourly_bars"].copy()
    sessions = tables["market_sessions"].copy()
    vix = tables["vix_term_structure"].copy()
    gex = tables["gex_microstructure"].copy()

    flat = es.merge(
        sessions[["session_id", "vix_regime_code", "n_hours"]],
        on="session_id",
        how="left",
        sort=False,
        validate="many_to_one",
    )
    flat = flat.merge(
        vix[
            [
                "session_id",
                "ts_utc",
                "vix",
                "vix9d",
                "vix3m",
                "vix_chg_1h",
                "vix_chg_24h",
                "vix_term_9d",
                "vix_term_3m",
                "vix_contango",
                "vix_z_120",
                "iv_rv_ratio",
            ]
        ],
        on=["session_id", "ts_utc"],
        how="left",
        sort=False,
        validate="one_to_one",
    )
    flat = flat.merge(
        gex[
            [
                "session_id",
                "ts_utc",
                "gamma_exposure_proxy",
                "flip_distance_proxy",
                "flow_imbalance_proxy",
            ]
        ],
        on=["session_id", "ts_utc"],
        how="left",
        sort=False,
        validate="one_to_one",
    )
    flat = flat.sort_values("ts_utc", kind="mergesort").reset_index(drop=True)

    vix = flat["vix"]
    vix9d = flat["vix9d"]
    vix3m = flat["vix3m"]
    rv_24h = flat["rv_24h"]
    rv_4h = flat["rv_4h"]
    volume_z = flat["volume_z_120"]

    flat["vix_slope_3m_9d"] = vix3m - vix9d
    flat["vix9d_rel_spread"] = vix9d / vix - 1.0
    flat["vix3m_rel_spread"] = vix3m / vix - 1.0
    flat["term_spread_abs"] = (vix3m - vix9d).abs()
    flat["vrp_ratio_vs_mean_120"] = flat["iv_rv_ratio"] / _rolling(flat["iv_rv_ratio"], 120, 24, "mean") - 1.0
    flat["rv_ratio_24_72"] = rv_24h / flat["rv_72h"]
    flat["rv_ratio_4_24"] = rv_4h / rv_24h
    flat["range_volume_interaction"] = flat["range_pct"] * volume_z
    flat["abs_ret_4h"] = flat["ret_4h"].abs()
    flat["abs_ret_24h"] = flat["ret_24h"].abs()
    flat["ret_abs_momentum_24_4"] = flat["ret_24h"].abs() - flat["ret_4h"].abs()
    flat["vix_chg_contango_interaction"] = flat["vix_chg_1h"] * flat["vix_contango"]
    flat["volume_roll_std_24"] = _rolling(volume_z, 24, 6, "std")
    flat["rv24_roll_mean_24"] = _rolling(rv_24h, 24, 6, "mean")
    flat["rv24_roll_std_24"] = _rolling(rv_24h, 24, 6, "std")
    vix_min_120 = _rolling(vix, 120, 24, "min")
    vix_max_120 = _rolling(vix, 120, 24, "max")
    flat["vix_range_pos_120"] = (vix - vix_min_120) / (vix_max_120 - vix_min_120 + 1e-12)
    flat["hour_sin"] = np.sin(2.0 * np.pi * flat["hour_utc"] / 24.0)
    flat["hour_cos"] = np.cos(2.0 * np.pi * flat["hour_utc"] / 24.0)

    feature_columns = BASE_ES_FEATURES + RAW_JOINED_FEATURES + MANUAL_FEATURE_NAMES
    missing = [name for name in feature_columns if name not in flat.columns]
    if missing:
        raise KeyError("Manual flattening is missing features: %s" % ", ".join(missing))
    if len(MANUAL_FEATURE_NAMES) != 18:
        raise AssertionError("Manual flattening must define exactly 18 engineered features")
    return flat, feature_columns, list(MANUAL_FEATURE_NAMES)
