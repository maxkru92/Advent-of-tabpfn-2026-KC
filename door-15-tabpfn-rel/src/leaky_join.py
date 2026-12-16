"""Red-team negative control: Leaky-Naive-SQL-Join (future-leakage trap).

This module deliberately violates point-in-time discipline to quantify the
future-leakage illusion. Mirrors a naive analyst who groups and joins a table
on ``session_id`` **without** a ``ts_utc <= anchor_ts`` temporal cap:

* session-wide aggregates (mean/max/min/std) computed over every row of the
  session, including bars that occur after the anchor;
* next-bar feature values within the session via ``shift(-1)``.

The target and split columns are never used as features. The resulting arm is
excluded from the deployment decision rule and is labelled as a TRAP in the
chart and metrics. No step here is point-in-time valid.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import pandas as pd

from manual_flattening import build_manual_flattened

LEAKY_GROUP_COLUMNS: List[str] = [
    "ret_1h",
    "ret_4h",
    "ret_24h",
    "rv_4h",
    "rv_24h",
    "rv_72h",
    "range_pct",
    "volume_z_120",
    "vix",
    "vix9d",
    "vix3m",
    "iv_rv_ratio",
    "gamma_exposure_proxy",
]

LEAKY_SHIFT_COLUMNS: List[str] = [
    "ret_1h",
    "ret_4h",
    "rv_4h",
    "rv_24h",
    "range_pct",
    "volume_z_120",
    "vix",
    "vix9d",
    "iv_rv_ratio",
    "gamma_exposure_proxy",
]


def build_leaky_naive_join(tables: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Return ``(frame, feature_columns, engineered_names)`` with deliberate future leakage."""
    base_flat, base_features, _ = build_manual_flattened(tables)
    leaky = base_flat.copy()
    agg = leaky.groupby("session_id", sort=False)[LEAKY_GROUP_COLUMNS].agg(
        ["mean", "max", "min", "std"]
    )
    agg.columns = ["sess_%s_%s" % (col, stat) for col, stat in agg.columns]
    agg_columns = list(agg.columns)
    leaky = leaky.merge(agg, left_on="session_id", right_index=True, how="left", sort=False)
    next_columns: List[str] = []
    for col in LEAKY_SHIFT_COLUMNS:
        new_col = "next_" + col
        leaky[new_col] = leaky.groupby("session_id", sort=False)[col].shift(-1)
        next_columns.append(new_col)
    engineered = agg_columns + next_columns
    feature_columns = list(base_features) + engineered
    missing = [c for c in feature_columns if c not in leaky.columns]
    if missing:
        raise KeyError("Leaky control is missing features: %s" % ", ".join(missing))
    return leaky, feature_columns, engineered
