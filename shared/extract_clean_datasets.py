#!/usr/bin/env python3
"""Export clean, anonymized, self-contained Parquet datasets for Doors 01, 08 and 15.

The script scans the neighbouring Krupp Capital repositories READ-ONLY (it never
writes to them) and derives three curated benchmark datasets:

* ``door01_go_big.parquet``          -> Door 01 (Go Big TabPFN-4)
* ``door08_tabpfn4_thinking.parquet``-> Door 08 (TabPFN-4 Thinking)
* ``door15_rel_vol_regime.parquet``  -> Door 15 (TabPFN REL)

If a local cache is missing (for example on a fresh public clone), the script
falls back to a deterministic, statistically calibrated synthetic export with
the exact same schema. The provenance of every dataset is recorded in
``shared/datasets/MANIFEST.json``.

Usage:
    python3 shared/extract_clean_datasets.py
    python3 shared/extract_clean_datasets.py --force-fallback   # test fallback path
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SEED = 20261216
MAX_FILE_BYTES = 60 * 1024 * 1024
PIPELINE = "shared/extract_clean_datasets.py"
MANIFEST_VERSION = "1.0.0"
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)

# ---------------------------------------------------------------------------
# Canonical feature schemas
# ---------------------------------------------------------------------------

DOOR01_FEATURES: List[str] = [
    "ret_1m",
    "ret_5m",
    "ret_15m",
    "ret_30m",
    "ret_60m",
    "rv_5m",
    "rv_15m",
    "rv_60m",
    "range_pct",
    "close_loc",
    "log_volume",
    "volume_z_60",
    "sma_gap_15",
    "sma_gap_60",
    "vix_level",
    "vix_chg_15m",
    "vix_chg_60m",
    "spx_basis_pct",
    "minute_et",
    "dow",
]

DOOR08_FEATURES: List[str] = [
    "hurst",
    "rv_5m",
    "rv_30m",
    "vix",
    "us10y",
    "hy_corr",
    "net_gex_norm",
    "spot_flip_dist_pct",
    "call_wall_dist_pct",
    "put_wall_dist_pct",
    "kyle_lambda",
    "fragility",
    "atm_spread_bps",
    "avwap_dist_pct",
    "poc_dist_pct",
    "atm_iv",
    "iv_minus_rv",
    "skew_25d",
    "ssvi_residual",
    "net_vanna",
    "net_charm",
    "horizon_0dte",
    "horizon_short_swing",
    "horizon_swing",
    "minutes_since_rth_open",
    "macro_opex_flag",
]

DOOR08_CONTEXTS: List[str] = [
    "ES_0dte",
    "ES_swing",
    "ES_swing_short",
    "SPX_0dte",
    "SPX_swing",
    "SPX_swing_short",
    "SPY_0dte",
    "SPY_swing",
    "SPY_swing_short",
]

DOOR08_FALLBACK_ROWS: Dict[str, int] = {
    "0dte": 500,
    "swing": 458,
    "swing_short": 490,
}

DOOR15_FEATURES: List[str] = [
    "ret_1h",
    "ret_4h",
    "ret_24h",
    "rv_4h",
    "rv_24h",
    "rv_72h",
    "range_pct",
    "log_volume",
    "volume_z_120",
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
    "hour_utc",
    "dow",
]

# Strings that must never appear in exported string columns.
_BANNED_STRING_FRAGMENTS = ("/Users/", "\\Users\\", "/home/", "http://", "https://")


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _round_rate(value: float) -> float:
    return float(round(float(value), 6))


def _split_by_sessions(session_values: pd.Series) -> pd.Series:
    """Chronological 70/15/15 split on unique session keys."""
    sessions = np.sort(session_values.astype(str).unique())
    n_sessions = len(sessions)
    if n_sessions < 3:
        raise ValueError("Need at least three sessions for a chronological split")
    n_train = max(1, int(round(n_sessions * SPLIT_FRACTIONS[0])))
    n_valid = max(1, int(round(n_sessions * SPLIT_FRACTIONS[1])))
    if n_train + n_valid >= n_sessions:
        n_valid = max(1, n_sessions - n_train - 1)
    labels: Dict[str, str] = {}
    for index, session in enumerate(sessions):
        if index < n_train:
            labels[str(session)] = "train"
        elif index < n_train + n_valid:
            labels[str(session)] = "validation"
        else:
            labels[str(session)] = "test"
    return session_values.astype(str).map(labels)


def _split_by_row_order(n_rows: int) -> np.ndarray:
    """Chronological 70/15/15 split for row-ordered series."""
    if n_rows < 3:
        raise ValueError("Need at least three rows for a chronological split")
    n_train = int(round(n_rows * SPLIT_FRACTIONS[0]))
    n_valid = int(round(n_rows * SPLIT_FRACTIONS[1]))
    n_train = max(1, min(n_train, n_rows - 2))
    n_valid = max(1, min(n_valid, n_rows - n_train - 1))
    labels = np.empty(n_rows, dtype=object)
    labels[:n_train] = "train"
    labels[n_train : n_train + n_valid] = "validation"
    labels[n_train + n_valid :] = "test"
    return labels


def _merge_asof_value(
    base_ts: pd.Series,
    source: pd.DataFrame,
    column_name: str,
    tolerance: str = "30min",
    lag_minutes: int = 0,
) -> np.ndarray:
    """Point-in-time backward as-of join of one value column onto base_ts.

    ``lag_minutes > 0`` returns the value observed ``lag_minutes`` earlier
    (computed by shifting source timestamps forward before the as-of join).
    """
    source_frame = source[["ts", "value"]].dropna().copy()
    source_frame = source_frame.sort_values("ts").drop_duplicates("ts", keep="last")
    if lag_minutes:
        source_frame["ts"] = source_frame["ts"] + pd.Timedelta(minutes=lag_minutes)
    source_frame = source_frame.rename(columns={"value": column_name})
    merged = pd.merge_asof(
        pd.DataFrame({"ts": pd.to_datetime(base_ts)}),
        source_frame,
        on="ts",
        direction="backward",
        tolerance=pd.Timedelta(tolerance),
    )
    return merged[column_name].to_numpy()


def _assert_clean_frame(frame: pd.DataFrame) -> None:
    """Defense-in-depth checks before a dataset is written to disk."""
    banned_names = ("id", "client", "account", "email", "token", "secret", "password", "key")
    for column in frame.columns:
        lowered = column.lower()
        if lowered in banned_names or any(token in lowered for token in ("clientid", "account_id", "api_key")):
            raise ValueError("Refusing to export identifier-like column: %s" % column)
        if frame[column].dtype == object or pd.api.types.is_string_dtype(frame[column]):
            sample = frame[column].dropna().astype(str).head(200)
            for value in sample:
                if any(fragment in value for fragment in _BANNED_STRING_FRAGMENTS):
                    raise ValueError("Refusing to export string with path/URL fragment in column: %s" % column)
    if frame["target"].isna().any():
        raise ValueError("Target contains missing values")
    if not set(frame["target"].unique()).issubset({0, 1}):
        raise ValueError("Target must be binary 0/1")
    if not set(frame["split"].unique()).issubset({"train", "validation", "test"}):
        raise ValueError("Unexpected split labels")


# ---------------------------------------------------------------------------
# Read-only cache discovery (never writes to neighbouring repositories)
# ---------------------------------------------------------------------------


def _discover_mdqo_dir(workspace_root: Path) -> Optional[Path]:
    candidates: List[Path] = [
        workspace_root / "1. MDQO - Multi-Dimensionale Quantitative Overlay-KC-" / "MDQO_v3_Complete",
        workspace_root / "MDQO_v3_Complete",
    ]
    candidates.extend(sorted(path for path in workspace_root.glob("*/MDQO_v3_Complete") if path.is_dir()))
    for candidate in candidates:
        if (candidate / "data").is_dir():
            return candidate
    return None


def _discover_v12_gex_dir(workspace_root: Path) -> Optional[Path]:
    suite_root = workspace_root / "trading suite v12"
    candidates: List[Path] = []
    if suite_root.is_dir():
        candidates.extend(sorted(suite_root.glob("*/data/gex")))
        candidates.append(suite_root / "data" / "gex")
    candidates.extend(sorted(workspace_root.glob("*/data/gex")))
    for candidate in candidates:
        if (candidate / "hourly-es_future.csv").is_file():
            return candidate
    return None


def _count_files(root: Path, suffixes: Sequence[str], cap: int = 4000) -> int:
    """Count files by suffix under root without reading their contents."""
    if not root.is_dir():
        return 0
    count = 0
    visited = 0
    for _dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d for d in dirnames if d not in {".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache"}
        ]
        for filename in filenames:
            visited += 1
            if visited > cap * 25:
                return count
            if filename.endswith(tuple(suffixes)):
                count += 1
                if count >= cap:
                    return count
    return count


def _scan_local_caches(
    workspace_root: Path, mdqo_dir: Optional[Path], gex_dir: Optional[Path]
) -> Dict[str, Any]:
    """Build a compact, path-safe inventory of local cache files (read-only)."""
    repositories: List[Dict[str, Any]] = []

    warehouse_dir = workspace_root / "Data-Warehouse-KC--main"
    repositories.append(
        {
            "repository": "internal warehouse SQL schema reference",
            "present": warehouse_dir.is_dir(),
            "parquet_files": _count_files(warehouse_dir / "warehouse", [".parquet"])
            + _count_files(warehouse_dir / "historic", [".parquet"]),
            "duckdb_files": _count_files(warehouse_dir / "warehouse", [".duckdb"])
            + _count_files(warehouse_dir / "historic", [".duckdb"]),
            "schema_reference": "internal warehouse schema contract (read-only reference)"
            if (warehouse_dir / "warehouse" / "oracle_schema.sql").is_file()
            else None,
            "used_for_export": False,
            "note": "Schema contract reviewed; no local parquet/duckdb data cache found in scanned folders.",
        }
    )

    if mdqo_dir is not None:
        snapshots_dir = mdqo_dir / "data" / "snapshots"
        pfn_dir = mdqo_dir / "data" / "pfn_context"
        repositories.append(
            {
                "repository": "internal intraday futures & options cache",
                "present": True,
                "parquet_files": _count_files(snapshots_dir / "parquet", [".parquet"], cap=12000),
                "duckdb_files": _count_files(snapshots_dir, [".duckdb"]),
                "npz_contexts": _count_files(pfn_dir, [".npz"]),
                "compressed_bars": _count_files(pfn_dir, [".jsonl.gz"]),
                "used_for_export": True,
                "note": "Snapshot parquet files (payload JSON) inventoried; compressed minute-bar and context files used read-only for Doors 01 and 08.",
            }
        )
    else:
        repositories.append({"repository": "internal intraday futures & options cache", "present": False, "used_for_export": False})

    if gex_dir is not None:
        repositories.append(
            {
                "repository": "internal hourly volatility & futures archive",
                "present": True,
                "gex_csv_files": _count_files(gex_dir, [".csv"], cap=100),
                "used_for_export": True,
                "note": "Hourly ES/VIX/VIX9D/VIX3M CSVs used read-only for Door 15; account/ledger files are not touched.",
            }
        )
    else:
        repositories.append({"repository": "internal hourly volatility & futures archive", "present": False, "used_for_export": False})

    orderflow_dir = workspace_root / "kruppcapital-reverse-engineering-workspace" / "work" / "orderflow-terminal"
    orderflow_parquet = _count_files(orderflow_dir, [".parquet"], cap=200) if orderflow_dir.is_dir() else 0
    orderflow_duckdb = _count_files(orderflow_dir, [".duckdb"], cap=200) if orderflow_dir.is_dir() else 0
    repositories.append(
        {
            "repository": "internal ECharts terminal theme reference",
            "present": orderflow_dir.is_dir(),
            "parquet_files": orderflow_parquet,
            "duckdb_files": orderflow_duckdb,
            "used_for_export": False,
            "note": "Scanned read-only for parquet/duckdb caches; none used for the current export." if orderflow_dir.is_dir() else "Not present in this workspace.",
        }
    )

    return {
        "mode": "read_only",
        "repositories": repositories,
        "summary": {
            "parquet_files_seen": int(sum(r.get("parquet_files", 0) for r in repositories)),
            "duckdb_files_seen": int(sum(r.get("duckdb_files", 0) for r in repositories)),
            "npz_contexts_seen": int(sum(r.get("npz_contexts", 0) for r in repositories)),
        },
    }


# ---------------------------------------------------------------------------
# Door 01 — Go Big TabPFN-4 (ES intraday market-state panel)
# ---------------------------------------------------------------------------


def _build_door01_frame(
    bars_es: pd.DataFrame,
    bars_vix: pd.DataFrame,
    bars_spx: pd.DataFrame,
) -> pd.DataFrame:
    """Turn raw minute bars into a PIT feature frame with a forward-15-bar label."""
    es = bars_es[["t", "date_et", "minute_et", "open", "high", "low", "close", "volume"]].copy()
    es["ts"] = pd.to_datetime(es["t"])
    es["date_et"] = es["date_et"].astype(str)
    for column in ("open", "high", "low", "close", "volume", "minute_et"):
        es[column] = pd.to_numeric(es[column], errors="coerce")
    es = es.dropna(subset=["ts", "close", "date_et"]).sort_values("ts")
    es = es.drop_duplicates("ts", keep="last").reset_index(drop=True)

    # --- strictly backward-looking intraday features (per session where needed)
    grouped_close = es.groupby("date_et", sort=False)["close"]
    es["ret_1m"] = np.log(es["close"] / grouped_close.shift(1))
    for horizon in (5, 15, 30, 60):
        es["ret_%dm" % horizon] = np.log(es["close"] / grouped_close.shift(horizon))
    for window in (5, 15, 60):
        es["rv_%dm" % window] = es["ret_1m"].rolling(window, min_periods=max(3, window // 3)).std()

    high_low = es["high"] - es["low"]
    es["range_pct"] = high_low / es["close"]
    es["close_loc"] = (es["close"] - es["low"]) / high_low.where(high_low > 0)
    es["log_volume"] = np.log1p(es["volume"].clip(lower=0))
    volume_mean = es["volume"].rolling(60, min_periods=20).mean()
    volume_std = es["volume"].rolling(60, min_periods=20).std()
    es["volume_z_60"] = (es["volume"] - volume_mean) / volume_std.where(volume_std > 0)
    es["sma_gap_15"] = es["close"] / es["close"].rolling(15, min_periods=5).mean() - 1.0
    es["sma_gap_60"] = es["close"] / es["close"].rolling(60, min_periods=20).mean() - 1.0

    # --- point-in-time VIX alignment (as-of backward, bounded staleness)
    vix = bars_vix[["t", "close"]].copy()
    vix["ts"] = pd.to_datetime(vix["t"])
    vix["value"] = pd.to_numeric(vix["close"], errors="coerce")
    vix = vix.dropna(subset=["ts", "value"])
    es["vix_level"] = _merge_asof_value(es["ts"], vix, "vix_level", tolerance="30min")
    vix_lag_15 = _merge_asof_value(es["ts"], vix, "vix_lag_15", tolerance="5min", lag_minutes=15)
    vix_lag_60 = _merge_asof_value(es["ts"], vix, "vix_lag_60", tolerance="5min", lag_minutes=60)
    es["vix_chg_15m"] = es["vix_level"] - vix_lag_15
    es["vix_chg_60m"] = es["vix_level"] - vix_lag_60

    # --- ES vs SPX cash basis (as-of backward, 5-minute staleness bound)
    spx = bars_spx[["t", "close"]].copy()
    spx["ts"] = pd.to_datetime(spx["t"])
    spx["value"] = pd.to_numeric(spx["close"], errors="coerce")
    spx = spx.dropna(subset=["ts", "value"])
    es["spx_close"] = _merge_asof_value(es["ts"], spx, "spx_close", tolerance="5min")
    es["spx_basis_pct"] = es["close"] / es["spx_close"] - 1.0

    es["minute_et"] = es["minute_et"].astype(float)
    es["dow"] = pd.to_datetime(es["date_et"], errors="coerce").dt.day_of_week.astype(float)

    # --- target: direction of the close 15 bars ahead within the same session
    forward_close = es.groupby("date_et", sort=False)["close"].shift(-15)
    es["raw_target"] = np.where(forward_close.notna(), (forward_close > es["close"]).astype(float), np.nan)
    es["split"] = _split_by_sessions(es["date_et"])

    rth_mask = es["minute_et"].between(570.0, 959.0)
    out = es.loc[rth_mask & es["raw_target"].notna()].copy()
    out = out.sort_values("ts").reset_index(drop=True)

    out["ts_utc"] = out["ts"].dt.tz_localize("UTC")
    out["symbol"] = "ES"
    out["target"] = out["raw_target"].astype("int8")
    for feature in DOOR01_FEATURES:
        out[feature] = pd.to_numeric(out[feature], errors="coerce").astype("float64")
    return out[["ts_utc", "symbol"] + DOOR01_FEATURES + ["target", "split"]]


def _make_fallback_door01_bars(seed: int) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministic GARCH-style fallback calibrated to the real ES RTH schema."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-11-03", periods=280)
    es_rows: List[Dict[str, Any]] = []
    vix_rows: List[Dict[str, Any]] = []
    spx_rows: List[Dict[str, Any]] = []
    price = 6800.0
    ewma_abs = 0.00055
    minutes = np.arange(570, 960)
    session_position = (minutes - 570) / 389.0
    session_shape = 1.0 + 0.35 * (2.0 * session_position - 1.0) ** 2

    for day in dates:
        date_str = day.strftime("%Y-%m-%d")
        day_vol = 0.00055 * float(np.exp(0.22 * rng.standard_normal()))
        sigma = day_vol
        returns = np.empty(len(minutes), dtype=np.float64)
        for index in range(len(minutes)):
            shock = rng.standard_t(df=5) / np.sqrt(5.0 / 3.0)
            step = float(np.clip(sigma * session_shape[index] * shock, -0.015, 0.015))
            returns[index] = step
            sigma = float(np.sqrt(max(0.06 * day_vol ** 2 + 0.10 * step ** 2 + 0.84 * sigma ** 2, 1e-10)))

        closes = price * np.exp(np.cumsum(returns))
        opens = np.concatenate([[price], closes[:-1]])
        wick = np.abs(rng.normal(0.0, 0.6, len(minutes))) * np.maximum(
            np.abs(closes - opens), day_vol * price * 0.5
        )
        highs = np.maximum(opens, closes) + wick
        lows = np.minimum(opens, closes) - wick
        volumes = rng.lognormal(mean=4.8, sigma=0.6, size=len(minutes)) * (
            1.0 + 25.0 * np.abs(returns) / max(day_vol, 1e-9)
        )

        for index, minute in enumerate(minutes):
            timestamp = day + pd.Timedelta(minutes=int(minute) + 300)
            stamp = timestamp.strftime("%Y-%m-%d %H:%M:%S")
            es_rows.append(
                {
                    "t": stamp,
                    "date_et": date_str,
                    "minute_et": int(minute),
                    "open": float(opens[index]),
                    "high": float(highs[index]),
                    "low": float(lows[index]),
                    "close": float(closes[index]),
                    "volume": int(max(1, round(float(volumes[index])))),
                }
            )
            ewma_abs = 0.985 * ewma_abs + 0.015 * abs(float(returns[index]))
            vix_value = float(np.clip(ewma_abs * 313.5 * 1.15 + rng.normal(0.0, 0.35), 9.0, 65.0))
            vix_rows.append({"t": stamp, "close": vix_value})
            basis = float(np.exp(rng.normal(0.0, 0.0004)))
            spx_rows.append({"t": stamp, "close": float(closes[index]) / basis})

        price = float(closes[-1]) * float(np.exp(rng.normal(0.0, 0.003)))

    return pd.DataFrame(es_rows), pd.DataFrame(vix_rows), pd.DataFrame(spx_rows)


# ---------------------------------------------------------------------------
# Door 08 — TabPFN-4 Thinking (26-feature PIT context benchmark)
# ---------------------------------------------------------------------------


def _build_door08_frame(
    arrays: Dict[str, Tuple[np.ndarray, np.ndarray]],
    feature_names: Sequence[str],
) -> pd.DataFrame:
    ordered_contexts = [ctx for ctx in DOOR08_CONTEXTS if ctx in arrays]
    ordered_contexts += sorted(ctx for ctx in arrays if ctx not in ordered_contexts)
    frames: List[pd.DataFrame] = []
    for context_id in ordered_contexts:
        features_matrix, labels = arrays[context_id]
        n_rows = features_matrix.shape[0]
        symbol, horizon = context_id.split("_", 1)
        frame = pd.DataFrame(
            {
                "context": context_id,
                "symbol": symbol,
                "horizon": horizon,
                "row_order": np.arange(n_rows, dtype=np.int32),
            }
        )
        for index, name in enumerate(feature_names):
            frame[name] = features_matrix[:, index].astype("float64")
        frame["target"] = labels.astype("int8")
        frame["split"] = _split_by_row_order(n_rows)
        frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    return out[["context", "symbol", "horizon", "row_order"] + list(feature_names) + ["target", "split"]]


def _load_door08_from_cache(pfn_dir: Path) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], List[str]]:
    manifest_path = pfn_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    feature_names = list(manifest["feature_names"])
    arrays: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for npz_path in sorted(pfn_dir.glob("context_*.npz")):
        context_id = npz_path.stem[len("context_") :]
        with np.load(npz_path, allow_pickle=False) as archive:
            features_matrix = np.asarray(archive["X"], dtype=np.float64)
            labels = np.asarray(archive["y"])
        if features_matrix.ndim != 2 or features_matrix.shape[1] != len(feature_names):
            raise ValueError("Unexpected feature matrix shape in %s" % npz_path.name)
        if labels.shape[0] != features_matrix.shape[0]:
            raise ValueError("Feature/label row mismatch in %s" % npz_path.name)
        arrays[context_id] = (features_matrix, labels)
    return arrays, feature_names


def _make_fallback_door08_arrays(seed: int) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Deterministic fallback calibrated to the real pfn_context marginals.

    The source contexts are PIT-only: 12 option-surface features stay fully
    missing and ``us10y`` is present in ~2% of rows. The fallback mirrors this
    missingness contract and adds a modest synthetic signal.
    """
    rng = np.random.default_rng(seed)
    arrays: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for context_id in DOOR08_CONTEXTS:
        _, horizon = context_id.split("_", 1)
        n_rows = DOOR08_FALLBACK_ROWS[horizon]
        columns: Dict[str, np.ndarray] = {name: np.full(n_rows, np.nan) for name in DOOR08_FEATURES}

        hurst = rng.normal(0.098, 0.016, n_rows)
        hurst[rng.random(n_rows) < 0.021] = np.nan
        columns["hurst"] = hurst
        columns["rv_5m"] = np.clip(rng.lognormal(np.log(0.0052), 0.55, n_rows), 0.0008, 0.05)
        columns["rv_30m"] = np.clip(rng.lognormal(np.log(0.0058), 0.50, n_rows), 0.001, 0.05)
        columns["vix"] = np.clip(rng.normal(18.25, 3.67, n_rows), 9.0, 60.0)
        us10y = rng.normal(4.96, 0.07, n_rows)
        us10y[rng.random(n_rows) > 0.019] = np.nan
        columns["us10y"] = us10y
        columns["hy_corr"] = np.clip(rng.normal(0.925, 0.08, n_rows), -0.5, 1.0)
        columns["kyle_lambda"] = np.clip(rng.lognormal(-4.1, 0.9, n_rows), 0.0001, 2.0)
        columns["avwap_dist_pct"] = rng.normal(0.01, 0.24, n_rows)
        columns["poc_dist_pct"] = rng.normal(0.004, 0.26, n_rows)
        columns["horizon_0dte"] = np.full(n_rows, 1.0 if horizon == "0dte" else 0.0)
        columns["horizon_short_swing"] = np.full(n_rows, 1.0 if horizon == "swing_short" else 0.0)
        columns["horizon_swing"] = np.full(n_rows, 1.0 if horizon == "swing" else 0.0)
        columns["minutes_since_rth_open"] = 120.0 + 60.0 * rng.integers(-1, 2, n_rows).astype(float)
        columns["macro_opex_flag"] = (rng.random(n_rows) < 0.0456).astype(float)

        features_matrix = np.column_stack([columns[name] for name in DOOR08_FEATURES])
        rv_z = np.nan_to_num((features_matrix[:, 1] - np.nanmean(features_matrix[:, 1])) / max(np.nanstd(features_matrix[:, 1]), 1e-9))
        vix_z = np.nan_to_num((features_matrix[:, 3] - 18.25) / 3.67)
        avwap = np.nan_to_num(features_matrix[:, 13])
        score = -0.7 * rv_z + 0.5 * vix_z - 0.35 * avwap + rng.normal(0.0, 0.9, n_rows)
        labels = (score > np.quantile(score, 1.0 - 0.51)).astype(np.int64)
        arrays[context_id] = (features_matrix, labels)
    return arrays


# ---------------------------------------------------------------------------
# Door 15 — TabPFN REL (hourly volatility-regime reliability benchmark)
# ---------------------------------------------------------------------------


def _build_door15_frame(
    es: pd.DataFrame,
    vix: pd.DataFrame,
    vix9d: pd.DataFrame,
    vix3m: pd.DataFrame,
) -> pd.DataFrame:
    """Build the hourly ES + VIX surface feature panel with a 4h vol-expansion label."""
    frame = es[["ts", "open", "high", "low", "close", "volume"]].copy()
    for column in ("open", "high", "low", "close", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["ts"] = pd.to_datetime(frame["ts"], utc=True)
    frame = frame.dropna(subset=["ts", "close"]).sort_values("ts")
    frame = frame.drop_duplicates("ts", keep="last").reset_index(drop=True)

    # --- ES features computed on the full hourly series (PIT, backward looking)
    log_close = np.log(frame["close"])
    frame["ret_1h"] = log_close.diff()
    frame["ret_4h"] = log_close - log_close.shift(4)
    frame["ret_24h"] = log_close - log_close.shift(24)
    frame["rv_4h"] = frame["ret_1h"].rolling(4, min_periods=4).std()
    frame["rv_24h"] = frame["ret_1h"].rolling(24, min_periods=12).std()
    frame["rv_72h"] = frame["ret_1h"].rolling(72, min_periods=24).std()
    high_low = frame["high"] - frame["low"]
    frame["range_pct"] = high_low / frame["close"]
    frame["log_volume"] = np.log1p(frame["volume"].clip(lower=0))
    volume_mean = frame["volume"].rolling(120, min_periods=30).mean()
    volume_std = frame["volume"].rolling(120, min_periods=30).std()
    frame["volume_z_120"] = (frame["volume"] - volume_mean) / volume_std.where(volume_std > 0)

    # --- target ingredients: forward 4-bar RV vs trailing 24-bar RV
    next_four = pd.concat([frame["ret_1h"].shift(-step) for step in range(1, 5)], axis=1)
    forward_rv = next_four.std(axis=1)
    forward_rv[next_four.notna().all(axis=1) == False] = np.nan  # noqa: E712
    frame["forward_rv_4h"] = forward_rv

    # --- VIX term structure joined as-of backward (bounded 90-minute staleness)
    for name, source in (("vix", vix), ("vix9d", vix9d), ("vix3m", vix3m)):
        series = source[["ts", "close"]].copy()
        series["ts"] = pd.to_datetime(series["ts"], utc=True)
        series["value"] = pd.to_numeric(series["close"], errors="coerce")
        series = series.dropna(subset=["ts", "value"]).sort_values("ts")
        merged = pd.merge_asof(
            frame[["ts"]],
            series[["ts", "value"]].rename(columns={"value": name}),
            on="ts",
            direction="backward",
            tolerance=pd.Timedelta("90min"),
        )
        frame[name] = merged[name].to_numpy()

    vix_source = vix[["ts", "close"]].copy()
    vix_source["ts"] = pd.to_datetime(vix_source["ts"], utc=True)
    vix_source["value"] = pd.to_numeric(vix_source["close"], errors="coerce")
    frame["vix_lag_1h"] = _merge_asof_value(frame["ts"], vix_source, "vix_lag_1h", tolerance="15min", lag_minutes=60)
    frame["vix_lag_24h"] = _merge_asof_value(frame["ts"], vix_source, "vix_lag_24h", tolerance="30min", lag_minutes=1440)

    valid = (
        frame["vix"].notna()
        & frame["vix9d"].notna()
        & frame["vix3m"].notna()
        & frame["forward_rv_4h"].notna()
        & frame["rv_24h"].notna()
        & (frame["rv_24h"] > 0)
    )
    out = frame.loc[valid].sort_values("ts").reset_index(drop=True)

    # --- VIX-derived features on the filtered hourly panel
    out["vix_chg_1h"] = out["vix"] - out["vix_lag_1h"]
    out["vix_chg_24h"] = out["vix"] - out["vix_lag_24h"]
    out["vix_term_9d"] = out["vix9d"] - out["vix"]
    out["vix_term_3m"] = out["vix3m"] - out["vix"]
    out["vix_contango"] = out["vix9d"] / out["vix3m"].where(out["vix3m"] > 0)
    vix_mean = out["vix"].rolling(120, min_periods=30).mean()
    vix_std = out["vix"].rolling(120, min_periods=30).std()
    out["vix_z_120"] = (out["vix"] - vix_mean) / vix_std.where(vix_std > 0)
    out["iv_rv_ratio"] = (out["vix"] / 100.0) / out["rv_24h"].where(out["rv_24h"] > 0)
    out["hour_utc"] = out["ts"].dt.hour.astype(float)
    out["dow"] = out["ts"].dt.day_of_week.astype(float)

    out["target"] = (out["forward_rv_4h"] > 1.25 * out["rv_24h"]).astype("int8")
    out["split"] = _split_by_row_order(len(out))
    out["symbol"] = "ES"
    out["ts_utc"] = out["ts"]
    for feature in DOOR15_FEATURES:
        out[feature] = pd.to_numeric(out[feature], errors="coerce").astype("float64")
    return out[["ts_utc", "symbol"] + DOOR15_FEATURES + ["target", "split"]]


def _load_hourly_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["ts"] = pd.to_datetime(frame["ts_utc"], utc=True)
    for column in ("open", "high", "low", "close", "volume"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def _make_fallback_door15_sources(
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministic GARCH(1,1) hourly fallback calibrated to the real schema."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-05-01", periods=600)
    timestamps = pd.DatetimeIndex(
        [day + pd.Timedelta(hours=hour) for day in dates for hour in range(13, 21)], tz="UTC"
    )
    n_rows = len(timestamps)

    hourly_sigma = 0.0022
    omega = (hourly_sigma ** 2) * (1.0 - 0.08 - 0.88)
    sigma_sq = hourly_sigma ** 2
    returns = np.empty(n_rows, dtype=np.float64)
    for index in range(n_rows):
        shock = rng.standard_t(df=5) / np.sqrt(5.0 / 3.0)
        step = float(np.clip(np.sqrt(sigma_sq) * shock, -0.04, 0.04))
        returns[index] = step
        sigma_sq = omega + 0.08 * step ** 2 + 0.88 * sigma_sq

    closes = 5200.0 * np.exp(np.cumsum(returns))
    opens = np.concatenate([[5200.0], closes[:-1]])
    wick = np.abs(rng.normal(0.0, 0.5, n_rows)) * np.maximum(np.abs(closes - opens), 5200.0 * 0.0006)
    volumes = rng.lognormal(mean=12.2, sigma=0.5, size=n_rows)
    es = pd.DataFrame(
        {
            "ts": timestamps,
            "open": opens,
            "high": np.maximum(opens, closes) + wick,
            "low": np.minimum(opens, closes) - wick,
            "close": closes,
            "volume": volumes,
        }
    )

    # EWMA of absolute shocks drives a VIX-like term structure.
    ewma_abs = np.empty(n_rows, dtype=np.float64)
    level = hourly_sigma * 0.8
    for index in range(n_rows):
        level = 0.94 * level + 0.06 * abs(returns[index])
        ewma_abs[index] = level
    base_vix = np.clip(ewma_abs * 100.0 * np.sqrt(252.0 * 6.5) * 2.0 + rng.normal(0.0, 0.45, n_rows), 9.0, 70.0)
    vix = pd.DataFrame({"ts": timestamps, "close": base_vix})
    vix9d = pd.DataFrame({"ts": timestamps, "close": base_vix * np.exp(0.02 + rng.normal(0.0, 0.015, n_rows))})
    vix3m = pd.DataFrame({"ts": timestamps, "close": base_vix * np.exp(0.06 + rng.normal(0.0, 0.02, n_rows))})
    return es, vix, vix9d, vix3m


# ---------------------------------------------------------------------------
# Writing, validation and manifest
# ---------------------------------------------------------------------------


def _write_parquet(frame: pd.DataFrame, path: Path, dataset_id: str) -> None:
    _assert_clean_frame(frame)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata.update(
        {
            b"kc.dataset": dataset_id.encode("utf-8"),
            b"kc.pipeline": PIPELINE.encode("utf-8"),
            b"kc.compression": b"zstd",
        }
    )
    table = table.replace_schema_metadata(metadata)
    tmp_path = path.with_suffix(".parquet.tmp")
    pq.write_table(
        table,
        tmp_path,
        compression="zstd",
        compression_level=3,
        use_dictionary=True,
        write_statistics=True,
    )
    if tmp_path.stat().st_size >= MAX_FILE_BYTES:
        raise RuntimeError("Dataset exceeds 60 MB limit: %s" % path.name)
    os.replace(tmp_path, path)


def _describe_dataset(
    *,
    dataset_id: str,
    door: str,
    title: str,
    frame: pd.DataFrame,
    features: Sequence[str],
    meta_columns: Sequence[str],
    target_definition: str,
    provenance: Dict[str, Any],
    split_policy: str,
    notes: str,
    path: Path,
) -> Dict[str, Any]:
    positive_rate = _round_rate(frame["target"].mean())
    split_counts = frame["split"].value_counts().reindex(["train", "validation", "test"]).fillna(0).astype(int).to_dict()
    size_bytes = path.stat().st_size
    return {
        "id": dataset_id,
        "door": door,
        "file": path.name,
        "title": title,
        "mode": provenance["mode"],
        "rows": int(len(frame)),
        "feature_count": len(features),
        "features": list(features),
        "meta_columns": list(meta_columns),
        "target": {
            "name": "target",
            "type": "binary",
            "positive_rate": positive_rate,
            "definition": target_definition,
        },
        "split": {
            "policy": split_policy,
            "counts": {key: int(value) for key, value in split_counts.items()},
        },
        "missing_policy": "NaN values are preserved as-is (no imputation); features are strictly point-in-time and missing data stays missing.",
        "missing_fraction_by_feature": {
            feature: _round_rate(frame[feature].isna().mean()) for feature in features
        },
        "provenance": provenance,
        "notes": notes,
        "parquet": {
            "compression": "zstd",
            "bytes": int(size_bytes),
            "size_mb": round(size_bytes / (1024.0 * 1024.0), 3),
            "sha256": _sha256(path),
            "schema": {column: str(frame[column].dtype) for column in frame.columns},
        },
    }


def _provenance_local(sources: List[Dict[str, Any]], transformations: str) -> Dict[str, Any]:
    return {
        "mode": "local_cache",
        "read_only_sources": True,
        "sources": sources,
        "transformations": transformations,
    }


def _provenance_fallback(calibration: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "mode": "fallback_synthetic",
        "read_only_sources": True,
        "sources": [
            {
                "repository": "shared/extract_clean_datasets.py",
                "kind": "deterministic_seeded_generator",
            }
        ],
        "calibration": calibration,
    }


def _build_door01_provenance(
    use_cache: bool,
    rows_es: int = 0,
    rows_vix: int = 0,
    rows_spx: int = 0,
) -> Dict[str, Any]:
    if not use_cache:
        return _provenance_fallback(
            {
                "seed": SEED + 1,
                "sessions": 280,
                "bars_per_session": 390,
                "model": "GARCH(1,1)-style per-minute returns with Student-t(5) shocks, U-shaped intraday vol, EWMA-driven VIX and noisy ES/SPX basis",
                "reference_statistics": "minute sigma 0.055%, hourly VIX range 9-65, ES level ~6800",
            }
        )
    return _provenance_local(
        [
            {
                "repository": "internal intraday futures & options cache",
                "path": "minute-bar series (ES)",
                "rows_read": int(rows_es),
                "detail": "ES 1-minute bars, RTH filter 570-959 ET minutes",
            },
            {
                "repository": "internal intraday futures & options cache",
                "path": "minute-bar series (VIX close)",
                "rows_read": int(rows_vix),
                "detail": "VIX close aligned backward via as-of join (max staleness 30 min)",
            },
            {
                "repository": "internal intraday futures & options cache",
                "path": "minute-bar series (SPX cash close)",
                "rows_read": int(rows_spx),
                "detail": "SPX cash close aligned backward via as-of join (max staleness 5 min) for basis feature",
            },
        ],
        "RTH rows (minute_et 570-959) with complete forward label; log returns per session; rolling volatility, volume z-score, SMA gaps, VIX level/changes, ES-SPX basis; chronological split by session date.",
    )


def _build_door08_provenance(
    use_cache: bool,
    row_counts: Optional[Dict[str, Tuple[int, int]]] = None,
) -> Dict[str, Any]:
    if not use_cache:
        return _provenance_fallback(
            {
                "seed": SEED + 2,
                "contexts": DOOR08_CONTEXTS,
                "rows_per_context": DOOR08_FALLBACK_ROWS,
                "model": "Calibrated normal/lognormal marginals matching source means/stds; same missingness mask (12 features fully NaN, us10y ~2% non-null); synthetic signal from rv_5m, vix and avwap_dist_pct.",
            }
        )
    sources: List[Dict[str, Any]] = []
    counts = row_counts or {}
    for context_id in DOOR08_CONTEXTS:
        if context_id in counts:
            rows, features = counts[context_id]
            sources.append(
                {
                    "repository": "internal intraday futures & options cache",
                    "path": "context feature matrix (%s)" % context_id,
                    "rows_read": int(rows),
                    "features": int(features),
                }
            )
    sources.append(
        {
            "repository": "internal intraday futures & options cache",
            "path": "context feature manifest (feature order and PIT contract)",
            "detail": "Feature order, context list and PIT-only missingness contract",
        }
    )
    return _provenance_local(
        sources,
        "Stacked 9 context matrices (ES/SPX/SPY x 0dte/swing_short/swing) with canonical 26-feature order; binary context labels preserved; row order kept chronological per context; NaN features preserved.",
    )


def _build_door15_provenance(
    use_cache: bool,
    row_counts: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    if not use_cache:
        return _provenance_fallback(
            {
                "seed": SEED + 3,
                "business_days": 600,
                "hours_per_day": 8,
                "model": "GARCH(1,1) hourly returns with Student-t(5) shocks; EWMA-driven VIX with noisy VIX9D/VIX3M term structure",
                "reference_statistics": "hourly sigma ~0.22%, VIX range 9-70, ES level ~5200",
            }
        )
    counts = row_counts or {}
    return _provenance_local(
        [
            {
                "repository": "internal hourly volatility & futures archive",
                "path": "hourly ES futures OHLCV series",
                "rows_read": int(counts.get("es", 0)),
                "detail": "Hourly ES futures OHLCV",
            },
            {
                "repository": "internal hourly volatility & futures archive",
                "path": "hourly VIX close series",
                "rows_read": int(counts.get("vix", 0)),
                "detail": "Hourly VIX close, joined as-of backward (max staleness 90 min)",
            },
            {
                "repository": "internal hourly volatility & futures archive",
                "path": "hourly VIX9D close series",
                "rows_read": int(counts.get("vix9d", 0)),
                "detail": "Hourly VIX9D close, joined as-of backward (max staleness 90 min)",
            },
            {
                "repository": "internal hourly volatility & futures archive",
                "path": "hourly VIX3M close series",
                "rows_read": int(counts.get("vix3m", 0)),
                "detail": "Hourly VIX3M close, joined as-of backward (max staleness 90 min)",
            },
        ],
        "Filtered to hours with complete VIX/VIX9D/VIX3M term structure and a valid forward label; ES hourly returns, realized volatility, volume z-score, VIX term-structure slopes, contango, VIX z-score and IV/RV ratio; chronological split by timestamp.",
    )


def export_all(
    workspace_root: Path,
    out_dir: Path,
    force_fallback: bool = False,
    quiet: bool = False,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)

    mdqo_dir = _discover_mdqo_dir(workspace_root)
    gex_dir = _discover_v12_gex_dir(workspace_root)
    cache_scan = _scan_local_caches(workspace_root, mdqo_dir, gex_dir)

    datasets: List[Dict[str, Any]] = []

    # ------------------------------ Door 01 ------------------------------
    bars_dir = mdqo_dir / "data" / "pfn_context" if mdqo_dir is not None else None
    door01_required = ["bars_ES.jsonl.gz", "bars_VIX.jsonl.gz", "bars_SPX.jsonl.gz"]
    door01_real = (
        not force_fallback
        and bars_dir is not None
        and all((bars_dir / name).is_file() for name in door01_required)
    )
    if door01_real:
        bars_es = _load_jsonl_gz(bars_dir / "bars_ES.jsonl.gz")
        bars_vix = _load_jsonl_gz(bars_dir / "bars_VIX.jsonl.gz")
        bars_spx = _load_jsonl_gz(bars_dir / "bars_SPX.jsonl.gz")
        frame = _build_door01_frame(bars_es, bars_vix, bars_spx)
        provenance = _build_door01_provenance(True, len(bars_es), len(bars_vix), len(bars_spx))
        notes = "Real local cache export. Label uses the close 15 bars ahead within the same session; the last 15 bars of each session have no label and are dropped."
    else:
        bars_es, bars_vix, bars_spx = _make_fallback_door01_bars(SEED + 1)
        frame = _build_door01_frame(bars_es, bars_vix, bars_spx)
        provenance = _build_door01_provenance(False)
        notes = "Deterministic synthetic fallback (real internal intraday cache not found or --force-fallback was set). Same schema and feature pipeline as the local-cache export."
    path01 = out_dir / "door01_go_big.parquet"
    _write_parquet(frame, path01, "door01_go_big")
    datasets.append(
        _describe_dataset(
            dataset_id="door01_go_big",
            door="door-01-go-big-tabpfn4",
            title="Go Big TabPFN-4: ES intraday market-state panel",
            frame=frame,
            features=DOOR01_FEATURES,
            meta_columns=["ts_utc", "symbol"],
            target_definition="target = 1 if the ES close 15 bars ahead within the same RTH session is greater than the current close, else 0.",
            provenance=provenance,
            split_policy="Chronological 70/15/15 split on unique ET session dates (train earliest, test latest).",
            notes=notes,
            path=path01,
        )
    )

    # ------------------------------ Door 08 ------------------------------
    if not force_fallback and bars_dir is not None:
        context_files = sorted(bars_dir.glob("context_*.npz"))
        if len(context_files) == len(DOOR08_CONTEXTS) and (bars_dir / "manifest.json").is_file():
            arrays, feature_names = _load_door08_from_cache(bars_dir)
        else:
            arrays, feature_names = {}, list(DOOR08_FEATURES)
    else:
        arrays, feature_names = {}, list(DOOR08_FEATURES)

    if arrays:
        if feature_names != DOOR08_FEATURES:
            raise ValueError("Source feature order differs from canonical DOOR08_FEATURES")
        frame08 = _build_door08_frame(arrays, feature_names)
        door08_counts = {
            context_id: (int(arrays[context_id][0].shape[0]), int(arrays[context_id][0].shape[1]))
            for context_id in DOOR08_CONTEXTS
            if context_id in arrays
        }
        provenance08 = _build_door08_provenance(True, door08_counts)
        notes08 = (
            "Real local cache export. The source manifest follows the PIT_ONLY_NO_LOOK_AHEAD law: 12 option-surface "
            "features are fully missing and us10y is present in ~2% of rows; NaN values are intentionally kept."
        )
    else:
        arrays = _make_fallback_door08_arrays(SEED + 2)
        frame08 = _build_door08_frame(arrays, DOOR08_FEATURES)
        provenance08 = _build_door08_provenance(False)
        notes08 = "Deterministic synthetic fallback (real internal PIT context cache not found or --force-fallback was set). Same schema and missingness contract as the local-cache export."
    path08 = out_dir / "door08_tabpfn4_thinking.parquet"
    _write_parquet(frame08, path08, "door08_tabpfn4_thinking")
    datasets.append(
        _describe_dataset(
            dataset_id="door08_tabpfn4_thinking",
            door="door-08-tabpfn4-thinking",
            title="TabPFN-4 Thinking: 26-feature PIT context benchmark",
            frame=frame08,
            features=DOOR08_FEATURES,
            meta_columns=["context", "symbol", "horizon", "row_order"],
            target_definition="target = binary context label y from the internal PIT context export (positive rate approx. 0.51 across the nine contexts).",
            provenance=provenance08,
            split_policy="Chronological 70/15/15 split on row order within each context (rows follow source time order; context first/last dates 2025-12-08 to 2026-12-04 per source manifest).",
            notes=notes08,
            path=path08,
        )
    )

    # ------------------------------ Door 15 ------------------------------
    door15_required = ["hourly-es_future.csv", "hourly-vix.csv", "hourly-vix9d.csv", "hourly-vix3m.csv"]
    door15_real = not force_fallback and gex_dir is not None and all((gex_dir / name).is_file() for name in door15_required)
    if door15_real:
        assert gex_dir is not None
        es = _load_hourly_csv(gex_dir / "hourly-es_future.csv")
        vix = _load_hourly_csv(gex_dir / "hourly-vix.csv")
        vix9d = _load_hourly_csv(gex_dir / "hourly-vix9d.csv")
        vix3m = _load_hourly_csv(gex_dir / "hourly-vix3m.csv")
        frame15 = _build_door15_frame(es, vix, vix9d, vix3m)
        door15_counts = {"es": len(es), "vix": len(vix), "vix9d": len(vix9d), "vix3m": len(vix3m)}
        provenance15 = _build_door15_provenance(True, door15_counts)
        notes15 = "Real local cache export. Only market OHLCV/volatility CSVs are read; account/ledger tables are not used."
    else:
        es, vix, vix9d, vix3m = _make_fallback_door15_sources(SEED + 3)
        frame15 = _build_door15_frame(es, vix, vix9d, vix3m)
        provenance15 = _build_door15_provenance(False)
        notes15 = "Deterministic synthetic fallback (real internal hourly volatility archive CSVs not found or --force-fallback was set). Same schema and feature pipeline as the local-cache export."
    path15 = out_dir / "door15_rel_vol_regime.parquet"
    _write_parquet(frame15, path15, "door15_rel_vol_regime")
    datasets.append(
        _describe_dataset(
            dataset_id="door15_rel_vol_regime",
            door="door-15-tabpfn-rel",
            title="TabPFN REL: hourly volatility-regime reliability benchmark",
            frame=frame15,
            features=DOOR15_FEATURES,
            meta_columns=["ts_utc", "symbol"],
            target_definition="target = 1 if forward 4-bar realized volatility (std of next four hourly log returns) is greater than 1.25 x trailing 24-bar realized volatility, else 0.",
            provenance=provenance15,
            split_policy="Chronological 70/15/15 split on timestamp (train earliest, test latest).",
            notes=notes15,
            path=path15,
        )
    )

    manifest: Dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "pipeline": PIPELINE,
        "seed": SEED,
        "compression": "zstd",
        "max_dataset_size_mb": 60,
        "anonymization": (
            "Only derived market features, public instrument symbols (ES/SPX/SPY), timestamps and binary labels are exported. "
            "Account IDs, order/fill IDs, client identifiers, hostnames, absolute local paths and credentials are never written."
        ),
        "point_in_time_policy": (
            "Features use only information available at or before each timestamp; targets use strictly future bars; "
            "missing values remain NaN (no imputation, no zero-filling)."
        ),
        "local_cache_scan": cache_scan,
        "datasets": datasets,
    }
    manifest_path = out_dir / "MANIFEST.json"
    tmp_manifest = manifest_path.with_suffix(".json.tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)

    if not quiet:
        print("[extract_clean_datasets] workspace root: %s" % workspace_root.name)
        for entry in datasets:
            print(
                "[extract_clean_datasets] %-30s mode=%-17s rows=%6d features=%2d size=%6.3f MB pos_rate=%.3f"
                % (
                    entry["id"],
                    entry["mode"],
                    entry["rows"],
                    entry["feature_count"],
                    entry["parquet"]["size_mb"],
                    entry["target"]["positive_rate"],
                )
            )
        print("[extract_clean_datasets] manifest: %s" % (manifest_path.name))
        print("[extract_clean_datasets] OK: %d datasets written to %s" % (len(datasets), out_dir.name))
    return manifest


def _load_jsonl_gz(path: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export clean Parquet datasets for Doors 01, 08 and 15.")
    parser.add_argument(
        "--workspace-root",
        default=None,
        help="Workspace root that contains the neighbouring repositories (default: two levels above this script).",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for Parquet files and MANIFEST.json (default: shared/datasets).",
    )
    parser.add_argument(
        "--force-fallback",
        action="store_true",
        help="Ignore local caches and exercise the deterministic synthetic fallback exporters.",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress the stdout summary.")
    args = parser.parse_args(argv)

    script_dir = Path(__file__).resolve().parent
    default_root = script_dir.parent.parent
    workspace_root = Path(args.workspace_root).resolve() if args.workspace_root else default_root
    out_dir = Path(args.out_dir).resolve() if args.out_dir else script_dir / "datasets"

    export_all(
        workspace_root=workspace_root,
        out_dir=out_dir,
        force_fallback=args.force_fallback,
        quiet=args.quiet,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
