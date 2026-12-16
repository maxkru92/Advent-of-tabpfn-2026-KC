"""Deterministic 4-table relational decomposition of the Door 15 dataset.

The shared dataset ``shared/datasets/door15_rel_vol_regime.parquet`` is split
into a small star schema with primary/foreign keys:

* ``market_sessions``      (PK: session_id)              dimension
* ``es_hourly_bars``       (PK: session_id, ts_utc)      fact table
* ``vix_term_structure``   (PK: session_id, ts_utc; FK: session_id)  dimension
* ``gex_microstructure``   (PK: session_id, ts_utc; FK: session_id)  dimension

GEX PROXY DISCLOSURE
--------------------
The shared dataset has NO raw dealer-gamma / options-flow fields. The
``gex_microstructure`` table therefore carries clearly named PIT *proxy*
columns derived only from features available at or before ``ts_utc``:

* ``gamma_exposure_proxy``  = (vix_contango - 1) * 100 * (1 - clip(vix_z_120, -3, 3) / 6)
* ``flip_distance_proxy``   = (vix - vix9d) / vix
* ``flow_imbalance_proxy``  = tanh(ret_1h / (rv_24h + 1e-6)) * tanh(volume_z_120)

NaN values stay NaN (no imputation, no zero-filling). The proxies are
descriptive stand-ins only and must not be read as exchange-grade GEX data.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
DOOR_DIR = SRC_DIR.parent
REPO_ROOT = DOOR_DIR.parent
DEFAULT_SOURCE = REPO_ROOT / "shared" / "datasets" / "door15_rel_vol_regime.parquet"
DEFAULT_REL_DIR = DOOR_DIR / "data" / "relational"
SCHEMA_FILENAME = "schema.json"
COMPRESSION = "zstd"

TABLE_FILES = {
    "market_sessions": "market_sessions.parquet",
    "es_hourly_bars": "es_hourly_bars.parquet",
    "vix_term_structure": "vix_term_structure.parquet",
    "gex_microstructure": "gex_microstructure.parquet",
}

GEX_PROXY_FORMULAS = {
    "gamma_exposure_proxy": "(vix_contango - 1.0) * 100.0 * (1.0 - clip(vix_z_120, -3, 3) / 6.0)",
    "flip_distance_proxy": "(vix - vix9d) / vix",
    "flow_imbalance_proxy": "tanh(ret_1h / (rv_24h + 1e-6)) * tanh(volume_z_120)",
}

GEX_PROXY_DISCLOSURE = (
    "The shared Door 15 dataset has no raw dealer-gamma or options-flow fields. "
    "gex_microstructure carries PIT proxy columns derived only from current-row "
    "features (formulas in schema.json): gamma_exposure_proxy, flip_distance_proxy, "
    "flow_imbalance_proxy. Treat them as descriptive proxies, not exchange-grade GEX."
)

VIX_REGIME_THRESHOLDS = (15.0, 20.0, 30.0)  # low / normal / elevated / stress


def _session_ids(frame: pd.DataFrame) -> pd.Series:
    return "S" + frame["ts_utc"].dt.strftime("%Y-%m-%d")


def _vix_regime_code(vix_value: float) -> int:
    low, normal, elevated = VIX_REGIME_THRESHOLDS
    if pd.isna(vix_value):
        return -1
    if vix_value < low:
        return 0
    if vix_value < normal:
        return 1
    if vix_value < elevated:
        return 2
    return 3


def _vix_regime_name(code: int) -> str:
    return {-1: "unknown", 0: "low", 1: "normal", 2: "elevated", 3: "stress"}[code]


def build_relational_tables(
    source_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    write: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Decompose the Door 15 dataset into the four relational tables.

    Deterministic: no timestamps, no randomness, NaN preserved, sorted by
    session_id + ts_utc.
    """
    source = Path(source_path) if source_path is not None else DEFAULT_SOURCE
    frame = pd.read_parquet(source).sort_values("ts_utc", kind="mergesort").reset_index(drop=True)
    frame = frame.copy()
    frame["session_id"] = _session_ids(frame)

    # --- market_sessions (one row per ET/UTC calendar session date) ----------
    session_open_vix = frame.groupby("session_id", sort=True)["vix"].first()
    sessions = (
        frame.groupby("session_id", sort=True)
        .agg(
            session_date=("ts_utc", lambda s: s.iloc[0].strftime("%Y-%m-%d")),
            weekday=("ts_utc", lambda s: int(s.iloc[0].weekday())),
            n_hours=("ts_utc", "size"),
        )
        .reset_index()
    )
    sessions["vix_open"] = sessions["session_id"].map(session_open_vix).astype(float)
    sessions["vix_regime_code"] = sessions["vix_open"].map(_vix_regime_code).astype("int8")
    sessions["vix_regime"] = sessions["vix_regime_code"].map(_vix_regime_name).astype("object")
    sessions = sessions[
        [
            "session_id",
            "session_date",
            "weekday",
            "n_hours",
            "vix_open",
            "vix_regime_code",
            "vix_regime",
        ]
    ]

    # --- es_hourly_bars (fact table: ES returns/range/volume + target/split) --
    es_columns = [
        "session_id",
        "ts_utc",
        "symbol",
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
        "target",
        "split",
    ]
    es_hourly_bars = frame[es_columns].copy()
    es_hourly_bars["target"] = es_hourly_bars["target"].astype("int8")

    # --- vix_term_structure (VIX complex + derived slope / inversion flags) ---
    vix_cols = [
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
    vix_term_structure = frame[vix_cols].copy()
    vix_term_structure["slope_3m_9d"] = vix_term_structure["vix3m"] - vix_term_structure["vix9d"]
    vix_term_structure["inversion_flag"] = (vix_term_structure["vix3m"] < vix_term_structure["vix"]).astype("int8")
    vix_term_structure["inversion_9d_flag"] = (vix_term_structure["vix9d"] > vix_term_structure["vix"]).astype("int8")

    # --- gex_microstructure (documented PIT proxies; no raw GEX available) ---
    vix_z_capped = frame["vix_z_120"].clip(lower=-3.0, upper=3.0)
    gex_microstructure = pd.DataFrame(
        {
            "session_id": frame["session_id"].to_numpy(),
            "ts_utc": frame["ts_utc"].to_numpy(),
            "gamma_exposure_proxy": ((frame["vix_contango"] - 1.0) * 100.0 * (1.0 - vix_z_capped / 6.0)).to_numpy(),
            "flip_distance_proxy": ((frame["vix"] - frame["vix9d"]) / frame["vix"]).to_numpy(),
            "flow_imbalance_proxy": (
                np.tanh(frame["ret_1h"] / (frame["rv_24h"] + 1e-6)) * np.tanh(frame["volume_z_120"])
            ).to_numpy(),
        }
    )

    tables: Dict[str, pd.DataFrame] = {
        "market_sessions": sessions,
        "es_hourly_bars": es_hourly_bars,
        "vix_term_structure": vix_term_structure,
        "gex_microstructure": gex_microstructure,
    }

    if write:
        write_relational_tables(tables, out_dir=out_dir)
    return tables


def build_schema(tables: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Return the JSON-serialisable relational schema (PK/FK + provenance)."""
    return {
        "schema_version": "1.0.0",
        "source_dataset": "shared/datasets/door15_rel_vol_regime.parquet",
        "generated_by": "door-15-tabpfn-rel/src/relational_schema.py",
        "row_count": int(len(tables["es_hourly_bars"])),
        "compression": COMPRESSION,
        "tables": {
            "market_sessions": {
                "file": TABLE_FILES["market_sessions"],
                "primary_key": ["session_id"],
                "foreign_keys": {},
                "columns": list(tables["market_sessions"].columns),
                "role": "dimension",
            },
            "es_hourly_bars": {
                "file": TABLE_FILES["es_hourly_bars"],
                "primary_key": ["session_id", "ts_utc"],
                "foreign_keys": {"session_id": {"table": "market_sessions", "columns": ["session_id"]}},
                "columns": list(tables["es_hourly_bars"].columns),
                "role": "fact",
            },
            "vix_term_structure": {
                "file": TABLE_FILES["vix_term_structure"],
                "primary_key": ["session_id", "ts_utc"],
                "foreign_keys": {"session_id": {"table": "market_sessions", "columns": ["session_id"]}},
                "columns": list(tables["vix_term_structure"].columns),
                "role": "dimension",
            },
            "gex_microstructure": {
                "file": TABLE_FILES["gex_microstructure"],
                "primary_key": ["session_id", "ts_utc"],
                "foreign_keys": {"session_id": {"table": "market_sessions", "columns": ["session_id"]}},
                "columns": list(tables["gex_microstructure"].columns),
                "role": "dimension",
                "proxy_columns": list(GEX_PROXY_FORMULAS.keys()),
                "proxy_formulas": GEX_PROXY_FORMULAS,
                "proxy_disclosure": GEX_PROXY_DISCLOSURE,
            },
        },
        "relationships": [
            {
                "left_table": "es_hourly_bars",
                "left_columns": ["session_id", "ts_utc"],
                "right_table": "vix_term_structure",
                "right_columns": ["session_id", "ts_utc"],
            },
            {
                "left_table": "es_hourly_bars",
                "left_columns": ["session_id", "ts_utc"],
                "right_table": "gex_microstructure",
                "right_columns": ["session_id", "ts_utc"],
            },
            {
                "left_table": "es_hourly_bars",
                "left_columns": ["session_id"],
                "right_table": "market_sessions",
                "right_columns": ["session_id"],
            },
        ],
        "gex_proxy_disclosure": GEX_PROXY_DISCLOSURE,
        "point_in_time_policy": "All columns derive from current-row or backward-looking features; NaN preserved; target never used as a feature.",
    }


def write_relational_tables(tables: Dict[str, pd.DataFrame], out_dir: Optional[Path] = None) -> Path:
    target_dir = Path(out_dir) if out_dir is not None else DEFAULT_REL_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        path = target_dir / TABLE_FILES[name]
        tmp = path.with_name(path.name + ".tmp")
        frame.to_parquet(tmp, engine="pyarrow", compression=COMPRESSION, index=False)
        os.replace(tmp, path)
    schema = build_schema(tables)
    schema_path = target_dir / SCHEMA_FILENAME
    tmp_schema = schema_path.with_suffix(".json.tmp")
    tmp_schema.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_schema, schema_path)
    return target_dir


def load_schema(out_dir: Optional[Path] = None) -> Dict[str, Any]:
    target_dir = Path(out_dir) if out_dir is not None else DEFAULT_REL_DIR
    schema_path = target_dir / SCHEMA_FILENAME
    if not schema_path.is_file():
        build_relational_tables(out_dir=target_dir)
    return json.loads(schema_path.read_text(encoding="utf-8"))


def load_relational_tables(
    out_dir: Optional[Path] = None,
    schema: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
    target_dir = Path(out_dir) if out_dir is not None else DEFAULT_REL_DIR
    if schema is None:
        schema = load_schema(target_dir)
    tables: Dict[str, pd.DataFrame] = {}
    for name, spec in schema["tables"].items():
        path = target_dir / spec["file"]
        if not path.is_file():
            build_relational_tables(out_dir=target_dir)
            schema = load_schema(target_dir)
            break
        tables[name] = pd.read_parquet(path)
    else:
        return tables, schema
    for name, spec in schema["tables"].items():
        tables[name] = pd.read_parquet(target_dir / spec["file"])
    return tables, schema


def table_stats(tables: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    return {
        name: {
            "rows": int(len(frame)),
            "columns": int(len(frame.columns)),
            "column_names": list(frame.columns),
        }
        for name, frame in tables.items()
    }
