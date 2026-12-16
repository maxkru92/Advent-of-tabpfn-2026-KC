"""Live TabPFN-4 and hosted TabPFN-Rel backends for Door 15.

The live path uses the hosted APIs through ``tabpfn-client >= 0.11.2``
(``TabPFNClassifier(model_path="v4_default")``) and ``tabpfn-rel >= 0.0.6``
(``TabPFNRel(model="client")`` with ``PredictiveContext`` and an
``at_timestamp`` cutoff). Credentials are read from the repository ``.env``
(or the process environment, which wins) via ``python-dotenv``; nothing here
ever logs the credential value.

The TabPFN-Rel relational predictive interface expects single-column primary
keys and naive-UTC timestamps. ``build_tabpfn_rel_spec`` therefore writes a
deterministic RPI view of the four-table star schema to a working directory
and defines a temporal label task whose anchors sit one second after each bar
close. That one-second offset makes RelBench's strict ``< anchor`` DFS cutoff
include the bar's own close-time features without admitting the next bar
(>= 30 minutes later): exact point-in-time features with no look-ahead.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SRC_DIR = Path(__file__).resolve().parent
DOOR_DIR = SRC_DIR.parent
REPO_ROOT = DOOR_DIR.parent

SEED = 20261216
RPI_ES_FEATURES: List[str] = [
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
RPI_VIX_FEATURES: List[str] = [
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
    "slope_3m_9d",
    "inversion_flag",
    "inversion_9d_flag",
]
RPI_GEX_FEATURES: List[str] = [
    "gamma_exposure_proxy",
    "flip_distance_proxy",
    "flow_imbalance_proxy",
]
RPI_SESSION_FEATURES: List[str] = ["weekday", "vix_open", "vix_regime_code"]


class LiveModeUnavailable(RuntimeError):
    """Raised when --live is requested without a usable TabPFN credential."""


def _load_env_file(env_path: Optional[Any] = None) -> None:
    """Load the repository .env (or an explicit/test override) without secrets in logs."""
    from dotenv import load_dotenv

    if env_path is None:
        env_path = os.environ.get("KC_ENV_FILE") or str(REPO_ROOT / ".env")
    path = Path(env_path)
    if path.is_file():
        load_dotenv(path, override=False)


def configure_live_auth(env_path: Optional[Any] = None) -> str:
    """Load credentials and authenticate tabpfn-client; fail closed if missing."""
    _load_env_file(env_path)
    access_value = (os.getenv("TABPFN_TOKEN") or "").strip() or (
        os.getenv("TABPFN_API_KEY") or ""
    ).strip()
    if not access_value:
        raise LiveModeUnavailable(
            "Live mode requires a TabPFN credential: set TABPFN_TOKEN (or "
            "TABPFN_API_KEY) in the repository .env or environment. No network "
            "call was made."
        )
    try:
        from tabpfn_client import set_access_token
    except Exception as exc:  # pragma: no cover - depends on environment
        raise LiveModeUnavailable(
            "tabpfn-client is not installed: %s: %s" % (type(exc).__name__, exc)
        ) from None
    set_access_token(access_value)
    return "tabpfn_client"


def run_tabpfn4_live(
    X_train: Any,
    y_train: Any,
    X_test: Any,
    *,
    seed: int = SEED,
    env_path: Optional[Any] = None,
) -> Any:
    """Fit hosted TabPFN-4 (``v4_default``) on train and score test probabilities."""
    import numpy as np

    configure_live_auth(env_path)
    from tabpfn_client import TabPFNClassifier

    model = TabPFNClassifier(model_path="v4_default", random_state=int(seed))
    model.fit(X_train, np.asarray(y_train, dtype=int))
    proba = np.asarray(model.predict_proba(X_test), dtype=float)[:, 1]
    return np.clip(proba, 1e-6, 1.0 - 1e-6)


def _naive_utc(series: Any) -> Any:
    import pandas as pd

    return pd.to_datetime(series, utc=True).dt.tz_localize(None)


def build_tabpfn_rel_spec(
    tables: Dict[str, Any],
    out_dir: Path,
) -> Tuple[Any, Dict[str, Any]]:
    """Write the deterministic RPI relational view and return (spec, meta)."""
    import numpy as np
    import pandas as pd
    from relarena_core.userdb import DatabaseSpec, PredictiveQuerySpec
    from relarena_core.userdb.ingest import TableSource
    from relarena_core.userdb.spec import PredictiveTaskSpec

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    es_src = tables["es_hourly_bars"].sort_values("ts_utc", kind="mergesort").reset_index(drop=True)
    vix_src = tables["vix_term_structure"].sort_values("ts_utc", kind="mergesort").reset_index(drop=True)
    gex_src = tables["gex_microstructure"].sort_values("ts_utc", kind="mergesort").reset_index(drop=True)
    sessions_src = tables["market_sessions"].copy()
    n = len(es_src)
    if not (len(vix_src) == len(gex_src) == n):
        raise ValueError("RPI schema requires equal row counts across the three fact tables")

    bar_ids = np.arange(n, dtype=np.int64)
    es = es_src.copy()
    es["bar_id"] = bar_ids
    es["ts_naive"] = _naive_utc(es["ts_utc"])
    es["spine_key"] = es["session_id"].astype(str) + "|" + es["ts_utc"].astype(str)
    vix = vix_src.copy()
    vix["spine_key"] = vix["session_id"].astype(str) + "|" + vix["ts_utc"].astype(str)
    gex = gex_src.copy()
    gex["spine_key"] = gex["session_id"].astype(str) + "|" + gex["ts_utc"].astype(str)
    if not np.array_equal(es["spine_key"].to_numpy(), vix["spine_key"].to_numpy()):
        raise ValueError("RPI vix_term_structure is not row-aligned with es_hourly_bars")
    if not np.array_equal(es["spine_key"].to_numpy(), gex["spine_key"].to_numpy()):
        raise ValueError("RPI gex_microstructure is not row-aligned with es_hourly_bars")

    sessions_sorted = sessions_src.sort_values(["session_date", "session_id"], kind="mergesort").reset_index(drop=True)
    session_ids = sessions_sorted["session_id"].astype(str).tolist()
    session_map = {sid: idx for idx, sid in enumerate(session_ids)}
    if not set(es["session_id"].astype(str)).issubset(set(session_map)):
        raise ValueError("RPI session_id mapping is incomplete")
    es["session_id_int"] = es["session_id"].astype(str).map(session_map).astype(np.int64)

    paths: Dict[str, str] = {}

    def write_table(name: str, frame: Any) -> None:
        path = out_dir / (name + ".parquet")
        frame.to_parquet(path, index=False)
        paths[name] = str(path)

    bars = es[["bar_id", "ts_naive", "session_id_int"]].rename(columns={"ts_naive": "ts_utc"})
    write_table("rpi_bars", bars)

    sessions = pd.DataFrame(
        {
            "session_id": np.arange(len(sessions_sorted), dtype=np.int64),
            "weekday": pd.to_numeric(sessions_sorted["weekday"], errors="coerce").astype(float),
            "vix_open": pd.to_numeric(sessions_sorted["vix_open"], errors="coerce").astype(float),
            "vix_regime_code": pd.to_numeric(sessions_sorted["vix_regime_code"], errors="coerce").astype(float),
        }
    )
    write_table("rpi_market_sessions", sessions)

    es_feat = es[["bar_id", "ts_naive"] + RPI_ES_FEATURES].rename(columns={"ts_naive": "ts_utc"}).copy()
    es_feat.insert(0, "es_row_id", np.arange(n, dtype=np.int64))
    write_table("rpi_es_features", es_feat)

    vix_feat = pd.DataFrame(
        {
            "vix_row_id": np.arange(n, dtype=np.int64),
            "bar_id": bar_ids,
            "ts_utc": es["ts_naive"].to_numpy(),
        }
    )
    for col in RPI_VIX_FEATURES:
        vix_feat[col] = pd.to_numeric(vix[col], errors="coerce").to_numpy(dtype=float)
    write_table("rpi_vix_term_structure", vix_feat)

    gex_feat = pd.DataFrame(
        {
            "gex_row_id": np.arange(n, dtype=np.int64),
            "bar_id": bar_ids,
            "ts_utc": es["ts_naive"].to_numpy(),
        }
    )
    for col in RPI_GEX_FEATURES:
        gex_feat[col] = pd.to_numeric(gex[col], errors="coerce").to_numpy(dtype=float)
    write_table("rpi_gex_microstructure", gex_feat)

    labels = pd.DataFrame(
        {
            "label_id": np.arange(n, dtype=np.int64),
            "bar_id": bar_ids,
            "ts_utc": es["ts_naive"].to_numpy(),
            "target": pd.to_numeric(es["target"], errors="coerce").astype(np.int64).to_numpy(),
        }
    )
    write_table("rpi_bar_labels", labels)

    last_test_ts = pd.Timestamp(es.loc[es["split"] == "test", "ts_naive"].max())
    first_ts = pd.Timestamp(es["ts_naive"].min())
    last_val_ts = pd.Timestamp(es.loc[es["split"] == "validation", "ts_naive"].max())
    first_val_ts = pd.Timestamp(es.loc[es["split"] == "validation", "ts_naive"].min())
    sentinel = pd.DataFrame(
        {
            "sentinel_id": [0, 1],
            "ts_utc": [first_ts - pd.Timedelta(hours=1), last_test_ts + pd.Timedelta(hours=1)],
            "note_code": [0, 0],
        }
    )
    write_table("rpi_calendar_sentinel", sentinel)

    delta = pd.Timedelta(minutes=30)
    offsets = (last_val_ts - first_val_ts)
    steps = int(offsets / delta) + 1
    val_anchor = first_val_ts + pd.Timedelta(seconds=1)
    test_anchor = last_test_ts + pd.Timedelta(seconds=1)
    query = (
        "SELECT t.timestamp AS ts_utc, l.bar_id AS bar_id, l.target AS target "
        "FROM bar_labels l INNER JOIN timestamp_df t "
        "ON l.ts_utc = t.timestamp - INTERVAL 1 SECOND"
    )
    db_spec = DatabaseSpec(
        tables={
            "bars": TableSource(
                path=paths["rpi_bars"],
                pkey="bar_id",
                time_col="ts_utc",
                fkeys={"session_id_int": "market_sessions"},
            ),
            "market_sessions": TableSource(
                path=paths["rpi_market_sessions"], pkey="session_id", time_col=None, fkeys={}
            ),
            "es_features": TableSource(
                path=paths["rpi_es_features"],
                pkey="es_row_id",
                time_col="ts_utc",
                fkeys={"bar_id": "bars"},
            ),
            "vix_term_structure": TableSource(
                path=paths["rpi_vix_term_structure"],
                pkey="vix_row_id",
                time_col="ts_utc",
                fkeys={"bar_id": "bars"},
            ),
            "gex_microstructure": TableSource(
                path=paths["rpi_gex_microstructure"],
                pkey="gex_row_id",
                time_col="ts_utc",
                fkeys={"bar_id": "bars"},
            ),
            "bar_labels": TableSource(
                path=paths["rpi_bar_labels"], pkey="label_id", time_col="ts_utc", fkeys={}
            ),
            "calendar_sentinel": TableSource(
                path=paths["rpi_calendar_sentinel"],
                pkey="sentinel_id",
                time_col="ts_utc",
                fkeys={},
            ),
        }
    )
    task = PredictiveTaskSpec(
        entity_table="bars",
        entity_col="bar_id",
        time_col="ts_utc",
        target_col="target",
        task_type="binary_classification",
        timedelta=delta,
        query=query,
        val_timestamp=val_anchor,
        test_timestamp=test_anchor,
        num_eval_timestamps=steps,
    )
    spec = PredictiveQuerySpec(database=db_spec, task=task)
    test_bar_ids = es.loc[es["split"] == "test", "bar_id"].astype(int).tolist()
    meta = {
        "rpi_tables": sorted(db_spec.tables.keys()),
        "rpi_feature_count_raw": len(RPI_ES_FEATURES) + len(RPI_VIX_FEATURES) + len(RPI_GEX_FEATURES) + len(RPI_SESSION_FEATURES),
        "anchor_offset_seconds": 1,
        "test_bar_ids": test_bar_ids,
        "timedelta": "30min",
        "val_timestamp": str(val_anchor),
        "test_timestamp": str(test_anchor),
        "rows_total": n,
    }
    return spec, meta


def run_tabpfn_rel_live(
    tables: Dict[str, Any],
    *,
    work_dir: Path,
    seed: int = SEED,
    env_path: Optional[Any] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Fit hosted TabPFN-Rel on the 4-table RPI schema and score the 624 test bars."""
    import numpy as np
    import pandas as pd

    configure_live_auth(env_path)
    from relarena_core.userdb import PredictiveContext, PredictiveQuery
    from tabpfn_rel import TabPFNRel

    spec, meta = build_tabpfn_rel_spec(tables, out_dir=Path(work_dir) / "rpi")
    ctx = PredictiveContext(spec, data_version="door15-rpi-v1")
    split_rows = {name: int(len(ctx._source._tables[name].df)) for name in ("train", "val", "test")}
    if split_rows["train"] != 2915 or split_rows["val"] != 625:
        raise RuntimeError("Unexpected TabPFN-Rel RPI split rows: %r" % split_rows)

    started = time.perf_counter()
    model = TabPFNRel(model="client")
    cache_dir = Path(work_dir) / "cache"
    model.fit(ctx, n_trials=0, seed=int(seed), cache_dir=cache_dir)
    fit_seconds = time.perf_counter() - started

    started_pred = time.perf_counter()
    pred_df = model.predict(
        PredictiveQuery(entities=meta["test_bar_ids"], at_timestamp="test_timestamp"),
        cache_dir=cache_dir,
    )
    predict_seconds = time.perf_counter() - started_pred
    pred_df = pred_df.copy()
    pred_df["bar_id"] = pred_df["bar_id"].astype(int)
    pred_df = pred_df.set_index("bar_id").reindex(meta["test_bar_ids"])
    pred_cols = [c for c in pred_df.columns if c.endswith("_pred")]
    if not pred_cols:
        raise RuntimeError("TabPFN-Rel prediction frame has no *_pred column")
    if pred_df[pred_cols[0]].isna().any():
        raise RuntimeError("TabPFN-Rel prediction frame is missing test bar ids")
    proba = np.clip(pred_df[pred_cols[0]].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)

    feature_count: Optional[int] = None
    try:
        fitted_model = model._fitted._model  # type: ignore[union-attr]
        cols = getattr(getattr(fitted_model, "_fitted", None), "feature_cols", None)
        if cols is not None:
            feature_count = int(len(cols))
    except Exception:
        feature_count = None

    info = {
        "engine": "tabpfn_rel_client_v4_rpi",
        "tfm": "tabpfn-v4-api-simple",
        "model_config": dict(model.config or {}),
        "split_rows": split_rows,
        "fit_seconds": round(fit_seconds, 3),
        "predict_seconds": round(predict_seconds, 3),
        "feature_count": feature_count,
        "rpi": {k: v for k, v in meta.items() if k != "test_bar_ids"},
        "note": (
            "Hosted TabPFNRel(model='client'), n_trials=0, DFS depth 4, hard-pool context, "
            "4-table RPI star schema with at_timestamp cutoff; raw probabilities saved only "
            "in predictions_test.csv, not in metrics.json."
        ),
    }
    return proba, info
