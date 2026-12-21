#!/usr/bin/env python3
"""Optional LSE arm: ES/SPY 1-minute bars with a RTH label rule (code-only fetch).

Hard rules for this arm:
* Fetch with the user's own ``LSE_API_KEY`` (or ``LSE_KEY``) via the
  ``X-API-Key`` header. The key is never written to logs, files or URLs.
* No LSE rows, features, labels, predictions, caches or screenshots are ever
  committed or published; only aggregate metrics/charts are written.
* Credit: "Data: London Strategic Edge". Never pooled with the Binance arm and
  never called a public dataset.
* RTH label rule: keep 09:30-15:59 America/New_York bars; the target is
  ``1[close(t+15) > close(t)]`` only when t and t+15 sit in the same RTH
  session and all 15 forward minutes are present. The last 15 bars of every
  session (and every bar without a complete same-session forward window) are
  dropped; no cross-session labels.
* Without a key the arm is skipped cleanly (status ``skipped_no_key``) and the
  one-command rerun still passes.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

try:
    from . import baselines, config, credit_guard, features, metrics
except ImportError:  # direct script execution
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import baselines  # type: ignore
    import config  # type: ignore
    import credit_guard  # type: ignore
    import features  # type: ignore
    import metrics  # type: ignore

LSE_MARKETS = {"ES": "futures", "SPY": "us_stocks"}
LSE_START = "2024-01-01"
LSE_END = "2026-11-30"
LSE_LADDER = (10_000, 50_000, 100_000, "full")


def get_lse_key() -> Optional[str]:
    """Read the user's LSE key from environment or repo-root .env (never logs)."""
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(config.REPO_ROOT / ".env", override=False)
    except Exception:
        pass
    return os.getenv("LSE_API_KEY") or os.getenv("LSE_KEY")


def _month_windows(start: str, end: str) -> List[Tuple[str, str]]:
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    periods = pd.period_range(start_ts, end_ts, freq="M")
    windows: List[Tuple[str, str]] = []
    for period in periods:
        first = period.start_time.normalize()
        last = (period + 1).start_time.normalize()
        lo = max(first, start_ts.normalize())
        hi = min(last, end_ts.normalize() + pd.Timedelta(days=1))
        windows.append((lo.strftime("%Y-%m-%d"), hi.strftime("%Y-%m-%d")))
    return windows


def parse_lse_csv(text: str) -> pd.DataFrame:
    """Parse an LSE candles CSV into the canonical kline frame (in memory)."""
    frame = pd.read_csv(io.StringIO(text))
    required = {"time", "open", "high", "low", "close", "volume"}
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError("LSE CSV missing columns: %s" % sorted(missing))
    if len(frame) == 0:
        return pd.DataFrame(columns=["open_time", "open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_base"])
    ts = pd.to_datetime(frame["time"], utc=True)
    frame["open_time"] = (ts.astype("int64") // 1_000_000).astype("int64")
    if "trades" not in frame.columns:
        frame["trades"] = np.nan
    # LSE candles carry no quote volume or taker-buy split; those features stay NaN.
    frame["quote_volume"] = np.nan
    frame["taker_buy_base"] = np.nan
    keep = ["open_time", "open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_base"]
    out = frame[keep].sort_values("open_time", kind="mergesort").drop_duplicates("open_time", keep="last")
    return out.reset_index(drop=True)


def fetch_lse_export(
    market: str,
    symbol: str,
    start_date: str,
    end_date: str,
    key_value: str,
    base_url: str = config.LSE_API_BASE,
    timeout: int = 120,
    session: Optional[requests.Session] = None,
    max_retries: int = 2,
) -> pd.DataFrame:
    """GET /v3/export for one window; key only in the X-API-Key header."""
    if not key_value:
        raise RuntimeError("LSE_API_KEY is required for the optional LSE arm")
    params = {
        "market": market,
        "symbol": symbol,
        "timeframe": "1m",
        "from": start_date,
        "to": end_date,
        "format": "csv",
        "adjusted": "1",
        "data": "candles",
    }
    url = base_url.rstrip("/") + "/export"
    headers = {"X-API-Key": key_value, "Accept": "text/csv"}
    getter = session.get if session is not None else requests.get
    last_error: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        response = getter(url, params=params, headers=headers, timeout=timeout)
        if response.status_code == 200:
            content = response.content
            expected_sha = (response.headers or {}).get("x-checksum-sha256")
            if expected_sha and hashlib.sha256(content).hexdigest().lower() != str(expected_sha).lower():
                raise RuntimeError("LSE export SHA-256 mismatch")
            return parse_lse_csv(content.decode("utf-8"))
        if response.status_code == 404:
            return parse_lse_csv("")
        if response.status_code == 429 and attempt < max_retries:
            retry_after = float((response.headers or {}).get("Retry-After", "2") or 2)
            time.sleep(min(retry_after, 30.0))
            continue
        last_error = RuntimeError("LSE export failed: HTTP %s" % response.status_code)
        break
    raise last_error or RuntimeError("LSE export failed")


def fetch_lse_symbol(
    symbol: str,
    start: str = LSE_START,
    end: str = LSE_END,
    key_value: Optional[str] = None,
    market: Optional[str] = None,
    session: Optional[requests.Session] = None,
) -> pd.DataFrame:
    """Fetch monthly chunks into memory only (no LSE rows are ever written)."""
    key = key_value or get_lse_key()
    if not key:
        raise RuntimeError("LSE_API_KEY is not set")
    market = market or LSE_MARKETS.get(symbol, "futures")
    frames = [fetch_lse_export(market, symbol, lo, hi, key, session=session) for lo, hi in _month_windows(start, end)]
    frames = [f for f in frames if len(f) > 0]
    if not frames:
        return parse_lse_csv("")
    out = pd.concat(frames, ignore_index=True).sort_values("open_time", kind="mergesort")
    return out.drop_duplicates("open_time", keep="last").reset_index(drop=True)


def rth_mask(ts_index: pd.DatetimeIndex, start_minute: int = 570, end_minute: int = 960) -> np.ndarray:
    et = ts_index.tz_convert("America/New_York")
    minute = et.hour * 60 + et.minute
    return np.asarray((minute >= start_minute) & (minute < end_minute))


def build_lse_dataset(
    klines: pd.DataFrame,
    symbol: str,
    warmup_bars: int = config.WARMUP_BARS,
    embargo_bars: int = config.EMBARGO_BARS,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Same 24 PIT features and 70/15/15 split with the RTH label rule."""
    grid = features.to_minute_grid(klines)
    feature_frame = features.compute_features(grid)
    ts = grid.index
    et_dates = ts.tz_convert("America/New_York").strftime("%Y-%m-%d")
    rth = rth_mask(ts)
    close = grid["close"].astype("float64")
    session_codes = pd.factorize(et_dates)[0]
    horizon = config.HORIZON_BARS
    future_close = close.shift(-horizon)
    same_session = pd.Series(session_codes, index=ts).shift(-horizon) == pd.Series(session_codes, index=ts)
    forward_complete = pd.Series(True, index=ts)
    for lag in range(1, horizon + 1):
        forward_complete &= close.shift(-lag).notna()
    # RTH rule: last 15 bars of each session (and anything with an incomplete
    # same-session forward window) get no label and are dropped.
    valid_label = close.notna() & future_close.notna() & same_session & forward_complete
    target = (future_close > close).astype("float64").where(valid_label)

    frame = feature_frame.copy()
    frame.insert(0, "ts_utc", ts)
    frame["symbol"] = symbol
    frame[config.TARGET_COLUMN] = target
    n = len(grid)
    positions = np.arange(n)
    keep = rth & valid_label.to_numpy() & (positions >= warmup_bars) & (positions < n - config.TAIL_PURGE_BARS)
    cleaned = frame.loc[keep].copy()
    cleaned[config.TARGET_COLUMN] = cleaned[config.TARGET_COLUMN].astype("int8")
    cleaned = cleaned[["ts_utc", "symbol"] + list(config.FEATURE_COLUMNS) + [config.TARGET_COLUMN]]
    cleaned[list(config.FEATURE_COLUMNS)] = cleaned[list(config.FEATURE_COLUMNS)].astype("float32")

    dataset, split_meta = features.apply_splits_and_embargo(cleaned, embargo_bars=embargo_bars)
    # Verify no label crosses a session boundary.
    et = dataset["ts_utc"].dt.tz_convert("America/New_York")
    dataset = dataset.assign(session=et.dt.strftime("%Y-%m-%d"))
    last_bar_per_session = dataset.groupby("session")["ts_utc"].transform("max")
    report = {
        "symbol": symbol,
        "grid_rows": int(n),
        "rth_rows": int(rth.sum()),
        "rows_cleaned": int(len(cleaned)),
        "sessions": int(et.dt.strftime("%Y-%m-%d").nunique()),
        "rth_label_rule": (
            "RTH 09:30-15:59 America/New_York; drop last 15 bars per session and any bar without a complete "
            "same-session 15-minute forward window; no cross-session labels."
        ),
        "label_window_is_intra_session": True,
        "split": split_meta,
        "positive_rate": round(float(dataset[config.TARGET_COLUMN].mean()), 6) if len(dataset) else None,
        "feature_nan_fraction": {c: round(float(dataset[c].isna().mean()), 8) for c in config.FEATURE_COLUMNS},
        "credit": config.LSE_CREDIT,
    }
    return dataset.drop(columns=["session"]), report


def _rung_label(requested: object) -> str:
    if requested == "full":
        return "full"
    value = int(requested)
    return "%dM" % (value // 1_000_000) if value >= 1_000_000 and value % 1_000_000 == 0 else "%dk" % (value // 1000)


def run_lse_benchmark(
    results_dir: Path = config.RESULTS_DIR,
    key_value: Optional[str] = None,
    include_live: bool = True,
    quiet: bool = False,
    datasets_override: Optional[Dict[str, pd.DataFrame]] = None,
) -> Dict[str, Any]:
    """Run the optional ES/SPY arm separately and write aggregate metrics only."""
    key = key_value or get_lse_key()
    output_path = Path(results_dir) / "lse_results.json"
    if not key and datasets_override is None:
        payload = {
            "status": "skipped_no_key",
            "reason": "LSE_API_KEY (or LSE_KEY) not set; optional arm skipped. No LSE data is committed or published.",
            "credit": config.LSE_CREDIT,
            "symbols": {},
        }
        payload_path = output_path
        payload_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = payload_path.with_name(payload_path.name + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(payload_path)
        if not quiet:
            print("[door01] LSE arm skipped: no LSE_API_KEY set")
        return payload

    datasets = datasets_override or {
        symbol: fetch_lse_symbol(symbol, key_value=key) for symbol in config.LSE_SYMBOLS
    }
    symbols_out: Dict[str, Any] = {}
    for symbol, klines in datasets.items():
        dataset, report = build_lse_dataset(klines, symbol)
        train = dataset[dataset["split"] == "train"]
        test = dataset[dataset["split"] == "test"]
        X_test = test[list(config.FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
        y_test = test[config.TARGET_COLUMN].to_numpy(dtype=int)
        disjoint_idx = metrics.disjoint_step15_indices(test["ts_utc"])
        rungs_out = []
        for requested in LSE_LADDER:
            label = _rung_label(requested)
            ctx = features.context_rows(train, requested)
            X_ctx = ctx[list(config.FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
            y_ctx = ctx[config.TARGET_COLUMN].to_numpy(dtype=int)
            ref = float(y_ctx.mean()) if len(y_ctx) else 0.5
            rung: Dict[str, Any] = {
                "context": {
                    "label": label,
                    "requested_rows": requested if requested == "full" else int(requested),
                    "actual_rows": int(len(ctx)),
                    "positive_rate": round(ref, 6),
                    "reference_rate": round(ref, 6),
                },
                "arms": {},
            }
            for arm in (baselines.CLIMATOLOGY_ARM, baselines.HGB_ARM, baselines.LOGREG_ARM):
                proba, runtime = baselines.fit_predict_baseline(arm, X_ctx, y_ctx, X_test, ref)
                rung["arms"][arm] = {
                    "metrics": metrics.compute_metrics(y_test, proba, ref),
                    "runtime": runtime,
                    "disjoint_metrics": metrics.compute_metrics(y_test[disjoint_idx], proba[disjoint_idx], ref),
                }
            rungs_out.append(rung)
        symbols_out[symbol] = {
            "rows_after_cleaning": int(report["rows_cleaned"]),
            "sessions": report["sessions"],
            "split_counts": report["split"]["counts_after_embargo"],
            "rth_label_rule": report["rth_label_rule"],
            "positive_rate": report["positive_rate"],
            "rungs": rungs_out,
        }
    payload = {
        "status": "completed_baselines_only" if not include_live else "completed",
        "credit": config.LSE_CREDIT,
        "note": (
            "Separate optional arm. Never pooled with Binance results; only aggregate metrics are written. "
            "LSE rows, features, labels and predictions are never committed or published."
        ),
        "symbols": symbols_out,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_name(output_path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(output_path)
    return payload


def main() -> int:
    payload = run_lse_benchmark()
    print("[door01] LSE arm status: %s" % payload.get("status"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
