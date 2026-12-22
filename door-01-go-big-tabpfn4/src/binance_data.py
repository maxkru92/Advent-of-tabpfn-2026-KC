#!/usr/bin/env python3
"""Binance Vision Spot 1m kline download, SHA-256 verification and gap report.

Monthly zip files are fetched from ``data.binance.vision`` together with their
``.CHECKSUM`` sidecar, verified by SHA-256, parsed into OHLCV + taker columns,
deduplicated on open time and checked for minute gaps. Raw zips stay local
under ``data/raw_binance`` (gitignored); the committed manifest records URLs,
hashes, row counts, gap report and the CC BY-NC-SA 4.0 licence.
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

try:
    from . import config
except ImportError:  # direct script execution
    import config  # type: ignore

KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades",
    "taker_buy_base",
    "taker_buy_quote",
    "ignore",
]
NUMERIC_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades",
    "taker_buy_base",
    "taker_buy_quote",
]


def month_list(start: str = config.START_MONTH, end: str = config.END_MONTH) -> List[str]:
    """Inclusive list of YYYY-MM strings."""
    start_ts = pd.Period(start, freq="M")
    end_ts = pd.Period(end, freq="M")
    if end_ts < start_ts:
        raise ValueError("end month must be >= start month")
    return [str(p) for p in pd.period_range(start_ts, end_ts, freq="M")]


def kline_urls(symbol: str, month: str, base: str = config.BINANCE_BASE) -> Tuple[str, str]:
    name = "%s-1m-%s.zip" % (symbol, month)
    url = "%s/%s/1m/%s" % (base, symbol, name)
    return url, url + ".CHECKSUM"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_checksum(text: str) -> Tuple[str, Optional[str]]:
    """Return (sha256, filename) from a Binance .CHECKSUM file."""
    first = text.strip().splitlines()[0].strip()
    parts = first.split()
    if not parts or len(parts[0]) != 64:
        raise ValueError("invalid CHECKSUM content")
    filename = parts[1] if len(parts) > 1 else None
    return parts[0].lower(), filename


def _download(url: str, dest: Path, session: Optional[requests.Session] = None, timeout: int = 120) -> None:
    if dest.is_file() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    getter = (session or requests).get
    response = getter(url, timeout=timeout, stream=True)
    if response.status_code != 200:
        raise RuntimeError("download failed (%s): %s" % (response.status_code, url))
    tmp = dest.with_name(dest.name + ".part")
    with tmp.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=1 << 20):
            if chunk:
                handle.write(chunk)
    tmp.replace(dest)


def download_month(
    symbol: str,
    month: str,
    raw_dir: Path = config.RAW_DIR,
    session: Optional[requests.Session] = None,
    base: str = config.BINANCE_BASE,
    timeout: int = 120,
) -> Dict[str, Any]:
    """Download one monthly zip + CHECKSUM and verify the SHA-256."""
    url, checksum_url = kline_urls(symbol, month, base)
    symbol_dir = Path(raw_dir) / symbol
    zip_path = symbol_dir / ("%s-1m-%s.zip" % (symbol, month))
    checksum_path = symbol_dir / (zip_path.name + ".CHECKSUM")
    _download(url, zip_path, session=session, timeout=timeout)
    _download(checksum_url, checksum_path, session=session, timeout=timeout)
    expected, listed_name = parse_checksum(checksum_path.read_text(encoding="utf-8"))
    if listed_name is not None and listed_name != zip_path.name:
        raise RuntimeError("CHECKSUM filename mismatch for %s: %s" % (zip_path.name, listed_name))
    actual = sha256_file(zip_path)
    if actual != expected:
        raise RuntimeError("SHA-256 mismatch for %s: expected %s got %s" % (zip_path.name, expected, actual))
    return {
        "symbol": symbol,
        "month": month,
        "kline_url": url,
        "checksum_url": checksum_url,
        "zip_file": "%s/%s" % (symbol, zip_path.name),
        "sha256": actual,
        "sha256_verified": True,
        "zip_bytes": int(zip_path.stat().st_size),
    }


def _read_zip_csv(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if n.endswith(".csv")]
        if len(names) != 1:
            raise RuntimeError("expected one CSV in %s, got %r" % (path.name, names))
        with archive.open(names[0]) as handle:
            raw = handle.read()
    first_line = raw.split(b"\n", 1)[0].decode("utf-8", errors="replace").lower()
    has_header = "open_time" in first_line
    if has_header:
        frame = pd.read_csv(io.BytesIO(raw), header=0, dtype="float64")
        frame = frame.rename(
            columns={
                "count": "trades",
                "taker_buy_volume": "taker_buy_base",
                "taker_buy_quote_volume": "taker_buy_quote",
                "ignore": "ignore",
            }
        )
    else:
        frame = pd.read_csv(
            io.BytesIO(raw),
            header=None,
            names=KLINE_COLUMNS,
                    dtype={k: "float64" for k in NUMERIC_COLUMNS if k != "ignore"},
    )
    missing = [c for c in NUMERIC_COLUMNS if c not in frame.columns]
    if missing:
        raise RuntimeError("%s is missing columns %s" % (path.name, missing))
    return frame


def parse_kline_zip(path: Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Parse one monthly zip into clean rows with millisecond open times."""
    frame = _read_zip_csv(Path(path))
    rows_raw = int(len(frame))
    sample_ts = float(frame["open_time"].dropna().iloc[0]) if len(frame) else 0.0
    unit = "us" if sample_ts > 1e14 else "ms"
    if unit == "us":
        frame["open_time"] = frame["open_time"] / 1000.0
        frame["close_time"] = frame["close_time"] / 1000.0
    frame["open_time"] = frame["open_time"].round().astype("int64")
    frame["close_time"] = frame["close_time"].round().astype("int64")
    frame = frame.drop(columns=[c for c in ["ignore"] if c in frame.columns])
    # Sanity: if mixed units slipped in, normalise the remaining microsecond rows.
    if unit == "ms" and len(frame) and float(frame["open_time"].max()) > 1e14:
        huge = frame["open_time"] > 1e14
        frame.loc[huge, "open_time"] = frame.loc[huge, "open_time"] // 1000
        frame.loc[huge, "close_time"] = frame.loc[huge, "close_time"] // 1000
        unit = "mixed_us"
    before = int(len(frame))
    frame = frame.sort_values("open_time", kind="mergesort")
    frame = frame.drop_duplicates(subset=["open_time"], keep="last").reset_index(drop=True)
    duplicates = before - int(len(frame))
    keep = ["open_time", "open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_base", "taker_buy_quote"]
    frame = frame[keep]
    month = pd.to_datetime(frame["open_time"].iloc[0], unit="ms", utc=True).strftime("%Y-%m")
    frame["month"] = month
    meta = {
        "rows_raw": rows_raw,
        "rows_deduped": int(len(frame)),
        "duplicates": int(duplicates),
        "timestamp_unit": unit,
        "first_open_time_ms": int(frame["open_time"].iloc[0]),
        "last_open_time_ms": int(frame["open_time"].iloc[-1]),
    }
    return frame, meta


def download_all(symbols: Iterable[str], months: Iterable[str], raw_dir: Path = config.RAW_DIR, workers: int = 8) -> List[Dict[str, Any]]:
    """Download and verify all symbol-months in parallel."""
    tasks = [(s, m) for s in symbols for m in months]
    results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(download_month, s, m, raw_dir): (s, m) for s, m in tasks}
        for fut in as_completed(futures):
            results.append(fut.result())
    results.sort(key=lambda row: (row["symbol"], row["month"]))
    return results


def load_symbol_klines(symbol: str, months: Iterable[str], raw_dir: Path = config.RAW_DIR) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Parse every verified monthly zip for a symbol; return rows + per-month meta."""
    frames: List[pd.DataFrame] = []
    month_meta: Dict[str, Dict[str, Any]] = {}
    symbol_dir = Path(raw_dir) / symbol
    for month in months:
        zip_path = symbol_dir / ("%s-1m-%s.zip" % (symbol, month))
        if not zip_path.is_file():
            raise FileNotFoundError("missing verified monthly zip: %s" % zip_path)
        frame, meta = parse_kline_zip(zip_path)
        frames.append(frame)
        month_meta[month] = meta
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values("open_time", kind="mergesort")
    before = int(len(combined))
    combined = combined.drop_duplicates(subset=["open_time"], keep="last").reset_index(drop=True)
    dup_total = before - int(len(combined))
    return combined, {"months": month_meta, "rows_raw": int(sum(m["rows_raw"] for m in month_meta.values())), "rows_deduped": int(len(combined)), "duplicates": int(dup_total)}


def gap_report(open_time_ms: np.ndarray) -> Dict[str, Any]:
    """Minute-gap report on a deduplicated, sorted open_time array (ms)."""
    times = np.asarray(open_time_ms, dtype=np.int64)
    if times.size == 0:
        return {"rows": 0, "expected_minutes": 0, "missing_minutes": 0, "gaps": [], "duplicate_rows_removed": 0}
    expected = int((times[-1] - times[0]) // 60_000) + 1
    diffs = np.diff(times) // 60_000
    gap_idx = np.where(diffs > 1)[0]
    gaps: List[Dict[str, Any]] = []
    missing = 0
    for idx in gap_idx:
        count = int(diffs[idx] - 1)
        missing += count
        gaps.append(
            {
                "after_utc": pd.to_datetime(int(times[idx]), unit="ms", utc=True).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "before_utc": pd.to_datetime(int(times[idx + 1]), unit="ms", utc=True).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "missing_minutes": count,
            }
        )
    n = int(times.size)
    return {
        "rows": n,
        "first_utc": pd.to_datetime(int(times[0]), unit="ms", utc=True).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "last_utc": pd.to_datetime(int(times[-1]), unit="ms", utc=True).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "expected_minutes": expected,
        "missing_minutes": int(missing),
        "missing_fraction": round(float(missing) / float(expected), 8) if expected else 0.0,
        "gap_count": int(len(gaps)),
        "gaps": gaps,
        "max_gap_minutes": int(max((g["missing_minutes"] for g in gaps), default=0)),
    }


def binance_manifest_entry(symbol: str, download_rows: List[Dict[str, Any]], parse_meta: Dict[str, Any], gaps: Dict[str, Any]) -> Dict[str, Any]:
    by_symbol = [row for row in download_rows if row["symbol"] == symbol]
    months = []
    for row in by_symbol:
        meta = parse_meta["months"].get(row["month"], {})
        months.append(
            {
                "month": row["month"],
                "kline_url": row["kline_url"],
                "checksum_url": row["checksum_url"],
                "sha256": row["sha256"],
                "sha256_verified": bool(row["sha256_verified"]),
                "zip_bytes": int(row["zip_bytes"]),
                "rows_raw": int(meta.get("rows_raw", 0)),
                "rows_deduped": int(meta.get("rows_deduped", 0)),
                "duplicates_removed": int(meta.get("duplicates", 0)),
                "timestamp_unit": meta.get("timestamp_unit", "unknown"),
            }
        )
    return {
        "symbol": symbol,
        "source": "Binance Vision Spot monthly klines",
        "licence": config.BINANCE_LICENCE,
        "attribution": config.BINANCE_ATTRIBUTION,
        "commercial_use": "non-commercial only; no Binance endorsement or logo",
        "months_requested": len(by_symbol),
        "months": months,
        "rows_raw": int(parse_meta["rows_raw"]),
        "rows_deduped": int(parse_meta["rows_deduped"]),
        "duplicates_removed": int(parse_meta["duplicates"]),
        "gap_report": gaps,
    }


def write_manifest(path: Path, manifest: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
