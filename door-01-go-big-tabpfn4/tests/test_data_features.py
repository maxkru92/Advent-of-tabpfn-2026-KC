"""Tests for Binance Vision download/verify, parsing, features, target and splits."""
from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _make_zip(path: Path, rows, *, header: bool = False) -> Path:
    lines = []
    if header:
        lines.append(
            "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore"
        )
    for row in rows:
        lines.append(",".join(str(v) for v in row))
    csv_bytes = ("\n".join(lines) + "\n").encode("utf-8")
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(path.stem + ".csv", csv_bytes)
    return path


def _row(ts_ms: int, close: float, volume: float = 10.0, taker: float = 6.0, unit_us: bool = False) -> list:
    mult = 1000 if unit_us else 1
    return [
        ts_ms * mult,
        close - 0.5,
        close + 1.0,
        close - 1.0,
        close,
        volume,
        (ts_ms + 59_999) * mult,
        volume * close,
        100,
        taker,
        taker * close,
        0,
    ]


def _synthetic_klines(n_minutes: int = 400, start: str = "2026-01-01") -> pd.DataFrame:
    rng = np.random.default_rng(7)
    start_ms = int(pd.Timestamp(start, tz="UTC").value // 1_000_000)
    close = 100.0 + np.cumsum(rng.normal(0, 0.2, size=n_minutes))
    rows = []
    for i in range(n_minutes):
        ts = start_ms + i * 60_000
        c = float(close[i])
        volume = float(max(1.0, 20.0 + rng.normal(0, 3.0)))
        taker = float(volume * rng.uniform(0.3, 0.7))
        rows.append(
            {
                "open_time": ts,
                "open": c - 0.1,
                "high": c + 0.5,
                "low": c - 0.5,
                "close": c,
                "volume": volume,
                "close_time": ts + 59_999,
                "quote_volume": volume * c,
                "trades": float(50 + rng.integers(0, 20)),
                "taker_buy_base": taker,
                "taker_buy_quote": taker * c,
            }
        )
    return pd.DataFrame(rows)


def test_month_plan_covers_2024_01_to_2026_11(binance_module):
    months = binance_module.month_list()
    assert len(months) == 35
    assert months[0] == "2024-01"
    assert months[-1] == "2026-11"
    url, checksum = binance_module.kline_urls("BTCUSDT", "2025-01")
    assert url.endswith("/BTCUSDT/1m/BTCUSDT-1m-2025-01.zip")
    assert checksum == url + ".CHECKSUM"


def test_parse_checksum_and_sha256(binance_module, tmp_path):
    payload = b"hello binance"
    path = tmp_path / "x.zip"
    path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    assert binance_module.sha256_file(path) == digest
    sha, name = binance_module.parse_checksum("%s  x.zip\n" % digest.upper())
    assert sha == digest
    assert name == "x.zip"
    with pytest.raises(ValueError):
        binance_module.parse_checksum("not-a-checksum")


def test_parse_microsecond_timestamps_and_dedupe(binance_module, tmp_path):
    base_ms = int(pd.Timestamp("2025-01-01", tz="UTC").value // 1_000_000)
    rows = [
        _row(base_ms, 100.0, unit_us=True),
        _row(base_ms, 101.0, unit_us=True),  # duplicate open_time, later row wins
        _row(base_ms + 60_000, 102.0, unit_us=True),
    ]
    zip_path = _make_zip(tmp_path / "BTCUSDT-1m-2025-01.zip", rows)
    frame, meta = binance_module.parse_kline_zip(zip_path)
    assert meta["timestamp_unit"] == "us"
    assert meta["rows_raw"] == 3
    assert meta["rows_deduped"] == 2
    assert meta["duplicates"] == 1
    assert frame["open_time"].iloc[0] == base_ms  # converted to milliseconds
    assert frame["close"].iloc[0] == 101.0
    assert frame["month"].iloc[0] == "2025-01"


def test_parse_csv_with_header(binance_module, tmp_path):
    base_ms = int(pd.Timestamp("2026-03-01", tz="UTC").value // 1_000_000)
    rows = [_row(base_ms, 100.0), _row(base_ms + 60_000, 101.0)]
    zip_path = _make_zip(tmp_path / "ETHUSDT-1m-2026-03.zip", rows, header=True)
    frame, meta = binance_module.parse_kline_zip(zip_path)
    assert meta["rows_deduped"] == 2
    assert list(frame["close"]) == [100.0, 101.0]


def test_gap_report_counts_missing_minutes(binance_module):
    base_ms = int(pd.Timestamp("2025-06-01", tz="UTC").value // 1_000_000)
    times = np.array([base_ms, base_ms + 60_000, base_ms + 180_000, base_ms + 240_000], dtype=np.int64)
    report = binance_module.gap_report(times)
    assert report["rows"] == 4
    assert report["expected_minutes"] == 5
    assert report["missing_minutes"] == 1
    assert report["gap_count"] == 1
    assert report["max_gap_minutes"] == 1
    assert report["gaps"][0]["missing_minutes"] == 1


def test_24_pit_feature_names_and_no_retail_indicators(features_module, config_module):
    names = list(features_module.config.FEATURE_COLUMNS)
    assert len(names) == 24
    assert names == list(config_module.FEATURE_COLUMNS)
    lowered = " ".join(names).lower()
    for banned in ("rsi", "sma", "ema", "macd"):
        assert banned not in lowered
    for required in ("ret_1m", "rv_5m", "range_pct", "close_loc", "log_volume", "log_quote_volume", "log_trades", "volume_z_60", "taker_buy_ratio", "taker_imbalance", "tod_sin", "tod_cos", "dow_sin", "dow_cos"):
        assert required in names


def test_target_definition_and_warmup_tail_purge(features_module, config_module):
    klines = _synthetic_klines(400)
    dataset, report = features_module.build_symbol_dataset(klines, "BTCUSDT")
    assert report["warmup_bars"] == 120
    assert report["tail_purge_bars"] == 15
    assert report["rows_cleaned"] == 400 - 120 - 15
    assert report["split"]["embargo_rows_removed"] == 30
    assert len(dataset) == report["rows_cleaned"] - 30
    assert list(dataset.columns) == ["ts_utc", "symbol"] + list(config_module.FEATURE_COLUMNS) + ["target", "split"]
    assert dataset["target"].isin([0, 1]).all()
    # Spot-check target against the original grid.
    grid = features_module.to_minute_grid(klines)
    t0 = dataset["ts_utc"].iloc[10]
    pos = int(np.where(grid.index == t0)[0][0])
    expected = int(grid["close"].iloc[pos + 15] > grid["close"].iloc[pos])
    assert int(dataset["target"].iloc[10]) == expected


def test_features_are_point_in_time(features_module):
    klines = _synthetic_klines(360)
    grid = features_module.to_minute_grid(klines)
    base = features_module.compute_features(grid)
    perturbed = klines.copy()
    cut = 300
    perturbed.loc[cut:, ["open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy_base"]] *= 3.0
    grid2 = features_module.to_minute_grid(perturbed)
    changed = features_module.compute_features(grid2)
    before = base.iloc[:cut]
    before_changed = changed.iloc[:cut]
    pd.testing.assert_frame_equal(before, before_changed)


def test_splits_chronological_and_embargo_both_boundaries(features_module, metrics_module):
    klines = _synthetic_klines(600)
    dataset, report = features_module.build_symbol_dataset(klines, "BTCUSDT")
    splits = report["split"]
    assert splits["embargo_bars"] == 15
    assert splits["embargo_rows_removed"] == 30
    assert splits["counts_before_embargo"]["train"] - splits["counts_after_embargo"]["train"] == 15
    assert splits["counts_before_embargo"]["validation"] - splits["counts_after_embargo"]["validation"] == 15
    checks = metrics_module.verify_no_boundary_leakage(dataset)
    assert checks["train_validation"]["ok"] is True
    assert checks["validation_test"]["ok"] is True
    assert dataset["ts_utc"].is_monotonic_increasing


def test_missing_bar_blocks_feature_lookahead_and_target(features_module):
    klines = _synthetic_klines(400)
    ts_drop = klines["open_time"].iloc[200]
    gapped = klines[klines["open_time"] != ts_drop].reset_index(drop=True)
    dataset, report = features_module.build_symbol_dataset(gapped, "BTCUSDT")
    dropped_ts = pd.to_datetime(ts_drop, unit="ms", utc=True)
    assert dropped_ts not in set(dataset["ts_utc"])
    # Rows whose 15-bar forward window crosses the gap are removed.
    assert report["rows_dropped_no_target"] >= 15
