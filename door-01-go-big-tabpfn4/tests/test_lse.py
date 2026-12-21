"""Tests for the optional LSE arm: code-only fetch, RTH label rule, no-key skip."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


def _session_bars(day: str, start_et: str = "09:30", minutes: int = 390) -> pd.DataFrame:
    """Synthetic 1-minute RTH bars for one NY session (prices only)."""
    start = pd.Timestamp("%s %s" % (day, start_et), tz="America/New_York").tz_convert("UTC")
    base_ms = int(start.value // 1_000_000)
    rng = np.random.default_rng(int(day.replace("-", "")) % 100000)
    closes = 100.0 + np.cumsum(rng.normal(0, 0.2, size=minutes))
    rows = []
    for i in range(minutes):
        c = float(closes[i])
        rows.append(
            {
                "open_time": base_ms + i * 60_000,
                "open": c - 0.1,
                "high": c + 0.5,
                "low": c - 0.5,
                "close": c,
                "volume": 1000.0 + float(i),
                "quote_volume": np.nan,
                "trades": float(100 + i),
                "taker_buy_base": np.nan,
            }
        )
    return pd.DataFrame(rows)


def _synthetic_sessions(days=None) -> pd.DataFrame:
    days = days or ["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09"]
    return pd.concat([_session_bars(d) for d in days], ignore_index=True)


def test_lse_rth_label_rule_drops_last_15_bars_per_session(lse_module, config_module):
    bars = _synthetic_sessions()
    dataset, report = lse_module.build_lse_dataset(bars, "SPY")
    assert "RTH" in report["rth_label_rule"]
    assert report["sessions"] == 5
    # Every kept row sits inside RTH and has a same-session 15-minute forward label.
    et = dataset["ts_utc"].dt.tz_convert("America/New_York")
    minute = et.dt.hour * 60 + et.dt.minute
    assert ((minute >= 570) & (minute < 960)).all()
    # After the 120-bar warm-up, the final 15 bars of each session have no label
    # and must not appear in the cleaned rows (checked per NY session).
    per_session = et.dt.strftime("%Y-%m-%d").value_counts().sort_index()
    for day, count in per_session.items():
        full_day = len(bars) // 5
        # 120-bar warm-up and embargo rows can only reduce the count further.
        assert count <= full_day - 15
    # No bar from the last 15 minutes of any session survives.
    last_15 = et.dt.strftime("%Y-%m-%d") + " " + minute.astype(str)
    for day in per_session.index:
        assert not any((minute[et.dt.strftime("%Y-%m-%d") == day] >= 945).tolist())


def test_lse_no_cross_session_labels(lse_module):
    bars = _synthetic_sessions(["2026-01-05", "2026-01-06"])
    grid = lse_module.features.to_minute_grid(bars)
    dataset, report = lse_module.build_lse_dataset(bars, "ES")
    # Count rows that remain in the last 15 RTH minutes of either session: zero.
    et = dataset["ts_utc"].dt.tz_convert("America/New_York")
    minute = et.dt.hour * 60 + et.dt.minute
    assert not ((minute >= 945) & (minute < 960)).any()
    # The last RTH bar of session 1 (15:59 ET) is never labelled with session 2 prices.
    assert len(dataset) > 0
    assert report["label_window_is_intra_session"] is True


def test_lse_missing_columns_become_nan_features(lse_module):
    bars = _synthetic_sessions()
    dataset, report = lse_module.build_lse_dataset(bars, "SPY")
    for column in ("taker_buy_ratio", "taker_buy_ratio_15m", "taker_imbalance", "taker_imbalance_15m", "log_quote_volume"):
        assert column in dataset.columns
        assert report["feature_nan_fraction"][column] == 1.0


def test_lse_skips_cleanly_without_key(lse_module, tmp_path, monkeypatch):
    monkeypatch.delenv("LSE_API_KEY", raising=False)
    monkeypatch.delenv("LSE_KEY", raising=False)
    # Also make the repo-root .env invisible to the key loader.
    monkeypatch.setattr(lse_module, "get_lse_key", lambda: None)
    payload = lse_module.run_lse_benchmark(results_dir=tmp_path, key_value=None, quiet=True)
    assert payload["status"] == "skipped_no_key"
    assert payload["credit"] == "Data: London Strategic Edge"
    saved = json.loads((tmp_path / "lse_results.json").read_text(encoding="utf-8"))
    assert saved["status"] == "skipped_no_key"
    assert not (tmp_path / "lse_data.csv").exists()


def test_lse_parse_csv_and_fetch_uses_header_key(lse_module, monkeypatch):
    csv_text = (
        '"time","open","high","low","close","volume","trades"\n'
        '"2026-01-05 14:30:00",100,101,99,100.5,1200,250\n'
        '"2026-01-05 14:31:00",100.5,101,100,100.8,1300,260\n'
    )
    parsed = lse_module.parse_lse_csv(csv_text)
    assert len(parsed) == 2
    assert parsed["open_time"].iloc[0] == int(pd.Timestamp("2026-01-05 14:30:00", tz="UTC").value // 1_000_000)
    assert "quote_volume" in parsed.columns and parsed["quote_volume"].isna().all()

    captured = {}

    class FakeSession:
        def get(self, url, params=None, headers=None, timeout=60):
            captured["url"] = url
            captured["params"] = params
            captured["headers"] = headers
            return SimpleNamespace(status_code=200, content=csv_text.encode("utf-8"), headers={})

    frame = lse_module.fetch_lse_export(
        "us_stocks", "SPY", "2026-01-05", "2026-01-06", "fake-key-value", session=FakeSession()
    )
    assert len(frame) == 2
    assert captured["url"].endswith("/v3/export")
    assert captured["headers"]["X-API-Key"] == "fake-key-value"
    assert "key" not in captured["params"]
    assert captured["params"]["timeframe"] == "1m"


def test_lse_month_windows_cover_range(lse_module):
    windows = lse_module._month_windows("2024-01-15", "2024-03-10")
    assert windows[0][0] == "2024-01-15"
    assert windows[-1][1] == "2024-03-11"
    assert len(windows) == 3
