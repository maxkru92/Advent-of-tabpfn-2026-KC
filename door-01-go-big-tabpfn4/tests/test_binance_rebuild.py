import json, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from prepare_binance import FEATURES, build_features, split, months

def synth(n=2000):
    ts = pd.date_range("2026-01-01", periods=n, freq="min", tz="UTC")
    close = 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 1e-4, n)))
    return pd.DataFrame({"open_time": 1767225600000 + np.arange(n) * 60000, "open": close,
        "high": close * 1.001, "low": close * 0.999, "close": close,
        "volume": 10.0 + np.arange(n) % 7, "close_time": 0, "quote_volume": 1000.0, "trades": 100,
        "taker_buy_base": 5.0 + np.arange(n) % 3, "taker_buy_quote": 500.0, "ignore": 0})

def test_months():
    assert list(months("2024-11", "2025-02")) == ["2024-11", "2024-12", "2025-01", "2025-02"]

def test_features_pit_and_target():
    f = build_features(synth())
    assert list(f.columns[1:25]) == FEATURES and len(FEATURES) == 24
    assert not any("rsi" in c or "sma" in c for c in FEATURES)
    # PIT: mutating future bars must not change earlier features
    raw = synth(); f1 = build_features(raw)
    raw2 = raw.copy(); raw2.loc[1500:, "close"] *= 2; raw2.loc[1500:, "high"] *= 2
    f2 = build_features(raw2)
    pd.testing.assert_frame_equal(f1.iloc[:1000][FEATURES], f2.iloc[:1000][FEATURES])

def test_split_embargo():
    f = build_features(synth(5000)); out, sizes = split(f)
    assert sum(sizes.values()) == len(out)
    tr = out[out.split == "train"].ts.max(); va = out[out.split == "validation"]
    assert (va.ts.min() - tr).total_seconds() >= 16 * 60

def test_no_lse_data_tracked():
    root = Path(__file__).parent.parent
    tracked = subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True)
    if tracked.returncode == 0:
        bad = [p for p in tracked.stdout.splitlines()
               if "data/lse" in p or p.endswith((".parquet",)) and "lse" in p.lower()]
        assert not bad, f"LSE data tracked: {bad}"
    gi = (root / ".gitignore").read_text() if (root / ".gitignore").exists() else ""
    assert "data/lse/" in gi and "*.parquet" in gi

def test_metrics_schema_if_present():
    p = Path(__file__).parent.parent / "results" / "metrics.json"
    if p.exists():
        doc = json.loads(p.read_text())
        assert doc["mode"] in ("live", "offline_demo_baselines_only")
        for v in doc["results"].values():
            if "brier" in v: assert 0 <= v["brier"] <= 1
