#!/usr/bin/env python3
"""Download Binance Vision spot 1m klines, verify SHA-256, build PIT features.

Public dataset (CC BY-NC-SA 4.0, attribution in MANIFEST.json). Key-free.
Features use bars <= t only; target y = 1[close(t+15) > close(t)].
Chronological 70/15/15 split with 15-bar embargo at both boundaries.
"""
from __future__ import annotations
import argparse, hashlib, io, json, sys, urllib.request, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

BASE = "https://data.binance.vision/data/spot/monthly/klines"
FEATURES = ["ret_1m","ret_5m","ret_15m","ret_60m","ret_240m",
 "rv_5m","rv_15m","rv_60m","rv_240m","range_5m","range_15m","range_60m",
 "close_loc","log_volume","log_quote_volume","log_trades","volume_z_60",
 "taker_buy_base_ratio","taker_imbalance_1m","taker_imbalance_15m",
 "tod_sin","tod_cos","dow_sin","dow_cos"]
COLS = ["open_time","open","high","low","close","volume","close_time",
 "quote_volume","trades","taker_buy_base","taker_buy_quote","ignore"]

def months(start: str, end: str):
    y, m = map(int, start.split("-")); y2, m2 = map(int, end.split("-"))
    while (y, m) <= (y2, m2):
        yield f"{y:04d}-{m:02d}"
        m += 1
        if m > 12: y, m = y + 1, 1

def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "kc-door01-rebuild/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()

def download(symbol: str, start: str, end: str, cache: Path):
    cache.mkdir(parents=True, exist_ok=True)
    frames, manifest_files = [], []
    for ym in months(start, end):
        name = f"{symbol}-1m-{ym}.zip"
        url = f"{BASE}/{symbol}/1m/{name}"
        blob = fetch(url)
        sha = hashlib.sha256(blob).hexdigest()
        # Binance publishes <file>.CHECKSUM with "<sha256>  <filename>"
        try:
            expected = fetch(url + ".CHECKSUM").decode().split()[0].strip().lower()
            verified = expected == sha
        except Exception:
            expected, verified = None, False
        if expected and not verified:
            raise SystemExit(f"SHA-256 mismatch for {name}")
        (cache / name).write_bytes(blob)
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            csv_name = z.namelist()[0]
            raw = z.read(csv_name)
        # Header present in newer files; detect non-numeric first field.
        first = raw.split(b"\n", 1)[0].decode(errors="ignore")
        has_header = not first.split(",")[0].strip().isdigit()
        df = pd.read_csv(io.BytesIO(raw), header=0 if has_header else None,
                         names=None if has_header else COLS)
        df.columns = COLS[:len(df.columns)]
        frames.append(df)
        manifest_files.append({"file": name, "url": url, "sha256": sha,
                               "checksum_verified": verified, "rows": int(len(df))})
        print(f"{name}: {len(df)} rows sha256_verified={verified}")
    return pd.concat(frames, ignore_index=True), manifest_files

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Binance switched spot timestamps ms -> us in 2025; normalise by magnitude.
    ts = df["open_time"].astype("int64")
    ts_ms = np.where(ts > 10**15, ts // 1000, ts)
    df["ts"] = pd.to_datetime(ts_ms, unit="ms", utc=True)
    df = df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    gaps = int((df["ts"].diff().dt.total_seconds() > 60).sum())
    for c in ["open","high","low","close","volume","quote_volume","trades",
              "taker_buy_base","taker_buy_quote"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    logc = np.log(df["close"]); r1 = logc.diff()
    f = pd.DataFrame({"ts": df["ts"]})
    for w in (1, 5, 15, 60, 240):
        f[f"ret_{w}m"] = logc.diff(w)
    for w in (5, 15, 60, 240):
        f[f"rv_{w}m"] = r1.rolling(w).std()
    rng = (df["high"] - df["low"]) / df["close"]
    for w in (5, 15, 60):
        f[f"range_{w}m"] = rng.rolling(w).mean()
    f["close_loc"] = (df["close"] - df["low"]) / (df["high"] - df["low"]).replace(0, np.nan)
    f["log_volume"] = np.log1p(df["volume"])
    f["log_quote_volume"] = np.log1p(df["quote_volume"])
    f["log_trades"] = np.log1p(df["trades"])
    f["volume_z_60"] = (df["volume"] - df["volume"].rolling(60).mean()) / df["volume"].rolling(60).std()
    f["taker_buy_base_ratio"] = df["taker_buy_base"] / df["volume"].replace(0, np.nan)
    imb = 2 * f["taker_buy_base_ratio"] - 1
    f["taker_imbalance_1m"] = imb
    f["taker_imbalance_15m"] = imb.rolling(15).mean()
    minute = df["ts"].dt.hour * 60 + df["ts"].dt.minute
    f["tod_sin"] = np.sin(2 * np.pi * minute / 1440); f["tod_cos"] = np.cos(2 * np.pi * minute / 1440)
    dow = df["ts"].dt.dayofweek
    f["dow_sin"] = np.sin(2 * np.pi * dow / 7); f["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    f["target"] = (df["close"].shift(-15) > df["close"]).astype("float")
    f["fwd_logret_15m"] = logc.shift(-15) - logc
    f = f.iloc[240:-15].dropna(subset=FEATURES + ["target"]).reset_index(drop=True)
    f.attrs["gaps_over_60s"] = gaps
    return f

def split(df: pd.DataFrame, embargo: int = 15):
    n = len(df); i1, i2 = int(n * 0.70), int(n * 0.85)
    parts = {"train": df.iloc[:i1 - embargo], "validation": df.iloc[i1:i2 - embargo],
             "test": df.iloc[i2:]}
    for k, v in parts.items(): v = v.copy(); v["split"] = k; parts[k] = v
    return pd.concat(parts.values(), ignore_index=True), {k: int(len(v)) for k, v in parts.items()}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT"); ap.add_argument("--start", default="2024-01")
    ap.add_argument("--end", default="2026-11"); ap.add_argument("--verify-sha256", action="store_true")
    ap.add_argument("--out", default="data/btcusdt_1m.parquet")
    ap.add_argument("--cache", default="data/raw_binance")
    a = ap.parse_args()
    raw, files = download(a.symbol, a.start, a.end, Path(a.cache))
    feat = build_features(raw)
    out, sizes = split(feat)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.out, index=False)
    manifest = {
        "dataset": f"Binance Vision Spot {a.symbol} 1m klines {a.start}..{a.end}",
        "licence": "CC BY-NC-SA 4.0 (Binance public data terms); attribution: Binance Vision",
        "public": True, "key_required": False, "files": files,
        "raw_rows": int(len(raw)), "feature_rows": int(len(feat)),
        "gaps_over_60s": feat.attrs.get("gaps_over_60s"),
        "features": FEATURES, "target": "y=1[close(t+15)>close(t)]",
        "split": {"policy": "chronological 70/15/15, 15-bar embargo both boundaries", "sizes": sizes},
        "period": {"start": str(out["ts"].min()), "end": str(out["ts"].max())},
        "prevalence": {k: float(g["target"].mean()) for k, g in out.groupby("split")},
        "prevalence_by_year": {str(k): float(g["target"].mean()) for k, g in out.groupby(out["ts"].dt.year)},
    }
    Path(a.out).with_name(f"MANIFEST-{a.symbol}.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest[k] for k in ("raw_rows","feature_rows","gaps_over_60s","split","prevalence")}, indent=2))

if __name__ == "__main__":
    main()
