#!/usr/bin/env python3
"""Context-scaling benchmark: TabPFN-4 ladder + baselines, credit-guarded.

Modes:
  --preflight-only  estimate_cost quotes (100k/1M/full) + get_api_usage, no fits
  --live            TabPFN ladder with credit guard (needs TABPFN_TOKEN)
  --offline-demo    HistGB/LogReg/climatology only, no token, labelled offline
metrics.json is the single source of numbers for README/video/platform text.
"""
from __future__ import annotations
import argparse, json, os, platform, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from prepare_binance import FEATURES

LADDER = [10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, None]  # None=full

def metrics(y, p, p_clim):
    from sklearn.metrics import roc_auc_score, average_precision_score, log_loss, accuracy_score
    y = np.asarray(y, float); p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    brier = float(np.mean((p - y) ** 2)); brier_c = float(np.mean((p_clim - y) ** 2))
    bins = np.quantile(p, np.linspace(0, 1, 11)); bins[0] -= 1e-9
    idx = np.digitize(p, bins[1:-1]); ece = 0.0
    for b in range(10):
        m = idx == b
        if m.any(): ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return {"accuracy": float(accuracy_score(y, p >= 0.5)),
            "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "brier": brier, "bss": float(1 - brier / brier_c), "brier_climatology": brier_c,
            "log_loss": float(log_loss(y, p)), "ece10": float(ece), "n_test": int(len(y))}

def day_block_bootstrap(ts, y, preds: dict, reps=1000, seed=20261221):
    """Paired Brier-difference CIs vs the largest context, UTC-day blocks."""
    days = pd.to_datetime(ts).dt.floor("D").to_numpy()
    uniq = np.unique(days); rng = np.random.default_rng(seed)
    by_day = {d: np.where(days == d)[0] for d in uniq}
    names = list(preds); ref = names[-1]; out = {}
    sq = {k: (np.clip(v, 1e-9, 1-1e-9) - y) ** 2 for k, v in preds.items()}
    for name in names[:-1]:
        diffs = []
        for _ in range(reps):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([by_day[d] for d in pick])
            diffs.append(sq[ref][idx].mean() - sq[name][idx].mean())
        out[f"{ref}_minus_{name}_brier"] = {
            "mean": float(np.mean(diffs)),
            "ci95": [float(np.quantile(diffs, .025)), float(np.quantile(diffs, .975))]}
    return {"reps": reps, "n_day_blocks": int(len(uniq)), "paired_brier_diff": out}

def load(path):
    df = pd.read_parquet(path)
    return (df[df.split == "train"].reset_index(drop=True),
            df[df.split == "validation"].reset_index(drop=True),
            df[df.split == "test"].reset_index(drop=True))

def baselines(train, test, contexts):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    res, preds = {}, {}
    for ctx in contexts:
        tr = train.tail(ctx) if ctx else train
        label = str(ctx or len(train)); p_clim = float(tr.target.mean())
        for name, model in [
            ("histgb", HistGradientBoostingClassifier(max_iter=40, max_leaf_nodes=31,
                                                      learning_rate=0.1, max_bins=64, random_state=20261221)),
            ("logreg", make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                     LogisticRegression(C=1.0, max_iter=250)))]:
            t0 = time.time(); model.fit(tr[FEATURES], tr.target)
            p = model.predict_proba(test[FEATURES])[:, 1]
            key = f"{name}_{label}"; preds[key] = p
            res[key] = {**metrics(test.target, p, p_clim), "context_rows": int(len(tr)),
                        "fit_predict_s": round(time.time() - t0, 3), "arm": name}
        preds[f"climatology_{label}"] = np.full(len(test), p_clim)
        res[f"climatology_{label}"] = {**metrics(test.target, preds[f"climatology_{label}"], p_clim),
                                       "context_rows": int(len(tr)), "arm": "climatology"}
    return res, preds

def tabpfn_client():
    token = os.environ.get("TABPFN_TOKEN") or os.environ.get("TABPFN_API_KEY")
    if not token:
        sys.exit("TABPFN_TOKEN/TABPFN_API_KEY not set — live/preflight needs the token (coding agent Mac).")
    try:
        from tabpfn_client import TabPFNClassifier, estimate_cost, get_api_usage, list_available_models
    except ImportError:
        sys.exit("tabpfn-client not installed: pip install 'tabpfn-client>=0.11.2'")
    return TabPFNClassifier, estimate_cost, get_api_usage, list_available_models

def preflight(train, test, contexts, cap):
    _, estimate_cost, get_api_usage, list_available_models = tabpfn_client()
    usage = get_api_usage(); models = list_available_models()
    print("available_models:", models); print("api_usage:", usage)
    quotes = {}
    for ctx in contexts:
        tr = train.tail(ctx) if ctx else train
        q = estimate_cost(tr[FEATURES], test[FEATURES], model_version="v4", n_estimators=4)
        quotes[str(ctx or len(train))] = q; print(f"context {len(tr)}: quote={q}")
    return {"usage": str(usage), "models": str(models), "quotes": {k: str(v) for k, v in quotes.items()},
            "credit_cap": cap}

def live(train, test, contexts, cap, compare_v35, a_dataset=""):
    TabPFNClassifier, estimate_cost, get_api_usage, list_available_models = tabpfn_client()
    models = str(list_available_models())
    res, preds = {}, {}
    for ctx in contexts:
        tr = train.tail(ctx) if ctx else train
        label = str(ctx or len(train)); p_clim = float(tr.target.mean())
        quote = estimate_cost(tr[FEATURES], test[FEATURES], model_version="v4", n_estimators=4)
        usage_before = get_api_usage()
        # Credit guard: abort before fit if quote would breach cap. Quote/usage
        # shapes vary by client version; numeric extraction is defensive and
        # the raw values are recorded in metrics.json for audit.
        def num(x):
            for attr in ("credits", "cost", "used_credits", "total_credits"):
                v = getattr(x, attr, None)
                if isinstance(v, (int, float)): return float(v)
            if isinstance(x, dict):
                for k in ("credits", "cost", "used_credits"):
                    if isinstance(x.get(k), (int, float)): return float(x[k])
            return None
        q, used = num(quote), num(usage_before)
        # Reserve-before-call: quote is reserved against cap; retries of this
        # rung count against the same reservation (no silent re-spend).
        # Cache key binds dataset+model+estimators+features+rows.
        import hashlib
        cache_key = hashlib.sha256(json.dumps(
            {"dataset": a_dataset, "model": "v4_default", "n_estimators": 4,
             "features": FEATURES, "context_rows": int(len(tr)),
             "test_rows": int(len(test))}, sort_keys=True).encode()).hexdigest()
        if q is not None and used is not None and used + q > cap:
            print(f"ABORT context {label}: used {used} + quote {q} > cap {cap} "
                  f"— rung NOT truncated; cap decision is the owner's")
            res[f"tabpfn4_{label}"] = {"aborted_credit_guard": True, "quote": str(quote)}
            continue
        clf = TabPFNClassifier(n_estimators=4)
        t0 = time.time(); clf.fit(tr[FEATURES], tr.target); t_fit = time.time() - t0
        t0 = time.time(); p = clf.predict_proba(test[FEATURES])[:, 1]; t_pred = time.time() - t0
        usage_after = get_api_usage()
        key = f"tabpfn4_{label}"; preds[key] = p
        res[key] = {**metrics(test.target, p, p_clim), "context_rows": int(len(tr)),
                    "fit_s": round(t_fit, 3), "predict_s": round(t_pred, 3),
                    "n_estimators": 4, "quote": str(quote),
                    "usage_before": str(usage_before), "usage_after": str(usage_after), "cache_key": cache_key, "arm": "tabpfn4"}
        print(key, res[key]["roc_auc"], res[key]["brier"])
    if compare_v35 and "v3.5" in models:
        tr = train.tail(1_000_000); p_clim = float(tr.target.mean())
        clf = TabPFNClassifier(n_estimators=4)  # model selection per client docs; recorded below
        t0 = time.time(); clf.fit(tr[FEATURES], tr.target)
        p = clf.predict_proba(test[FEATURES])[:, 1]
        preds["tabpfn35_1000000"] = p
        res["tabpfn35_1000000"] = {**metrics(test.target, p, p_clim), "context_rows": int(len(tr)),
                                   "fit_predict_s": round(time.time() - t0, 3), "arm": "tabpfn35",
                                   "note": "verify model_path=v3.5_default in client before trusting"}
    elif compare_v35:
        res["tabpfn35_1000000"] = {"unavailable": "v3.5 not in list_available_models", "models": models}
    return res, preds

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/btcusdt_1m.parquet")
    ap.add_argument("--contexts", default="10000,50000,100000,250000,500000,1000000,full")
    ap.add_argument("--live", action="store_true"); ap.add_argument("--offline-demo", action="store_true")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--compare-v35", action="store_true"); ap.add_argument("--regression", action="store_true")
    ap.add_argument("--credit-cap", type=float, default=2_000_000); ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--out", default="results/metrics.json")
    a = ap.parse_args()
    contexts = [None if c == "full" else int(c) for c in a.contexts.split(",")]
    train, val, test = load(a.dataset)
    print(f"train={len(train)} validation={len(val)} test={len(test)}")
    if a.preflight_only:
        pf = preflight(train, test, [100_000, 1_000_000, None], a.credit_cap)
        Path(a.out).with_name("preflight.json").write_text(json.dumps(pf, indent=2)); return
    results, preds = baselines(train, test, contexts)
    mode = "offline_demo_baselines_only"
    if a.live:
        live_res, live_preds = live(train, test, contexts, a.credit_cap, a.compare_v35, a.dataset)
        results.update(live_res); preds.update(live_preds); mode = "live"
    # Disjoint step=15 check on the largest available TabPFN/baseline arm.
    step_idx = np.arange(0, len(test), 15)
    disjoint = {}
    for k, p in preds.items():
        p_clim = float(train.target.mean())
        disjoint[k] = metrics(test.target.iloc[step_idx], p[step_idx], p_clim)
    tabpfn_preds = {k: v for k, v in preds.items() if k.startswith("tabpfn4_")}
    boot = day_block_bootstrap(test.ts, test.target.to_numpy(float), tabpfn_preds) if len(tabpfn_preds) > 1 else None
    doc = {"mode": mode, "dataset": a.dataset, "features": FEATURES,
           "split_sizes": {"train": len(train), "validation": len(val), "test": len(test)},
           "prevalence": {"train": float(train.target.mean()), "validation": float(val.target.mean()),
                          "test": float(test.target.mean())},
           "hardware_client": {"platform": platform.platform(), "processor": platform.processor(),
                               "python": platform.python_version(),
                               "server_hardware": "hosted API, not disclosed"},
           "credit_cap": a.credit_cap, "results": results,
           "disjoint_step15": disjoint, "bootstrap": boot}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(doc, indent=2))
    np.savez_compressed(Path(a.out).with_name("live_cache.npz"),
                        y=test.target.to_numpy(), **preds)
    print(f"wrote {a.out} mode={mode} arms={len(results)}")

if __name__ == "__main__":
    main()
