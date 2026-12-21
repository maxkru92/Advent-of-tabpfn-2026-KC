#!/usr/bin/env python3
"""Door 01 rebuild pipeline: data, offline baselines, live cache, metric assembly."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from . import baselines, binance_data, config, credit_guard, features, metrics
except ImportError:  # direct script execution
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import baselines  # type: ignore
    import binance_data  # type: ignore
    import config  # type: ignore
    import credit_guard  # type: ignore
    import features  # type: ignore
    import metrics  # type: ignore

LIVE_ARMS = {
    config.V4_MODEL_PATH: "tabpfn4_v4",
    config.V35_MODEL_PATH: "tabpfn3_5",
}
OFFLINE_ARMS = (baselines.CLIMATOLOGY_ARM, baselines.HGB_ARM, baselines.LOGREG_ARM)


def rung_label(requested: object) -> str:
    if requested == "full":
        return "full"
    value = int(requested)
    if value >= 1_000_000 and value % 1_000_000 == 0:
        return "%dM" % (value // 1_000_000)
    return "%dk" % (value // 1000)


def _iso(value: Any) -> str:
    return pd.Timestamp(value).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------- #
# Data preparation
# --------------------------------------------------------------------------- #
def prepare_all(
    symbols: Sequence[str] = tuple(config.SYMBOL_LADDERS),
    start: str = config.START_MONTH,
    end: str = config.END_MONTH,
    raw_dir: Path = config.RAW_DIR,
    processed_dir: Path = config.PROCESSED_DIR,
    manifest_path: Path = config.RESULTS_DIR / "data_manifest.json",
    workers: int = 8,
    quiet: bool = False,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any]]:
    """Download + verify monthly zips, build features, write manifest."""
    months = binance_data.month_list(start, end)
    if not quiet:
        print("[door01] downloading %d symbol-months from Binance Vision" % (len(months) * len(symbols)))
    downloads = binance_data.download_all(symbols, months, raw_dir=raw_dir, workers=workers)
    manifest: Dict[str, Any] = {
        "schema_version": "1.0",
        "door": "door-01-go-big-tabpfn4",
        "source": "Binance Vision Spot monthly klines",
        "url_pattern": config.BINANCE_BASE + "/<SYMBOL>/1m/<SYMBOL>-1m-<YYYY-MM>.zip",
        "checksum_pattern": "<url>.CHECKSUM (SHA-256)",
        "month_range": [start, end],
        "months_requested": len(months),
        "licence": config.BINANCE_LICENCE,
        "attribution": config.BINANCE_ATTRIBUTION,
        "commercial_use": "non-commercial only; derived artefacts keep CC BY-NC-SA 4.0; no Binance endorsement or logo",
        "feature_columns": list(config.FEATURE_COLUMNS),
        "feature_count": len(config.FEATURE_COLUMNS),
        "target_definition": config.TARGET_DEFINITION,
        "symbols": {},
    }
    datasets: Dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        klines, parse_meta = binance_data.load_symbol_klines(symbol, months, raw_dir)
        gaps = binance_data.gap_report(klines["open_time"].to_numpy())
        dataset, report = features.build_symbol_dataset(klines, symbol)
        processed_dir.mkdir(parents=True, exist_ok=True)
        processed_path = processed_dir / ("%s_features.parquet" % symbol)
        tmp_path = processed_path.with_name(processed_path.name + ".tmp")
        dataset.to_parquet(tmp_path, index=False, compression="zstd")
        tmp_path.replace(processed_path)
        entry = binance_data.binance_manifest_entry(symbol, downloads, parse_meta, gaps)
        entry["processed"] = {
            "file": "data/processed/%s" % processed_path.name,
            "rows": int(len(dataset)),
            "sha256": binance_data.sha256_file(processed_path),
            "bytes": int(processed_path.stat().st_size),
            "features": list(config.FEATURE_COLUMNS),
            "rows_report": report,
        }
        manifest["symbols"][symbol] = entry
        datasets[symbol] = dataset
        if not quiet:
            print(
                "[door01] %s rows_deduped=%d duplicates=%d missing_minutes=%d feature_rows=%d"
                % (
                    symbol,
                    entry["rows_deduped"],
                    entry["duplicates_removed"],
                    gaps["missing_minutes"],
                    len(dataset),
                )
            )
    binance_data.write_manifest(manifest_path, manifest)
    return datasets, manifest


def load_processed(
    symbols: Sequence[str] = tuple(config.SYMBOL_LADDERS),
    processed_dir: Path = config.PROCESSED_DIR,
) -> Dict[str, pd.DataFrame]:
    datasets: Dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        path = processed_dir / ("%s_features.parquet" % symbol)
        if not path.is_file():
            raise FileNotFoundError(
                "missing processed dataset %s; run build_metrics.py --prepare first" % path
            )
        dataset = pd.read_parquet(path)
        dataset["ts_utc"] = pd.to_datetime(dataset["ts_utc"], utc=True)
        datasets[symbol] = dataset.sort_values("ts_utc", kind="mergesort").reset_index(drop=True)
    return datasets


def data_manifest(manifest_path: Path = config.RESULTS_DIR / "data_manifest.json") -> Dict[str, Any]:
    return json.loads(Path(manifest_path).read_text(encoding="utf-8"))


def build_context_metadata(datasets: Dict[str, pd.DataFrame]) -> Dict[str, Dict[str, Any]]:
    """Context ladder metadata for every symbol (no feature matrices)."""
    contexts: Dict[str, Dict[str, Any]] = {}
    for symbol, dataset in datasets.items():
        train = dataset[dataset["split"] == "train"]
        test = dataset[dataset["split"] == "test"]
        ladder = config.SYMBOL_LADDERS[symbol]
        rungs: Dict[str, Dict[str, Any]] = {}
        for requested in ladder:
            label = rung_label(requested)
            ctx = features.context_rows(train, requested)
            rungs[label] = {
                "label": label,
                "requested_rows": requested if requested == "full" else int(requested),
                "actual_rows": int(len(ctx)),
                "first_ts_utc": _iso(ctx["ts_utc"].iloc[0]),
                "last_ts_utc": _iso(ctx["ts_utc"].iloc[-1]),
                "positive_rate": round(float(ctx[config.TARGET_COLUMN].mean()), 6),
                "reference_rate": round(float(ctx[config.TARGET_COLUMN].mean()), 6),
            }
        contexts[symbol] = {
            "ladder": list(ladder),
            "n_test": int(len(test)),
            "rungs": rungs,
        }
    return contexts


# --------------------------------------------------------------------------- #
# Offline baselines
# --------------------------------------------------------------------------- #
def run_offline_baselines(
    datasets: Dict[str, pd.DataFrame],
    quiet: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Fit HistGB / LogReg / climatology on every rung; return results + full probas."""
    out: Dict[str, Any] = {
        "arms": baselines.arm_metadata(),
        "symbols": {},
    }
    full_probas: Dict[str, np.ndarray] = {}
    for symbol, dataset in datasets.items():
        train = dataset[dataset["split"] == "train"]
        test = dataset[dataset["split"] == "test"]
        X_test = test[list(config.FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
        y_test = test[config.TARGET_COLUMN].to_numpy(dtype=int)
        disjoint_idx = metrics.disjoint_step15_indices(test["ts_utc"])
        sym_out: Dict[str, Any] = {"rungs": {}}
        for requested in config.SYMBOL_LADDERS[symbol]:
            label = rung_label(requested)
            ctx = features.context_rows(train, requested)
            X_ctx = ctx[list(config.FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
            y_ctx = ctx[config.TARGET_COLUMN].to_numpy(dtype=int)
            reference_rate = float(y_ctx.mean())
            rung_out: Dict[str, Any] = {}
            for arm in OFFLINE_ARMS:
                proba, runtime = baselines.fit_predict_baseline(arm, X_ctx, y_ctx, X_test, reference_rate)
                rung_out[arm] = {
                    "metrics": metrics.compute_metrics(y_test, proba, reference_rate),
                    "runtime": runtime,
                    "disjoint_metrics": metrics.compute_metrics(
                        y_test[disjoint_idx], proba[disjoint_idx], reference_rate
                    ),
                }
                if label == "full":
                    full_probas["%s__%s" % (symbol, arm)] = proba.astype(np.float32)
                if not quiet:
                    m = rung_out[arm]["metrics"]
                    print(
                        "[door01] offline %s %-4s %-22s acc=%.4f roc=%.4f pr=%.4f bss=%+.4f"
                        % (
                            symbol,
                            label,
                            arm,
                            m["accuracy"] or 0.0,
                            m["roc_auc"] or 0.0,
                            m["pr_auc"] or 0.0,
                            m["bss"] or 0.0,
                        )
                    )
            sym_out["rungs"][label] = rung_out
        out["symbols"][symbol] = sym_out
    return out, full_probas


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_offline_cache(
    offline: Dict[str, Any],
    full_probas: Dict[str, np.ndarray],
    results_dir: Path = config.RESULTS_DIR,
) -> None:
    _write_json(results_dir / "offline_baselines.json", offline)
    np.savez_compressed(
        results_dir / "baseline_full_probas.npz",
        **{key: value.astype(np.float32) for key, value in full_probas.items()},
    )


def load_offline_cache(results_dir: Path = config.RESULTS_DIR) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    offline = json.loads((results_dir / "offline_baselines.json").read_text(encoding="utf-8"))
    probas: Dict[str, np.ndarray] = {}
    npz_path = results_dir / "baseline_full_probas.npz"
    if npz_path.is_file():
        with np.load(npz_path, allow_pickle=False) as data:
            probas = {key: np.asarray(data[key], dtype=np.float32) for key in data.files}
    return offline, probas


# --------------------------------------------------------------------------- #
# Live cache + hardware metadata
# --------------------------------------------------------------------------- #
def input_fingerprint(dataset: pd.DataFrame, n_train_rows: int, test_rows: int, model_path: str, n_estimators: int) -> str:
    train = dataset[dataset["split"] == "train"]
    test = dataset[dataset["split"] == "test"]
    ctx = train.tail(int(n_train_rows))
    parts = [
        str(len(dataset)),
        str(int(n_train_rows)),
        str(int(test_rows)),
        _iso(ctx["ts_utc"].iloc[0]),
        _iso(ctx["ts_utc"].iloc[-1]),
        _iso(test["ts_utc"].iloc[0]),
        _iso(test["ts_utc"].iloc[-1]),
        model_path,
        str(int(n_estimators)),
        ",".join(config.FEATURE_COLUMNS),
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


class LivePredictionCache:
    """Atomic cache of live probabilities and call metadata under results/."""

    def __init__(self, directory: Path = config.RESULTS_DIR) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.npz_path = self.directory / "live_cache.npz"
        self.meta_path = self.directory / "live_cache_meta.json"
        self.arrays: Dict[str, np.ndarray] = {}
        self.meta: Dict[str, Dict[str, Any]] = {}
        if self.npz_path.is_file() and self.meta_path.is_file():
            try:
                with np.load(self.npz_path, allow_pickle=False) as data:
                    self.arrays = {key: np.asarray(data[key], dtype=np.float32) for key in data.files}
                loaded = json.loads(self.meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.meta = loaded
            except Exception:
                self.arrays = {}
                self.meta = {}

    def get(self, key: str, fingerprint: str) -> Optional[Tuple[np.ndarray, Dict[str, Any]]]:
        if key not in self.arrays:
            return None
        info = dict(self.meta.get(key, {}))
        if info.get("fingerprint") != fingerprint:
            return None
        return self.arrays[key], info

    def put(self, key: str, proba: np.ndarray, info: Dict[str, Any]) -> None:
        self.arrays[key] = np.asarray(proba, dtype=np.float32)
        self.meta[key] = dict(info)
        tmp_npz = self.npz_path.with_name(self.npz_path.name + ".tmp.npz")
        np.savez_compressed(tmp_npz, **{k: v.astype(np.float32) for k, v in self.arrays.items()})
        os.replace(tmp_npz, self.npz_path)
        _write_json(self.meta_path, self.meta)


def hardware_info() -> Dict[str, Any]:
    import sklearn  # noqa: PLC0415

    info: Dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": int(os.cpu_count() or 0),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }
    try:
        import pyarrow  # noqa: PLC0415

        info["pyarrow"] = pyarrow.__version__
    except Exception:
        pass
    try:
        import tabpfn_client  # noqa: PLC0415

        info["tabpfn_client"] = getattr(tabpfn_client, "__version__", "unknown")
    except Exception:
        pass
    if sys.platform == "darwin":
        for key, cmd in (("cpu_brand", ["sysctl", "-n", "machdep.cpu.brand_string"]), ("ram_bytes", ["sysctl", "-n", "hw.memsize"])):
            try:
                value = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False).stdout.strip()
                if key == "ram_bytes" and value.isdigit():
                    info["ram_gb"] = round(int(value) / (1024 ** 3), 1)
                elif value:
                    info[key] = value
            except Exception:
                pass
    else:
        try:
            info["cpu_brand"] = platform.processor()
        except Exception:
            pass
    return info


def load_tabpfn_token(repo_root: Path = config.REPO_ROOT) -> Optional[str]:
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(repo_root / ".env", override=False)
    except Exception:
        pass
    return os.getenv("TABPFN_TOKEN") or os.getenv("TABPFN_API_KEY")


def _make_classifier(model_path: str, access_value: str) -> Any:
    from tabpfn_client import TabPFNClassifier, set_access_token  # type: ignore

    set_access_token(access_value)
    return TabPFNClassifier(
        model_path=model_path,
        n_estimators=config.N_ESTIMATORS,
        random_state=config.SEED,
    )


# --------------------------------------------------------------------------- #
# Live runs (guarded, cached)
# --------------------------------------------------------------------------- #
def run_live(
    datasets: Dict[str, pd.DataFrame],
    preflight: Dict[str, Any],
    quiet: bool = False,
    results_dir: Path = config.RESULTS_DIR,
    access_value: Optional[str] = None,
    cache: Optional[LivePredictionCache] = None,
    only_keys: Optional[Sequence[str]] = None,
    skip_keys: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run every planned live fit not already in the cache (credit guarded)."""
    credit_guard.assert_preflight_ok(preflight)
    if access_value is None:
        access_value = load_tabpfn_token()
    cache = cache or LivePredictionCache(results_dir)
    guard = credit_guard.CreditGuard(preflight, ledger_path=results_dir / "credit_ledger.json")
    quote_by_key = {q["key"]: q for q in preflight["quotes"]}
    planned_quotes = list(preflight["quotes"])
    if skip_keys:
        skip_set = set(skip_keys)
        unknown = sorted(skip_set - set(quote_by_key))
        if unknown:
            raise credit_guard.CreditGuardError("skip_keys not in preflight plan: %s" % unknown)
        planned_quotes = [q for q in planned_quotes if q["key"] not in skip_set]
    if only_keys:
        available = {q["key"] for q in planned_quotes}
        unknown = [k for k in only_keys if k not in available]
        if unknown:
            raise credit_guard.CreditGuardError("only_keys not in preflight plan: %s" % unknown)
        planned_quotes = [quote_by_key[k] for k in only_keys]
    state = {
        "new_calls": 0,
        "cache_hits": 0,
        "retries": 0,
        "spent_actual": 0,
        "planned": len(planned_quotes),
        "skipped_keys": sorted(set(skip_keys or [])),
    }
    for item in planned_quotes:
        symbol = item["symbol"]
        label = item["label"]
        model_path = item["model_path"]
        arm_id = LIVE_ARMS[model_path]
        dataset = datasets[symbol]
        train = dataset[dataset["split"] == "train"]
        test = dataset[dataset["split"] == "test"]
        requested = next(r for r in config.SYMBOL_LADDERS[symbol] if rung_label(r) == label)
        ctx = features.context_rows(train, requested)
        X_train = ctx[list(config.FEATURE_COLUMNS)]
        y_train = ctx[config.TARGET_COLUMN].to_numpy(dtype=int)
        X_test = test[list(config.FEATURE_COLUMNS)]
        fingerprint = input_fingerprint(dataset, len(ctx), len(test), model_path, config.N_ESTIMATORS)
        cache_key = "%s__%s__n%d__%s" % (symbol, model_path, config.N_ESTIMATORS, label)
        cached = cache.get(cache_key, fingerprint)
        if cached is not None:
            state["cache_hits"] += 1
            if not quiet:
                print("[door01] cache hit %s (%s)" % (cache_key, arm_id))
            continue
        if not access_value:
            raise credit_guard.CreditGuardError(
                "live run needs TABPFN_TOKEN or TABPFN_API_KEY (repo-root .env or environment)"
            )

        def _call() -> Tuple[np.ndarray, Dict[str, Any]]:
            classifier = _make_classifier(model_path, access_value)
            fit_start = time.perf_counter()
            classifier.fit(X_train, y_train)
            fit_seconds = time.perf_counter() - fit_start
            predict_start = time.perf_counter()
            proba_raw = np.asarray(classifier.predict_proba(X_test), dtype=float)
            predict_seconds = time.perf_counter() - predict_start
            classes = list(getattr(classifier, "classes_", [0, 1]))
            positive = proba_raw[:, classes.index(1)] if 1 in classes else proba_raw[:, -1]
            return positive, {"fit_seconds": round(fit_seconds, 6), "predict_seconds": round(predict_seconds, 6)}

        (proba, timing), ledger_entry = guard.run_call(item["key"], _call)
        info = {
            "cache_key": cache_key,
            "symbol": symbol,
            "label": label,
            "model_path": model_path,
            "n_estimators": config.N_ESTIMATORS,
            "n_train": int(len(ctx)),
            "n_test": int(len(test)),
            "fingerprint": fingerprint,
            "fit_seconds": timing["fit_seconds"],
            "predict_seconds": timing["predict_seconds"],
            "estimated_cost_credits": int(item["estimated_cost"]),
            "actual_used_credits": int(ledger_entry["actual_used"]),
            "retries": int(ledger_entry["retries"]),
            "pricing_version": item.get("pricing_version", ""),
            "cache_hit": False,
        }
        cache.put(cache_key, proba.astype(np.float32), info)
        state["new_calls"] += 1
        state["retries"] += int(ledger_entry["retries"])
        state["spent_actual"] += int(ledger_entry["actual_used"])
        if not quiet:
            print(
                "[door01] live %-34s fit=%.1fs predict=%.1fs est=%d actual=%d retries=%d"
                % (
                    cache_key,
                    timing["fit_seconds"],
                    timing["predict_seconds"],
                    item["estimated_cost"],
                    ledger_entry["actual_used"],
                    ledger_entry["retries"],
                )
            )
    return state


# --------------------------------------------------------------------------- #
# Metric assembly (works from caches; 0 API calls)
# --------------------------------------------------------------------------- #
def preflight_quote_key(symbol: str, label: str, model_path: str) -> str:
    version_tag = "v4" if model_path == config.V4_MODEL_PATH else "v3.5"
    return "%s|%s|%s" % (symbol, version_tag, label)


def item_quote_cost(
    preflight: Optional[Dict[str, Any]],
    symbol: str,
    label: str,
    model_path: str,
    n_estimators: int = config.N_ESTIMATORS,
) -> int:
    """Estimated credit cost of one planned fit from the preflight quotes."""
    if not preflight:
        return 0
    key = preflight_quote_key(symbol, label, model_path)
    for quote in preflight.get("quotes", []):
        if quote.get("key") == key and int(quote.get("n_estimators", n_estimators)) == int(n_estimators):
            return int(quote.get("estimated_cost", 0))
    return 0


def assemble_metrics(
    datasets: Dict[str, pd.DataFrame],
    manifest: Dict[str, Any],
    offline: Dict[str, Any],
    full_probas: Dict[str, np.ndarray],
    preflight: Optional[Dict[str, Any]] = None,
    results_dir: Path = config.RESULTS_DIR,
    live_scope: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Combine offline baselines + live cache into results/metrics.json."""
    cache = LivePredictionCache(results_dir)
    skipped_scope = set((live_scope or {}).get("skipped_keys") or [])
    scope_reason = str((live_scope or {}).get("reason") or "declared baselines-only in results/live_scope.json")
    symbols_out: Dict[str, Any] = {}
    live_keys_found = 0
    live_keys_expected = 0
    pending_live: List[Dict[str, Any]] = []
    skipped_live: List[Dict[str, Any]] = []
    cached_live_keys: List[str] = []
    cache_credits_actual = 0
    cache_retries = 0
    for symbol, dataset in datasets.items():
        train = dataset[dataset["split"] == "train"]
        validation = dataset[dataset["split"] == "validation"]
        test = dataset[dataset["split"] == "test"]
        y_test = test[config.TARGET_COLUMN].to_numpy(dtype=int)
        disjoint_idx = metrics.disjoint_step15_indices(test["ts_utc"])
        rungs_out: List[Dict[str, Any]] = []
        context_meta = build_context_metadata({symbol: dataset})[symbol]
        for requested in config.SYMBOL_LADDERS[symbol]:
            label = rung_label(requested)
            rung_meta = context_meta["rungs"][label]
            reference_rate = float(rung_meta["reference_rate"])
            arms_out: Dict[str, Any] = {}
            for arm in OFFLINE_ARMS:
                entry = offline["symbols"][symbol]["rungs"][label][arm]
                arms_out[arm] = {
                    "metrics": entry["metrics"],
                    "runtime": entry["runtime"],
                    "credits": {"estimated": 0, "actual": 0, "retries": 0, "cache_hit": True},
                    "disjoint_metrics": entry["disjoint_metrics"],
                }
            for model_path, arm_id in LIVE_ARMS.items():
                if model_path == config.V35_MODEL_PATH and label != "1M":
                    continue
                if model_path == config.V35_MODEL_PATH and symbol != config.PRIMARY_SYMBOL:
                    continue
                expected_key = "%s__%s__n%d__%s" % (symbol, model_path, config.N_ESTIMATORS, label)
                is_expected = (model_path == config.V4_MODEL_PATH) or (
                    model_path == config.V35_MODEL_PATH
                    and preflight is not None
                    and preflight.get("v35_available")
                )
                ctx = features.context_rows(train, requested)
                fingerprint = input_fingerprint(dataset, len(ctx), len(test), model_path, config.N_ESTIMATORS)
                quote_key = preflight_quote_key(symbol, label, model_path)
                if is_expected and quote_key in skipped_scope:
                    skipped_live.append(
                        {
                            "key": expected_key,
                            "preflight_key": quote_key,
                            "symbol": symbol,
                            "label": label,
                            "arm": arm_id,
                            "model_path": model_path,
                            "n_train": int(len(ctx)),
                            "n_test": int(len(test)),
                            "estimated_cost": int(item_quote_cost(preflight, symbol, label, model_path, config.N_ESTIMATORS)),
                            "status": "BASELINES_ONLY",
                            "reason": scope_reason,
                        }
                    )
                    continue
                if is_expected:
                    live_keys_expected += 1
                cached = cache.get(expected_key, fingerprint)
                if cached is None:
                    if is_expected:
                        pending_live.append(
                            {
                                "key": expected_key,
                                "symbol": symbol,
                                "label": label,
                                "arm": arm_id,
                                "model_path": model_path,
                                "n_train": int(len(ctx)),
                                "n_test": int(len(test)),
                                "estimated_cost": int(item_quote_cost(preflight, symbol, label, model_path, config.N_ESTIMATORS)),
                                "status": "PENDING",
                            }
                        )
                    continue
                proba, info = cached
                live_keys_found += 1
                cached_live_keys.append(expected_key)
                cache_credits_actual += int(info.get("actual_used_credits") or 0)
                cache_retries += int(info.get("retries") or 0)
                arms_out[arm_id] = {
                    "metrics": metrics.compute_metrics(y_test, proba, reference_rate),
                    "runtime": {
                        "fit_seconds": info.get("fit_seconds"),
                        "predict_seconds": info.get("predict_seconds"),
                    },
                    "credits": {
                        "estimated": info.get("estimated_cost_credits"),
                        "actual": info.get("actual_used_credits"),
                        "retries": info.get("retries", 0),
                        "cache_hit": True,
                    },
                    "disjoint_metrics": metrics.compute_metrics(
                        y_test[disjoint_idx], proba[disjoint_idx], reference_rate
                    ),
                    "model_path": model_path,
                    "n_estimators": info.get("n_estimators", config.N_ESTIMATORS),
                    "pricing_version": info.get("pricing_version", ""),
                    "live_cache_key": expected_key,
                }
            rungs_out.append(
                {
                    "context": rung_meta,
                    "arms": arms_out,
                }
            )
        symbols_out[symbol] = {
            "rows_total": int(len(dataset)),
            "split_counts": {name: int((dataset["split"] == name).sum()) for name in config.SPLIT_NAMES},
            "positive_rate": {
                name: round(float(dataset.loc[dataset["split"] == name, config.TARGET_COLUMN].mean()), 6)
                for name in config.SPLIT_NAMES
            },
            "first_ts_utc": _iso(dataset["ts_utc"].iloc[0]),
            "last_ts_utc": _iso(dataset["ts_utc"].iloc[-1]),
            "leakage_checks": metrics.verify_no_boundary_leakage(dataset),
            "rungs": rungs_out,
        }

    # --- Data summary (from the verified Binance manifest) ---------------
    data_block: Dict[str, Any] = {
        "source": manifest.get("source"),
        "url_pattern": manifest.get("url_pattern"),
        "checksum_pattern": manifest.get("checksum_pattern"),
        "month_range": manifest.get("month_range"),
        "licence": manifest.get("licence"),
        "attribution": manifest.get("attribution"),
        "symbols": {},
    }
    for symbol, entry in (manifest.get("symbols") or {}).items():
        months = entry.get("months", [])
        data_block["symbols"][symbol] = {
            "months": len(months),
            "us_months": int(sum(1 for m in months if str(m.get("timestamp_unit", "")).startswith("us"))),
            "rows_raw": int(entry.get("rows_raw", 0)),
            "rows_deduped": int(entry.get("rows_deduped", 0)),
            "duplicates_removed": int(entry.get("duplicates_removed", 0)),
            "missing_minutes": int((entry.get("gap_report") or {}).get("missing_minutes", 0)),
            "gap_count": int((entry.get("gap_report") or {}).get("gap_count", 0)),
            "max_gap_minutes": int((entry.get("gap_report") or {}).get("max_gap_minutes", 0)),
            "first_utc": (entry.get("gap_report") or {}).get("first_utc"),
            "last_utc": (entry.get("gap_report") or {}).get("last_utc"),
            "sha256_verified_months": int(sum(1 for m in months if m.get("sha256_verified"))),
        }

    # --- UTC-day block bootstrap on the primary symbol -------------------
    primary = config.PRIMARY_SYMBOL
    dataset = datasets[primary]
    test = dataset[dataset["split"] == "test"]
    y_test = test[config.TARGET_COLUMN].to_numpy(dtype=int)
    ts_test = test["ts_utc"].to_numpy()
    train = dataset[dataset["split"] == "train"]
    test_rows = len(test)
    series: Dict[str, np.ndarray] = {}
    references: Dict[str, float] = {}

    def _live_proba(label: str, model_path: str) -> Optional[np.ndarray]:
        requested = next((r for r in config.SYMBOL_LADDERS[primary] if rung_label(r) == label), None)
        if requested is None:
            return None
        ctx = features.context_rows(train, requested)
        fp = input_fingerprint(dataset, len(ctx), test_rows, model_path, config.N_ESTIMATORS)
        key = "%s__%s__n%d__%s" % (primary, model_path, config.N_ESTIMATORS, label)
        cached = cache.get(key, fp)
        return None if cached is None else cached[0]

    def _ref(label: str) -> float:
        requested = next(r for r in config.SYMBOL_LADDERS[primary] if rung_label(r) == label)
        return float(features.context_rows(train, requested)[config.TARGET_COLUMN].mean())

    for label, model_path, name in (
        ("full", config.V4_MODEL_PATH, "tabpfn4_v4_full"),
        ("1M", config.V4_MODEL_PATH, "tabpfn4_v4_1M"),
        ("10k", config.V4_MODEL_PATH, "tabpfn4_v4_10k"),
        ("1M", config.V35_MODEL_PATH, "tabpfn3_5_1M"),
    ):
        proba = _live_proba(label, model_path)
        if proba is not None:
            series[name] = proba.astype(np.float64)
            references[name] = _ref(label)
    for arm in (baselines.HGB_ARM, baselines.LOGREG_ARM):
        key = "%s__%s" % (primary, arm)
        if key in full_probas:
            series["%s_full" % arm] = full_probas[key].astype(np.float64)
            references["%s_full" % arm] = _ref("full")
    if "tabpfn4_v4_full" in references:
        series["climatology_full"] = np.full(test_rows, _ref("full"), dtype=np.float64)
        references["climatology_full"] = _ref("full")

    comparisons: List[Tuple[str, str, str]] = []
    for name, left, right in (
        ("full_minus_10k_v4", "tabpfn4_v4_full", "tabpfn4_v4_10k"),
        ("full_minus_1M_v4", "tabpfn4_v4_full", "tabpfn4_v4_1M"),
        ("v4_minus_histgb_full", "tabpfn4_v4_full", "hist_gradient_boosting_full"),
        ("v4_minus_logreg_full", "tabpfn4_v4_full", "logistic_regression_full"),
        ("v4_minus_climatology_full", "tabpfn4_v4_full", "climatology_full"),
        ("v4_minus_v35_1M", "tabpfn4_v4_1M", "tabpfn3_5_1M"),
    ):
        if left in series and right in series:
            comparisons.append((name, left, right))
    bootstrap = None
    if comparisons:
        bootstrap = metrics.day_block_bootstrap(
            y_test,
            ts_test,
            series,
            references,
            comparisons,
            n_replicates=config.BOOTSTRAP_REPLICATES,
            seed=config.BOOTSTRAP_SEED,
            metrics=("accuracy", "roc_auc", "pr_auc", "brier", "bss", "log_loss"),
        )

    # Disjoint step-15 summary per symbol.
    disjoint_summary: Dict[str, Any] = {}
    for symbol, dataset in datasets.items():
        test = dataset[dataset["split"] == "test"]
        idx = metrics.disjoint_step15_indices(test["ts_utc"])
        disjoint_summary[symbol] = {
            "step_minutes": int(config.DISJOINT_STEP),
            "rule": "greedy selection of test rows at least 15 minutes apart (non-overlapping 15-bar labels)",
            "n_rows": int(len(idx)),
            "share_of_test": round(float(len(idx)) / float(len(test)), 6),
        }

    # Reliability bins for the primary symbol's full-context arms.
    reliability_primary: Dict[str, Any] = {"symbol": primary, "n_test": int(test_rows), "arms": {}}
    for arm_id, series_key in (
        (LIVE_ARMS[config.V4_MODEL_PATH], "tabpfn4_v4_full"),
        (baselines.HGB_ARM, "%s_full" % baselines.HGB_ARM),
        (baselines.LOGREG_ARM, "%s_full" % baselines.LOGREG_ARM),
        (baselines.CLIMATOLOGY_ARM, "climatology_full"),
    ):
        proba = series.get(series_key)
        if proba is None:
            continue
        reference = references.get(series_key, 0.5)
        overall = metrics.compute_metrics(y_test, proba, reference)
        reliability_primary["arms"][arm_id] = {
            "bins": metrics.reliability_bins(y_test, proba, n_bins=config.ECE_BINS),
            "ece": overall["ece"],
            "brier": overall["brier"],
            "bss": overall["bss"],
        }

    lse_path = Path(results_dir) / "lse_results.json"
    if lse_path.is_file():
        lse_block = json.loads(lse_path.read_text(encoding="utf-8"))
    else:
        lse_block = {
            "status": "not_run",
            "reason": "optional arm; requires LSE_API_KEY; no LSE data is ever committed or published",
            "credit": config.LSE_CREDIT,
        }

    live_status = (
        "complete"
        if live_keys_expected > 0 and live_keys_found >= live_keys_expected
        else ("partial" if live_keys_found > 0 else "empty")
    )
    live_used = live_status == "complete"
    ledger_path = Path(results_dir) / "credit_ledger.json"
    if ledger_path.is_file():
        try:
            live_ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        except Exception:
            live_ledger = {"entries": []}
    else:
        live_ledger = {"entries": []}
    meta: Dict[str, Any] = {
        "execution_mode": {"complete": "live", "partial": "live_partial_cache"}.get(live_status, "offline_baselines"),
        "live_tabpfn_used": live_used,
        "seed": config.SEED,
        "dataset": "Binance Vision Spot monthly 1m klines (BTCUSDT, ETHUSDT; 2024-01..2026-11)",
        "data_manifest": "results/data_manifest.json",
        "licence": config.BINANCE_LICENCE,
        "attribution": config.BINANCE_ATTRIBUTION,
        "target_definition": config.TARGET_DEFINITION,
        "features": list(config.FEATURE_COLUMNS),
        "feature_count": len(config.FEATURE_COLUMNS),
        "split_policy": (
            "Chronological 70/15/15 by rows per symbol; 15-bar embargo at both split boundaries; "
            "120-bar warm-up purge; 15-bar tail purge."
        ),
        "horizon_bars": config.HORIZON_BARS,
        "embargo_bars": config.EMBARGO_BARS,
        "warmup_bars": config.WARMUP_BARS,
        "evaluated_on": "official chronological test split per symbol (evaluated once)",
        "models": {
            "tabpfn4_v4": {"model_path": config.V4_MODEL_PATH, "n_estimators": config.N_ESTIMATORS},
            "tabpfn3_5": {
                "model_path": config.V35_MODEL_PATH,
                "n_estimators": config.N_ESTIMATORS,
                "promoted": bool(preflight and preflight.get("v35_available")),
            },
        },
        "hardware": hardware_info(),
        "live_cache": {
            "file": "results/live_cache.npz",
            "meta": "results/live_cache_meta.json",
            "status": live_status,
            "keys_expected": int(live_keys_expected),
            "keys_found": int(live_keys_found),
            "cached_keys": sorted(cached_live_keys),
            "pending_keys": [p["key"] for p in pending_live],
            "skipped_keys": [s["key"] for s in skipped_live],
            "scope_mode": str((live_scope or {}).get("mode") or "full"),
            "scope_reason": scope_reason,
            "credits_actual_used": int(cache_credits_actual),
            "retries": int(cache_retries),
            "rerun_api_calls": 0,
        },
        "numbers_source": "results/metrics.json",
    }
    payload: Dict[str, Any] = {
        "schema_version": "2.0",
        "door": "door-01-go-big-tabpfn4",
        "meta": meta,
        "embargo": {
            "horizon_bars": config.HORIZON_BARS,
            "embargo_bars": config.EMBARGO_BARS,
            "warmup_bars": config.WARMUP_BARS,
            "tail_purge_bars": config.TAIL_PURGE_BARS,
            "rule": (
                "Drop first 120 grid bars (warm-up), last 15 grid bars (no full forward label), "
                "and the last 15 rows of train and validation at each split boundary."
            ),
        },
        "arms": dict(
            {
                LIVE_ARMS[config.V4_MODEL_PATH]: {
                    "display_name": "TabPFN-4 (v4_default, n_estimators=4)",
                    "engine": "tabpfn_client.TabPFNClassifier",
                    "model_path": config.V4_MODEL_PATH,
                    "n_estimators": config.N_ESTIMATORS,
                },
                LIVE_ARMS[config.V35_MODEL_PATH]: {
                    "display_name": "TabPFN-3.5 (v3.5_default, n_estimators=4)",
                    "engine": "tabpfn_client.TabPFNClassifier",
                    "model_path": config.V35_MODEL_PATH,
                    "n_estimators": config.N_ESTIMATORS,
                },
            },
            **baselines.arm_metadata(),
        ),
        "data": data_block,
        "symbols": symbols_out,
        "utc_day_block_bootstrap": bootstrap,
        "disjoint_step15": disjoint_summary,
        "reliability_primary_full": reliability_primary,
        "preflight": preflight,
        "pending_live_fits": pending_live,
        "skipped_live_fits": skipped_live,
        "live_ledger": live_ledger,
        "lse_optional": lse_block,
    }
    return payload


def write_metrics(payload: Dict[str, Any], results_dir: Path = config.RESULTS_DIR) -> Path:
    path = Path(results_dir) / "metrics.json"
    _write_json(path, payload)
    return path
