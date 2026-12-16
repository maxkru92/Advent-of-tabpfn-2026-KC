#!/usr/bin/env python3
"""Live TabPFN-4 client, prediction cache and model-arm factories for Door 01.

Extracted from ``benchmark_scaling.py``; keeps the live path fail-closed and
never logs credentials. Every symbol is re-exported by the main script.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from .metrics_stats import SEED
except ImportError:  # direct script execution
    from metrics_stats import SEED  # type: ignore

REPO_ROOT = Path(__file__).resolve().parents[2]
LIVE_CREDIT_CAP = 250000


LIVE_ARM_ID = "tabpfn4_live"


OFFLINE_ARM_ID = "tabpfn4_offline_surrogate"


HGB_ARM_ID = "hist_gradient_boosting"


LOGREG_ARM_ID = "logistic_regression"


PRIMARY_ARM_ORDER = (OFFLINE_ARM_ID, HGB_ARM_ID, LOGREG_ARM_ID)


LIVE_ARM_ORDER = (LIVE_ARM_ID, HGB_ARM_ID, LOGREG_ARM_ID)


HGB_SURROGATE_PARAMS: Dict[str, Any] = {
    "max_iter": 55,
    "max_leaf_nodes": 15,
    "learning_rate": 0.07,
    "l2_regularization": 2.0,
    "max_bins": 64,
    "early_stopping": False,
    "random_state": SEED,
}


HGB_BASELINE_PARAMS: Dict[str, Any] = {
    "max_iter": 40,
    "max_leaf_nodes": 31,
    "learning_rate": 0.1,
    "max_bins": 64,
    "early_stopping": False,
    "random_state": SEED,
}


LOGREG_PARAMS: Dict[str, Any] = {
    "max_iter": 250,
    "C": 1.0,
    "solver": "lbfgs",
    "random_state": SEED,
}


class _ProbaArm:
    """Common interface: fit(X, y) + predict_positive_proba(X) -> 1D array."""

    def predict_proba(self, X: Any) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def predict_positive_proba(self, X: Any) -> np.ndarray:
        proba = np.asarray(self.predict_proba(X), dtype=float)
        if proba.ndim == 1:
            return proba
        classes = getattr(self, "classes_", None)
        if classes is None:
            classes = getattr(getattr(self, "model", None), "classes_", [0, 1])
        classes = list(classes)
        if 1 in classes:
            return proba[:, classes.index(1)]
        return proba[:, -1]


class TabPFN4OfflineSurrogate(_ProbaArm):
    """Deterministic offline stand-in for TabPFN-4 (never reported as live)."""

    def __init__(self, seed: int = SEED, params: Optional[Dict[str, Any]] = None) -> None:
        config = dict(HGB_SURROGATE_PARAMS)
        if params:
            config.update(params)
        config["random_state"] = int(config.get("random_state", seed))
        self.params = config
        self.model = HistGradientBoostingClassifier(**config)
        self.classes_ = None

    def fit(self, X: pd.DataFrame, y: Sequence[Any], sample_weight: Optional[Sequence[Any]] = None) -> "TabPFN4OfflineSurrogate":
        weights = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self.model.fit(X, np.asarray(y), sample_weight=weights)
        self.classes_ = self.model.classes_
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)


class HistGradientBoostingArm(_ProbaArm):
    def __init__(self, seed: int = SEED, params: Optional[Dict[str, Any]] = None) -> None:
        config = dict(HGB_BASELINE_PARAMS)
        if params:
            config.update(params)
        config["random_state"] = int(config.get("random_state", seed))
        self.params = config
        self.model = HistGradientBoostingClassifier(**config)

    def fit(self, X: pd.DataFrame, y: Sequence[Any], sample_weight: Optional[Sequence[Any]] = None) -> "HistGradientBoostingArm":
        weights = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self.model.fit(X, np.asarray(y), sample_weight=weights)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)


class LogisticRegressionArm(_ProbaArm):
    def __init__(self, seed: int = SEED, params: Optional[Dict[str, Any]] = None) -> None:
        config = dict(LOGREG_PARAMS)
        if params:
            config.update(params)
        config["random_state"] = int(config.get("random_state", seed))
        self.params = config
        self.model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(**config),
        )

    def fit(self, X: pd.DataFrame, y: Sequence[Any], sample_weight: Optional[Sequence[Any]] = None) -> "LogisticRegressionArm":
        extras: Dict[str, Any] = {}
        if sample_weight is not None:
            extras["logisticregression__sample_weight"] = np.asarray(sample_weight, dtype=float)
        self.model.fit(X, np.asarray(y), **extras)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)


class TabPFN4LiveRunner(_ProbaArm):
    """Adapter around the real TabPFN-4 classifier (tabpfn or tabpfn_client)."""

    def __init__(self, classifier: Any, backend: str) -> None:
        self.model = classifier
        self.backend = backend
        self.classes_ = getattr(classifier, "classes_", None)

    @staticmethod
    def _to_matrix(X: Any) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            return X.to_numpy()
        return np.asarray(X)

    def fit(self, X: Any, y: Sequence[Any], sample_weight: Optional[Sequence[Any]] = None) -> "TabPFN4LiveRunner":
        extras: Dict[str, Any] = {}
        if sample_weight is not None:
            extras["sample_weight"] = np.asarray(sample_weight, dtype=float)
        self.model.fit(X if isinstance(X, pd.DataFrame) else self._to_matrix(X), np.asarray(y), **extras)
        self.classes_ = getattr(self.model, "classes_", None)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        features = X if isinstance(X, pd.DataFrame) else self._to_matrix(X)
        return np.asarray(self.model.predict_proba(features), dtype=float)


class LivePredictionCache:
    """Atomic cache of live probabilities and per-call metadata under results/."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.npz_path = self.directory / "live_cache.npz"
        self.meta_path = self.directory / "live_cache_meta.json"
        self.arrays: Dict[str, np.ndarray] = {}
        self.meta: Dict[str, Dict[str, Any]] = {}
        if self.npz_path.is_file() and self.meta_path.is_file():
            try:
                with np.load(self.npz_path, allow_pickle=False) as data:
                    self.arrays = {key: np.asarray(data[key], dtype=float) for key in data.files}
                loaded = json.loads(self.meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.meta = loaded
            except Exception:
                self.arrays = {}
                self.meta = {}

    def get(self, key: str) -> Optional[Tuple[np.ndarray, Dict[str, Any]]]:
        if key in self.arrays:
            return self.arrays[key], dict(self.meta.get(key, {}))
        return None

    def put(self, key: str, proba: np.ndarray, meta: Dict[str, Any]) -> None:
        self.arrays[key] = np.asarray(proba, dtype=float)
        self.meta[key] = dict(meta)
        tmp_npz = self.npz_path.with_name(self.npz_path.name + ".tmp.npz")
        with tmp_npz.open("wb") as handle:
            np.savez(handle, **self.arrays)
        os.replace(tmp_npz, self.npz_path)
        tmp_meta = self.meta_path.with_name(self.meta_path.name + ".tmp")
        tmp_meta.write_text(json.dumps(self.meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp_meta, self.meta_path)


def estimate_live_cost(X_train: Any, X_test: Any) -> Optional[int]:
    """Server-side quota estimate for one fit+predict call (free; no data upload)."""
    try:
        from tabpfn_client import estimate_cost  # type: ignore

        response = estimate_cost(X_train, X_test)
        value = getattr(response, "estimated_cost", None)
        return int(value) if value is not None else None
    except Exception:
        return None


def _live_fit_predict(
    factory: Callable[[], Any],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_eval: pd.DataFrame,
    cache: LivePredictionCache,
    cache_key: str,
    sample_weight: Optional[np.ndarray],
    quiet: bool,
    live_state: Dict[str, Any],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fit/predict through the live API with cache + quota guard (never logs secrets)."""
    cached = cache.get(cache_key)
    if cached is not None:
        proba, info = cached
        info["cache_hit"] = True
        live_state["cache_hits"] = int(live_state.get("cache_hits", 0)) + 1
        if not quiet:
            print("[door01] cache hit %s" % cache_key)
        return proba, info
    cost = estimate_live_cost(X_train, X_eval)
    existing_cost = sum(int(entry.get("estimated_cost_credits") or 0) for entry in cache.meta.values())
    if cost is not None and existing_cost + cost > LIVE_CREDIT_CAP:
        raise RuntimeError(
            "Live run stopped by credit guard: cached+new estimate %d > cap %d credits."
            % (existing_cost + cost, LIVE_CREDIT_CAP)
        )
    arm = factory()
    fit_start = time.perf_counter()
    arm.fit(X_train, y_train, sample_weight=sample_weight)
    fit_seconds = time.perf_counter() - fit_start
    predict_start = time.perf_counter()
    proba = np.asarray(arm.predict_positive_proba(X_eval), dtype=float)
    predict_seconds = time.perf_counter() - predict_start
    info = {
        "fit_seconds": round(fit_seconds, 3),
        "predict_seconds": round(predict_seconds, 3),
        "estimated_cost_credits": cost,
        "cache_hit": False,
    }
    cache.put(cache_key, proba, info)
    live_state["new_calls"] = int(live_state.get("new_calls", 0)) + 1
    if not quiet:
        print(
            "[door01] live %-28s fit=%.1fs predict=%.1fs est_cost=%s"
            % (cache_key, fit_seconds, predict_seconds, cost)
        )
    return proba, info


def load_live_credential(repo_root: Optional[Path] = None) -> Optional[str]:
    """Load the hosted TabPFN credential from environment or repo-root .env."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(root / ".env", override=False)
    except Exception:
        pass
    return os.getenv("TABPFN_TOKEN") or os.getenv("TABPFN_API_KEY")


def make_live_tabpfn_classifier(
    seed: int = SEED,
    credential_loader: Optional[Callable[[], Optional[str]]] = None,
) -> Tuple[Any, str]:
    """Return a real TabPFN-4 classifier or raise RuntimeError (never fallback)."""
    try:
        from tabpfn_client import TabPFNClassifier as ClientTabPFNClassifier  # type: ignore
        from tabpfn_client import set_access_token  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "Live mode requires the `tabpfn-client>=0.11.2` package. Install it with "
            "`uv pip install 'tabpfn-client>=0.11.2'` and set TABPFN_TOKEN or TABPFN_API_KEY "
            "in the repo-root .env (or environment), or run with `--offline-demo`."
        ) from exc
    loader = credential_loader or load_live_credential
    credential_value = loader()
    if not credential_value:
        raise RuntimeError(
            "Live mode requires TABPFN_TOKEN or TABPFN_API_KEY in the environment or repo-root .env; "
            "set it for `--live` or run with `--offline-demo`."
        )
    set_access_token(credential_value)
    model_path = os.getenv("TABPFN_MODEL_PATH", "v4_default")
    classifier = ClientTabPFNClassifier(model_path=model_path, random_state=seed)
    return classifier, "tabpfn_client:%s" % model_path


def build_arm_factories(
    mode: str,
    seed: int = SEED,
    classifier_factory: Optional[Callable[[], Tuple[Any, str]]] = None,
) -> Tuple[Dict[str, Callable[[], Any]], Dict[str, Dict[str, Any]], str]:
    if mode == "live":
        factory_fn = classifier_factory or (lambda: make_live_tabpfn_classifier(seed=seed))
        classifier, backend = factory_fn()  # validate eagerly
        factories: Dict[str, Callable[[], Any]] = {
            LIVE_ARM_ID: lambda: TabPFN4LiveRunner(classifier, backend),
            HGB_ARM_ID: lambda: HistGradientBoostingArm(seed),
            LOGREG_ARM_ID: lambda: LogisticRegressionArm(seed),
        }
        meta = {
            LIVE_ARM_ID: {
                "display_name": "TabPFN-4 (live)",
                "family": "primary",
                "engine": "tabpfn_live",
                "backend": backend,
                "hyperparameters": {"backend": backend},
            },
            HGB_ARM_ID: {
                "display_name": "HistGradientBoosting baseline",
                "family": "baseline",
                "engine": "sklearn.ensemble.HistGradientBoostingClassifier",
                "hyperparameters": dict(HGB_BASELINE_PARAMS),
            },
            LOGREG_ARM_ID: {
                "display_name": "Logistic Regression baseline",
                "family": "baseline",
                "engine": "sklearn.linear_model.LogisticRegression",
                "hyperparameters": dict(LOGREG_PARAMS),
            },
        }
        return factories, meta, LIVE_ARM_ID

    factories = {
        OFFLINE_ARM_ID: lambda: TabPFN4OfflineSurrogate(seed),
        HGB_ARM_ID: lambda: HistGradientBoostingArm(seed),
        LOGREG_ARM_ID: lambda: LogisticRegressionArm(seed),
    }
    meta = {
        OFFLINE_ARM_ID: {
            "display_name": "TabPFN-4 · offline demo surrogate",
            "family": "primary",
            "engine": "sklearn.ensemble.HistGradientBoostingClassifier",
            "offline_surrogate": True,
            "disclosure": (
                "Offline demo surrogate on the real official splits; NOT a live TabPFN-4 API result. "
                "Use --live with tabpfn/tabpfn_client for real TabPFN-4 inference."
            ),
            "hyperparameters": dict(HGB_SURROGATE_PARAMS),
        },
        HGB_ARM_ID: {
            "display_name": "HistGradientBoosting baseline",
            "family": "baseline",
            "engine": "sklearn.ensemble.HistGradientBoostingClassifier",
            "hyperparameters": dict(HGB_BASELINE_PARAMS),
        },
        LOGREG_ARM_ID: {
            "display_name": "Logistic Regression baseline",
            "family": "baseline",
            "engine": "sklearn.linear_model.LogisticRegression",
            "hyperparameters": dict(LOGREG_PARAMS),
        },
    }
    return factories, meta, OFFLINE_ARM_ID


__all__ = [
    "LIVE_ARM_ID",
    "OFFLINE_ARM_ID",
    "HGB_ARM_ID",
    "LOGREG_ARM_ID",
    "PRIMARY_ARM_ORDER",
    "LIVE_ARM_ORDER",
    "HGB_SURROGATE_PARAMS",
    "HGB_BASELINE_PARAMS",
    "LOGREG_PARAMS",
    "LIVE_CREDIT_CAP",
    "_ProbaArm",
    "TabPFN4OfflineSurrogate",
    "HistGradientBoostingArm",
    "LogisticRegressionArm",
    "TabPFN4LiveRunner",
    "LivePredictionCache",
    "estimate_live_cost",
    "_live_fit_predict",
]
