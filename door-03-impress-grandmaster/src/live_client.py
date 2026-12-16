#!/usr/bin/env python3
"""Model execution and atomic output helpers for Door 03.

This is the Door 03 execution/cache layer next to the existing
``model_adapter.py`` live client. It wraps prediction helpers, the supporting
Door 08 NaN benchmark and atomic JSON writes. The main script re-exports every
symbol for backward compatibility.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

try:  # package import
    from . import data_gate, metrics_stats, model_adapter as ma
    from .data_gate import DOOR08_REL
    from .metrics_stats import SEED, compute_binary_metrics
except ImportError:  # direct script execution
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import data_gate  # type: ignore
    import metrics_stats  # type: ignore
    import model_adapter as ma  # type: ignore
    from data_gate import DOOR08_REL  # type: ignore
    from metrics_stats import SEED, compute_binary_metrics  # type: ignore

def _sanitize(value: Any) -> Any:
    """Recursively make values strict-JSON safe (no NaN/Inf, no numpy types)."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "tolist"):
        return _sanitize(value.tolist())
    if hasattr(value, "item"):
        return _sanitize(value.item())
    return str(value)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    text = json.dumps(_sanitize(payload), indent=2, allow_nan=False) + "\n"
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


class _ImputedModel:
    """Train-only median imputation wrapper around a model adapter."""

    def __init__(self, base: Any):
        self.base = base
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)

    def fit(self, X: Any, y: Any) -> "_ImputedModel":
        self.base.fit(self.imputer.fit_transform(X), y)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.base.predict_proba(self.imputer.transform(X))


def _predict_pair(model: Any, X_first: Any, X_second: Any, mode: str) -> Tuple[np.ndarray, np.ndarray]:
    """Predict two compatible frames; live mode uses one API call to save quota."""
    if mode == "live":
        if isinstance(X_first, pd.DataFrame) and isinstance(X_second, pd.DataFrame):
            combined = pd.concat([X_first, X_second], axis=0)
            prob = ma.predict_positive_proba(model, combined)
        else:
            combined_np = np.concatenate([np.asarray(X_first), np.asarray(X_second)], axis=0)
            prob = ma.predict_positive_proba(model, combined_np)
        cut = len(X_first)
        return prob[:cut], prob[cut:]
    return ma.predict_positive_proba(model, X_first), ma.predict_positive_proba(model, X_second)


def _build_gbdt(seed: int = SEED) -> Any:
    """LightGBM on native-NaN engineered features (HistGB fallback if unavailable)."""
    try:
        from lightgbm import LGBMClassifier  # type: ignore

        return LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=1,
            deterministic=True,
            force_col_wise=True,
            verbose=-1,
        )
    except Exception:
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=seed,
        )


def run_door08_nan_benchmark(
    df08: pd.DataFrame,
    ds_ref: Dict[str, Any],
    seed: int = SEED,
    mode: str = "offline-demo",
) -> Dict[str, Any]:
    """Supporting robustness check: native NaN vs median imputation + indicators on Door 08."""
    features = list(ds_ref["features"])
    train = df08[df08["split"] == "train"]
    val = df08[df08["split"] == "validation"]
    test = df08[df08["split"] == "test"]
    y_train = train["target"].astype(int).to_numpy()
    y_val = val["target"].astype(int).to_numpy()
    y_test = test["target"].astype(int).to_numpy()
    train_rate = float(y_train.mean())

    native = ma.make_tabpfn4(mode, seed).fit(train[features], y_train)
    native_p_val, native_p_test = _predict_pair(native, val[features], test[features], mode)
    native_val = compute_binary_metrics(y_val, native_p_val, train_rate)
    native_test = compute_binary_metrics(y_test, native_p_test, train_rate)

    imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    X_train_imp = imputer.fit_transform(train[features].astype(float))
    X_val_imp = imputer.transform(val[features].astype(float))
    X_test_imp = imputer.transform(test[features].astype(float))
    imputed = ma.make_tabpfn4(mode, seed).fit(X_train_imp, y_train)
    imputed_p_val, imputed_p_test = _predict_pair(imputed, X_val_imp, X_test_imp, mode)
    imputed_val = compute_binary_metrics(y_val, imputed_p_val, train_rate)
    imputed_test = compute_binary_metrics(y_test, imputed_p_test, train_rate)

    all_missing = sorted(f for f in features if float(train[f].isna().mean()) >= 0.999)
    brier_better = native_val["brier"] < imputed_val["brier"]
    pr_better = native_val["pr_auc"] > imputed_val["pr_auc"]
    if brier_better and pr_better:
        interpretation = (
            "Native NaN preservation beat median imputation + missing indicators on BOTH validation "
            "Brier and validation PR-AUC in this supporting Door 08 check."
        )
    else:
        interpretation = (
            "Native NaN preservation did NOT beat median imputation + missing indicators on both "
            "validation metrics (honest result); the main Door 15 gate is unaffected."
        )
    return {
        "dataset": DOOR08_REL,
        "rows": int(len(df08)),
        "features": len(features),
        "native_nan_features_fully_missing": all_missing,
        "execution_mode": mode,
        "metrics_engine": "tabpfn4_live" if mode == "live" else "tabpfn4_offline_surrogate",
        "calibration_reference": "train prevalence climatology",
        "native_nan": {"validation": native_val, "test": native_test},
        "median_imputation_with_indicators": {"validation": imputed_val, "test": imputed_test},
        "native_nan_wins_validation_brier": bool(brier_better),
        "native_nan_wins_validation_pr_auc": bool(pr_better),
        "interpretation": interpretation,
    }


__all__ = [
    "_sanitize",
    "write_json",
    "_ImputedModel",
    "_predict_pair",
    "_build_gbdt",
    "run_door08_nan_benchmark",
]
