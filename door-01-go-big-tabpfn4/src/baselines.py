#!/usr/bin/env python3
"""Offline baselines: HistGradientBoosting, Logistic Regression, climatology."""
from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from . import config
except ImportError:  # direct script execution
    import config  # type: ignore

CLIMATOLOGY_ARM = "climatology"
HGB_ARM = "hist_gradient_boosting"
LOGREG_ARM = "logistic_regression"

HGB_PARAMS: Dict[str, Any] = {
    "max_iter": 80,
    "max_leaf_nodes": 31,
    "learning_rate": 0.1,
    "l2_regularization": 1.0,
    "max_bins": 64,
    "early_stopping": False,
    "random_state": config.SEED,
}

LOGREG_PARAMS: Dict[str, Any] = {
    "max_iter": 200,
    "C": 1.0,
    "solver": "lbfgs",
    "random_state": config.SEED,
}


def arm_metadata() -> Dict[str, Dict[str, Any]]:
    return {
        CLIMATOLOGY_ARM: {
            "display_name": "Climatology baseline",
            "engine": "constant context positive rate",
            "hyperparameters": {},
        },
        HGB_ARM: {
            "display_name": "HistGradientBoosting baseline",
            "engine": "sklearn.ensemble.HistGradientBoostingClassifier",
            "hyperparameters": dict(HGB_PARAMS),
        },
        LOGREG_ARM: {
            "display_name": "Logistic Regression baseline",
            "engine": "sklearn.pipeline(SimpleImputer(median), StandardScaler, LogisticRegression)",
            "hyperparameters": dict(LOGREG_PARAMS),
        },
    }


def fit_predict_baseline(
    name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    reference_rate: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fit one baseline on the context rows and return positive-class probabilities."""
    y = np.asarray(y_train, dtype=int)
    if name == CLIMATOLOGY_ARM:
        start = time.perf_counter()
        proba = np.full(len(X_test), float(reference_rate), dtype=float)
        seconds = time.perf_counter() - start
        return proba, {"fit_seconds": 0.0, "predict_seconds": round(seconds, 6)}

    if name == HGB_ARM:
        model = HistGradientBoostingClassifier(**HGB_PARAMS)
    elif name == LOGREG_ARM:
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(**LOGREG_PARAMS),
        )
    else:
        raise ValueError("unknown baseline: %s" % name)

    fit_start = time.perf_counter()
    model.fit(X_train, y)
    fit_seconds = time.perf_counter() - fit_start
    predict_start = time.perf_counter()
    proba = np.asarray(model.predict_proba(X_test), dtype=float)
    predict_seconds = time.perf_counter() - predict_start
    classes = list(getattr(model, "classes_", [0, 1]))
    positive = proba[:, classes.index(1)] if 1 in classes else proba[:, -1]
    return positive, {"fit_seconds": round(fit_seconds, 6), "predict_seconds": round(predict_seconds, 6)}
