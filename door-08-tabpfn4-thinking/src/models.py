#!/usr/bin/env python3
"""Offline surrogate models, model metadata and NaN-ablation helpers for Door 08.

Extracted from ``benchmark_thinking.py``; the main script re-exports every symbol
for backward compatibility.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:  # package mode
    from .data import SEED, classification_metrics
except ImportError:  # direct script mode
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from data import SEED, classification_metrics  # type: ignore

OFFLINE_MODELS: Dict[str, Dict[str, Any]] = {
    "thinking_off": {
        "display_name": "TabPFN-4 Thinking OFF · offline demo",
        "engine": "logistic_regression_surrogate",
        "hyperparameters": {
            "imputer": "median (fit on train)",
            "scaler": "standard (fit on train)",
            "C": 0.1,
            "max_iter": 1000,
            "random_state": SEED,
        },
        "compute_note": "Fast linear path: median imputation + logistic regression.",
    },
    "thinking_on": {
        "display_name": "TabPFN-4 Thinking ON · offline demo",
        "engine": "soft_voting_ensemble_surrogate",
        "hyperparameters": {
            "members": [
                "HistGradientBoostingClassifier(native NaN, max_iter=100, max_leaf_nodes=15, lr=0.05, min_samples_leaf=30, l2=5.0)",
                "Pipeline(median imputer, ExtraTreesClassifier(n_estimators=300, min_samples_leaf=8, max_depth=8))",
                "Pipeline(median imputer, RandomForestClassifier(n_estimators=300, min_samples_leaf=8, max_depth=8))",
            ],
            "voting": "soft (equal weights)",
            "random_state": SEED,
        },
        "compute_note": "Heavier nonlinear ensemble; HGB branch consumes native NaNs.",
    },
    "hybrid": {
        "display_name": "Adaptive KC Hybrid Gate · offline demo",
        "engine": "gate(thinking_off -> thinking_on)",
        "hyperparameters": {
            "rule": "ON iff horizon in validation-selected enabled_horizons",
            "selection": "validation split only",
        },
    },
}


def _live_models(selected_effort: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    effort_label = (" · effort=%s" % selected_effort) if selected_effort else ""
    return {
        "thinking_off": {
            "display_name": "TabPFN-4 Thinking OFF · live API",
            "engine": "tabpfn_client(TabPFNClassifier, model_path='v4_default', thinking=False)",
        },
        "thinking_on": {
            "display_name": "TabPFN-4 Thinking ON%s · live API" % effort_label,
            "engine": (
                "tabpfn_client(TabPFNClassifier, model_path='v4_default', thinking_mode=True, "
                "thinking_effort='%s', thinking_metric='log_loss', group_col='context', "
                "group_time_col='row_order')" % (selected_effort or "micro")
            ),
        },
        "hybrid": {
            "display_name": "Adaptive KC Hybrid Gate · live API",
            "engine": "gate(live thinking_off -> live thinking_on on validation-selected horizons)",
        },
    }


def build_offline_estimators() -> Tuple[Any, Any]:
    """Return (Thinking OFF estimator, Thinking ON estimator) with fixed seeds."""
    off = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(C=0.1, max_iter=1000, random_state=SEED)),
        ]
    )
    on = VotingClassifier(
        [
            (
                "hgb_native_nan",
                HistGradientBoostingClassifier(**_hgb_params()),
            ),
            (
                "extra_trees",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        (
                            "model",
                            ExtraTreesClassifier(
                                n_estimators=300,
                                min_samples_leaf=8,
                                max_depth=8,
                                random_state=SEED,
                                n_jobs=1,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "random_forest",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        (
                            "model",
                            RandomForestClassifier(
                                n_estimators=300,
                                min_samples_leaf=8,
                                max_depth=8,
                                random_state=SEED,
                                n_jobs=1,
                            ),
                        ),
                    ]
                ),
            ),
        ],
        voting="soft",
    )
    return off, on


def _positive_proba(estimator: Any, features_frame: pd.DataFrame) -> np.ndarray:
    proba = np.asarray(estimator.predict_proba(features_frame), dtype=float)
    if proba.ndim != 2 or proba.shape[1] < 2:
        raise ValueError("estimator returned unexpected predict_proba shape")
    return proba[:, 1]


def _hgb_params() -> Dict[str, Any]:
    return {
        "max_iter": 100,
        "max_leaf_nodes": 15,
        "learning_rate": 0.05,
        "min_samples_leaf": 30,
        "l2_regularization": 5.0,
        "random_state": SEED,
    }


def _run_offline_ablation(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    features: List[str],
    active_cols: List[str],
    climatology: float,
) -> Dict[str, Any]:
    """Native-NaN (26) vs Active-13 vs median-imputed keep_empty_features (26)."""
    native = HistGradientBoostingClassifier(**_hgb_params()).fit(train[features], train["target"])
    active = HistGradientBoostingClassifier(**_hgb_params()).fit(train[active_cols], train["target"])
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    imputed = Pipeline(
        [
            ("imputer", imputer),
            ("model", HistGradientBoostingClassifier(**_hgb_params())),
        ]
    ).fit(train[features], train["target"])
    arms: Dict[str, Any] = {}
    for key, model, cols in (
        ("native_nan_26", native, features),
        ("active_13", active, active_cols),
        ("median_imputed_keep_empty_26", imputed, features),
    ):
        arms[key] = {
            "n_features": len(cols),
            "validation": classification_metrics(
                _positive_proba(model, validation[cols]), validation["target"], climatology
            ),
            "test": classification_metrics(
                _positive_proba(model, test[cols]), test["target"], climatology
            ),
        }
    arms["active_13"]["features_dropped"] = [c for c in features if c not in active_cols]
    arms["median_imputed_keep_empty_26"]["imputer"] = (
        "SimpleImputer(strategy='median', keep_empty_features=True), fit on train"
    )
    result: Dict[str, Any] = {
        "definition": (
            "Native-NaN (26 features) vs Active-13 (features observed in train) vs "
            "median-imputed with keep_empty_features=True (26 features)."
        ),
        "engine": "sklearn HistGradientBoostingClassifier (offline demo)",
        "arms": arms,
        "test_brier_delta_vs_native": {
            "active_13_minus_native": round(
                arms["active_13"]["test"]["brier"] - arms["native_nan_26"]["test"]["brier"], 6
            ),
            "imputed_minus_native": round(
                arms["median_imputed_keep_empty_26"]["test"]["brier"]
                - arms["native_nan_26"]["test"]["brier"],
                6,
            ),
        },
        "features_active_13": list(active_cols),
        "note": (
            "us10y is all-NaN in train (populated only late in test), so the train-active "
            "feature set has 13 columns; no validation/test data is used to choose features."
        ),
    }
    return result


__all__ = [
    "OFFLINE_MODELS",
    "_live_models",
    "build_offline_estimators",
    "_positive_proba",
    "_hgb_params",
    "_run_offline_ablation",
]
