"""Model adapters for Door 03 — Track B "In the Wild".

Two interchangeable TabPFN-4 paths share the same fit / predict interface:

* ``LiveTabPFN4Classifier`` — real TabPFN-4 via the local ``tabpfn`` package or
  ``tabpfn_client`` (``TABPFN_API_KEY`` from the environment). Raises
  ``LiveTabPFNUnavailable`` if no real backend is available; never fakes a
  live result.
* ``OfflineTabPFN4Surrogate`` — deterministic, seeded, lightweight sklearn
  surrogate used by ``--offline-demo`` (clearly labelled "TabPFN-4 ·
  offline demo"). It is NOT the TabPFN-4 model.

``predict_positive_proba`` normalises positive-class probabilities from
either adapter (1-D wrapper output) or a plain sklearn estimator (2-D output).
"""
from __future__ import annotations

import os

# Small tabular fits: avoid OpenMP/BLAS thread-pool contention (keeps offline demo fast).
for _thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_var, "1")

from typing import Any, Callable, Dict, Optional

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42

SURROGATE_DEFAULT_PARAMS: Dict[str, Any] = {
    "max_iter": 80,
    "learning_rate": 0.05,
    "max_leaf_nodes": 7,
    "min_samples_leaf": 30,
    "l2_regularization": 1.0,
    "early_stopping": False,
}


class LiveTabPFNUnavailable(RuntimeError):
    """Raised when ``--live`` is requested without a usable TabPFN-4 backend."""


def _positive_proba(raw: Any) -> np.ndarray:
    arr = np.asarray(raw, dtype=float)
    if arr.ndim == 2:
        if arr.shape[1] < 2:
            raise ValueError("predict_proba returned fewer than two columns")
        arr = arr[:, 1]
    if arr.ndim != 1:
        raise ValueError("predict_proba returned an unexpected shape %r" % (arr.shape,))
    return np.clip(arr, 1e-6, 1.0 - 1e-6)


def predict_positive_proba(model: Any, X: Any) -> np.ndarray:
    """Return 1-D positive-class probabilities for any supported model."""
    return _positive_proba(model.predict_proba(X))


def load_live_tabpfn_class() -> Any:
    """Load a real TabPFN-4 classifier class or raise ``LiveTabPFNUnavailable``.

    Order: local ``tabpfn`` package first, then ``tabpfn_client`` when
    ``TABPFN_API_KEY`` is exported. Never returns a surrogate.
    """
    try:
        from tabpfn import TabPFNClassifier  # type: ignore

        return TabPFNClassifier
    except Exception:
        pass
    if os.environ.get("TABPFN_API_KEY"):
        try:
            import tabpfn_client  # type: ignore

            setter = getattr(tabpfn_client, "set_access_token", None)
            if callable(setter):
                setter(os.environ["TABPFN_API_KEY"])
            cls = getattr(tabpfn_client, "TabPFNClassifier", None)
            if cls is not None:
                return cls
        except Exception as exc:
            raise LiveTabPFNUnavailable(
                "Live TabPFN-4 requested (--live) but tabpfn_client could not be loaded: %s" % exc
            ) from exc
    raise LiveTabPFNUnavailable(
        "Live TabPFN-4 requested (--live) but no real backend is available: install the "
        "`tabpfn` package or `tabpfn-client` with TABPFN_API_KEY exported. No live results "
        "were produced; rerun with --offline-demo for the deterministic surrogate."
    )


class LiveTabPFN4Classifier:
    """Thin live TabPFN-4 adapter; exits loudly if the backend is missing."""

    engine_name = "tabpfn4_live"
    display_name = "TabPFN-4 · live"

    def __init__(self, seed: int = SEED, backend_loader: Optional[Callable[[], Any]] = None):
        self.seed = seed
        self._backend_loader = backend_loader or load_live_tabpfn_class
        self.backend: Optional[str] = None
        self._model: Any = None

    def fit(self, X: Any, y: Any) -> "LiveTabPFN4Classifier":
        cls = self._backend_loader()
        try:
            model = cls(random_state=self.seed)
        except TypeError:
            model = cls()
        self._model = model.fit(X, np.asarray(y).astype(int))
        self.backend = getattr(cls, "__module__", "tabpfn")
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("LiveTabPFN4Classifier is not fitted")
        return _positive_proba(self._model.predict_proba(X))


class OfflineTabPFN4Surrogate:
    """Deterministic offline demo surrogate for the TabPFN-4 path.

    HistGradientBoosting with native NaN handling and fixed hyperparameters.
    Results from this adapter must always be labelled "offline demo".
    """

    engine_name = "tabpfn4_offline_surrogate"
    display_name = "TabPFN-4 · offline demo"

    def __init__(self, seed: int = SEED, **overrides: Any):
        params = dict(SURROGATE_DEFAULT_PARAMS)
        params.update(overrides)
        params["random_state"] = seed
        self.params = params
        self._model = HistGradientBoostingClassifier(**params)

    def fit(self, X: Any, y: Any) -> "OfflineTabPFN4Surrogate":
        self._model.fit(X, np.asarray(y).astype(int))
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return _positive_proba(self._model.predict_proba(X))


def make_tabpfn4(mode: str, seed: int = SEED) -> Any:
    """Create the TabPFN-4 path adapter for ``offline-demo`` or ``live``."""
    if mode == "offline-demo":
        return OfflineTabPFN4Surrogate(seed=seed)
    if mode == "live":
        return LiveTabPFN4Classifier(seed=seed)
    raise ValueError("mode must be 'offline-demo' or 'live', got %r" % (mode,))


def build_logistic_pipeline(seed: int = SEED, C: float = 1.0) -> Pipeline:
    """Train-only median imputation + standardisation + logistic regression."""
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=C,
                    max_iter=2000,
                    solver="lbfgs",
                    random_state=seed,
                ),
            ),
        ]
    )
