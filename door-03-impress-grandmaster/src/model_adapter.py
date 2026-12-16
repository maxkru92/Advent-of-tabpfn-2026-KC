"""Model adapters for Door 03 — Track B "In the Wild".

Two interchangeable TabPFN-4 paths share the same fit / predict interface:

* ``LiveTabPFN4Classifier`` — real TabPFN-4 via ``tabpfn-client >= 0.11.2``
  (``model_path="v4_default"``; credentials from ``TABPFN_TOKEN`` or
  ``TABPFN_API_KEY``, loaded from the ignored repo-root ``.env``). Raises
  ``LiveTabPFNUnavailable`` if no real backend or credentials are available;
  never fakes a live result.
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

from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
LIVE_MODEL_PATH = "v4_default"
REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = REPO_ROOT / ".env"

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


def load_env_credentials() -> Optional[str]:
    """Load ignored repo-root ``.env`` and return the hosted API credential.

    ``TABPFN_TOKEN`` is the native tabpfn-client variable; ``TABPFN_API_KEY``
    is accepted as a compatibility fallback. An already-exported CI variable
    wins (``override=False``). The value is never logged.
    """
    try:
        from dotenv import load_dotenv  # type: ignore

        if Path(ENV_PATH).is_file():
            load_dotenv(Path(ENV_PATH), override=False)
    except Exception:
        pass
    return os.getenv("TABPFN_TOKEN") or os.getenv("TABPFN_API_KEY")


def load_live_tabpfn_class() -> Any:
    """Load the real hosted TabPFN-4 classifier or raise ``LiveTabPFNUnavailable``.

    Uses ``tabpfn_client >= 0.11.2`` (``model_path="v4_default"``) with auth
    bridged through ``set_access_token``. Falls back to a local ``tabpfn``
    package only when ``tabpfn_client`` is not installed. Never returns a
    surrogate.
    """
    try:
        import tabpfn_client  # type: ignore
    except Exception as exc:
        try:
            from tabpfn import TabPFNClassifier  # type: ignore

            return TabPFNClassifier
        except Exception:
            raise LiveTabPFNUnavailable(
                "Live TabPFN-4 requested (--live) but neither tabpfn-client nor tabpfn is "
                "installed: %s. No live results were produced; rerun with --offline-demo." % exc
            ) from exc

    credential_value = load_env_credentials()
    if not credential_value:
        raise LiveTabPFNUnavailable(
            "Live TabPFN-4 requested (--live) but no hosted API credential is available. "
            "Set TABPFN_TOKEN (or TABPFN_API_KEY) in the ignored repo-root .env or the "
            "environment. No live results were produced; rerun with --offline-demo."
        )
    try:
        setter = getattr(tabpfn_client, "set_access_token", None)
        if callable(setter):
            setter(credential_value)
        cls = getattr(tabpfn_client, "TabPFNClassifier", None)
    except Exception as exc:
        raise LiveTabPFNUnavailable(
            "Live TabPFN-4 requested (--live) but tabpfn_client authentication failed: %s" % exc
        ) from exc
    if cls is None:
        raise LiveTabPFNUnavailable(
            "Live TabPFN-4 requested (--live) but tabpfn_client.TabPFNClassifier is missing."
        )
    return cls


class LiveTabPFN4Classifier:
    """Thin live TabPFN-4 adapter; exits loudly if the backend is missing."""

    engine_name = "tabpfn4_live"
    display_name = "TabPFN-4 · live (v4_default)"

    def __init__(
        self,
        seed: int = SEED,
        backend_loader: Optional[Callable[[], Any]] = None,
        model_path: str = LIVE_MODEL_PATH,
    ):
        self.seed = seed
        self._backend_loader = backend_loader or load_live_tabpfn_class
        self.model_path = model_path
        self.backend: Optional[str] = None
        self._model: Any = None

    def fit(self, X: Any, y: Any) -> "LiveTabPFN4Classifier":
        cls = self._backend_loader()
        try:
            model = cls(model_path=self.model_path, random_state=self.seed)
        except TypeError:
            try:
                model = cls(random_state=self.seed)
            except TypeError:
                model = cls()
        self._model = model.fit(X, np.asarray(y).astype(int))
        self.backend = getattr(cls, "__module__", "tabpfn_client")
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
