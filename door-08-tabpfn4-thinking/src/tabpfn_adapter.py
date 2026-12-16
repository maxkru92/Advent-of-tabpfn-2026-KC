"""Live TabPFN-4 / TabPFN-4-Thinking adapter for Door 08.

Uses the hosted ``tabpfn-client >= 0.11.2`` client (``model_path="v4_default"``).
Credentials are read from the repository-root ``.env`` (via python-dotenv) or
the process environment: ``TABPFN_TOKEN`` (preferred, native for tabpfn-client)
or ``TABPFN_API_KEY``.  The credential is never logged, printed or written to
artifacts.

Thinking mode contract (tabpfn-client >= 0.11.2):
* ``thinking_metric="log_loss"``
* pooled multi-context fit with ``group_col="context"`` and
  ``group_time_col="row_order"`` (both columns must be present in X DataFrames)
* never combines thinking mode with ``fit_mode="fit_with_cache"``,
  ``sample_weight`` or ``time_col``.
"""
from __future__ import annotations

import inspect
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_NAMES = ("TABPFN_TOKEN", "TABPFN_API_KEY")
DEFAULT_MODEL_PATH = "v4_default"
DEFAULT_SEED = 42
THINKING_METRIC = "log_loss"
GROUP_COLUMN = "context"
GROUP_TIME_COLUMN = "row_order"


class LiveTabPFNUnavailable(RuntimeError):
    """Raised when live TabPFN-4 execution is requested but not possible."""


def _load_env_file() -> None:
    """Load repo-root .env without overriding already-exported variables."""
    if os.environ.get("TABPFN_DISABLE_DOTENV"):
        return
    try:
        from dotenv import load_dotenv  # type: ignore
    except Exception:
        return
    env_path = REPO_ROOT / ".env"
    if env_path.is_file():
        load_dotenv(env_path, override=False)


def _env_credential() -> str:
    _load_env_file()
    for name in ENV_NAMES:
        value = os.getenv(name)
        if value:
            return value
    return ""


def _default_client_factory() -> Callable[..., Any]:
    try:
        from tabpfn_client import TabPFNClassifier  # type: ignore

        return TabPFNClassifier
    except Exception as exc:
        raise LiveTabPFNUnavailable(
            "Live mode requires the `tabpfn-client>=0.11.2` package (Python >= 3.10) "
            "and TABPFN_TOKEN or TABPFN_API_KEY in the repo-root .env or environment. "
            "Offline evaluation is available via --offline-demo."
        ) from exc


def _authenticate(credential_value: str) -> None:
    try:
        from tabpfn_client import set_access_token  # type: ignore
    except Exception as exc:
        raise LiveTabPFNUnavailable(
            "Live mode requires the `tabpfn-client>=0.11.2` package. "
            "Install it with `uv pip install tabpfn-client>=0.11.2`."
        ) from exc
    try:
        set_access_token(credential_value)
    except Exception as exc:
        raise LiveTabPFNUnavailable("tabpfn-client authentication setup failed.") from exc


def _accepts(parameters: Dict[str, inspect.Parameter], name: str) -> bool:
    if name in parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values())


class LiveTabPFNRunner:
    """Fit/predict adapter for TabPFN-4 v4_default with optional Thinking mode."""

    def __init__(
        self,
        credential: Optional[str] = None,
        client_factory: Optional[Callable[..., Any]] = None,
        model_path: str = DEFAULT_MODEL_PATH,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self._explicit_credential = credential
        self._client_factory = client_factory
        self._model_path = model_path
        self._seed = int(seed)

    def _credential(self) -> str:
        if self._explicit_credential is not None:
            return str(self._explicit_credential)
        return _env_credential()

    def status(self) -> Dict[str, Any]:
        return {
            "backend": "tabpfn_client" if self._client_factory is None else "injected_client",
            "credential_present": bool(self._credential()),
            "model_path": self._model_path,
            "seed": self._seed,
            "thinking_metric": THINKING_METRIC,
            "group_col": GROUP_COLUMN,
            "group_time_col": GROUP_TIME_COLUMN,
            "fit_with_cache_used": False,
            "sample_weight_used": False,
            "time_col_used": False,
        }

    def _build_classifier(self, thinking: bool, thinking_effort: Optional[str]) -> Any:
        credential_value = self._credential()
        if not credential_value:
            raise LiveTabPFNUnavailable(
                "Live mode requires TABPFN_TOKEN or TABPFN_API_KEY in the repo-root .env "
                "or the process environment. Run --offline-demo for the deterministic "
                "surrogate benchmark."
            )
        if self._client_factory is None:
            factory = _default_client_factory()
            _authenticate(credential_value)
        else:
            factory = self._client_factory
        try:
            parameters = dict(inspect.signature(factory).parameters)
        except (TypeError, ValueError):
            parameters = {}
        kwargs: Dict[str, Any] = {}
        if _accepts(parameters, "model_path"):
            kwargs["model_path"] = self._model_path
        elif _accepts(parameters, "model"):
            kwargs["model"] = self._model_path
        if _accepts(parameters, "random_state"):
            kwargs["random_state"] = self._seed
        if thinking:
            effort = str(thinking_effort or "micro")
            if not (
                _accepts(parameters, "thinking_mode") or _accepts(parameters, "thinking_effort")
            ):
                raise LiveTabPFNUnavailable(
                    "Installed TabPFN client does not expose thinking mode flags; cannot run "
                    "TabPFN-4 Thinking ON in live mode with this client version."
                )
            if _accepts(parameters, "thinking_mode"):
                kwargs["thinking_mode"] = True
            if _accepts(parameters, "thinking_effort"):
                kwargs["thinking_effort"] = effort
            if _accepts(parameters, "thinking_metric"):
                kwargs["thinking_metric"] = THINKING_METRIC
            if _accepts(parameters, "group_col"):
                kwargs["group_col"] = GROUP_COLUMN
            if _accepts(parameters, "group_time_col"):
                kwargs["group_time_col"] = GROUP_TIME_COLUMN
        try:
            return factory(**kwargs)
        except LiveTabPFNUnavailable:
            raise
        except Exception as exc:
            raise LiveTabPFNUnavailable(
                "TabPFN client rejected the requested configuration (%s)." % type(exc).__name__
            ) from exc

    def fit(
        self,
        x_train: Any,
        y_train: Any,
        thinking: bool = False,
        thinking_effort: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Fit a fresh TabPFN-4 model and return a model bundle with fit timing."""
        if thinking:
            if not hasattr(x_train, "columns"):
                raise ValueError(
                    "Thinking mode requires a pandas DataFrame X with columns "
                    "'context' and 'row_order' (group_col / group_time_col)."
                )
            missing = [
                col for col in (GROUP_COLUMN, GROUP_TIME_COLUMN) if col not in x_train.columns
            ]
            if missing:
                raise ValueError("Thinking X is missing required group/time columns: %s" % missing)
        classifier = self._build_classifier(thinking=thinking, thinking_effort=thinking_effort)
        start = time.perf_counter()
        classifier.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - start
        server_timings = getattr(classifier, "fit_timings_", None)
        if isinstance(server_timings, dict):
            server_timings = {
                str(k): round(float(v), 6)
                for k, v in server_timings.items()
                if isinstance(v, (int, float))
            }
        else:
            server_timings = None
        return {
            "classifier": classifier,
            "thinking": bool(thinking),
            "thinking_effort": thinking_effort if thinking else None,
            "fit_seconds": float(fit_seconds),
            "server_fit_timings": server_timings,
        }

    def predict_proba(self, model_bundle: Dict[str, Any], x_eval: Any) -> Tuple[np.ndarray, float]:
        """Return (positive-class probabilities, predict seconds) for a fitted bundle."""
        classifier = model_bundle["classifier"] if isinstance(model_bundle, dict) else model_bundle
        start = time.perf_counter()
        proba = np.asarray(classifier.predict_proba(x_eval), dtype=float)
        predict_seconds = time.perf_counter() - start
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1], float(predict_seconds)
        raise LiveTabPFNUnavailable("TabPFN client returned unexpected predict_proba shape")

    def fit_predict(
        self,
        x_train: Any,
        y_train: Any,
        x_eval: Any,
        thinking: bool = False,
        thinking_effort: Optional[str] = None,
    ) -> np.ndarray:
        """Convenience wrapper: fit once and return positive-class probabilities."""
        bundle = self.fit(x_train, y_train, thinking=thinking, thinking_effort=thinking_effort)
        probs, _seconds = self.predict_proba(bundle, x_eval)
        return probs
