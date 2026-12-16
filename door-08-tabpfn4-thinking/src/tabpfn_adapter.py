"""Live TabPFN-4 Thinking adapter for Door 08.

The offline demo never imports this module's live backend. In ``--live`` mode
the benchmark uses :class:`LiveTabPFNRunner` to call the real TabPFN-4 client
(``tabpfn_client`` with ``TABPFN_API_KEY`` from the environment, or local
``tabpfn``) with the Thinking flag set per variant.
"""
from __future__ import annotations

import inspect
import os
from typing import Any, Callable, Optional

import numpy as np

ENV_KEY_NAME = "TABPFN_API_KEY"  # name only, never a value


class LiveTabPFNUnavailable(RuntimeError):
    """Raised when live TabPFN-4 execution is requested but not possible."""


def _default_client_factory() -> Callable[..., Any]:
    try:
        from tabpfn_client import TabPFNClassifier  # type: ignore

        return TabPFNClassifier
    except Exception:
        pass
    try:
        from tabpfn import TabPFNClassifier  # type: ignore

        return TabPFNClassifier
    except Exception as exc:
        raise LiveTabPFNUnavailable(
            "Live mode requires the `tabpfn-client` (API, needs TABPFN_API_KEY in the "
            "environment) or `tabpfn` (local) package. Offline evaluation is available "
            "without credentials via --offline-demo."
        ) from exc


class LiveTabPFNRunner:
    """Thin adapter with the same ``fit_predict`` interface for OFF and ON variants."""

    def __init__(
        self,
        credential: Optional[str] = None,
        client_factory: Optional[Callable[..., Any]] = None,
        model: Optional[str] = None,
    ) -> None:
        # Only read the credential from the environment; never accept it in logs/args.
        self._credential = credential if credential is not None else os.environ.get(ENV_KEY_NAME)
        self._client_factory = client_factory
        self._model = model

    def status(self) -> dict:
        return {
            "backend": "tabpfn_client" if self._client_factory is None else "injected_client",
            "credential_present": bool(self._credential),
            "model": self._model,
        }

    def fit_predict(
        self,
        x_train: Any,
        y_train: Any,
        x_eval: Any,
        thinking: bool,
    ) -> np.ndarray:
        """Fit a fresh TabPFN-4 classifier and return positive-class probabilities."""
        if not self._credential:
            raise LiveTabPFNUnavailable(
                "Live mode requires %s to be set in the environment (placeholders only in "
                "docs; never commit credentials). Run --offline-demo for the deterministic "
                "evaluation." % ENV_KEY_NAME
            )
        factory = self._client_factory or _default_client_factory()
        kwargs: dict = {}
        try:
            signature = inspect.signature(factory)
            parameters = signature.parameters
        except (TypeError, ValueError):
            parameters = {}
        if "thinking" in parameters:
            kwargs["thinking"] = bool(thinking)
        elif thinking:
            raise LiveTabPFNUnavailable(
                "Installed TabPFN client does not expose a `thinking` flag; cannot run "
                "TabPFN-4 Thinking ON in live mode with this client version."
            )
        # Without a `thinking` parameter, OFF is the client's default behaviour.
        if self._model and "model" in parameters:
            kwargs["model"] = self._model
        try:
            classifier = factory(**kwargs)
        except TypeError as exc:
            raise LiveTabPFNUnavailable(
                "TabPFN client rejected the requested thinking flags (%s)." % exc
            ) from exc
        classifier.fit(x_train, y_train)
        proba = np.asarray(classifier.predict_proba(x_eval), dtype=float)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1]
        raise LiveTabPFNUnavailable("TabPFN client returned unexpected predict_proba shape")
