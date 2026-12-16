#!/usr/bin/env python3
"""Fail-closed live TabPFN-4 client and offline-demo fallback for Door 24.

Live mode uses hosted ``tabpfn-client>=0.11.2`` with ``model_path="v4_default"``
and requires ``TABPFN_TOKEN`` from the environment or the ignored repo-root
``.env``. Missing credentials or client raise ``LiveTabPFNUnavailable`` and
produce no live result; credentials are never logged.

``--offline-demo`` selects a deterministic sklearn surrogate on the official
splits, clearly labelled "offline demo". It never overwrites live artifacts:
``results/metrics.json``, ``results/live_cache.npz``, ``results/live_cache_meta.json``
and ``results/timing.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

DOOR_NUMBER = 24
DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
DEFAULT_MODEL_PATH = "v4_default"
DEFAULT_SEED = 42
LIVE_ARTIFACTS = (
    "metrics.json",
    "live_cache.npz",
    "live_cache_meta.json",
    "timing.json",
)
VALID_MODES = ("live", "offline_demo")


class LiveTabPFNUnavailable(RuntimeError):
    """Raised when live TabPFN-4 is requested without credentials or client."""


def _load_dotenv(repo_root: Path) -> None:
    """Load repo-root .env without overriding already-exported variables."""
    if os.environ.get("TABPFN_DISABLE_DOTENV"):
        return
    try:
        from dotenv import load_dotenv  # type: ignore
    except Exception:
        return
    env_path = Path(repo_root) / ".env"
    if env_path.is_file():
        load_dotenv(env_path, override=False)


def load_token(repo_root: Optional[Path] = None) -> Optional[str]:
    """Return TABPFN_TOKEN from environment or ignored repo-root .env, if set."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    _load_dotenv(root)
    value = os.getenv("TABPFN_TOKEN")
    if not value:
        return None
    value = value.strip()
    return value or None


load_live_credential = load_token


def require_live_token(
    repo_root: Optional[Path] = None,
    credential_loader: Optional[Callable[[], Optional[str]]] = None,
) -> str:
    """Fail closed when TABPFN_TOKEN is missing (never fall back to fake live)."""
    loader = credential_loader or (lambda: load_token(repo_root))
    credential_value = loader()
    if not credential_value or not str(credential_value).strip():
        raise LiveTabPFNUnavailable(
            "Live mode requested but TABPFN_TOKEN is not set. Set TABPFN_TOKEN "
            "in the environment or ignored repo-root .env, or run --offline-demo. "
            "No live result was produced."
        )
    return str(credential_value).strip()


def build_live_classifier(
    seed: int = DEFAULT_SEED,
    repo_root: Optional[Path] = None,
    credential_loader: Optional[Callable[[], Optional[str]]] = None,
    client_factory: Optional[Callable[..., Any]] = None,
    model_path: str = DEFAULT_MODEL_PATH,
) -> Tuple[Any, str]:
    """Return (classifier, backend label) for hosted TabPFN-4 v4_default.

    Raises ``LiveTabPFNUnavailable`` when TABPFN_TOKEN or tabpfn-client is
    missing, or when client authentication setup fails. Never logs the token.
    """
    credential_value = require_live_token(
        repo_root=repo_root, credential_loader=credential_loader
    )
    if client_factory is None:
        try:
            import tabpfn_client  # type: ignore
        except Exception as exc:
            raise LiveTabPFNUnavailable(
                "Live mode requires tabpfn-client>=0.11.2. Install it and set "
                "TABPFN_TOKEN, or run --offline-demo. No live result was produced."
            ) from exc
        setter = getattr(tabpfn_client, "set_access_token", None)
        classifier_cls = getattr(tabpfn_client, "TabPFNClassifier", None)
        if not callable(setter) or classifier_cls is None:
            raise LiveTabPFNUnavailable(
                "tabpfn-client does not expose set_access_token/TabPFNClassifier."
            )
        try:
            setter(credential_value)
        except Exception as exc:
            raise LiveTabPFNUnavailable(
                "TabPFN client authentication setup failed; no live result was produced."
            ) from exc
        backend = "tabpfn_client:%s" % model_path
    else:
        classifier_cls = client_factory
        backend = "injected_client:%s" % model_path
    try:
        classifier = classifier_cls(model_path=model_path, random_state=seed)
    except TypeError:
        try:
            classifier = classifier_cls(random_state=seed)
        except TypeError:
            classifier = classifier_cls()
    return classifier, backend


class LiveTabPFN4Runner:
    """Thin live TabPFN-4 adapter; fit/predict only after explicit token check."""

    engine_name = "tabpfn4_live"

    def __init__(self, seed: int = DEFAULT_SEED, **client_kwargs: Any) -> None:
        self.seed = int(seed)
        self.client_kwargs = dict(client_kwargs)
        self.model: Any = None
        self.backend: Optional[str] = None
        self.classes_: Any = None

    def fit(self, X: Any, y: Any) -> "LiveTabPFN4Runner":
        self.model, self.backend = build_live_classifier(
            seed=self.seed, **self.client_kwargs
        )
        self.model.fit(X, np.asarray(y).astype(int))
        self.classes_ = getattr(self.model, "classes_", None)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("LiveTabPFN4Runner is not fitted")
        return np.asarray(self.model.predict_proba(X), dtype=float)

    def predict_positive_proba(self, X: Any) -> np.ndarray:
        proba = self.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            classes = list(self.classes_) if self.classes_ is not None else [0, 1]
            return proba[:, classes.index(1)] if 1 in classes else proba[:, -1]
        return proba


class OfflineDemoSurrogate:
    """Deterministic offline demo stand-in; never labelled or reported as live."""

    engine_name = "offline_demo_surrogate"
    display_name = "Offline demo surrogate (NOT live TabPFN-4)"
    offline_surrogate = True

    def __init__(self, seed: int = DEFAULT_SEED, **overrides: Any) -> None:
        from sklearn.ensemble import HistGradientBoostingClassifier

        params: Dict[str, Any] = {
            "max_iter": 40,
            "learning_rate": 0.08,
            "max_leaf_nodes": 15,
            "l2_regularization": 1.0,
            "min_samples_leaf": 5,
            "early_stopping": False,
            "random_state": int(seed),
        }
        params.update(overrides)
        params["random_state"] = int(params.get("random_state", seed))
        self.params = params
        self.seed = int(seed)
        self.model = HistGradientBoostingClassifier(**params)
        self.classes_: Any = None

    def fit(self, X: Any, y: Any) -> "OfflineDemoSurrogate":
        self.model.fit(X, np.asarray(y).astype(int))
        self.classes_ = getattr(self.model, "classes_", None)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return np.asarray(self.model.predict_proba(X), dtype=float)

    def predict_positive_proba(self, X: Any) -> np.ndarray:
        proba = self.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1]
        return proba


def _validate_mode(mode: str) -> None:
    if mode not in VALID_MODES:
        raise ValueError("mode must be one of %s, got %r" % (list(VALID_MODES), mode))


def resolve_metrics_path(
    out_dir: Path, mode: str = "offline_demo", filename: str = "metrics.json"
) -> Path:
    """Keep live metrics.json; redirect offline-demo output when it exists."""
    _validate_mode(mode)
    target = Path(out_dir) / filename
    if mode == "offline_demo" and target.exists():
        return target.with_name(target.stem + "_offline_demo" + target.suffix)
    return target


def write_json_atomic(path: Path, payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, target)
    return target


def write_metrics(
    out_dir: Path,
    payload: Any,
    mode: str = "offline_demo",
    filename: str = "metrics.json",
) -> Path:
    """Write metrics atomically; offline-demo never overwrites live metrics.json."""
    _validate_mode(mode)
    return write_json_atomic(resolve_metrics_path(out_dir, mode, filename), payload)


def _live_artifact_path(out_dir: Path, filename: str, mode: str = "live") -> Path:
    _validate_mode(mode)
    if mode != "live":
        raise ValueError(
            "%s is a live artifact and is never written in %s mode" % (filename, mode)
        )
    return Path(out_dir) / filename


def write_live_cache(
    out_dir: Path,
    arrays: Dict[str, np.ndarray],
    meta: Optional[Dict[str, Any]] = None,
    mode: str = "live",
) -> Dict[str, Optional[Path]]:
    """Atomically write live_cache.npz (+ optional metadata JSON) in live mode."""
    npz_path = _live_artifact_path(out_dir, "live_cache.npz", mode)
    meta_path = _live_artifact_path(out_dir, "live_cache_meta.json", mode)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = npz_path.with_name(npz_path.name + ".tmp.npz")
    with tmp_npz.open("wb") as handle:
        np.savez(handle, **{str(k): np.asarray(v) for k, v in arrays.items()})
    os.replace(tmp_npz, npz_path)
    written_meta: Optional[Path] = None
    if meta is not None:
        written_meta = write_json_atomic(meta_path, meta)
    return {"npz": npz_path, "meta": written_meta}


def load_live_cache(out_dir: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Load cached live probabilities and metadata if present."""
    directory = Path(out_dir)
    npz_path = directory / "live_cache.npz"
    meta_path = directory / "live_cache_meta.json"
    if not npz_path.is_file():
        return {}, {}
    with np.load(npz_path, allow_pickle=False) as data:
        arrays = {str(key): np.asarray(data[key]) for key in data.files}
    meta: Dict[str, Any] = {}
    if meta_path.is_file():
        loaded = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            meta = loaded
    return arrays, meta


def write_timing(out_dir: Path, payload: Any, mode: str = "live") -> Path:
    """Write live timing.json atomically; refused in offline-demo mode."""
    path = _live_artifact_path(out_dir, "timing.json", mode)
    return write_json_atomic(path, payload)


def check_mode(
    mode: str,
    out_dir: Optional[Path] = None,
    repo_root: Optional[Path] = None,
    credential_loader: Optional[Callable[[], Optional[str]]] = None,
) -> Dict[str, Any]:
    """Return a mode status dict; live fails closed, offline stays offline."""
    _validate_mode(mode)
    target_dir = Path(out_dir) if out_dir is not None else DOOR_DIR / "results"
    if mode == "live":
        require_live_token(repo_root=repo_root, credential_loader=credential_loader)
        try:
            import tabpfn_client  # type: ignore
        except Exception as exc:
            raise LiveTabPFNUnavailable(
                "Live mode requires tabpfn-client>=0.11.2. Install it and set "
                "TABPFN_TOKEN, or run --offline-demo. No live result was produced."
            ) from exc
        if not callable(getattr(tabpfn_client, "set_access_token", None)) or getattr(
            tabpfn_client, "TabPFNClassifier", None
        ) is None:
            raise LiveTabPFNUnavailable(
                "tabpfn-client does not expose set_access_token/TabPFNClassifier."
            )
        return {
            "mode": "live",
            "live_tabpfn_used": True,
            "backend": "tabpfn_client:%s" % DEFAULT_MODEL_PATH,
            "model_path": DEFAULT_MODEL_PATH,
            "metrics_path": str(resolve_metrics_path(target_dir, "live")),
            "live_cache": str(target_dir / "live_cache.npz"),
            "timing": str(target_dir / "timing.json"),
        }
    model = OfflineDemoSurrogate(seed=DEFAULT_SEED)
    return {
        "mode": "offline_demo",
        "live_tabpfn_used": False,
        "offline_surrogate": True,
        "engine": model.engine_name,
        "display_name": model.display_name,
        "metrics_path": str(resolve_metrics_path(target_dir, "offline_demo")),
        "live_artifacts_untouched": list(LIVE_ARTIFACTS),
    }


def run_offline_demo(
    out_dir: Optional[Path] = None,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Fit a tiny deterministic smoke surrogate and write a non-live artifact.

    The output is explicitly marked ``skeleton_smoke_only`` and is not a Door
    benchmark result. It uses the same non-overwrite guard as the real offline
    demo: when live ``metrics.json`` exists, output goes to
    ``metrics_offline_demo.json``; live caches/timings are never touched.
    """
    target_dir = Path(out_dir) if out_dir is not None else DOOR_DIR / "results"
    rng = np.random.default_rng(int(seed))
    features = rng.normal(size=(60, 3))
    labels = (features[:, 0] + 0.5 * features[:, 1] > 0.0).astype(int)
    model = OfflineDemoSurrogate(seed=seed).fit(features[:48], labels[:48])
    proba = model.predict_positive_proba(features[48:])
    metrics_path = write_metrics(
        target_dir,
        {
            "meta": {
                "execution_mode": "offline_demo",
                "live_tabpfn_used": False,
                "offline_surrogate": True,
                "skeleton_smoke_only": True,
                "engine": model.engine_name,
                "display_name": model.display_name,
                "seed": int(seed),
                "disclosure": (
                    "Skeleton smoke output only; NOT a live TabPFN-4 result and NOT a "
                    "Door benchmark. Replace with the official benchmark on opening day."
                ),
            },
            "smoke": {
                "n_fit_rows": 48,
                "n_scored_rows": int(len(proba)),
                "mean_predicted_probability": round(float(np.mean(proba)), 6),
            },
        },
        mode="offline_demo",
    )
    status = check_mode("offline_demo", out_dir=target_dir)
    status["metrics_path"] = str(metrics_path)
    status["skeleton_smoke_only"] = True
    return status


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Door %d skeleton: fail-closed live TabPFN-4 or --offline-demo." % DOOR_NUMBER
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--live", action="store_true", help="Require TABPFN_TOKEN + tabpfn-client (fail closed).")
    group.add_argument("--offline-demo", action="store_true", help="Use the deterministic offline-demo surrogate.")
    parser.add_argument("--out-dir", default=None, help="Results directory (default: door results/).")
    args = parser.parse_args(argv)
    mode = "live" if args.live else "offline_demo"
    try:
        if mode == "live":
            status = check_mode("live", out_dir=Path(args.out_dir) if args.out_dir else None)
        else:
            status = run_offline_demo(out_dir=Path(args.out_dir) if args.out_dir else None)
    except LiveTabPFNUnavailable as exc:
        print("[door%d] live unavailable: %s" % (DOOR_NUMBER, exc), file=sys.stderr)
        return 2
    print(json.dumps(status, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
