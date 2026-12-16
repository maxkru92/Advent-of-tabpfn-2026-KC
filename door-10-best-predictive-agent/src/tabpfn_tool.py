"""TabPFN-4 tool adapter, fail-closed preflight guardrails and LOFO explanations.

Dual-mode contract
------------------
* ``offline-demo`` (default): deterministic, seeded offline surrogate built from
  scikit-learn on the official splits (fast, no API key or GPU). All outputs are
  labelled ``tabpfn4_offline_surrogate`` / ``TabPFN-4 · offline demo``.
* ``live``: real TabPFN-4 backend via ``tabpfn`` (local) or ``tabpfn_client``
  (remote, requires ``TABPFN_API_KEY`` in the environment). Never falls back
  silently: missing backend or key raises :class:`LiveBackendUnavailable`.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.metrics_utils import entropy_bits, normal_ci_90

SEED = 20261216
DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
SHARED_DATASETS = REPO_ROOT / "shared" / "datasets"
MANIFEST_PATH = SHARED_DATASETS / "MANIFEST.json"
DOOR08_PATH = SHARED_DATASETS / "door08_tabpfn4_thinking.parquet"
DOOR15_PATH = SHARED_DATASETS / "door15_rel_vol_regime.parquet"

READ_ONLY_DATASETS = {
    "door08_tabpfn4_thinking": DOOR08_PATH,
    "door15_rel_vol_regime": DOOR15_PATH,
}
TASK_SCOPE_HORIZON = "0dte"


class LiveBackendUnavailable(RuntimeError):
    """Raised when --live is requested without a usable TabPFN-4 backend."""


def load_manifest() -> Dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def dataset_features(dataset_id: str) -> List[str]:
    for entry in load_manifest()["datasets"]:
        if entry["id"] == dataset_id:
            return list(entry["features"])
    raise KeyError("Unknown dataset id: %s" % dataset_id)


def dataset_meta(dataset_id: str) -> Dict[str, Any]:
    for entry in load_manifest()["datasets"]:
        if entry["id"] == dataset_id:
            return entry
    raise KeyError("Unknown dataset id: %s" % dataset_id)


DOOR08_FEATURES: List[str] = dataset_features("door08_tabpfn4_thinking")
DOOR15_FEATURES: List[str] = dataset_features("door15_rel_vol_regime")


def load_dataset(dataset_id: str) -> pd.DataFrame:
    if dataset_id not in READ_ONLY_DATASETS:
        raise KeyError("Unknown dataset id: %s" % dataset_id)
    return pd.read_parquet(READ_ONLY_DATASETS[dataset_id])


# ---------------------------------------------------------------------------
# Preflight guardrails (fail closed before any TabPFN call)
# ---------------------------------------------------------------------------


@dataclass
class PreflightResult:
    ok: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    checks: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"ok": self.ok, "errors": list(self.errors), "warnings": list(self.warnings), "checks": dict(self.checks)}


def _check_chronology(frame: pd.DataFrame, errors: List[str], checks: Dict[str, Any]) -> None:
    checked = False
    if "ts_utc" in frame.columns:
        ts = pd.to_datetime(frame["ts_utc"], utc=True, errors="coerce")
        if ts.isna().any():
            errors.append("leakage_check_failed: ts_utc contains unparseable timestamps")
        elif not ts.is_monotonic_increasing:
            errors.append("leakage_check_failed: ts_utc is not sorted ascending (reversed or shuffled timestamps)")
        if "split" in frame.columns and not ts.isna().any():
            tmp = pd.DataFrame({"ts": ts.to_numpy(), "split": frame["split"].to_numpy()})
            bounds = []
            for split_name in ("train", "validation", "test"):
                part = tmp[tmp["split"] == split_name]
                if len(part):
                    bounds.append((split_name, float(part["ts"].astype("int64").min()), float(part["ts"].astype("int64").max())))
            for prev, nxt in zip(bounds, bounds[1:]):
                if prev[2] >= nxt[1]:
                    errors.append("leakage_check_failed: timestamp overlap between %s and %s splits" % (prev[0], nxt[0]))
        checked = True
    if "row_order" in frame.columns:
        groups = frame.groupby("context", sort=False) if "context" in frame.columns else [("all", frame)]
        for ctx, part in groups:
            # Keep the incoming row order: sorting first would hide shuffled rows.
            if not part["row_order"].is_monotonic_increasing:
                errors.append("leakage_check_failed: row_order is not increasing in context %s (shuffled or reversed rows)" % ctx)
                break
            if "split" in part.columns:
                split_bounds: List[Tuple[str, int, int]] = []
                for split_name in ("train", "validation", "test"):
                    sub = part[part["split"] == split_name]
                    if len(sub):
                        split_bounds.append((split_name, int(sub["row_order"].min()), int(sub["row_order"].max())))
                for prev, nxt in zip(split_bounds, split_bounds[1:]):
                    if prev[2] >= nxt[1]:
                        errors.append(
                            "leakage_check_failed: split order violates chronology in context %s (%s vs %s)" % (ctx, prev[0], nxt[0])
                        )
                        break
        checked = True
    if not checked:
        checks["chronology_checked"] = False
    else:
        checks["chronology_checked"] = True


def preflight_check(
    frame: pd.DataFrame,
    *,
    feature_columns: Optional[Sequence[str]] = None,
    target_column: str = "target",
    task_type: str = "classification",
    max_rows: int = 500,
    max_features: int = 64,
    require_chronology: bool = True,
) -> PreflightResult:
    """Validate a frame before it reaches the prediction tool. Fail closed."""
    errors: List[str] = []
    warnings: List[str] = []
    checks: Dict[str, Any] = {}

    if not isinstance(frame, pd.DataFrame):
        return PreflightResult(False, ["invalid_frame: expected a pandas DataFrame"], [], {})
    checks["rows"] = int(len(frame))
    if len(frame) == 0:
        errors.append("empty_frame: no rows to score")
    if len(frame) > int(max_rows):
        errors.append("row_limit_exceeded: %d rows > max_rows=%d" % (len(frame), int(max_rows)))

    columns = list(feature_columns) if feature_columns is not None else [c for c in frame.columns if c not in {target_column, "split", "ts_utc", "context", "symbol", "horizon", "row_order"}]
    checks["features"] = int(len(columns))
    if not columns:
        errors.append("no_features: feature_columns is empty")
    if len(columns) > int(max_features):
        errors.append("feature_limit_exceeded: %d features > max_features=%d" % (len(columns), int(max_features)))
    missing_features = [c for c in columns if c not in frame.columns]
    if missing_features:
        errors.append("missing_features: %s" % ", ".join(missing_features[:10]))
    non_numeric: List[str] = []
    for col in columns:
        if col in frame.columns and not pd.api.types.is_numeric_dtype(frame[col]):
            non_numeric.append(col)
    if non_numeric:
        errors.append("non_numeric_features: %s" % ", ".join(non_numeric[:10]))

    checks["task_type"] = task_type
    if task_type not in ("classification", "regression"):
        errors.append("unsupported_task_type: %s (expected classification or regression)" % task_type)

    target_ok = target_column in frame.columns
    checks["target_present"] = bool(target_ok)
    if not target_ok:
        errors.append("missing_target: %s" % target_column)
    elif len(frame) > 0:
        target = frame[target_column]
        if target.isna().any():
            errors.append("target_has_missing_values: %s" % target_column)
        if task_type == "classification":
            invalid = sorted(set(target.dropna().unique().tolist()) - {0, 1, 0.0, 1.0})
            if invalid:
                errors.append("invalid_classification_target: values %s not in {0, 1}" % invalid[:5])
        elif task_type == "regression" and not pd.api.types.is_numeric_dtype(target):
            errors.append("invalid_regression_target: target must be numeric")

    if len(frame) > 0 and columns:
        present = [c for c in columns if c in frame.columns]
        if present:
            missing_fraction = float(frame[present].isna().to_numpy().mean())
            checks["missing_fraction"] = round(missing_fraction, 4)
            if missing_fraction > 0:
                warnings.append("native_nan_preserved: %.2f%% missing feature cells passed through" % (100.0 * missing_fraction))
            all_nan = [c for c in present if frame[c].isna().all()]
            if all_nan:
                checks["all_nan_features"] = all_nan
                warnings.append("all_nan_features: %d column(s) fully missing (kept for native NaN handling)" % len(all_nan))

    checks["chronology_checked"] = False
    if require_chronology and len(frame) > 0:
        _check_chronology(frame, errors, checks)
        if not checks.get("chronology_checked") and not any("leakage_check_failed" in e for e in errors):
            warnings.append("chronology_not_verified: no ts_utc or row_order column present")

    return PreflightResult(ok=not errors, errors=errors, warnings=warnings, checks=checks)


# ---------------------------------------------------------------------------
# TabPFN-4 adapter / tool
# ---------------------------------------------------------------------------


def _default_live_backend() -> Any:
    """Create a live TabPFN-4 classifier or raise LiveBackendUnavailable."""
    try:
        from tabpfn import TabPFNClassifier  # type: ignore

        return TabPFNClassifier(device="cpu")
    except Exception as local_exc:  # pragma: no cover - depends on environment
        local_error = local_exc
    try:
        from tabpfn_client import TabPFNClassifier as RemoteTabPFNClassifier  # type: ignore
    except Exception:
        raise LiveBackendUnavailable(
            "Live TabPFN-4 backend unavailable: install tabpfn (local) or tabpfn_client "
            "and set the TABPFN_API_KEY environment variable for the remote client. "
            "Use --offline-demo for the deterministic offline benchmark."
        ) from local_error
    if not os.environ.get("TABPFN_API_KEY"):
        raise LiveBackendUnavailable(
            "Live TabPFN-4 remote backend needs the TABPFN_API_KEY environment variable; no key found. "
            "Use --offline-demo for the deterministic offline benchmark."
        )
    return RemoteTabPFNClassifier()


class TabPFN4Classifier:
    """Dual-mode classifier wrapper with a stable scikit-learn-like interface."""

    def __init__(
        self,
        mode: str = "offline-demo",
        seed: int = SEED,
        feature_columns: Optional[Sequence[str]] = None,
        live_backend_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        if mode not in ("offline-demo", "live"):
            raise ValueError("mode must be 'offline-demo' or 'live', got %r" % mode)
        self.mode = mode
        self.seed = int(seed)
        self.feature_columns = list(feature_columns) if feature_columns is not None else list(DOOR08_FEATURES)
        self._live_backend_factory = live_backend_factory or _default_live_backend
        self.engine = "tabpfn4_offline_surrogate" if mode == "offline-demo" else "tabpfn4_live"
        self.display_name = "TabPFN-4 · offline demo" if mode == "offline-demo" else "TabPFN-4 · live"
        self.model: Optional[Any] = None
        self.base_model_: Optional[Any] = None
        self.train_medians_: Optional[pd.Series] = None
        self.calibration_: str = "uncalibrated"
        self.n_train_: int = 0
        self.n_validation_: int = 0

    def fit(self, train: pd.DataFrame, validation: Optional[pd.DataFrame] = None) -> "TabPFN4Classifier":
        missing = [c for c in self.feature_columns if c not in train.columns]
        if missing:
            raise ValueError("Training frame misses feature columns: %s" % ", ".join(missing[:8]))
        if "target" not in train.columns:
            raise ValueError("Training frame misses target column")
        X_train = train[self.feature_columns]
        y_train = train["target"].astype(int).to_numpy()
        self.train_medians_ = X_train.median(numeric_only=True).fillna(0.0)
        self.n_train_ = int(len(train))

        if self.mode == "live":
            backend = self._live_backend_factory()
            backend.fit(X_train.to_numpy(dtype=float), y_train)
            self.base_model_ = backend
            self.model = backend
            self.calibration_ = "none"
            if validation is not None and len(validation) >= 20 and validation["target"].nunique() == 2:
                try:
                    calibrated = CalibratedClassifierCV(estimator=FrozenEstimator(backend), method="sigmoid")
                    calibrated.fit(validation[self.feature_columns].to_numpy(dtype=float), validation["target"].astype(int).to_numpy())
                    self.model = calibrated
                    self.calibration_ = "sigmoid_validation"
                    self.n_validation_ = int(len(validation))
                except Exception:
                    self.model = backend
                    self.calibration_ = "none"
            return self

        base = HistGradientBoostingClassifier(
            max_iter=100,
            max_depth=2,
            learning_rate=0.05,
            min_samples_leaf=25,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=self.seed,
        )
        base.fit(X_train, y_train)
        self.base_model_ = base
        self.model = base
        self.calibration_ = "uncalibrated"
        if validation is not None and len(validation) >= 20 and validation["target"].nunique() == 2:
            calibrated = CalibratedClassifierCV(estimator=FrozenEstimator(base), method="sigmoid")
            calibrated.fit(validation[self.feature_columns], validation["target"].astype(int).to_numpy())
            self.model = calibrated
            self.calibration_ = "sigmoid_validation"
            self.n_validation_ = int(len(validation))
        return self

    def _check_fitted(self) -> None:
        if self.model is None:
            raise RuntimeError("TabPFN4Classifier is not fitted; call fit() first")

    def predict_proba_array(self, frame: pd.DataFrame, base: bool = False) -> np.ndarray:
        self._check_fitted()
        missing = [c for c in self.feature_columns if c not in frame.columns]
        if missing:
            raise ValueError("Inference frame misses feature columns: %s" % ", ".join(missing[:8]))
        model = self.base_model_ if base and self.base_model_ is not None else self.model
        if self.mode == "live":
            X = frame[self.feature_columns].to_numpy(dtype=float)
        else:
            X = frame[self.feature_columns]
        proba = np.asarray(model.predict_proba(X), dtype=float)
        return proba[:, 1]

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.predict_proba_array(frame, base=False)

    def explain_prediction(self, row: pd.Series, top_k: int = 5) -> Dict[str, Any]:
        """Single-row explanation via leave-one-feature-out (LOFO) occlusion."""
        self._check_fitted()
        if self.train_medians_ is None:
            raise RuntimeError("Missing training medians for LOFO explanation")
        row_frame = pd.DataFrame([{feat: row[feat] for feat in self.feature_columns}])
        prob = float(self.predict_proba(row_frame)[0])
        n_features = len(self.feature_columns)
        pert = pd.concat([row_frame] * n_features, ignore_index=True)
        for i, feat in enumerate(self.feature_columns):
            median = self.train_medians_.get(feat, 0.0)
            pert.loc[i, feat] = float(median) if pd.notna(median) else np.nan
        pert_probs = self.predict_proba(pert)
        drivers: List[Dict[str, Any]] = []
        for i, feat in enumerate(self.feature_columns):
            raw_value = row_frame.iloc[0][feat]
            delta = prob - float(pert_probs[i])
            if abs(delta) < 1e-4:
                direction = "neutral"
            elif delta > 0:
                direction = "increases"
            else:
                direction = "decreases"
            drivers.append(
                {
                    "feature": feat,
                    "value": None if pd.isna(raw_value) else round(float(raw_value), 6),
                    "replacement_median": None if pd.isna(self.train_medians_.get(feat)) else round(float(self.train_medians_[feat]), 6),
                    "delta_probability": round(float(delta), 4),
                    "direction": direction,
                }
            )
        drivers.sort(key=lambda d: (-abs(d["delta_probability"]), d["feature"]))
        top_drivers = drivers[: max(1, int(top_k))]
        bits = entropy_bits(prob)
        up = [d["feature"] for d in top_drivers if d["delta_probability"] > 0][:2]
        down = [d["feature"] for d in top_drivers if d["delta_probability"] < 0][:2]
        rationale = (
            "Calibrated P(target=1)=%.3f (entropy %.2f bits, confidence %.2f). "
            "Top LOFO drivers: %s.%s%s"
            % (
                prob,
                bits,
                1.0 - bits,
                ", ".join("%s (%+.3f)" % (d["feature"], d["delta_probability"]) for d in top_drivers[:3]),
                (" Upward: %s." % ", ".join(up)) if up else "",
                (" Downward: %s." % ", ".join(down)) if down else "",
            )
        )
        return {
            "probability": round(prob, 4),
            "entropy_bits": round(bits, 4),
            "confidence": round(1.0 - bits, 4),
            "lofo_drivers": top_drivers,
            "rationale": rationale,
        }

    def global_lofo(self, frame: pd.DataFrame, max_rows: int = 120, top_k: int = 10) -> List[Dict[str, Any]]:
        """Aggregate LOFO occlusion importance on a deterministic row sample."""
        self._check_fitted()
        if self.train_medians_ is None:
            raise RuntimeError("Missing training medians for LOFO explanation")
        n = len(frame)
        if n == 0:
            return []
        if n > max_rows:
            step = int(np.ceil(n / float(max_rows)))
            sample = frame.iloc[::step].head(max_rows)
        else:
            sample = frame
        X = sample[self.feature_columns].reset_index(drop=True)
        base_probs = self.predict_proba(X)
        rows: List[Dict[str, Any]] = []
        for feat in self.feature_columns:
            pert = X.copy()
            median = self.train_medians_.get(feat, 0.0)
            pert[feat] = float(median) if pd.notna(median) else np.nan
            delta = base_probs - self.predict_proba(pert)
            mean_delta = float(np.mean(delta))
            mean_abs = float(np.mean(np.abs(delta)))
            if abs(mean_delta) < 1e-4:
                direction = "neutral"
            elif mean_delta > 0:
                direction = "increases"
            else:
                direction = "decreases"
            rows.append(
                {
                    "feature": feat,
                    "mean_abs_delta": round(mean_abs, 4),
                    "mean_delta": round(mean_delta, 4),
                    "direction": direction,
                }
            )
        rows.sort(key=lambda r: (-r["mean_abs_delta"], r["feature"]))
        return rows[: max(1, int(top_k))]


def build_context_windows(
    frame: pd.DataFrame,
    probs: np.ndarray,
    *,
    horizon: str = "0dte",
    n_windows: int = 5,
    threshold: float = 0.58,
) -> List[Dict[str, Any]]:
    """Aggregate calibrated probabilities into chronological context windows."""
    if len(frame) != len(probs):
        raise ValueError("frame and probs must have equal length")
    if n_windows < 2:
        raise ValueError("n_windows must be >= 2")
    tmp = frame[["symbol", "row_order", "target"]].copy().reset_index(drop=True)
    tmp["probability"] = np.asarray(probs, dtype=float)
    windows: List[Dict[str, Any]] = []
    horizon_label = horizon.upper() if horizon == "0dte" else horizon
    for symbol in sorted(tmp["symbol"].unique().tolist()):
        part = tmp[tmp["symbol"] == symbol].sort_values("row_order", kind="mergesort").reset_index(drop=True)
        position_chunks = np.array_split(np.arange(len(part)), int(n_windows))
        for idx, positions in enumerate(position_chunks, start=1):
            if len(positions) == 0:
                continue
            chunk = part.iloc[positions]
            mean_prob = float(chunk["probability"].mean())
            ci_low, ci_high = normal_ci_90(mean_prob, len(chunk))
            windows.append(
                {
                    "label": "%s %s W%d" % (symbol, horizon_label, idx),
                    "symbol": symbol,
                    "window": idx,
                    "n": int(len(chunk)),
                    "row_order_min": int(chunk["row_order"].min()),
                    "row_order_max": int(chunk["row_order"].max()),
                    "probability": round(mean_prob, 4),
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "observed_rate": round(float(chunk["target"].mean()), 4),
                    "above_threshold": bool(mean_prob >= float(threshold)),
                }
            )
    windows.sort(key=lambda w: (-w["probability"], w["label"]))
    return windows


def build_tabpfn_tool(mode: str = "offline-demo", horizon: str = TASK_SCOPE_HORIZON) -> TabPFN4Classifier:
    """Fit the door-08 0DTE tool on official train/validation splits only."""
    df = load_dataset("door08_tabpfn4_thinking")
    subset = df[df["horizon"] == horizon]
    train = subset[subset["split"] == "train"].reset_index(drop=True)
    valid = subset[subset["split"] == "validation"].reset_index(drop=True)
    test = subset[subset["split"] == "test"].reset_index(drop=True)
    tool = TabPFN4Classifier(mode=mode, seed=SEED, feature_columns=DOOR08_FEATURES)
    tool.fit(train, valid)
    tool.test_frame_ = test  # type: ignore[attr-defined]
    tool.horizon_ = horizon  # type: ignore[attr-defined]
    tool.action_threshold_ = 0.58  # type: ignore[attr-defined]
    return tool
