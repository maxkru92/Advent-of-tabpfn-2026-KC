#!/usr/bin/env python3
"""Door 03b — MDQO v3.0 Gate-7 & Regime-Control Engine (deterministic reference).

Clean open-source implementation of the MDQO Gate-7 Veto & Uncertainty
Contract and the Schmitt-Trigger Hysteresis Regime State-Machine (P1..P6).
No broker client, no order routing and no credentials are included.

Layers
------
A — TabPFN-4 adapter: hosted ``v4_default`` probabilities (or seeded offline
    surrogate), with content-addressed prediction caching.
B — Gate-7 fail-closed veto: PASS iff ``P_win >= 0.58`` and normalized binary
    entropy ``U <= 0.25``; otherwise VETO / NO_TRADE with ``size_cap = 0``.
C — Regime state-machine P1..P6 with deterministic priority and dynamic
    ``size_cap`` control (0%, 50%, 100%).
D — Desk monitor simulation on the official chronological test split,
    comparing four control modes.
E — Deterministic metrics / telemetry serialization and flat NPZ cache.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED_DIR = REPO_ROOT / "shared"
DOOR15_REL = "shared/datasets/door15_rel_vol_regime.parquet"
DOOR08_REL = "shared/datasets/door08_tabpfn4_thinking.parquet"
MANIFEST_REL = "shared/datasets/MANIFEST.json"
DEFAULT_MANIFEST = REPO_ROOT / MANIFEST_REL

SEED = 42
LIVE_MODEL_PATH = "v4_default"
P_THRESHOLD = 0.58
U_THRESHOLD = 0.25
MACRO_U_ON = 0.35
MACRO_U_OFF = 0.30
P_FLIP_HYSTERESIS = 0.02
NAN_DRIFT_TOLERANCE = 0.015
PIT_AS_OF = pd.Timestamp("2026-09-18 16:00:00+00:00")
SPLITS = ("train", "validation", "test")

MODE_PREFIX = {
    "Unfiltered Raw Signals (No Gate 7)": "unfiltered",
    "Point-Estimate Filter Only (P >= 0.58, no U)": "point_estimate",
    "GBDT Meta-Labeling Gate (HistGradientBoosting)": "gbdt_meta",
    "MDQO Gate-7 TabPFN-4 Live (P >= 0.58 & U <= 0.25 + P1..P6)": "mdqo_gate7",
}


# =============================================================================
# Fail-closed data gate
# =============================================================================

class DataGateError(RuntimeError):
    """Raised when the fail-closed data gate rejects any input contract."""

    def __init__(self, reasons: Sequence[str]):
        self.reasons = list(reasons)
        super().__init__(
            "Fail-closed data gate rejected input (%d issue(s)): %s"
            % (len(self.reasons), "; ".join(self.reasons))
        )


def load_reference(manifest_path: Path = DEFAULT_MANIFEST) -> Dict[str, Dict[str, Any]]:
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    return {entry["id"]: entry for entry in payload.get("datasets", [])}


def _nan_drift(
    df: pd.DataFrame,
    dataset_id: str,
    reference: Dict[str, Dict[str, Any]],
    features: Sequence[str],
    reasons: List[str],
) -> Tuple[float, Optional[str]]:
    ref_entry = reference.get(dataset_id)
    if ref_entry is None:
        reasons.append("%s: schema drift — reference contract missing from MANIFEST.json" % dataset_id)
        return 0.0, None
    expected = ref_entry.get("missing_fraction_by_feature", {})
    max_drift = 0.0
    worst: Optional[str] = None
    for feature in features:
        if feature not in df.columns:
            continue
        if feature not in expected:
            reasons.append("%s: NaN drift — no reference fraction for %s" % (dataset_id, feature))
            continue
        actual = float(df[feature].isna().mean())
        ref_fraction = float(expected[feature])
        drift = abs(actual - ref_fraction)
        if drift > max_drift:
            max_drift, worst = drift, feature
        if drift > NAN_DRIFT_TOLERANCE:
            reasons.append(
                "%s: NaN drift for %s — actual %.4f vs reference %.4f (tolerance %.3f)"
                % (dataset_id, feature, actual, ref_fraction, NAN_DRIFT_TOLERANCE)
            )
    return round(max_drift, 6), worst


def _split_counts_check(
    df: pd.DataFrame,
    dataset_id: str,
    ref: Dict[str, Any],
    reasons: List[str],
) -> Dict[str, int]:
    counts = {split: int((df["split"] == split).sum()) for split in SPLITS} if "split" in df.columns else {}
    expected = dict((ref.get("split") or {}).get("counts") or {})
    if expected:
        for split in SPLITS:
            want = int(expected.get(split, 0))
            got = int(counts.get(split, 0))
            if got != want:
                reasons.append(
                    "%s: split count drift — %s expected %d, got %d"
                    % (dataset_id, split, want, got)
                )
    return counts


def _check_door15(df: pd.DataFrame, reference: Dict[str, Dict[str, Any]]) -> Tuple[Dict[str, Any], List[str]]:
    reasons: List[str] = []
    ref = reference.get("door15_rel_vol_regime")
    if ref is None:
        return {}, ["door15: schema drift — reference contract missing from MANIFEST.json"]
    if not isinstance(df, pd.DataFrame) or df.empty:
        return {}, ["door15: empty dataset"]

    meta_cols = list(ref.get("meta_columns", []))
    features = list(ref.get("features", []))
    expected = set(meta_cols) | set(features) | {"target", "split"}
    missing = sorted(expected - set(df.columns))
    extra = sorted(set(df.columns) - expected)
    if missing:
        reasons.append("door15: schema drift — missing columns: %s" % ", ".join(missing))
    if extra:
        reasons.append("door15: schema drift — unexpected columns: %s" % ", ".join(extra))

    present_features = [f for f in features if f in df.columns]
    non_numeric = [f for f in present_features if not pd.api.types.is_numeric_dtype(df[f])]
    if non_numeric:
        reasons.append("door15: schema drift — non-numeric feature columns: %s" % ", ".join(non_numeric))

    if "target" in df.columns:
        target = pd.to_numeric(df["target"], errors="coerce")
        if target.isna().any():
            reasons.append("door15: target contract violated — NaN or non-numeric target values")
        elif not set(target.unique().tolist()).issubset({0, 1}):
            reasons.append("door15: target contract violated — target must be binary {0, 1}")

    counts: Dict[str, int] = {}
    if "split" in df.columns:
        split_values = set(df["split"].dropna().astype(str).unique().tolist())
        if split_values != set(SPLITS) or df["split"].isna().any():
            reasons.append(
                "door15: split contract violated — expected exactly %s, got %s"
                % (list(SPLITS), sorted(split_values))
            )
        else:
            for split in SPLITS:
                if int((df["split"] == split).sum()) == 0:
                    reasons.append("door15: split contract violated — empty split %s" % split)
            counts = _split_counts_check(df, "door15", ref, reasons)

    ts_summary: Dict[str, Any] = {}
    if "ts_utc" in df.columns:
        ts = df["ts_utc"]
        if not pd.api.types.is_datetime64_any_dtype(ts):
            reasons.append("door15: PIT violation — ts_utc is not datetime64")
        else:
            if ts.isna().any():
                reasons.append("door15: PIT violation — NaT timestamps present")
            tz = getattr(ts.dt, "tz", None)
            if tz is None or str(tz) not in ("UTC", "utc"):
                reasons.append("door15: PIT violation — ts_utc must be timezone-aware UTC")
            if bool(ts.duplicated().any()):
                reasons.append(
                    "door15: PIT violation — %d duplicate timestamp(s)" % int(ts.duplicated().sum())
                )
            if not bool(ts.is_monotonic_increasing):
                reasons.append("door15: PIT violation — ts_utc is not monotonically increasing")
            if ts.notna().any() and ts.max() > PIT_AS_OF:
                reasons.append(
                    "door15: PIT violation — timestamp %s is after the declared as-of bound %s"
                    % (ts.max().isoformat(), PIT_AS_OF.isoformat())
                )
            if "split" in df.columns and not reasons:
                train_ts = df.loc[df["split"] == "train", "ts_utc"]
                val_ts = df.loc[df["split"] == "validation", "ts_utc"]
                test_ts = df.loc[df["split"] == "test", "ts_utc"]
                if not (len(train_ts) and len(val_ts) and len(test_ts)):
                    reasons.append("door15: PIT violation — cannot verify chronological split blocks")
                elif not (
                    train_ts.max() < val_ts.min()
                    and val_ts.max() < test_ts.min()
                    and train_ts.is_monotonic_increasing
                    and val_ts.is_monotonic_increasing
                    and test_ts.is_monotonic_increasing
                ):
                    reasons.append("door15: PIT violation — split blocks are not chronological")
            ts_summary = {
                "timestamp_min": ts.min().isoformat() if ts.notna().any() else None,
                "timestamp_max": ts.max().isoformat() if ts.notna().any() else None,
                "monotonic_increasing": bool(ts.is_monotonic_increasing),
                "duplicate_timestamps": int(ts.duplicated().sum()),
                "as_of_bound": PIT_AS_OF.isoformat(),
            }

    max_drift, worst_feature = _nan_drift(df, "door15_rel_vol_regime", reference, present_features, reasons)
    summary = {
        "dataset_id": "door15_rel_vol_regime",
        "path": DOOR15_REL,
        "rows": int(len(df)),
        "features": len(features),
        "split_counts": counts,
        "max_nan_drift": max_drift,
        "worst_nan_drift_feature": worst_feature,
        "checks": [
            "schema_exact_columns",
            "numeric_feature_dtypes",
            "binary_target_no_nan",
            "official_split_labels_and_counts",
            "pit_timestamps_monotonic_unique_chronological",
            "nan_drift_vs_manifest",
        ],
    }
    summary.update(ts_summary)
    return summary, reasons


def _check_door08(df: pd.DataFrame, reference: Dict[str, Dict[str, Any]]) -> Tuple[Dict[str, Any], List[str]]:
    reasons: List[str] = []
    ref = reference.get("door08_tabpfn4_thinking")
    if ref is None:
        return {}, ["door08: schema drift — reference contract missing from MANIFEST.json"]
    if not isinstance(df, pd.DataFrame) or df.empty:
        return {}, ["door08: empty dataset"]

    meta_cols = list(ref.get("meta_columns", []))
    features = list(ref.get("features", []))
    expected = set(meta_cols) | set(features) | {"target", "split"}
    missing = sorted(expected - set(df.columns))
    extra = sorted(set(df.columns) - expected)
    if missing:
        reasons.append("door08: schema drift — missing columns: %s" % ", ".join(missing))
    if extra:
        reasons.append("door08: schema drift — unexpected columns: %s" % ", ".join(extra))

    present_features = [f for f in features if f in df.columns]
    non_numeric = [f for f in present_features if not pd.api.types.is_numeric_dtype(df[f])]
    if non_numeric:
        reasons.append("door08: schema drift — non-numeric feature columns: %s" % ", ".join(non_numeric))

    if "target" in df.columns:
        target = pd.to_numeric(df["target"], errors="coerce")
        if target.isna().any() or not set(target.unique().tolist()).issubset({0, 1}):
            reasons.append("door08: target contract violated — target must be binary {0, 1} without NaN")

    counts: Dict[str, int] = {}
    if "split" in df.columns:
        split_values = set(df["split"].dropna().astype(str).unique().tolist())
        if split_values != set(SPLITS) or df["split"].isna().any():
            reasons.append(
                "door08: split contract violated — expected exactly %s, got %s"
                % (list(SPLITS), sorted(split_values))
            )
        else:
            counts = _split_counts_check(df, "door08", ref, reasons)

    contexts: List[str] = []
    if all(col in df.columns for col in ("context", "row_order", "split")):
        if df[["context", "row_order", "split"]].isna().any().any():
            reasons.append("door08: PIT violation — NaN in context / row_order / split")
        else:
            contexts = sorted(df["context"].astype(str).unique().tolist())
            for context in contexts:
                sub = df[df["context"].astype(str) == context]
                order = pd.to_numeric(sub["row_order"], errors="coerce")
                if order.isna().any() or not np.allclose(order.to_numpy(), np.arange(len(sub))):
                    reasons.append("door08: PIT violation — row_order is not contiguous 0..n-1 for %s" % context)
                    break
                try:
                    t_max = order[sub["split"] == "train"].max()
                    v = order[sub["split"] == "validation"]
                    t = order[sub["split"] == "test"]
                    if not (len(v) and len(t)) or not (t_max < v.min() and v.max() < t.min()):
                        reasons.append("door08: PIT violation — split blocks not chronological for %s" % context)
                        break
                except Exception:
                    reasons.append("door08: PIT violation — missing split block for %s" % context)
                    break
    else:
        reasons.append("door08: schema drift — context / row_order / split columns required")

    max_drift, worst_feature = _nan_drift(df, "door08_tabpfn4_thinking", reference, present_features, reasons)
    ref_missing = ref.get("missing_fraction_by_feature", {})
    contract_all_missing = sorted(
        feature for feature in present_features if float(ref_missing.get(feature, 0.0)) >= 0.999
    )
    for feature in contract_all_missing:
        if float(df[feature].isna().mean()) < 0.999:
            reasons.append(
                "door08: NaN drift — contract feature %s must stay fully missing (PIT_ONLY_NO_LOOK_AHEAD)"
                % feature
            )
    summary = {
        "dataset_id": "door08_tabpfn4_thinking",
        "path": DOOR08_REL,
        "rows": int(len(df)),
        "features": len(features),
        "contexts": len(contexts),
        "split_counts": counts,
        "max_nan_drift": max_drift,
        "worst_nan_drift_feature": worst_feature,
        "native_nan_contract_features": contract_all_missing,
        "checks": [
            "schema_exact_columns",
            "numeric_feature_dtypes",
            "binary_target_no_nan",
            "official_split_labels_and_counts",
            "context_row_order_pit",
            "nan_drift_vs_manifest",
            "native_nan_contract_preserved",
        ],
    }
    return summary, reasons


def run_data_gate(
    door15: pd.DataFrame,
    door08: pd.DataFrame,
    reference: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Validate both datasets; raise ``DataGateError`` with every reason found."""
    ref = reference if reference is not None else load_reference()
    summary15, reasons15 = _check_door15(door15, ref)
    summary08, reasons08 = _check_door08(door08, ref)
    reasons = reasons15 + reasons08
    if reasons:
        raise DataGateError(reasons)
    return {
        "status": "passed",
        "policy": "fail_closed",
        "reference": MANIFEST_REL,
        "nan_drift_tolerance": NAN_DRIFT_TOLERANCE,
        "checked_before_every_run": True,
        "door15": summary15,
        "door08": summary08,
    }


# =============================================================================
# Layer A — TabPFN-4 adapter (hosted v4_default or labeled offline surrogate)
# =============================================================================

class LiveTabPFNUnavailable(RuntimeError):
    """Raised when live TabPFN-4 is requested without a usable backend."""


def load_env_credentials() -> Optional[str]:
    """Load the ignored repo-root ``.env`` and return the TabPFN credential.

    An already-exported environment variable wins. The value is never logged.
    """
    try:
        from dotenv import load_dotenv  # type: ignore

        env_path = REPO_ROOT / ".env"
        if env_path.is_file():
            load_dotenv(env_path, override=False)
    except Exception:
        pass
    return os.getenv("TABPFN_TOKEN") or os.getenv("TABPFN_API_KEY")


def check_live_backend() -> None:
    """Fail closed before any network call when the live backend is missing."""
    credential_value = load_env_credentials()
    if not credential_value:
        raise LiveTabPFNUnavailable(
            "Live TabPFN-4 requested (--live) but no credential was found. "
            "Set TABPFN_TOKEN (or TABPFN_API_KEY) in the ignored repo-root .env. "
            "No live results were produced; use --offline-demo for a labeled surrogate run."
        )
    try:
        import tabpfn_client  # type: ignore  # noqa: F401
        return
    except Exception:
        try:
            from tabpfn import TabPFNClassifier  # type: ignore  # noqa: F401
            return
        except Exception as exc:
            raise LiveTabPFNUnavailable(
                "Live TabPFN-4 requested (--live) but neither tabpfn-client nor tabpfn is "
                "installed: %s. No live results were produced." % exc
            ) from exc


def _positive_proba(raw: Any) -> np.ndarray:
    arr = np.asarray(raw, dtype=float)
    if arr.ndim == 2:
        if arr.shape[1] < 2:
            raise ValueError("predict_proba returned fewer than two columns")
        arr = arr[:, 1]
    if arr.ndim != 1:
        raise ValueError("predict_proba returned an unexpected shape %r" % (arr.shape,))
    arr = np.clip(arr, 1e-6, 1.0 - 1e-6)
    if not np.all(np.isfinite(arr)):
        raise ValueError("predict_proba returned non-finite values")
    return arr


class TabPFN4Adapter:
    """Fit once and predict validation + test with hosted TabPFN-4 or surrogate.

    Predictions are cached in ``results/cache`` under a content hash that
    includes mode, seed, model path, feature schema and all arrays. This keeps
    tiny test fixtures from ever colliding with the official split cache.
    """

    def __init__(
        self,
        *,
        live: bool = False,
        random_state: int = SEED,
        cache_dir: Optional[Path] = None,
        use_cache: bool = True,
    ):
        self.live = bool(live)
        self.random_state = int(random_state)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else (DOOR_DIR / "results" / "cache")
        self.use_cache = bool(use_cache)

    def _cache_key(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        X_test: np.ndarray,
        feature_cols: Sequence[str],
    ) -> str:
        h = hashlib.sha256()
        h.update(("live" if self.live else "offline_demo").encode())
        h.update(str(self.random_state).encode())
        h.update(LIVE_MODEL_PATH.encode())
        h.update("|".join(str(c) for c in feature_cols).encode())
        for arr in (X_train, y_train, X_val, X_test):
            a = np.ascontiguousarray(arr)
            h.update(str(a.shape).encode())
            h.update(str(a.dtype).encode())
            h.update(a.tobytes())
        return h.hexdigest()[:32]

    def _fit_predict_arrays(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        X_test: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.live:
            check_live_backend()
            credential_value = load_env_credentials()
            assert credential_value is not None
            try:
                import tabpfn_client  # type: ignore

                setter = getattr(tabpfn_client, "set_access_token", None)
                if callable(setter):
                    setter(credential_value)
                cls = tabpfn_client.TabPFNClassifier
                try:
                    model = cls(model_path=LIVE_MODEL_PATH, random_state=self.random_state)
                except TypeError:
                    model = cls(random_state=self.random_state)
            except Exception as exc:
                raise LiveTabPFNUnavailable(
                    "Live TabPFN-4 authentication/backend setup failed: %s" % exc
                ) from exc
        else:
            from sklearn.ensemble import HistGradientBoostingClassifier

            model = HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.05,
                max_depth=6,
                early_stopping=False,
                random_state=self.random_state,
            )

        model.fit(X_train, np.asarray(y_train).astype(int))
        combined = np.concatenate([X_val, X_test], axis=0)
        proba = _positive_proba(model.predict_proba(combined))
        cut = len(X_val)
        return proba[:cut], proba[cut:]

    def fit_predict(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        X_test: np.ndarray,
        *,
        feature_cols: Optional[Sequence[str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        cols = list(feature_cols) if feature_cols is not None else [str(i) for i in range(X_train.shape[1])]
        cache_path: Optional[Path] = None
        if self.use_cache:
            key = self._cache_key(X_train, y_train, X_val, X_test, cols)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = self.cache_dir / ("pred_%s.npz" % key)
            if cache_path.exists():
                try:
                    payload = np.load(cache_path, allow_pickle=False)
                    val_p = np.asarray(payload["val_proba"], dtype=float)
                    test_p = np.asarray(payload["test_proba"], dtype=float)
                    if len(val_p) == len(X_val) and len(test_p) == len(X_test):
                        return val_p, test_p
                except Exception:
                    pass

        val_p, test_p = self._fit_predict_arrays(X_train, y_train, X_val, X_test)
        if cache_path is not None:
            tmp = cache_path.with_name(cache_path.name + ".tmp.npz")
            np.savez_compressed(tmp, val_proba=val_p, test_proba=test_p)
            os.replace(tmp, cache_path)
        return val_p, test_p


# =============================================================================
# Layer B — Gate-7 fail-closed veto & uncertainty contract
# =============================================================================

class Gate7Verdict(Enum):
    PASS = "PASS"
    VETO = "VETO"
    NO_TRADE = "NO_TRADE"


@dataclass(frozen=True)
class Gate7Result:
    """Result of the Gate-7 evaluation for a single prediction."""

    p_win: float
    entropy_u: float
    verdict: Gate7Verdict
    size_cap: float


def normalized_binary_entropy(p: float) -> float:
    """Normalized binary entropy U in [0, 1].

    ``U = -[p*log2(p) + (1-p)*log2(1-p)] / log2(2) = -sum(p*log2(p))``.
    """
    value = float(p)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError("probability must be finite and in [0, 1], got %r" % (p,))
    if value <= 0.0 or value >= 1.0:
        return 0.0
    h = -value * math.log2(value) - (1.0 - value) * math.log2(1.0 - value)
    return max(0.0, min(1.0, h / math.log2(2.0)))


def gate7_evaluate(
    p_win: float,
    *,
    p_threshold: float = P_THRESHOLD,
    u_threshold: float = U_THRESHOLD,
) -> Gate7Result:
    """Fail-closed Gate-7 evaluation.

    PASS only if ``P_win >= 0.58`` AND ``U <= 0.25``. Invalid or non-finite
    probabilities fail closed as NO_TRADE. All other outcomes are VETO.
    """
    try:
        p = float(p_win)
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError("invalid probability")
        u = normalized_binary_entropy(p)
    except (TypeError, ValueError):
        return Gate7Result(p_win=0.0, entropy_u=1.0, verdict=Gate7Verdict.NO_TRADE, size_cap=0.0)
    if p >= float(p_threshold) and u <= float(u_threshold):
        return Gate7Result(p_win=p, entropy_u=u, verdict=Gate7Verdict.PASS, size_cap=1.0)
    return Gate7Result(p_win=p, entropy_u=u, verdict=Gate7Verdict.VETO, size_cap=0.0)


# =============================================================================
# Layer C — Regime state-machine P1..P6 with Schmitt-trigger hysteresis
# =============================================================================

class RegimeState(Enum):
    P1_REGIME_LOCKED = "P1_REGIME_LOCKED"
    P2_REGIME_MACRO_ALARM = "P2_REGIME_MACRO_ALARM"
    P3_REGIME_FLIP_TRANSITION = "P3_REGIME_FLIP_TRANSITION"
    P4_REGIME_ACCEL_NEG = "P4_REGIME_ACCEL_NEG"
    P5_REGIME_FLOW_PRESSURE = "P5_REGIME_FLOW_PRESSURE"
    P6_REGIME_GAMMA_CORRIDOR = "P6_REGIME_GAMMA_CORRIDOR"


@dataclass
class RegimeTelemetry:
    """Telemetry snapshot for regime evaluation at one timestamp."""

    p_win: float
    entropy_u: float
    hard_lock: bool = False           # P1: data failure / drawdown breach / singularity lock
    macro_alarm: bool = False         # P2: U > 0.35 or explicit macro break
    regime_flip: bool = False         # P3: P_win centerline crossing
    accel_negative: bool = False      # P4: RV acceleration proxy
    flow_pressure: bool = False       # P5: order-flow pressure proxy
    gamma_corridor: bool = True       # P6: default dealer-gamma corridor


@dataclass
class RegimeStateMachine:
    """Deterministic P1..P6 priority state-machine with dynamic size caps.

    Priority: P1 > P2 > P3 > P4 > P5 > P6.
    Size caps: P1=0%, P2=50%, P3=50%, P4=0%, P5=50%, P6=100%.
    Schmitt-trigger hysteresis: P2 enters at U > 0.35 and stays while
    U >= 0.30; P3 holds while ``|P_win - 0.5| <= 0.02`` after a crossing.
    P1 is the hard lock for data/drawdown/singularity failures.
    """

    u_macro_alarm_on: float = MACRO_U_ON
    u_macro_alarm_off: float = MACRO_U_OFF
    p_flip_threshold: float = 0.50
    p_flip_hysteresis: float = P_FLIP_HYSTERESIS

    current_state: RegimeState = RegimeState.P6_REGIME_GAMMA_CORRIDOR
    _prev_p_win: Optional[float] = None
    _state_history: List[Tuple[int, RegimeState]] = field(default_factory=list)

    SIZE_CAPS = {
        RegimeState.P1_REGIME_LOCKED: 0.0,
        RegimeState.P2_REGIME_MACRO_ALARM: 0.5,
        RegimeState.P3_REGIME_FLIP_TRANSITION: 0.5,
        RegimeState.P4_REGIME_ACCEL_NEG: 0.0,
        RegimeState.P5_REGIME_FLOW_PRESSURE: 0.5,
        RegimeState.P6_REGIME_GAMMA_CORRIDOR: 1.0,
    }

    def evaluate(self, telemetry: RegimeTelemetry, step: int) -> Tuple[RegimeState, float]:
        """Evaluate one state step in strict priority order."""
        prev_state = self.current_state
        p = float(telemetry.p_win)
        u = float(telemetry.entropy_u)

        flip_crossed = bool(telemetry.regime_flip)
        if self._prev_p_win is not None:
            prev_side = self._prev_p_win >= self.p_flip_threshold
            curr_side = p >= self.p_flip_threshold
            if prev_side != curr_side:
                flip_crossed = True

        # P1: hard lock (data failure, drawdown breach, singularity lock).
        if telemetry.hard_lock:
            new_state = RegimeState.P1_REGIME_LOCKED
        # P2: macro alarm enters at U > 0.35; Schmitt hysteresis holds while U >= 0.30.
        elif telemetry.macro_alarm or u > self.u_macro_alarm_on:
            new_state = RegimeState.P2_REGIME_MACRO_ALARM
        elif prev_state == RegimeState.P2_REGIME_MACRO_ALARM and u >= self.u_macro_alarm_off:
            new_state = RegimeState.P2_REGIME_MACRO_ALARM
        # P3: flip transition; holds inside the 2-point deadband around 0.50.
        elif flip_crossed:
            new_state = RegimeState.P3_REGIME_FLIP_TRANSITION
        elif (
            prev_state == RegimeState.P3_REGIME_FLIP_TRANSITION
            and abs(p - self.p_flip_threshold) <= self.p_flip_hysteresis
        ):
            new_state = RegimeState.P3_REGIME_FLIP_TRANSITION
        # P4: negative RV acceleration proxy.
        elif telemetry.accel_negative:
            new_state = RegimeState.P4_REGIME_ACCEL_NEG
        # P5: flow pressure proxy.
        elif telemetry.flow_pressure:
            new_state = RegimeState.P5_REGIME_FLOW_PRESSURE
        # P6: default dealer-gamma corridor.
        else:
            new_state = RegimeState.P6_REGIME_GAMMA_CORRIDOR

        self.current_state = new_state
        self._prev_p_win = p
        self._state_history.append((int(step), new_state))
        return new_state, self.SIZE_CAPS[new_state]

    def get_history(self) -> List[Tuple[int, RegimeState]]:
        return list(self._state_history)


# =============================================================================
# Layer D — Desk monitor simulation (walk-forward on official test split)
# =============================================================================

class ControlMode(Enum):
    UNFILTERED = "Unfiltered Raw Signals (No Gate 7)"
    POINT_ESTIMATE = "Point-Estimate Filter Only (P >= 0.58, no U)"
    GBDT_META = "GBDT Meta-Labeling Gate (HistGradientBoosting)"
    MDQO_GATE7 = "MDQO Gate-7 TabPFN-4 Live (P >= 0.58 & U <= 0.25 + P1..P6)"


@dataclass
class DeskMonitorConfig:
    """Configuration for the desk monitor simulation."""

    train_rows: int
    val_rows: int
    test_rows: int
    feature_cols: List[str]
    target_col: str = "target"
    split_col: str = "split"
    p_threshold: float = P_THRESHOLD
    u_threshold: float = U_THRESHOLD
    live: bool = False
    random_state: int = SEED
    use_cache: bool = True


@dataclass
class DeskMonitorResult:
    """Results for one control mode on the official test split."""

    mode: ControlMode
    test_probas: np.ndarray
    test_targets: np.ndarray
    gate7_results: List[Gate7Result]
    regime_states: List[RegimeState]
    regime_caps: np.ndarray
    size_caps: np.ndarray
    full_metrics: Dict[str, Any]
    selected_metrics: Optional[Dict[str, Any]]
    n_pass: int
    n_trades: int
    pass_rate: float
    trade_rate: float
    avg_size_cap: float
    selective_win_rate: Optional[float]
    max_drawdown: float
    timing_ms: float
    brier: Optional[float]
    brier_skill_score: Optional[float]
    roc_auc: float
    pr_auc: float
    log_loss: Optional[float]
    ece: Optional[float]


def expected_calibration_error(y_true: Any, y_prob: Any, n_bins: int = 10) -> float:
    """Equal-width Expected Calibration Error in [0, 1]."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    if len(y) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for bin_id in range(n_bins):
        mask = bin_ids == bin_id
        if mask.any():
            ece += (mask.sum() / float(len(y))) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def compute_binary_metrics(
    y_true: Any,
    y_prob: Any,
    train_positive_rate: float,
) -> Dict[str, Any]:
    """ROC-AUC, PR-AUC, Brier, BSS, Log-Loss and ECE against train climatology."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    if len(y) == 0:
        raise ValueError("cannot compute metrics on an empty array")
    if len(np.unique(y)) < 2:
        roc_auc = 0.5
        pr_auc = float(np.mean(y))
    else:
        roc_auc = float(roc_auc_score(y, p))
        pr_auc = float(average_precision_score(y, p))
    brier = float(np.mean((y - p) ** 2))
    prevalence = float(train_positive_rate)
    brier_clim = float(np.mean((y - prevalence) ** 2))
    bss = 1.0 - (brier / brier_clim) if brier_clim > 0 else 0.0
    ll = float(log_loss(y, p, labels=[0, 1]))
    ece = expected_calibration_error(y, p, n_bins=10)
    return {
        "n": int(len(y)),
        "positives": int(np.sum(y)),
        "positive_rate": float(np.mean(y)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier": brier,
        "brier_climatology": brier_clim,
        "brier_skill_score": bss,
        "log_loss": ll,
        "ece": ece,
    }


def brier_skill_score(y_true: Any, y_prob: Any, train_positive_rate: Optional[float] = None) -> float:
    """Brier Skill Score vs a constant train-prevalence climatology."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    prevalence = float(np.mean(y)) if train_positive_rate is None else float(train_positive_rate)
    brier_model = float(np.mean((y - p) ** 2))
    brier_clim = float(np.mean((y - prevalence) ** 2))
    if brier_clim == 0.0:
        return 0.0
    return 1.0 - brier_model / brier_clim


def max_drawdown(returns: Any) -> float:
    """Maximum drawdown of an equity curve built from unitless proxy returns."""
    arr = np.asarray(returns, dtype=float)
    if arr.size == 0:
        return 0.0
    equity = np.cumprod(1.0 + arr)
    peak = np.maximum.accumulate(equity)
    dd = (equity - peak) / peak
    return float(np.min(dd))


def _build_regime_telemetry(
    probs: np.ndarray,
    entropies: np.ndarray,
    features: pd.DataFrame,
) -> List[RegimeTelemetry]:
    """Build deterministic PIT regime telemetry from probabilities + features."""
    rv4 = features["rv_4h"].to_numpy(dtype=float) if "rv_4h" in features.columns else None
    rv24 = features["rv_24h"].to_numpy(dtype=float) if "rv_24h" in features.columns else None
    volz = features["volume_z_120"].to_numpy(dtype=float) if "volume_z_120" in features.columns else None
    telemetry: List[RegimeTelemetry] = []
    for i in range(len(probs)):
        u = float(entropies[i])
        accel_negative = False
        if rv4 is not None and rv24 is not None:
            a, b = rv4[i], rv24[i]
            if np.isfinite(a) and np.isfinite(b) and b > 0:
                accel_negative = bool(a < b)
        flow_pressure = False
        if volz is not None:
            z = volz[i]
            flow_pressure = bool(np.isfinite(z) and abs(z) >= 2.5)
        telemetry.append(
            RegimeTelemetry(
                p_win=float(probs[i]),
                entropy_u=u,
                hard_lock=False,
                macro_alarm=bool(u > MACRO_U_ON),
                regime_flip=False,
                accel_negative=accel_negative,
                flow_pressure=flow_pressure,
                gamma_corridor=True,
            )
        )
    return telemetry


def _run_regime_sequence(
    probs: np.ndarray,
    entropies: np.ndarray,
    features: pd.DataFrame,
) -> Tuple[List[RegimeState], np.ndarray]:
    sm = RegimeStateMachine()
    states: List[RegimeState] = []
    caps: List[float] = []
    for i, tel in enumerate(_build_regime_telemetry(probs, entropies, features)):
        state, cap = sm.evaluate(tel, i)
        states.append(state)
        caps.append(cap)
    return states, np.asarray(caps, dtype=float)


def run_desk_monitor(
    config: DeskMonitorConfig,
    df: pd.DataFrame,
    *,
    offline_demo: bool = False,
) -> Dict[ControlMode, DeskMonitorResult]:
    """Run walk-forward desk monitor simulation on the official test split.

    Four control modes:
    1. UNFILTERED — 100% exposure, no Gate-7 veto.
    2. POINT_ESTIMATE — P >= 0.58 only, ignores entropy U and regime caps.
    3. GBDT_META — HistGradientBoosting probability gate at P >= 0.58.
    4. MDQO_GATE7 — Gate-7 (P >= 0.58 AND U <= 0.25) + P1..P6 size caps.
    """
    train_mask = df[config.split_col] == "train"
    val_mask = df[config.split_col] == "validation"
    test_mask = df[config.split_col] == "test"
    if not (train_mask.any() and val_mask.any() and test_mask.any()):
        raise ValueError("train, validation and test splits must all be non-empty")
    missing_cols = [c for c in config.feature_cols if c not in df.columns]
    if missing_cols:
        raise ValueError("missing feature columns: %s" % ", ".join(missing_cols))

    X_train = df.loc[train_mask, config.feature_cols].to_numpy(dtype=float)
    y_train = df.loc[train_mask, config.target_col].to_numpy(dtype=int)
    X_val = df.loc[val_mask, config.feature_cols].to_numpy(dtype=float)
    y_val = df.loc[val_mask, config.target_col].to_numpy(dtype=int)
    X_test = df.loc[test_mask, config.feature_cols].to_numpy(dtype=float)
    y_test = df.loc[test_mask, config.target_col].to_numpy(dtype=int)
    test_features = df.loc[test_mask, config.feature_cols].reset_index(drop=True)
    train_prev = float(np.mean(y_train))

    adapter = TabPFN4Adapter(
        live=bool(config.live) and not offline_demo,
        random_state=config.random_state,
        use_cache=config.use_cache,
    )
    val_probas_tabpfn, test_probas_tabpfn = adapter.fit_predict(
        X_train, y_train, X_val, X_test, feature_cols=config.feature_cols
    )

    from sklearn.impute import SimpleImputer
    from sklearn.ensemble import HistGradientBoostingClassifier

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)
    gbdt = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.05,
        max_depth=6,
        early_stopping=False,
        random_state=config.random_state,
    )
    gbdt.fit(X_train_imp, y_train)
    test_probas_gbdt = _positive_proba(gbdt.predict_proba(X_test_imp))

    n_test = len(y_test)
    results: Dict[ControlMode, DeskMonitorResult] = {}

    def _assemble(
        mode: ControlMode,
        probs: np.ndarray,
        gate7_results: List[Gate7Result],
        regime_states: List[RegimeState],
        regime_caps: np.ndarray,
        effective_caps: np.ndarray,
        elapsed_ms: float,
    ) -> DeskMonitorResult:
        pass_mask = np.asarray([g.verdict == Gate7Verdict.PASS for g in gate7_results], dtype=bool)
        trade_mask = effective_caps > 0.0
        full_metrics = compute_binary_metrics(y_test, probs, train_prev)
        selected_metrics = (
            compute_binary_metrics(y_test[trade_mask], probs[trade_mask], train_prev)
            if int(trade_mask.sum()) > 0
            else None
        )
        # Unitless 1%-scaled proxy return per test bar (max +/-0.5% per bar).
        proxy_returns = 0.01 * (probs - 0.5) * (y_test * 2 - 1) * effective_caps
        dd = max_drawdown(proxy_returns)
        n_pass = int(pass_mask.sum())
        n_trades = int(trade_mask.sum())
        sel = selected_metrics or {}
        return DeskMonitorResult(
            mode=mode,
            test_probas=np.asarray(probs, dtype=float),
            test_targets=np.asarray(y_test, dtype=int),
            gate7_results=gate7_results,
            regime_states=regime_states,
            regime_caps=np.asarray(regime_caps, dtype=float),
            size_caps=np.asarray(effective_caps, dtype=float),
            full_metrics=full_metrics,
            selected_metrics=selected_metrics,
            n_pass=n_pass,
            n_trades=n_trades,
            pass_rate=float(n_pass / n_test) if n_test else 0.0,
            trade_rate=float(n_trades / n_test) if n_test else 0.0,
            avg_size_cap=float(np.mean(effective_caps)) if n_test else 0.0,
            selective_win_rate=float(sel.get("positive_rate")) if selected_metrics else None,
            max_drawdown=dd,
            timing_ms=float(elapsed_ms),
            brier=float(sel.get("brier")) if selected_metrics else None,
            brier_skill_score=float(sel.get("brier_skill_score")) if selected_metrics else None,
            roc_auc=float(full_metrics["roc_auc"]),
            pr_auc=float(full_metrics["pr_auc"]),
            log_loss=float(sel.get("log_loss")) if selected_metrics else None,
            ece=float(sel.get("ece")) if selected_metrics else None,
        )

    # --- Mode 1: Unfiltered (100% exposure, no Gate 7) ---
    start = time.perf_counter()
    entropies_tabpfn = np.asarray([normalized_binary_entropy(p) for p in test_probas_tabpfn])
    gate7_unfiltered = [
        Gate7Result(p_win=float(p), entropy_u=float(u), verdict=Gate7Verdict.PASS, size_cap=1.0)
        for p, u in zip(test_probas_tabpfn, entropies_tabpfn)
    ]
    states_unfiltered, caps_regime_unfiltered = _run_regime_sequence(
        test_probas_tabpfn, entropies_tabpfn, test_features
    )
    effective_unfiltered = np.ones(n_test, dtype=float)
    results[ControlMode.UNFILTERED] = _assemble(
        ControlMode.UNFILTERED,
        test_probas_tabpfn,
        gate7_unfiltered,
        states_unfiltered,
        caps_regime_unfiltered,
        effective_unfiltered,
        (time.perf_counter() - start) * 1000.0,
    )

    # --- Mode 2: Point-Estimate Filter Only (P >= 0.58, ignores U) ---
    start = time.perf_counter()
    gate7_point = []
    for p, u in zip(test_probas_tabpfn, entropies_tabpfn):
        passed = bool(p >= config.p_threshold)
        gate7_point.append(
            Gate7Result(
                p_win=float(p),
                entropy_u=float(u),
                verdict=Gate7Verdict.PASS if passed else Gate7Verdict.VETO,
                size_cap=1.0 if passed else 0.0,
            )
        )
    effective_point = np.asarray(
        [1.0 if g.verdict == Gate7Verdict.PASS else 0.0 for g in gate7_point], dtype=float
    )
    results[ControlMode.POINT_ESTIMATE] = _assemble(
        ControlMode.POINT_ESTIMATE,
        test_probas_tabpfn,
        gate7_point,
        states_unfiltered,
        caps_regime_unfiltered,
        effective_point,
        (time.perf_counter() - start) * 1000.0,
    )

    # --- Mode 3: GBDT meta-labeling gate (HistGradientBoosting, P >= 0.58) ---
    start = time.perf_counter()
    entropies_gbdt = np.asarray([normalized_binary_entropy(p) for p in test_probas_gbdt])
    gate7_gbdt = []
    for p, u in zip(test_probas_gbdt, entropies_gbdt):
        passed = bool(p >= config.p_threshold)
        gate7_gbdt.append(
            Gate7Result(
                p_win=float(p),
                entropy_u=float(u),
                verdict=Gate7Verdict.PASS if passed else Gate7Verdict.VETO,
                size_cap=1.0 if passed else 0.0,
            )
        )
    states_gbdt, caps_regime_gbdt = _run_regime_sequence(
        test_probas_gbdt, entropies_gbdt, test_features
    )
    effective_gbdt = np.asarray(
        [1.0 if g.verdict == Gate7Verdict.PASS else 0.0 for g in gate7_gbdt], dtype=float
    )
    results[ControlMode.GBDT_META] = _assemble(
        ControlMode.GBDT_META,
        test_probas_gbdt,
        gate7_gbdt,
        states_gbdt,
        caps_regime_gbdt,
        effective_gbdt,
        (time.perf_counter() - start) * 1000.0,
    )

    # --- Mode 4: MDQO Gate-7 (P >= 0.58 AND U <= 0.25 + P1..P6 size caps) ---
    start = time.perf_counter()
    gate7_mdqo = [
        gate7_evaluate(p, p_threshold=config.p_threshold, u_threshold=config.u_threshold)
        for p in test_probas_tabpfn
    ]
    states_mdqo, caps_regime_mdqo = _run_regime_sequence(
        test_probas_tabpfn, entropies_tabpfn, test_features
    )
    effective_mdqo = np.asarray(
        [
            min(float(cap), float(g.size_cap))
            for cap, g in zip(caps_regime_mdqo, gate7_mdqo)
        ],
        dtype=float,
    )
    results[ControlMode.MDQO_GATE7] = _assemble(
        ControlMode.MDQO_GATE7,
        test_probas_tabpfn,
        gate7_mdqo,
        states_mdqo,
        caps_regime_mdqo,
        effective_mdqo,
        (time.perf_counter() - start) * 1000.0,
    )

    return results


# =============================================================================
# Layer E — Deterministic metrics / telemetry serialization
# =============================================================================

def _sanitize(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return round(number, 6) if math.isfinite(number) else None
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return {str(k): _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "tolist"):
        return _sanitize(value.tolist())
    if hasattr(value, "item"):
        return _sanitize(value.item())
    return str(value)


def serialize_results(
    results: Dict[ControlMode, DeskMonitorResult],
    *,
    live: bool,
    data_gate: Optional[Dict[str, Any]] = None,
    split_counts: Optional[Dict[str, int]] = None,
    test_timestamps: Optional[Sequence[str]] = None,
    cache_file: Optional[str] = None,
    random_state: int = SEED,
) -> Dict[str, Any]:
    """Serialize desk monitor results to a deterministic JSON-compatible dict."""
    split_counts = dict(split_counts or {})
    n_test = int(split_counts.get("test", 0)) or (
        len(next(iter(results.values())).test_targets) if results else 0
    )
    meta: Dict[str, Any] = {
        "door": "door-03b-mdqo-gate7-monitor",
        "track": 'Track B "In the Wild" — MDQO Gate-7 derivatives desk monitor',
        "execution_mode": "live" if live else "offline_demo",
        "live_tabpfn_used": bool(live),
        "engine_tabpfn": "tabpfn4_live" if live else "tabpfn4_offline_surrogate",
        "tabpfn_model": LIVE_MODEL_PATH,
        "live_client": "tabpfn-client>=0.11.2",
        "seed": int(random_state),
        "primary_dataset": DOOR15_REL,
        "supporting_dataset": DOOR08_REL,
        "split_policy": "official chronological 70/15/15 (train/validation/test) from shared/datasets/MANIFEST.json",
        "split_counts": split_counts,
        "test_rows": n_test,
        "calibration_reference": "train prevalence climatology for BSS and conditional metrics",
        "gate7_contract": {
            "p_threshold": P_THRESHOLD,
            "u_threshold": U_THRESHOLD,
            "entropy": "normalized binary entropy U = -sum(p*log2(p))/log2(2) in [0, 1]",
            "rule": "PASS iff P_win >= 0.58 AND U <= 0.25; otherwise VETO / NO_TRADE with size_cap = 0.0",
        },
        "regime_contract": {
            "priority": ["P1", "P2", "P3", "P4", "P5", "P6"],
            "triggers": {
                "P1": "hard lock (data failure / drawdown breach / singularity lock)",
                "P2": "U > 0.35 or macro alarm; Schmitt hysteresis holds while U >= 0.30",
                "P3": "P_win centerline crossing with 0.02 deadband; holds inside deadband",
                "P4": "negative RV acceleration proxy (rv_4h < rv_24h)",
                "P5": "flow pressure proxy (|volume_z_120| >= 2.5)",
                "P6": "default dealer-gamma corridor",
            },
            "size_caps": {
                "P1_REGIME_LOCKED": 0.0,
                "P2_REGIME_MACRO_ALARM": 0.5,
                "P3_REGIME_FLIP_TRANSITION": 0.5,
                "P4_REGIME_ACCEL_NEG": 0.0,
                "P5_REGIME_FLOW_PRESSURE": 0.5,
                "P6_REGIME_GAMMA_CORRIDOR": 1.0,
            },
            "hysteresis": {
                "macro_u_on": MACRO_U_ON,
                "macro_u_off": MACRO_U_OFF,
                "p_flip_deadband": P_FLIP_HYSTERESIS,
            },
        },
        "decision_rule": {
            "effective_cap": "min(regime_size_cap, gate7_size_cap); 0 on any Gate-7 veto",
            "metrics": "selected metrics use traded rows (effective cap > 0); full_test metrics use all test rows",
            "max_drawdown": "1%-scaled unitless proxy return 0.01 * (P_win - 0.5) * (2*target - 1) * effective_cap",
        },
        "disclaimer": "Live TabPFN-4 research output on the official shared dataset split; not investment advice.",
    }
    if not live:
        meta["offline_demo_note"] = (
            "Offline-demo surrogate (seeded HistGradientBoosting); not live TabPFN-4 results."
        )
    if cache_file:
        meta["cache_file"] = cache_file
    if data_gate is not None:
        meta["data_gate"] = data_gate

    modes_out: Dict[str, Any] = {}
    for mode, res in results.items():
        verdicts = [g.verdict.value for g in res.gate7_results]
        mode_payload: Dict[str, Any] = {
            "n_test": int(len(res.test_targets)),
            "n_pass": int(res.n_pass),
            "n_trades": int(res.n_trades),
            "pass_rate": float(res.pass_rate),
            "trade_rate": float(res.trade_rate),
            "avg_size_cap": float(res.avg_size_cap),
            "selective_win_rate": res.selective_win_rate,
            "max_drawdown": float(res.max_drawdown),
            "full_test": res.full_metrics,
            "selected": res.selected_metrics,
            "brier": res.brier,
            "brier_skill_score": res.brier_skill_score,
            "roc_auc": res.roc_auc,
            "pr_auc": res.pr_auc,
            "log_loss": res.log_loss,
            "ece": res.ece,
            "timing_ms": float(res.timing_ms),
            "gate7_distribution": {
                "PASS": int(sum(1 for v in verdicts if v == "PASS")),
                "VETO": int(sum(1 for v in verdicts if v == "VETO")),
                "NO_TRADE": int(sum(1 for v in verdicts if v == "NO_TRADE")),
            },
            "regime_distribution": {
                state.value: int(sum(1 for s in res.regime_states if s == state))
                for state in RegimeState
            },
        }
        modes_out[mode.value] = _sanitize(mode_payload)

    latest_signal: Optional[Dict[str, Any]] = None
    mdqo = results.get(ControlMode.MDQO_GATE7)
    if mdqo is not None and len(mdqo.test_targets) > 0:
        last_idx = len(mdqo.test_targets) - 1
        last_gate = mdqo.gate7_results[last_idx]
        last_state = mdqo.regime_states[last_idx]
        latest_signal = _sanitize(
            {
                "timestamp_utc": test_timestamps[-1] if test_timestamps else None,
                "p_win": float(last_gate.p_win),
                "entropy_u": float(last_gate.entropy_u),
                "gate7_verdict": last_gate.verdict.value,
                "gate7_size_cap": float(last_gate.size_cap),
                "regime_state": last_state.value,
                "regime_size_cap": float(mdqo.regime_caps[last_idx]),
                "effective_size_cap": float(mdqo.size_caps[last_idx]),
            }
        )

    return _sanitize({"meta": meta, "modes": modes_out, "latest_signal": latest_signal})


def save_results(
    results: Dict[ControlMode, DeskMonitorResult],
    *,
    live: bool,
    metrics_path: Path,
    timing_path: Path,
    cache_path: Path,
    data_gate: Optional[Dict[str, Any]] = None,
    split_counts: Optional[Dict[str, int]] = None,
    test_timestamps: Optional[Sequence[str]] = None,
    random_state: int = SEED,
) -> Dict[str, Any]:
    """Write metrics JSON, timing JSON and a flat non-pickled NPZ cache."""
    metrics_path = Path(metrics_path)
    timing_path = Path(timing_path)
    cache_path = Path(cache_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    timing_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    serialized = serialize_results(
        results,
        live=live,
        data_gate=data_gate,
        split_counts=split_counts,
        test_timestamps=test_timestamps,
        cache_file=cache_path.name,
        random_state=random_state,
    )
    tmp_metrics = metrics_path.with_name(metrics_path.name + ".tmp")
    tmp_metrics.write_text(
        json.dumps(serialized, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_metrics, metrics_path)

    timing_data = {
        "meta": {
            "execution_mode": serialized["meta"]["execution_mode"],
            "live_tabpfn_used": serialized["meta"]["live_tabpfn_used"],
        },
        "mode_timings_ms": {mode.value: round(float(res.timing_ms), 3) for mode, res in results.items()},
        "total_mode_timing_ms": round(sum(float(res.timing_ms) for res in results.values()), 3),
    }
    tmp_timing = timing_path.with_name(timing_path.name + ".tmp")
    tmp_timing.write_text(
        json.dumps(_sanitize(timing_data), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_timing, timing_path)

    timestamps_array = np.asarray([str(t) for t in (test_timestamps or [])], dtype=str)
    flat: Dict[str, np.ndarray] = {}
    for mode, res in results.items():
        prefix = MODE_PREFIX[mode.value]
        verdicts = np.asarray([g.verdict.value for g in res.gate7_results], dtype=str)
        states = np.asarray([s.value for s in res.regime_states], dtype=str)
        entropies = np.asarray([g.entropy_u for g in res.gate7_results], dtype=float)
        flat[prefix + "_probas"] = np.asarray(res.test_probas, dtype=float)
        flat[prefix + "_targets"] = np.asarray(res.test_targets, dtype=int)
        flat[prefix + "_entropy"] = entropies
        flat[prefix + "_verdicts"] = verdicts
        flat[prefix + "_regime_states"] = states
        flat[prefix + "_regime_caps"] = np.asarray(res.regime_caps, dtype=float)
        flat[prefix + "_size_caps"] = np.asarray(res.size_caps, dtype=float)
        flat[prefix + "_timestamps"] = timestamps_array
    # Explicit aliases used by the regime telemetry chart.
    mdqo = results[ControlMode.MDQO_GATE7]
    flat["mdqo_p_win"] = np.asarray(mdqo.test_probas, dtype=float)
    flat["mdqo_entropy"] = np.asarray([g.entropy_u for g in mdqo.gate7_results], dtype=float)
    flat["mdqo_size_cap"] = np.asarray(mdqo.size_caps, dtype=float)
    flat["mdqo_regime_states"] = np.asarray([s.value for s in mdqo.regime_states], dtype=str)
    flat["mdqo_verdicts"] = np.asarray([g.verdict.value for g in mdqo.gate7_results], dtype=str)
    flat["test_timestamps"] = timestamps_array
    flat["test_targets"] = np.asarray(mdqo.test_targets, dtype=int)

    tmp_cache = cache_path.with_name(cache_path.name + ".tmp.npz")
    np.savez_compressed(tmp_cache, **flat)
    os.replace(tmp_cache, cache_path)
    return serialized


__all__ = [
    "DOOR_DIR",
    "REPO_ROOT",
    "SHARED_DIR",
    "DOOR15_REL",
    "DOOR08_REL",
    "MANIFEST_REL",
    "SEED",
    "LIVE_MODEL_PATH",
    "P_THRESHOLD",
    "U_THRESHOLD",
    "MACRO_U_ON",
    "MACRO_U_OFF",
    "DataGateError",
    "load_reference",
    "run_data_gate",
    "LiveTabPFNUnavailable",
    "load_env_credentials",
    "check_live_backend",
    "TabPFN4Adapter",
    "Gate7Verdict",
    "Gate7Result",
    "normalized_binary_entropy",
    "gate7_evaluate",
    "RegimeState",
    "RegimeTelemetry",
    "RegimeStateMachine",
    "ControlMode",
    "DeskMonitorConfig",
    "DeskMonitorResult",
    "expected_calibration_error",
    "compute_binary_metrics",
    "brier_skill_score",
    "max_drawdown",
    "run_desk_monitor",
    "serialize_results",
    "save_results",
]
