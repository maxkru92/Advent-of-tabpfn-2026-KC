#!/usr/bin/env python3
"""TabPFN-4 hosted client wrapper + offline demo surrogates for Door 17.

Live mode uses the real hosted TabPFN-4 model (``v4_default``) through
``tabpfn-client`` with ``fit_mode="fit_with_cache"``. Credentials come from
``TABPFN_TOKEN`` (or ``TABPFN_API_KEY``) in the environment or the ignored
repo-root ``.env``; this module fails closed when no token is present.

Online/offline artifact writers are kept apart: --offline-demo writes ONLY
``metrics_offline_demo.json`` and can never overwrite live metrics, timing or
the live cache.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
DOOR_DIR = SRC_DIR.parent
REPO_ROOT = DOOR_DIR.parent

MODE_LIVE = "live"
MODE_OFFLINE = "offline_demo"
VALID_MODES = (MODE_LIVE, MODE_OFFLINE)

METRICS_NAME = "metrics.json"
OFFLINE_METRICS_NAME = "metrics_offline_demo.json"
TIMING_NAME = "timing.json"
LIVE_CACHE_NAME = "live_cache.npz"
LIVE_CACHE_META_NAME = "live_cache_meta.json"

MODEL_PATH = "v4_default"
FIT_MODE = "fit_with_cache"
N_JOINTS = 8

# The hosted model alias "v4_default" is priced by estimate_cost as version "v4".
COST_MODEL_VERSION = "v4"
LIVE_LOCK_NAME = ".live_run.lock"
# One lock per door (not per --out-dir), so parallel --live runs cannot spend
# from the same account at the same time.
LIVE_LOCK_DIR = DOOR_DIR / "results"


class LiveTabPFNUnavailable(RuntimeError):
    """Raised when --live is requested without usable TabPFN credentials/client."""


class LivePreflightError(LiveTabPFNUnavailable):
    """Raised when a live-run preflight check fails closed."""


class InsufficientLiveCredits(LivePreflightError):
    """Raised when free TabPFN credits do not cover the full estimated live run."""

    def __init__(
        self,
        message: str,
        *,
        required_credits: int,
        remaining_credits: Optional[int],
        preflight: Mapping[str, Any],
    ) -> None:
        super().__init__(message)
        self.required_credits = int(required_credits)
        self.remaining_credits = remaining_credits
        self.preflight = dict(preflight)


class LiveRunLocked(LiveTabPFNUnavailable):
    """Raised when another --live runner already holds the single-instance lock."""


# ---------------------------------------------------------------------------
# Live call instrumentation (real counters, never mode flags)
# ---------------------------------------------------------------------------


class LiveCallCounter:
    """Count successful calls made through instrumented live models.

    Each ``InstrumentedLiveModel`` registers one private slot. ``fit`` /
    ``predict`` / ``predict_proba`` advance the slot only after the hosted
    model call returns. ``_live_predict`` records each successful client
    predict round-trip through ``record_client_predict``. ``verified_live`` is
    true only when every registered model completed at least one fit and one
    prediction and the client count equals the model predict count, so a mode
    flag, an unused wrapper or a bypassed call path cannot produce a live proof.
    """

    def __init__(self) -> None:
        self._slots: Dict[object, List[int]] = {}
        self._client_predict_calls = 0

    def register_model(self) -> object:
        slot = object()
        self._slots[slot] = [0, 0]  # [fits, predicts]
        return slot

    def _record(self, slot: object, index: int) -> None:
        if slot not in self._slots:
            raise RuntimeError("unregistered live model slot")
        self._slots[slot][index] += 1

    def record_fit(self, slot: object) -> None:
        self._record(slot, 0)

    def record_predict(self, slot: object) -> None:
        self._record(slot, 1)

    def record_client_predict(self) -> None:
        if not self._slots:
            raise RuntimeError(
                "client predict recorded before any live model was registered"
            )
        self._client_predict_calls += 1

    def snapshot(self) -> Dict[str, Any]:
        fit_calls = sum(int(slot[0]) for slot in self._slots.values())
        predict_calls = sum(int(slot[1]) for slot in self._slots.values())
        client_predict_calls = int(self._client_predict_calls)
        all_models_exercised = bool(self._slots) and all(
            fits > 0 and predicts > 0 for fits, predicts in self._slots.values()
        )
        return {
            "verified_live": bool(
                all_models_exercised and client_predict_calls == predict_calls
            ),
            "live_api_called": bool(fit_calls + predict_calls > 0),
            "fit_calls": int(fit_calls),
            "predict_calls": int(predict_calls),
            "client_predict_calls": client_predict_calls,
        }


class InstrumentedLiveModel:
    """Proxy around a hosted TabPFN model that counts real client calls.

    Only ``build_live_regressor`` / ``build_live_classifier`` create these
    wrappers. Offline surrogates are rejected, and the counter advances only
    after the wrapped hosted model call returns successfully.
    """

    def __init__(self, model: Any, *, counter: LiveCallCounter) -> None:
        if getattr(model, "is_offline_surrogate", False):
            raise LiveTabPFNUnavailable(
                "refusing to wrap an offline surrogate as a live model"
            )
        self._model = model
        self._counter = counter
        self._counter_slot = counter.register_model()

    def fit(self, X: np.ndarray, y: np.ndarray) -> "InstrumentedLiveModel":
        self._model.fit(X, y)
        self._counter.record_fit(self._counter_slot)
        return self

    def predict(self, X: np.ndarray) -> Any:
        result = self._model.predict(X)
        self._counter.record_predict(self._counter_slot)
        return result

    def predict_proba(self, X: np.ndarray) -> Any:
        result = self._model.predict_proba(X)
        self._counter.record_predict(self._counter_slot)
        return result

    def __getattr__(self, attribute: str) -> Any:
        model = self.__dict__.get("_model")
        if model is None:
            raise AttributeError(attribute)
        return getattr(model, attribute)


# ---------------------------------------------------------------------------
# Credentials (never print or log token values)
# ---------------------------------------------------------------------------


def _read_env_file(path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


def load_token(repo_root: Optional[Path] = None) -> Optional[str]:
    """Return the TabPFN token from env or ignored .env files, or None."""
    for var in ("TABPFN_TOKEN", "TABPFN_API_KEY"):
        value = os.environ.get(var, "").strip()
        if value:
            return value
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    for candidate in (root / ".env", DOOR_DIR / ".env"):
        values = _read_env_file(candidate)
        for var in ("TABPFN_TOKEN", "TABPFN_API_KEY"):
            value = values.get(var, "").strip()
            if value:
                return value
    return None


def require_live_token(repo_root: Optional[Path] = None) -> str:
    credential_value = load_token(repo_root)
    if not credential_value or len(credential_value) < 20:
        raise LiveTabPFNUnavailable(
            "TABPFN_TOKEN is missing or too short; refusing --live instead of "
            "falling back to offline surrogates. Set TABPFN_TOKEN in .env."
        )
    return credential_value


def configure_live_client(repo_root: Optional[Path] = None) -> None:
    credential_value = require_live_token(repo_root)
    try:
        import tabpfn_client
    except Exception as exc:  # pragma: no cover - depends on environment
        raise LiveTabPFNUnavailable("tabpfn_client is not installed: %s" % exc) from exc
    tabpfn_client.set_access_token(credential_value)


def build_live_regressor(
    random_state: int = 42,
    repo_root: Optional[Path] = None,
    *,
    counter: LiveCallCounter,
) -> InstrumentedLiveModel:
    configure_live_client(repo_root)
    from tabpfn_client import TabPFNRegressor

    model = TabPFNRegressor(
        model_path=MODEL_PATH,
        random_state=int(random_state),
        fit_mode=FIT_MODE,
    )
    return InstrumentedLiveModel(model, counter=counter)


def build_live_classifier(
    random_state: int = 42,
    repo_root: Optional[Path] = None,
    *,
    counter: LiveCallCounter,
) -> InstrumentedLiveModel:
    configure_live_client(repo_root)
    from tabpfn_client import TabPFNClassifier

    model = TabPFNClassifier(
        model_path=MODEL_PATH,
        random_state=int(random_state),
        fit_mode=FIT_MODE,
    )
    return InstrumentedLiveModel(model, counter=counter)


# ---------------------------------------------------------------------------
# Single-instance live lock + credit preflight (fail closed, before any spend)
# ---------------------------------------------------------------------------


class LiveRunLock:
    """Exclusive non-blocking lock held for the whole --live run.

    The lock file stays on disk after release on purpose: unlinking a flock file
    can let a new process lock a fresh inode while an old process still runs.
    The OS releases the lock automatically if the process exits or crashes.
    """

    def __init__(self, out_dir: Path, lock_name: str = LIVE_LOCK_NAME) -> None:
        self.directory = Path(out_dir)
        self.path = self.directory / lock_name
        self._fd: Optional[int] = None

    @property
    def acquired(self) -> bool:
        return self._fd is not None

    def acquire(self) -> "LiveRunLock":
        if self._fd is not None:
            return self
        import fcntl

        self.directory.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.path), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            holder = ""
            try:
                holder = self.path.read_text(encoding="utf-8").strip()
            except OSError:
                holder = ""
            os.close(fd)
            detail = " (holder: %s)" % holder if holder else ""
            raise LiveRunLocked(
                "another --live runner holds the single-instance lock %s%s; "
                "refusing to start a parallel live run" % (self.path, detail)
            ) from exc
        self._fd = fd
        info = {
            "pid": os.getpid(),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "out_dir": str(self.directory.resolve()),
        }
        try:
            payload = (json.dumps(info, sort_keys=True) + "\n").encode("utf-8")
            os.lseek(fd, 0, os.SEEK_SET)
            os.ftruncate(fd, 0)
            os.write(fd, payload)
        except OSError:
            pass
        return self

    def release(self) -> None:
        fd = self._fd
        if fd is None:
            return
        self._fd = None
        import fcntl

        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def __enter__(self) -> "LiveRunLock":
        return self.acquire()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.release()
        return False


def acquire_live_lock(out_dir: Optional[Path] = None) -> LiveRunLock:
    """Return the door-wide single-instance live lock (or one for a custom dir)."""
    directory = Path(out_dir) if out_dir is not None else LIVE_LOCK_DIR
    return LiveRunLock(directory)


def live_call_counts(
    max_steps: int, action_hold: int, gate_every_steps: int
) -> Dict[str, int]:
    """Upper-bound live call counts for one full benchmark run."""
    max_steps_i = int(max_steps)
    hold_i = int(action_hold)
    gate_i = int(gate_every_steps)
    if max_steps_i <= 0 or hold_i <= 0 or gate_i <= 0:
        raise ValueError("max_steps, action_hold and gate_every_steps must be positive")
    refresh_steps = math.ceil(max_steps_i / hold_i)
    gate_evals = math.ceil(max_steps_i / math.lcm(hold_i, gate_i))
    return {
        "refresh_steps": int(refresh_steps),
        "zero_shot_warm_steps": int(refresh_steps),
        "few_shot_warm_steps": int(refresh_steps),
        "warning_gate_evals": int(gate_evals),
        "validation_warning_batches": 1,
        "test_torque_batches_zero_shot": 1,
        "test_torque_batches_few_shot": 1,
        "test_warning_batches": 1,
        "total_predict_calls": int(2 * refresh_steps + gate_evals + 4),
        "total_fit_calls": 3,
    }


def _extract_estimated_cost(response: Any) -> int:
    if isinstance(response, Mapping):
        value = response.get("estimated_cost")
    else:
        value = getattr(response, "estimated_cost", None)
    if value is None:
        raise LivePreflightError(
            "credit preflight failed closed: estimate_cost returned no estimated_cost"
        )
    try:
        cost = int(value)
    except (TypeError, ValueError) as exc:
        raise LivePreflightError(
            "credit preflight failed closed: invalid estimated_cost %r" % (value,)
        ) from exc
    if cost < 0:
        raise LivePreflightError(
            "credit preflight failed closed: negative estimated_cost %d" % cost
        )
    return cost


def estimate_live_run_cost(
    *,
    zero_shot_train_rows: int,
    few_shot_train_rows: int,
    classifier_train_rows: int,
    torque_feature_count: int,
    classifier_feature_count: int,
    n_joints: int,
    n_test_episodes: int,
    n_test_rows: int,
    n_validation_rows: int,
    max_steps: int,
    action_hold: int,
    gate_every_steps: int,
    estimate_fn: Optional[Callable[..., Any]] = None,
    cost_model_version: str = COST_MODEL_VERSION,
) -> Dict[str, Any]:
    """Full upper-bound live-run cost from free server-side estimate_cost calls.

    Covers 3 cold fits plus every cached predict call of the closed loop,
    validation, and the held-out test batches. Any estimate failure fails closed.
    """
    rows = {
        "zero_shot_train_rows": int(zero_shot_train_rows),
        "few_shot_train_rows": int(few_shot_train_rows),
        "classifier_train_rows": int(classifier_train_rows),
        "torque_feature_count": int(torque_feature_count),
        "classifier_feature_count": int(classifier_feature_count),
        "n_joints": int(n_joints),
        "n_test_episodes": int(n_test_episodes),
        "n_test_rows": int(n_test_rows),
        "n_validation_rows": int(n_validation_rows),
    }
    if any(value <= 0 for value in rows.values()):
        raise ValueError("live cost plan inputs must all be positive: %r" % (rows,))
    counts = live_call_counts(max_steps, action_hold, gate_every_steps)
    n_joints_i = rows["n_joints"]
    items: List[Dict[str, Any]] = [
        {
            "name": "tabpfn4_zero_shot_cold_fit",
            "operation": "predict",
            "train_rows": rows["zero_shot_train_rows"],
            "columns": rows["torque_feature_count"],
            "test_rows": None,
            "calls": 1,
        },
        {
            "name": "tabpfn4_few_shot_cold_fit",
            "operation": "predict",
            "train_rows": rows["few_shot_train_rows"],
            "columns": rows["torque_feature_count"],
            "test_rows": None,
            "calls": 1,
        },
        {
            "name": "tabpfn4_warning_classifier_fit",
            "operation": "predict",
            "train_rows": rows["classifier_train_rows"],
            "columns": rows["classifier_feature_count"],
            "test_rows": None,
            "calls": 1,
        },
        {
            "name": "zero_shot_warm_predict_steps",
            "operation": "cache_predict",
            "train_rows": rows["zero_shot_train_rows"],
            "columns": rows["torque_feature_count"],
            "test_rows": rows["n_test_episodes"] * n_joints_i,
            "calls": counts["zero_shot_warm_steps"],
        },
        {
            "name": "few_shot_warm_predict_steps",
            "operation": "cache_predict",
            "train_rows": rows["few_shot_train_rows"],
            "columns": rows["torque_feature_count"],
            "test_rows": 2 * rows["n_test_episodes"] * n_joints_i,
            "calls": counts["few_shot_warm_steps"],
        },
        {
            "name": "warning_gate_predict_steps",
            "operation": "cache_predict",
            "train_rows": rows["classifier_train_rows"],
            "columns": rows["classifier_feature_count"],
            "test_rows": rows["n_test_episodes"],
            "calls": counts["warning_gate_evals"],
        },
        {
            "name": "validation_warning_batch",
            "operation": "cache_predict",
            "train_rows": rows["classifier_train_rows"],
            "columns": rows["classifier_feature_count"],
            "test_rows": rows["n_validation_rows"],
            "calls": 1,
        },
        {
            "name": "test_torque_batch_zero_shot",
            "operation": "cache_predict",
            "train_rows": rows["zero_shot_train_rows"],
            "columns": rows["torque_feature_count"],
            "test_rows": rows["n_test_rows"] * n_joints_i,
            "calls": 1,
        },
        {
            "name": "test_torque_batch_few_shot",
            "operation": "cache_predict",
            "train_rows": rows["few_shot_train_rows"],
            "columns": rows["torque_feature_count"],
            "test_rows": rows["n_test_rows"] * n_joints_i,
            "calls": 1,
        },
        {
            "name": "test_warning_batch",
            "operation": "cache_predict",
            "train_rows": rows["classifier_train_rows"],
            "columns": rows["classifier_feature_count"],
            "test_rows": rows["n_test_rows"],
            "calls": 1,
        },
    ]
    if estimate_fn is None:
        try:
            from tabpfn_client import estimate_cost as _estimate_cost
        except Exception as exc:
            raise LivePreflightError(
                "credit preflight failed closed: tabpfn_client.estimate_cost is unavailable: %s"
                % exc
            ) from exc
        estimate_fn = _estimate_cost
    line_items: List[Dict[str, Any]] = []
    pricing_versions = set()
    for item in items:
        columns = int(item["columns"])
        x_train = np.zeros((int(item["train_rows"]), columns), dtype=np.float32)
        x_test = (
            np.zeros((int(item["test_rows"]), columns), dtype=np.float32)
            if item["test_rows"] is not None
            else None
        )
        try:
            if item["operation"] == "predict":
                response = estimate_fn(
                    x_train,
                    None,
                    model_version=cost_model_version,
                    operation="predict",
                )
            else:
                response = estimate_fn(
                    x_train,
                    x_test,
                    model_version=cost_model_version,
                    operation="cache_predict",
                )
        except Exception as exc:
            raise LivePreflightError(
                "credit preflight failed closed: TabPFN estimate_cost failed for %s: %s"
                % (item["name"], exc)
            ) from exc
        unit_cost = _extract_estimated_cost(response)
        calls = int(item["calls"])
        pricing_version = getattr(response, "pricing_version", None)
        if pricing_version is None and isinstance(response, Mapping):
            pricing_version = response.get("pricing_version")
        if pricing_version:
            pricing_versions.add(str(pricing_version))
        line_items.append(
            {
                **item,
                "unit_estimated_credits": unit_cost,
                "subtotal_estimated_credits": unit_cost * calls,
            }
        )
    total = int(sum(entry["subtotal_estimated_credits"] for entry in line_items))
    return {
        "total_estimated_credits": total,
        "fit_calls": 3,
        "predict_calls": int(counts["total_predict_calls"]),
        "max_steps": int(max_steps),
        "action_hold": int(action_hold),
        "gate_every_steps": int(gate_every_steps),
        "call_counts": counts,
        "line_items": line_items,
        "pricing_version": sorted(pricing_versions),
        "cost_model_version": str(cost_model_version),
    }


def _usage_int(usage: Mapping[str, Any], *keys: str) -> Optional[int]:
    for key in keys:
        if key not in usage:
            continue
        value = usage.get(key)
        if value is None or isinstance(value, bool):
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None


def api_credit_headroom(usage: Mapping[str, Any]) -> Dict[str, Any]:
    """Convert raw TabPFN usage counters into free-credit headroom (fail closed)."""
    if not isinstance(usage, Mapping):
        raise LivePreflightError(
            "credit preflight failed closed: unexpected TabPFN usage payload"
        )
    current_usage = _usage_int(usage, "current_usage")
    usage_limit = _usage_int(usage, "usage_limit")
    if current_usage is None or usage_limit is None:
        raise LivePreflightError(
            "credit preflight failed closed: TabPFN usage response lacks numeric "
            "current_usage/usage_limit"
        )
    monthly_usage = _usage_int(usage, "monthly_tokens_used", "monthly_usage")
    if monthly_usage is None:
        monthly_usage = current_usage
    monthly_limit = _usage_int(usage, "monthly_limit", "monthly_token_limit")
    if monthly_limit is None:
        monthly_limit = usage_limit
    daily_usage = _usage_int(usage, "daily_tokens_used", "daily_usage")
    daily_limit = _usage_int(usage, "daily_limit", "daily_token_limit")
    if daily_usage is None or daily_limit is None:
        raise LivePreflightError(
            "credit preflight failed closed: missing or malformed daily usage counters "
            "(both daily usage and daily limit are required)"
        )

    def _remaining(used: Optional[int], limit: Optional[int]) -> Optional[int]:
        if limit is None or limit < 0 or used is None:
            return None
        return max(0, int(limit) - int(used))

    current_remaining = _remaining(current_usage, usage_limit)
    monthly_remaining = _remaining(monthly_usage, monthly_limit)
    daily_remaining = (
        _remaining(daily_usage, daily_limit)
        if daily_usage is not None and daily_limit is not None
        else None
    )
    finite = [
        value
        for value in (current_remaining, monthly_remaining, daily_remaining)
        if value is not None
    ]
    unlimited = len(finite) == 0
    effective = None if unlimited else min(finite)
    return {
        "current_usage": current_usage,
        "usage_limit": usage_limit,
        "monthly_usage": monthly_usage,
        "monthly_limit": monthly_limit,
        "daily_usage": daily_usage,
        "daily_limit": daily_limit,
        "current_remaining_credits": current_remaining,
        "monthly_remaining_credits": monthly_remaining,
        "daily_remaining_credits": daily_remaining,
        "effective_remaining_credits": effective,
        "unlimited": unlimited,
        "reset_time": usage.get("reset_time"),
        "monthly_reset_time": usage.get("monthly_reset_time"),
        "daily_reset_time": usage.get("daily_reset_time"),
    }


def fetch_live_usage_raw() -> Dict[str, Any]:
    """Read raw TabPFN usage counters with the configured token (free call)."""
    try:
        import tabpfn_client
        from tabpfn_client.client import ServiceClient

        credential_value = tabpfn_client.get_access_token()
        response = ServiceClient.get_api_usage(credential_value)
    except Exception as exc:
        raise LivePreflightError(
            "credit preflight failed closed: could not read TabPFN API usage: %s" % exc
        ) from exc
    if isinstance(response, Mapping):
        return dict(response)
    if hasattr(response, "model_dump"):
        data = response.model_dump()
        if isinstance(data, Mapping):
            return dict(data)
    if hasattr(response, "__dict__"):
        return dict(vars(response))
    raise LivePreflightError(
        "credit preflight failed closed: unexpected TabPFN usage response"
    )


def preflight_live_credits(
    required_credits: int,
    *,
    usage: Optional[Mapping[str, Any]] = None,
    usage_fn: Optional[Callable[[], Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Refuse to start a live run unless free credits cover the full run cost."""
    required = int(required_credits)
    if required < 0:
        raise ValueError("required_credits must be non-negative")
    if usage is None:
        reader = usage_fn or fetch_live_usage_raw
        try:
            usage = reader()
        except LivePreflightError:
            raise
        except Exception as exc:
            raise LivePreflightError(
                "credit preflight failed closed: could not read TabPFN API usage: %s" % exc
            ) from exc
    headroom = api_credit_headroom(usage)
    remaining = headroom["effective_remaining_credits"]
    result: Dict[str, Any] = {
        "required_credits": required,
        "remaining_credits": remaining,
        **headroom,
    }
    if remaining is not None and remaining < required:
        daily_desc = "n/a"
        if headroom["daily_usage"] is not None and headroom["daily_limit"] is not None:
            daily_desc = "%s/%s" % (
                f"{int(headroom['daily_usage']):,}",
                f"{int(headroom['daily_limit']):,}",
            )
        reset_bits = []
        if headroom.get("daily_reset_time"):
            reset_bits.append("daily limit resets %s" % headroom["daily_reset_time"])
        monthly_reset = headroom.get("monthly_reset_time") or headroom.get("reset_time")
        if monthly_reset:
            reset_bits.append("monthly limit resets %s" % monthly_reset)
        reset_desc = "; ".join(reset_bits) if reset_bits else "limit reset time unknown"
        raise InsufficientLiveCredits(
            "not enough TabPFN credits for this live run: need %s credits, only %s free "
            "(monthly %s/%s, daily %s). %s. "
            "Refusing to start; no credits were spent."
            % (
                f"{required:,}",
                f"{remaining:,}",
                f"{headroom['monthly_usage']:,}",
                f"{headroom['monthly_limit']:,}",
                daily_desc,
                reset_desc,
            ),
            required_credits=required,
            remaining_credits=remaining,
            preflight=result,
        )
    return result


# ---------------------------------------------------------------------------
# Deterministic offline surrogates for --offline-demo (same fit/predict API)
# ---------------------------------------------------------------------------


class OfflineRegressorSurrogate:
    """Deterministic sklearn surrogate with the TabPFN regressor fit/predict API."""

    is_offline_surrogate = True

    def __init__(self, random_state: int = 42) -> None:
        from sklearn.ensemble import HistGradientBoostingRegressor

        self.random_state = int(random_state)
        self.fit_mode = FIT_MODE
        self.model_path = "offline_hist_gradient_boosting_surrogate"
        self._model = HistGradientBoostingRegressor(
            max_iter=100,
            learning_rate=0.07,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1e-3,
            early_stopping=False,
            random_state=self.random_state,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OfflineRegressorSurrogate":
        self._model.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float).reshape(-1))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self._model.predict(np.asarray(X, dtype=float)), dtype=float)


class OfflineClassifierSurrogate:
    """Deterministic sklearn surrogate with the TabPFN classifier fit/predict API."""

    is_offline_surrogate = True

    def __init__(self, random_state: int = 42) -> None:
        from sklearn.ensemble import HistGradientBoostingClassifier

        self.random_state = int(random_state)
        self.fit_mode = FIT_MODE
        self.model_path = "offline_hist_gradient_boosting_surrogate"
        self._model = HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.06,
            max_leaf_nodes=15,
            min_samples_leaf=5,
            l2_regularization=1e-3,
            early_stopping=False,
            random_state=self.random_state,
        )
        self.classes_: np.ndarray = np.array([0, 1])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OfflineClassifierSurrogate":
        arr = np.asarray(y, dtype=int).reshape(-1)
        self._model.fit(np.asarray(X, dtype=float), arr)
        self.classes_ = np.asarray(self._model.classes_, dtype=int)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        proba = np.asarray(self._model.predict_proba(np.asarray(X, dtype=float)), dtype=float)
        if proba.ndim == 2 and proba.shape[1] == 2:
            return proba
        # Degenerate one-class case: still return a two-column probability array.
        p1 = proba[:, 0] if proba.ndim == 2 else proba
        return np.column_stack([1.0 - p1, p1])


def build_offline_regressor(random_state: int = 42) -> OfflineRegressorSurrogate:
    return OfflineRegressorSurrogate(random_state=random_state)


def build_offline_classifier(random_state: int = 42) -> OfflineClassifierSurrogate:
    return OfflineClassifierSurrogate(random_state=random_state)


# ---------------------------------------------------------------------------
# Long-format multi-output torque adapter (one predict call -> 8 torques)
# ---------------------------------------------------------------------------


def make_long_context(
    X_sensor: np.ndarray, tau: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Stack one sensor row into 8 joint rows (state-major) with joint one-hot."""
    X = np.asarray(X_sensor, dtype=float)
    Y = np.asarray(tau, dtype=float)
    if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0] or Y.shape[1] != N_JOINTS:
        raise ValueError("expected X (n, d) and tau (n, 8)")
    n = X.shape[0]
    joint_ids = np.tile(np.arange(N_JOINTS), n)
    X_long = np.hstack([np.repeat(X, N_JOINTS, axis=0), np.eye(N_JOINTS)[joint_ids]])
    y_long = Y.reshape(-1)
    return X_long, y_long


def predict_torques_batch(model: Any, X_sensor: np.ndarray) -> np.ndarray:
    """Predict all 8 torques for all sensor rows in ONE model.predict call."""
    X = np.asarray(X_sensor, dtype=float)
    if X.ndim != 2:
        raise ValueError("expected 2D sensor features")
    if X.shape[0] == 0:
        return np.zeros((0, N_JOINTS), dtype=float)
    n = X.shape[0]
    joint_ids = np.tile(np.arange(N_JOINTS), n)
    X_long = np.hstack([np.repeat(X, N_JOINTS, axis=0), np.eye(N_JOINTS)[joint_ids]])
    pred = np.asarray(model.predict(X_long), dtype=float)
    if pred.ndim == 2 and pred.shape[1] == 1:
        pred = pred.reshape(-1)
    pred = pred.reshape(n, N_JOINTS)
    if not np.all(np.isfinite(pred)):
        raise RuntimeError("torque prediction contains non-finite values")
    return np.clip(pred, -1.0, 1.0)


def predict_positive_proba(model: Any, X: np.ndarray) -> np.ndarray:
    """Return P(y=1) from predict_proba, robust to column order."""
    proba = np.asarray(model.predict_proba(np.asarray(X, dtype=float)), dtype=float)
    if proba.ndim == 1:
        return np.clip(proba, 0.0, 1.0)
    if proba.shape[1] == 2:
        classes = getattr(model, "classes_", None)
        if classes is not None:
            class_list = list(np.asarray(classes).tolist())
            if 1 in class_list and class_list.index(1) == 0:
                return np.clip(proba[:, 0], 0.0, 1.0)
        return np.clip(proba[:, 1], 0.0, 1.0)
    raise RuntimeError("unexpected predict_proba shape %s" % (proba.shape,))


# ---------------------------------------------------------------------------
# Atomic artifact writers with strict live/offline separation
# ---------------------------------------------------------------------------


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    target = Path(path)
    _atomic_write_text(
        target, json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    )
    return target


def resolve_metrics_path(out_dir: Path, mode: str) -> Path:
    if mode == MODE_LIVE:
        return Path(out_dir) / METRICS_NAME
    if mode == MODE_OFFLINE:
        return Path(out_dir) / OFFLINE_METRICS_NAME
    raise ValueError("unknown mode %r" % (mode,))


def write_live_cache(
    out_dir: Path, arrays: Mapping[str, np.ndarray], meta: Mapping[str, Any]
) -> Tuple[Path, Path]:
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    npz_path = directory / LIVE_CACHE_NAME
    tmp = directory / (LIVE_CACHE_NAME + ".tmp.npz")
    np.savez_compressed(tmp, **{k: np.asarray(v) for k, v in arrays.items()})
    tmp.replace(npz_path)
    meta_path = write_json(directory / LIVE_CACHE_META_NAME, meta)
    return npz_path, meta_path


def write_mode_artifacts(
    out_dir: Path,
    mode: str,
    metrics: Mapping[str, Any],
    timing: Optional[Mapping[str, Any]] = None,
    cache_arrays: Optional[Mapping[str, np.ndarray]] = None,
    cache_meta: Optional[Mapping[str, Any]] = None,
) -> Dict[str, str]:
    """Write artifacts for the selected mode; offline_demo never touches live files."""
    if mode not in VALID_MODES:
        raise ValueError("unknown mode %r" % (mode,))
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    written: Dict[str, str] = {}
    if mode == MODE_OFFLINE:
        metrics_path = write_json(directory / OFFLINE_METRICS_NAME, metrics)
        written["metrics"] = str(metrics_path)
        return written
    # Live mode: metrics + timing + live cache (all atomically written).
    if timing is None:
        raise ValueError("live mode requires timing.json payload")
    if cache_arrays is not None or cache_meta is not None:
        if cache_arrays is None or cache_meta is None:
            raise ValueError("live cache requires both arrays and meta")
        npz_path, meta_path = write_live_cache(directory, cache_arrays, cache_meta)
        written["live_cache"] = str(npz_path)
        written["live_cache_meta"] = str(meta_path)
    metrics_path = write_json(directory / METRICS_NAME, metrics)
    timing_path = write_json(directory / TIMING_NAME, timing)
    written["metrics"] = str(metrics_path)
    written["timing"] = str(timing_path)
    return written


def load_live_cache(out_dir: Optional[Path] = None) -> Dict[str, np.ndarray]:
    directory = Path(out_dir) if out_dir is not None else DOOR_DIR / "results"
    path = directory / LIVE_CACHE_NAME
    if not path.is_file():
        raise FileNotFoundError("live cache missing: %s" % path)
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def load_live_cache_meta(out_dir: Optional[Path] = None) -> Dict[str, Any]:
    directory = Path(out_dir) if out_dir is not None else DOOR_DIR / "results"
    path = directory / LIVE_CACHE_META_NAME
    if not path.is_file():
        raise FileNotFoundError("live cache meta missing: %s" % path)
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()
