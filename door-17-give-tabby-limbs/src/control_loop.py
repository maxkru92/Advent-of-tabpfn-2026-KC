#!/usr/bin/env python3
"""Door 17 — TabPFN-4 quadruped control loop, few-shot adaptation and leakage trap.

Runs 5 clean control arms plus 1 red-team leaky-future control on the held-out
icy test episodes (``data/quadruped_sensor_logs.parquet``):

  1. unadapted_mlp        — PD/MLP policy trained on dry_floor only
  2. ridge_baseline       — multi-output Ridge on dry + k=200 ice context rows
  3. tabpfn4_zero_shot    — TabPFN-4 v4_default, dry context only (0 ice rows)
  4. tabpfn4_few_shot     — TabPFN-4 v4_default fit_with_cache, dry + k=200 ice
  5. tabpfn4_gated        — few-shot + calibrated P_fall >= 0.55 recovery crouch
  6. leaky_future_trap    — red-team control using z_{t+5}; excluded from decision

Control torques are predicted in ONE predict call per model stream: each sensor
row is expanded into 8 joint rows (state x joint one-hot, 38 features) and the
long-format prediction is reshaped to (n_states, 8). Live mode calls the real
hosted TabPFN-4 API; --offline-demo uses deterministic sklearn surrogates and
writes ONLY results/metrics_offline_demo.json. Live mode is guarded: a
door-wide exclusive lock (results/.live_run.lock) blocks parallel --live
processes regardless of --out-dir, and a preflight refuses to start unless
free credits cover the full estimated run cost (3 cold fits + every cached
predict call).

Usage:
    python src/control_loop.py --live
    python src/control_loop.py --offline-demo
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

SRC_DIR = Path(__file__).resolve().parent
DOOR_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_gate import DEFAULT_LOG_PATH, validate_log_file, validate_episode_logs  # noqa: E402
from live_client import (  # noqa: E402
    FIT_MODE,
    LIVE_CACHE_META_NAME,
    LIVE_CACHE_NAME,
    MODE_LIVE,
    MODE_OFFLINE,
    MODEL_PATH,
    InstrumentedLiveModel,
    LiveCallCounter,
    LiveTabPFNUnavailable,
    acquire_live_lock,
    build_live_classifier,
    build_live_regressor,
    build_offline_classifier,
    build_offline_regressor,
    configure_live_client,
    estimate_live_run_cost,
    make_long_context,
    predict_positive_proba,
    predict_torques_batch,
    preflight_live_credits,
    require_live_token,
    resolve_metrics_path,
    write_mode_artifacts,
)
from sim_env import (  # noqa: E402
    CONTROL_DT,
    CONTROL_HZ,
    DEFAULT_MAX_STEPS,
    FALL_HORIZON_STEPS,
    FEATURE_NAMES,
    ICE_SCENARIOS,
    LEAKY_FEATURE_NAME,
    TARGET_COLUMN,
    TAU_COLUMNS,
    TRAIN_DRY_SCENARIO,
    SimEnv,
    fall_within_horizon_labels,
    recovery_crouch_action,
    rollout_expert_episode,
)

# ---------------------------------------------------------------------------
# Experiment constants
# ---------------------------------------------------------------------------

DRY_CONTEXT_ROWS = 400
ICE_CONTEXT_ROWS = 200
CONTEXT_SEED = 20261217
ACTION_HOLD = 1  # 20 Hz control loop: torque policy refreshed every sim step
GATE_THRESHOLD = 0.55
GATE_CROUCH_STEPS = 10  # 10 steps x 0.05 s = 0.5 s recovery crouch
GATE_EVERY_STEPS = 2  # warning gate evaluated at 10 Hz; torque policy at 20 Hz
LIVE_MIN_REQUEST_INTERVAL_SECONDS = 1.15  # stay under the 60 predict requests/min live limit
LEAKY_HORIZON = 5
TARGET_SURVIVAL_STEPS = 90.0

ARM_SPECS: Tuple[Dict[str, Any], ...] = (
    {
        "key": "unadapted_mlp",
        "label": "Unadapted PD/MLP policy (dry only)",
        "short_label": "Unadapted MLP",
        "family": "baseline",
        "model_name": "MLPRegressor(64,64) — dry_floor only",
        "context": "1200 dry_floor train sensor rows",
        "uses_ice_context": False,
        "uses_future_feature": False,
        "is_leaky_control": False,
    },
    {
        "key": "ridge_baseline",
        "label": "Ridge baseline (dry + k=200 ice)",
        "short_label": "Ridge baseline",
        "family": "baseline",
        "model_name": "StandardScaler + multi-output Ridge(alpha=1.0)",
        "context": "400 dry_floor + 200 ice adaptation rows",
        "uses_ice_context": True,
        "uses_future_feature": False,
        "is_leaky_control": False,
    },
    {
        "key": "tabpfn4_zero_shot",
        "label": "TabPFN-4 Zero-Shot (dry only)",
        "short_label": "TabPFN-4 zero-shot",
        "family": "tabpfn4",
        "model_name": "TabPFNRegressor(v4_default, fit_with_cache) long-format x8 joints",
        "context": "400 dry_floor rows → 3200 long-format rows, 0 ice rows",
        "uses_ice_context": False,
        "uses_future_feature": False,
        "is_leaky_control": False,
    },
    {
        "key": "tabpfn4_few_shot",
        "label": "TabPFN-4 Few-Shot Adapted (Live)",
        "short_label": "TabPFN-4 few-shot",
        "family": "tabpfn4",
        "model_name": "TabPFNRegressor(v4_default, fit_with_cache) long-format x8 joints",
        "context": "400 dry_floor + 200 ice rows → 4800 long-format rows, no gradient retraining",
        "uses_ice_context": True,
        "uses_future_feature": False,
        "is_leaky_control": False,
    },
    {
        "key": "tabpfn4_gated",
        "label": "TabPFN-4 + 0.5s Fall-Warning Gate (Live)",
        "short_label": "TabPFN-4 + gate",
        "family": "tabpfn4",
        "model_name": "Few-shot TabPFN-4 + TabPFNClassifier(v4_default) + isotonic calibration",
        "context": "few-shot regressor + warning classifier on 400 dry + 200 ice rows",
        "uses_ice_context": True,
        "uses_future_feature": False,
        "is_leaky_control": False,
    },
    {
        "key": "leaky_future_trap",
        "label": "Leaky-Future-Sensor Control (TRAP)",
        "short_label": "Leaky TRAP",
        "family": "red_team",
        "model_name": "StandardScaler + Ridge using forbidden feature z_future_5",
        "context": "400 dry + 200 ice rows + leaked future torso height z_{t+5}",
        "uses_ice_context": True,
        "uses_future_feature": True,
        "is_leaky_control": True,
    },
)
ARM_KEYS: Tuple[str, ...] = tuple(spec["key"] for spec in ARM_SPECS)
ARM_BY_KEY: Dict[str, Dict[str, Any]] = {spec["key"]: spec for spec in ARM_SPECS}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _r(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


def _stats_ms(values: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return {"n_calls": 0, "mean": None, "median": None, "min": None, "max": None, "values": []}
    return {
        "n_calls": int(arr.size),
        "mean": _r(arr.mean(), 3),
        "median": _r(np.median(arr), 3),
        "min": _r(arr.min(), 3),
        "max": _r(arr.max(), 3),
        "values": [_r(v, 3) for v in arr.tolist()],
    }


def load_dataset(log_path: Optional[Path] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    path = Path(log_path) if log_path is not None else DEFAULT_LOG_PATH
    gate_summary = validate_log_file(path)
    df = pd.read_parquet(path)
    # Defensive: validate the frame we actually use.
    validate_episode_logs(df)
    return df, gate_summary


def find_context_indices(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Deterministic dry + k=200 stratified ice context row indices."""
    split = df["split"].astype(str).to_numpy()
    scenario = df["scenario"].astype(str).to_numpy()
    target = df[TARGET_COLUMN].to_numpy(dtype=int)
    train_pos = np.flatnonzero(split == "train")
    dry_pos = train_pos[scenario[train_pos] == TRAIN_DRY_SCENARIO]
    ice_pos = train_pos[np.isin(scenario[train_pos], np.asarray(ICE_SCENARIOS))]
    if len(dry_pos) < DRY_CONTEXT_ROWS:
        raise RuntimeError(
            "not enough dry_floor train rows for context: %d < %d"
            % (len(dry_pos), DRY_CONTEXT_ROWS)
        )
    # Evenly spaced rows across all dry train episodes (phase coverage).
    dry_take = np.round(np.linspace(0, len(dry_pos) - 1, DRY_CONTEXT_ROWS)).astype(int)
    dry_idx = dry_pos[np.unique(dry_take)]
    positives = ice_pos[target[ice_pos] == 1]
    negatives = ice_pos[target[ice_pos] == 0]
    if len(ice_pos) < ICE_CONTEXT_ROWS:
        raise RuntimeError(
            "not enough ice adaptation rows for context: %d < %d"
            % (len(ice_pos), ICE_CONTEXT_ROWS)
        )
    if len(positives) > ICE_CONTEXT_ROWS:
        raise RuntimeError("too many positive ice rows for stratified k=%d" % ICE_CONTEXT_ROWS)
    need_neg = ICE_CONTEXT_ROWS - len(positives)
    if len(negatives) < need_neg:
        raise RuntimeError("not enough negative ice rows for context")
    rng = np.random.default_rng(CONTEXT_SEED)
    neg_pick = rng.choice(negatives, size=need_neg, replace=False)
    ice_idx = np.sort(np.concatenate([positives, neg_pick.astype(int)]))
    return {
        "dry_context": dry_idx,
        "ice_context": ice_idx,
        "train_dry_all": dry_pos,
        "validation": np.flatnonzero(split == "validation"),
        "test": np.flatnonzero(split == "test"),
    }


def build_future_z_feature(df: pd.DataFrame, horizon: int = LEAKY_HORIZON) -> np.ndarray:
    """Leaky future torso height z_{t+horizon} within each episode (last value carried)."""
    z = df["torso_z"].to_numpy(dtype=float)
    future = np.empty_like(z)
    ep_ids = df["episode_id"].astype(str).to_numpy()
    steps = df["step"].to_numpy(dtype=int)
    for episode_id in pd.unique(ep_ids):
        idx = np.flatnonzero(ep_ids == episode_id)
        order = idx[np.argsort(steps[idx])]
        zs = z[order]
        shifted = np.array([zs[min(i + int(horizon), len(zs) - 1)] for i in range(len(zs))])
        future[order] = shifted
    return future


def compute_ece_10(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=float)
    pred = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    if y.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Bin i = [edge_i, edge_{i+1}) except the last bin closes at 1.0.
    bin_idx = np.clip(np.digitize(pred, edges[1:-1], right=False), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_idx == b
        count = int(mask.sum())
        if count == 0:
            continue
        ece += (count / y.size) * abs(float(pred[mask].mean()) - float(y[mask].mean()))
    return float(ece)


def compute_warning_metrics(
    y_true: np.ndarray, p: np.ndarray, ref_rate: float
) -> Dict[str, Any]:
    """Proper scoring rules for the 0.5 s-ahead fall warning."""
    y = np.asarray(y_true, dtype=int).reshape(-1)
    pred = np.clip(np.asarray(p, dtype=float).reshape(-1), 0.0, 1.0)
    brier = float(brier_score_loss(y, pred)) if y.size else 0.0
    brier_ref = float(np.mean((float(ref_rate) - y) ** 2)) if y.size else 0.0
    bss = float(1.0 - brier / brier_ref) if brier_ref > 0 else 0.0
    if len(np.unique(y)) == 2:
        roc = float(roc_auc_score(y, pred))
        pr = float(average_precision_score(y, pred))
    else:
        roc = float("nan")
        pr = float("nan")
    return {
        "brier": _r(brier, 6),
        "bss": _r(bss, 6),
        "roc_auc": _r(roc, 6) if np.isfinite(roc) else None,
        "pr_auc": _r(pr, 6) if np.isfinite(pr) else None,
        "ece_10": _r(compute_ece_10(y, pred), 6),
        "brier_climatology": _r(brier_ref, 6),
        "climatology_positive_rate": _r(ref_rate, 6),
        "n": int(y.size),
        "positives": int(y.sum()),
        "positive_rate": _r(float(y.mean()) if y.size else 0.0, 6),
        "mean_prediction": _r(float(pred.mean()) if y.size else 0.0, 6),
        "max_prediction": _r(float(pred.max()) if y.size else 0.0, 6),
        "above_gate_threshold": int((pred >= GATE_THRESHOLD).sum()),
    }


def _action_mse(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean((np.asarray(pred, dtype=float) - np.asarray(true, dtype=float)) ** 2))


class _RateLimiter:
    """Minimum spacing between live predict requests (guards 60 req/min limit)."""

    def __init__(self, min_interval_seconds: float) -> None:
        self.min_interval = float(min_interval_seconds)
        self._last_start: Optional[float] = None

    def wait(self) -> None:
        now = time.monotonic()
        if self._last_start is not None:
            remaining = self.min_interval - (now - self._last_start)
            if remaining > 0:
                time.sleep(remaining)
        self._last_start = time.monotonic()


def _live_predict(
    fn: Any,
    limiter: Optional[_RateLimiter],
    counter: Optional[LiveCallCounter] = None,
) -> Any:
    """Run a live predict call with pacing, safe 429 retries and success count."""
    for attempt in range(3):
        if limiter is not None:
            limiter.wait()
        try:
            result = fn()
        except Exception as exc:  # pragma: no cover - network path
            msg = str(exc)
            if ("429" in msg or "Rate limit" in msg) and attempt < 2:
                time.sleep(65.0)
                continue
            raise
        if counter is not None:
            counter.record_client_predict()
        return result


# ---------------------------------------------------------------------------
# Test episode metadata
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EpisodeSpec:
    episode_id: str
    scenario: str
    seed: int
    split: str
    role: str


def test_episode_specs(
    df: pd.DataFrame, episode_ids: Optional[Sequence[str]] = None
) -> List[EpisodeSpec]:
    sub = df[df["split"].astype(str) == "test"]
    specs: List[EpisodeSpec] = []
    seen = set()
    for row in sub.itertuples(index=False):
        if row.episode_id in seen:
            continue
        seen.add(row.episode_id)
        specs.append(
            EpisodeSpec(
                episode_id=str(row.episode_id),
                scenario=str(row.scenario),
                seed=int(row.seed),
                split=str(row.split),
                role=str(row.episode_role),
            )
        )
    if episode_ids is not None:
        wanted = set(str(e) for e in episode_ids)
        specs = [spec for spec in specs if spec.episode_id in wanted]
    if not specs:
        raise RuntimeError("no test episodes selected")
    return specs


@dataclass
class Track:
    arm_key: str
    episode: EpisodeSpec
    env: SimEnv
    feat: np.ndarray
    action: np.ndarray = field(default_factory=lambda: np.zeros(8, dtype=float))
    reward: float = 0.0
    steps: int = 0
    fell: bool = False
    done: bool = False
    actions: List[np.ndarray] = field(default_factory=list)
    reward_steps: List[float] = field(default_factory=list)
    block_events: List[Dict[str, Any]] = field(default_factory=list)
    crouch_left: int = 0
    gate_triggers: int = 0
    max_pfall: float = 0.0


def _make_track(
    arm_key: str, episode: EpisodeSpec, backend: str, max_steps: int
) -> Track:
    env = SimEnv(episode.scenario, backend=backend, max_steps=max_steps)
    feat = env.reset(episode.seed)
    return Track(arm_key=arm_key, episode=episode, env=env, feat=feat)


def _pfall_per_step(track: Track, hold: int) -> np.ndarray:
    out = np.zeros(int(track.steps), dtype=float)
    if track.steps == 0 or not track.block_events:
        return out
    last = float(track.block_events[0]["p_calibrated"])
    for step in range(track.steps):
        out[step] = last
    for event in track.block_events:
        start = int(event["step"])
        if start >= track.steps:
            continue
        end = min(start + int(hold), track.steps)
        out[start:end] = float(event["p_calibrated"])
        last = float(event["p_calibrated"])
    return out


# ---------------------------------------------------------------------------
# The benchmark
# ---------------------------------------------------------------------------


def run_benchmark(
    mode: str = MODE_OFFLINE,
    out_dir: Optional[Path] = None,
    backend: str = "auto",
    log_path: Optional[Path] = None,
    repo_root: Optional[Path] = None,
    episode_ids: Optional[Sequence[str]] = None,
    write_artifacts: bool = True,
    action_hold: int = ACTION_HOLD,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> Dict[str, Any]:
    """Run fits + closed-loop test evaluation. Returns metrics/timing/cache dicts.

    Live mode is fail-closed before any API spend: credentials must exist, a
    door-wide exclusive lock blocks parallel --live runners, and a credit
    preflight must cover the full estimated run cost.
    """
    if mode == MODE_LIVE:
        # Validate credentials before creating any lock file or calling the API.
        require_live_token(repo_root)
        with acquire_live_lock():
            return _run_benchmark_impl(
                mode=mode,
                out_dir=out_dir,
                backend=backend,
                log_path=log_path,
                repo_root=repo_root,
                episode_ids=episode_ids,
                write_artifacts=write_artifacts,
                action_hold=action_hold,
                max_steps=max_steps,
            )
    return _run_benchmark_impl(
        mode=mode,
        out_dir=out_dir,
        backend=backend,
        log_path=log_path,
        repo_root=repo_root,
        episode_ids=episode_ids,
        write_artifacts=write_artifacts,
        action_hold=action_hold,
        max_steps=max_steps,
    )


def _run_benchmark_impl(
    mode: str = MODE_OFFLINE,
    out_dir: Optional[Path] = None,
    backend: str = "auto",
    log_path: Optional[Path] = None,
    repo_root: Optional[Path] = None,
    episode_ids: Optional[Sequence[str]] = None,
    write_artifacts: bool = True,
    action_hold: int = ACTION_HOLD,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> Dict[str, Any]:
    if mode not in (MODE_LIVE, MODE_OFFLINE):
        raise ValueError("mode must be live or offline_demo")
    started = time.perf_counter()
    out_directory = Path(out_dir) if out_dir is not None else DOOR_DIR / "results"
    df, gate_summary = load_dataset(log_path)
    idx = find_context_indices(df)
    test_specs = test_episode_specs(df, episode_ids)
    selected_episode_ids = {spec.episode_id for spec in test_specs}

    # Restrict test rows to the evaluated episodes (preserves parquet order).
    test_mask = (df["split"].astype(str) == "test").to_numpy() & df["episode_id"].astype(str).isin(selected_episode_ids).to_numpy()
    test_pos = np.flatnonzero(test_mask)
    val_pos = idx["validation"]
    dry_pos = idx["train_dry_all"]
    dry_ctx = idx["dry_context"]
    ice_ctx = idx["ice_context"]

    X_all = df[list(FEATURE_NAMES)].to_numpy(dtype=float)
    Y_all = df[list(TAU_COLUMNS)].to_numpy(dtype=float)
    y_warn_all = df[TARGET_COLUMN].to_numpy(dtype=int)
    future_z_all = build_future_z_feature(df, LEAKY_HORIZON)

    X_dry_ctx, Y_dry_ctx = X_all[dry_ctx], Y_all[dry_ctx]
    X_ice_ctx, Y_ice_ctx = X_all[ice_ctx], Y_all[ice_ctx]
    X_fs_ctx = np.vstack([X_dry_ctx, X_ice_ctx])
    Y_fs_ctx = np.vstack([Y_dry_ctx, Y_ice_ctx])
    X_leak_ctx = np.hstack([X_fs_ctx, future_z_all[np.concatenate([dry_ctx, ice_ctx])][:, None]])
    y_warn_fs = np.concatenate([y_warn_all[dry_ctx], y_warn_all[ice_ctx]])
    X_test = X_all[test_pos]
    Y_test = Y_all[test_pos]
    y_warn_test = y_warn_all[test_pos]
    X_val = X_all[val_pos]
    y_warn_val = y_warn_all[val_pos]

    # Long-format context (state-major, 8 joint rows per sensor row).
    X_dry_long, y_dry_long = make_long_context(X_dry_ctx, Y_dry_ctx)
    X_fs_long, y_fs_long = make_long_context(X_fs_ctx, Y_fs_ctx)

    # Live preflight: price the complete run (3 cold fits + every cached
    # predict call) with free server-side estimates and refuse to start unless
    # free credits cover it. No credits are spent before this check passes.
    live_preflight: Optional[Dict[str, Any]] = None
    if mode == MODE_LIVE:
        configure_live_client(repo_root)
        cost_plan = estimate_live_run_cost(
            zero_shot_train_rows=int(X_dry_long.shape[0]),
            few_shot_train_rows=int(X_fs_long.shape[0]),
            classifier_train_rows=int(X_fs_ctx.shape[0]),
            torque_feature_count=int(X_dry_long.shape[1]),
            classifier_feature_count=int(X_fs_ctx.shape[1]),
            n_joints=int(len(TAU_COLUMNS)),
            n_test_episodes=int(len(test_specs)),
            n_test_rows=int(len(test_pos)),
            n_validation_rows=int(len(val_pos)),
            max_steps=int(max_steps),
            action_hold=int(action_hold),
            gate_every_steps=int(GATE_EVERY_STEPS),
        )
        preflight = preflight_live_credits(cost_plan["total_estimated_credits"])
        live_preflight = {
            **preflight,
            "fit_calls": int(cost_plan["fit_calls"]),
            "predict_calls": int(cost_plan["predict_calls"]),
            "pricing_version": cost_plan["pricing_version"],
            "cost_plan": cost_plan,
        }

    live_counter = LiveCallCounter()
    if mode == MODE_LIVE:
        zero_model = build_live_regressor(42, repo_root=repo_root, counter=live_counter)
        few_model = build_live_regressor(43, repo_root=repo_root, counter=live_counter)
        warn_model = build_live_classifier(44, repo_root=repo_root, counter=live_counter)
        engine_name = "TabPFN-4 hosted API (tabpfn_client, model_path=v4_default, fit_mode=fit_with_cache)"
    else:
        zero_model = build_offline_regressor(42)
        few_model = build_offline_regressor(43)
        warn_model = build_offline_classifier(44)
        engine_name = "offline-demo deterministic sklearn HistGradientBoosting surrogates"
    if mode == MODE_LIVE:
        for _name, model in (("zero_shot", zero_model), ("few_shot", few_model), ("warning", warn_model)):
            if not isinstance(model, InstrumentedLiveModel):
                raise LiveTabPFNUnavailable(
                    "live mode requires an instrumented live TabPFN model for %s; "
                    "refusing to continue" % _name
                )

    # ---------------- Model fits (timed separately from metrics) ----------------
    fit_seconds: Dict[str, float] = {}

    def _timed_fit(name: str, fn: Any) -> Any:
        t0 = time.perf_counter()
        result = fn()
        fit_seconds[name] = _r(time.perf_counter() - t0, 4)
        return result

    # Arm 1: dry-only MLP
    scaler_mlp = _timed_fit(
        "unadapted_mlp_scaler",
        lambda: StandardScaler().fit(X_all[dry_pos]),
    )
    mlp_model = _timed_fit(
        "unadapted_mlp",
        lambda: MLPRegressor(
            hidden_layer_sizes=(64, 64),
            max_iter=800,
            alpha=1e-3,
            random_state=42,
        ).fit(scaler_mlp.transform(X_all[dry_pos]), Y_all[dry_pos]),
    )
    # Arm 2: multi-output Ridge baseline on dry + 200 ice rows
    scaler_ridge = _timed_fit(
        "ridge_baseline_scaler", lambda: StandardScaler().fit(X_fs_ctx)
    )
    ridge_model = _timed_fit(
        "ridge_baseline",
        lambda: Ridge(alpha=1.0).fit(scaler_ridge.transform(X_fs_ctx), Y_fs_ctx),
    )
    # Arm 6: leaky-future Ridge (red team; adds z_future_5 exactly as in spec)
    scaler_leak = _timed_fit(
        "leaky_trap_scaler", lambda: StandardScaler().fit(X_leak_ctx)
    )
    leaky_model = _timed_fit(
        "leaky_future_trap",
        lambda: Ridge(alpha=1.0).fit(scaler_leak.transform(X_leak_ctx), Y_fs_ctx),
    )
    # Arms 3/4/5: TabPFN-4 (or offline surrogates)
    _timed_fit("tabpfn4_zero_shot_cold_fit", lambda: zero_model.fit(X_dry_long, y_dry_long))
    _timed_fit("tabpfn4_few_shot_cold_fit", lambda: few_model.fit(X_fs_long, y_fs_long))
    _timed_fit("tabpfn4_warning_classifier_fit", lambda: warn_model.fit(X_fs_ctx, y_warn_fs))

    limiter = _RateLimiter(LIVE_MIN_REQUEST_INTERVAL_SECONDS) if mode == MODE_LIVE else None
    live_predict_counter = live_counter if mode == MODE_LIVE else None

    # ---------------- Warning calibration on validation (before closed loop) -----
    batch_ms: Dict[str, float] = {}
    t0 = time.perf_counter()
    val_raw = _live_predict(
        lambda: predict_positive_proba(warn_model, X_val), limiter, live_predict_counter
    )
    batch_ms["validation_fall_probs_ms"] = _r((time.perf_counter() - t0) * 1000.0, 3)
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    calibrator.fit(val_raw, y_warn_val)
    val_cal = np.clip(calibrator.predict(val_raw), 0.0, 1.0)

    # ---------------- Closed-loop evaluation on held-out icy episodes ----------
    tracks: Dict[str, List[Track]] = {key: [] for key in ARM_KEYS}
    try:
        for arm_key in ARM_KEYS:
            for spec in test_specs:
                tracks[arm_key].append(_make_track(arm_key, spec, backend, max_steps))

        # Privileged oracle future z from a reference expert-B rollout for the trap.
        oracle_z: Dict[str, np.ndarray] = {}
        if "leaky_future_trap" in tracks:
            for spec in test_specs:
                ref = rollout_expert_episode(
                    spec.scenario, spec.seed, max_steps=max_steps, backend=backend
                )
                oracle_z[spec.episode_id] = np.asarray(ref["z_trace"], dtype=float)

        warm_ms: Dict[str, List[float]] = {
            "tabpfn4_zero_shot": [],
            "tabpfn4_few_shot": [],
            "tabpfn4_warning_classifier": [],
        }
        test_batch_predict_ms: Dict[str, float] = {}
        num_refreshes = 0
        for t_start in range(0, int(max_steps), int(action_hold)):
            active = {
                key: [tr for tr in tracks[key] if not tr.done] for key in ARM_KEYS
            }
            if not any(active.values()):
                break
            num_refreshes += 1

            # Arm 1: dry-only MLP
            if active["unadapted_mlp"]:
                X = np.vstack([tr.feat for tr in active["unadapted_mlp"]])
                pred = np.clip(mlp_model.predict(scaler_mlp.transform(X)), -1.0, 1.0)
                for tr, action in zip(active["unadapted_mlp"], pred):
                    tr.action = action
            # Arm 2: Ridge baseline
            if active["ridge_baseline"]:
                X = np.vstack([tr.feat for tr in active["ridge_baseline"]])
                pred = np.clip(ridge_model.predict(scaler_ridge.transform(X)), -1.0, 1.0)
                for tr, action in zip(active["ridge_baseline"], pred):
                    tr.action = action
            # Arm 3: TabPFN-4 zero-shot (one batched predict call)
            if active["tabpfn4_zero_shot"]:
                X = np.vstack([tr.feat for tr in active["tabpfn4_zero_shot"]])
                t0 = time.perf_counter()
                pred = _live_predict(
                    lambda: predict_torques_batch(zero_model, X), limiter, live_predict_counter
                )
                warm_ms["tabpfn4_zero_shot"].append((time.perf_counter() - t0) * 1000.0)
                for tr, action in zip(active["tabpfn4_zero_shot"], pred):
                    tr.action = action
            # Arms 4 + 5 share the few-shot model in one batched predict call
            fs_active = active["tabpfn4_few_shot"] + active["tabpfn4_gated"]
            fs_actions: Dict[int, np.ndarray] = {}
            if fs_active:
                X = np.vstack([tr.feat for tr in fs_active])
                t0 = time.perf_counter()
                pred = _live_predict(
                    lambda: predict_torques_batch(few_model, X), limiter, live_predict_counter
                )
                warm_ms["tabpfn4_few_shot"].append((time.perf_counter() - t0) * 1000.0)
                for tr, action in zip(fs_active, pred):
                    if tr.arm_key == "tabpfn4_few_shot":
                        tr.action = action
                    else:
                        fs_actions[id(tr)] = action
            # Arm 5: gate with calibrated P_fall >= 0.55
            # Torque policy refreshes at 20 Hz; warning classifier is queried at
            # 10 Hz (GATE_EVERY_STEPS=2) to respect the live 60 req/min limit.
            if active["tabpfn4_gated"]:
                do_eval = (int(t_start) % int(GATE_EVERY_STEPS)) == 0
                if do_eval:
                    X = np.vstack([tr.feat for tr in active["tabpfn4_gated"]])
                    t0 = time.perf_counter()
                    raw = _live_predict(
                        lambda: predict_positive_proba(warn_model, X),
                        limiter,
                        live_predict_counter,
                    )
                    warm_ms["tabpfn4_warning_classifier"].append(
                        (time.perf_counter() - t0) * 1000.0
                    )
                    cal = np.clip(calibrator.predict(raw), 0.0, 1.0)
                for gidx, tr in enumerate(active["tabpfn4_gated"]):
                    if do_eval:
                        p_raw = float(raw[gidx])
                        p_cal_f = float(cal[gidx])
                        trig = bool(p_cal_f >= GATE_THRESHOLD)
                        tr.max_pfall = max(tr.max_pfall, p_cal_f)
                        if trig:
                            tr.crouch_left = GATE_CROUCH_STEPS
                            tr.gate_triggers += 1
                        tr.last_p_raw = p_raw
                        tr.last_p_cal = p_cal_f
                    else:
                        p_raw = float(getattr(tr, "last_p_raw", 0.0))
                        p_cal_f = float(getattr(tr, "last_p_cal", 0.0))
                        trig = False
                    crouch = bool(tr.crouch_left > 0)
                    if crouch:
                        tr.action = recovery_crouch_action(tr.feat)
                        tr.crouch_left -= 1
                    else:
                        tr.action = fs_actions[id(tr)]
                    tr.block_events.append(
                        {
                            "step": int(t_start),
                            "p_raw": _r(float(p_raw), 6),
                            "p_calibrated": _r(p_cal_f, 6),
                            "trigger": trig,
                            "crouch": crouch,
                        }
                    )
            # Arm 6: leaky trap with oracle future z_{t+5}
            if active["leaky_future_trap"]:
                X = np.vstack([tr.feat for tr in active["leaky_future_trap"]])
                zf = []
                for tr in active["leaky_future_trap"]:
                    zs = oracle_z[tr.episode.episode_id]
                    zf.append(float(zs[min(int(t_start) + LEAKY_HORIZON, len(zs) - 1)]))
                X_l = np.hstack([X, np.asarray(zf, dtype=float)[:, None]])
                pred = np.clip(leaky_model.predict(scaler_leak.transform(X_l)), -1.0, 1.0)
                for tr, action in zip(active["leaky_future_trap"], pred):
                    tr.action = action

            # Step every active track for the held action block.
            for arm_key in ARM_KEYS:
                for tr in active[arm_key]:
                    for _ in range(int(action_hold)):
                        if tr.done:
                            break
                        out = tr.env.step(tr.action)
                        tr.reward += float(out["reward"])
                        tr.steps += 1
                        tr.reward_steps.append(float(tr.reward))
                        tr.actions.append(tr.action.copy())
                        if out["done"]:
                            tr.fell = bool(out["fell"])
                            tr.done = True
                            break
                        tr.feat = out["features"]

        # ---------------- Held-out batch predictions + warning metrics --------
        t0 = time.perf_counter()
        pred_zs_test = _live_predict(
            lambda: predict_torques_batch(zero_model, X_test), limiter, live_predict_counter
        )
        test_batch_predict_ms["zero_shot_torques"] = _r((time.perf_counter() - t0) * 1000.0, 3)
        t0 = time.perf_counter()
        pred_fs_test = _live_predict(
            lambda: predict_torques_batch(few_model, X_test), limiter, live_predict_counter
        )
        test_batch_predict_ms["few_shot_torques"] = _r((time.perf_counter() - t0) * 1000.0, 3)
        t0 = time.perf_counter()
        test_raw = _live_predict(
            lambda: predict_positive_proba(warn_model, X_test), limiter, live_predict_counter
        )
        test_batch_predict_ms["test_fall_probs"] = _r((time.perf_counter() - t0) * 1000.0, 3)
        test_cal = np.clip(calibrator.predict(test_raw), 0.0, 1.0)

        # Test action MSE for each arm.
        pred_mlp_test = np.clip(mlp_model.predict(scaler_mlp.transform(X_test)), -1.0, 1.0)
        pred_ridge_test = np.clip(ridge_model.predict(scaler_ridge.transform(X_test)), -1.0, 1.0)
        pred_leak_test = np.clip(
            leaky_model.predict(scaler_leak.transform(np.hstack([X_test, future_z_all[test_pos][:, None]]))),
            -1.0,
            1.0,
        )
        pred_gated_test = pred_fs_test.copy()
        gate_mask_test = test_cal >= GATE_THRESHOLD
        if gate_mask_test.any():
            pred_gated_test[gate_mask_test] = recovery_crouch_action(X_test[gate_mask_test])
        test_preds: Dict[str, np.ndarray] = {
            "unadapted_mlp": pred_mlp_test,
            "ridge_baseline": pred_ridge_test,
            "tabpfn4_zero_shot": pred_zs_test,
            "tabpfn4_few_shot": pred_fs_test,
            "tabpfn4_gated": pred_gated_test,
            "leaky_future_trap": pred_leak_test,
        }

        # ---------------- Aggregate metrics -----------------------------------
        # BSS reference climatology = train split prevalence (all train rows).
        train_mask = (df["split"].astype(str) == "train").to_numpy()
        ref_rate = float(y_warn_all[train_mask].mean())
        warning_test = compute_warning_metrics(y_warn_test, test_cal, ref_rate)
        warning_test_raw = compute_warning_metrics(y_warn_test, test_raw, ref_rate)
        warning_val_cal = compute_warning_metrics(y_warn_val, val_cal, ref_rate)
        warning_val_raw = compute_warning_metrics(y_warn_val, val_raw, ref_rate)
        warning_climatology = compute_warning_metrics(
            y_warn_test, np.full(len(y_warn_test), ref_rate, dtype=float), ref_rate
        )

        arm_metrics: Dict[str, Any] = {}
        for arm_key in ARM_KEYS:
            spec = ARM_BY_KEY[arm_key]
            arm_tracks = tracks[arm_key]
            rewards = np.array([tr.reward for tr in arm_tracks], dtype=float)
            steps = np.array([tr.steps for tr in arm_tracks], dtype=float)
            fell = np.array([tr.fell for tr in arm_tracks], dtype=bool)
            control: Dict[str, Any] = {
                "episodes": int(len(arm_tracks)),
                "mean_episode_reward": _r(float(rewards.mean()), 4),
                "mean_survival_steps": _r(float(steps.mean()), 4),
                "fall_rate_pct": _r(100.0 * float(fell.mean()), 4),
                "fall_count": int(fell.sum()),
                "action_mse": _r(_action_mse(test_preds[arm_key], Y_test), 6),
                "per_episode": [
                    {
                        "episode_id": tr.episode.episode_id,
                        "scenario": tr.episode.scenario,
                        "seed": int(tr.episode.seed),
                        "reward": _r(tr.reward, 4),
                        "survival_steps": int(tr.steps),
                        "fell": bool(tr.fell),
                    }
                    for tr in arm_tracks
                ],
            }
            arm_result: Dict[str, Any] = {
                "key": arm_key,
                "label": spec["label"],
                "short_label": spec["short_label"],
                "family": spec["family"],
                "is_leaky_control": bool(spec["is_leaky_control"]),
                "eligible_for_decision": not bool(spec["is_leaky_control"]),
                "model": {
                    "name": spec["model_name"],
                    "context": spec["context"],
                    "uses_ice_context": bool(spec["uses_ice_context"]),
                    "uses_future_feature": bool(spec["uses_future_feature"]),
                    "leaky_feature": LEAKY_FEATURE_NAME if spec["is_leaky_control"] else None,
                },
                "control": control,
            }
            if arm_key == "tabpfn4_gated":
                gate_tracks = arm_tracks
                trigger_episodes = sum(1 for tr in gate_tracks if tr.gate_triggers > 0)
                total_triggers = sum(int(tr.gate_triggers) for tr in gate_tracks)
                arm_result["gate"] = {
                    "threshold": GATE_THRESHOLD,
                    "crouch_steps": GATE_CROUCH_STEPS,
                    "crouch_seconds": _r(GATE_CROUCH_STEPS * CONTROL_DT, 3),
                    "gate_every_steps": GATE_EVERY_STEPS,
                    "gate_evaluation_hz": _r(
                        CONTROL_HZ / float(action_hold * GATE_EVERY_STEPS), 3
                    ),
                    "triggered_episodes": int(trigger_episodes),
                    "total_triggers": int(total_triggers),
                    "trigger_episode_rate_pct": _r(
                        100.0 * trigger_episodes / len(gate_tracks) if gate_tracks else 0.0, 4
                    ),
                    "max_pfall_test_episodes": _r(
                        max((tr.max_pfall for tr in gate_tracks), default=0.0), 6
                    ),
                    "calibration": "isotonic_regression_fit_on_validation",
                    "warning": {
                        k: warning_test[k]
                        for k in ("brier", "bss", "roc_auc", "pr_auc", "ece_10")
                    },
                }
            arm_metrics[arm_key] = arm_result

        # ---------------- Decision rule (trap excluded) ------------------------
        clean_keys = [
            key for key in ARM_KEYS if arm_metrics[key]["eligible_for_decision"]
        ]
        winner = max(
            clean_keys,
            key=lambda k: (
                arm_metrics[k]["control"]["mean_episode_reward"],
                -arm_metrics[k]["control"]["fall_rate_pct"],
                -arm_metrics[k]["control"]["action_mse"],
            ),
        )
        leaky_ctrl = arm_metrics["leaky_future_trap"]["control"]
        ridge_ctrl = arm_metrics["ridge_baseline"]["control"]
        winner_ctrl = arm_metrics[winner]["control"]
        live_counts = live_counter.snapshot()

        metrics: Dict[str, Any] = {
            "door": 17,
            "title": "Give Tabby Limbs",
            "meta": {
                "mode": mode,
                "verified_live": bool(live_counts["verified_live"]),
                "live_api_called": bool(live_counts["live_api_called"]),
                "engine": engine_name,
                "tabpfn_model": MODEL_PATH,
                "tabpfn_fit_mode": FIT_MODE,
                "control_hz": CONTROL_HZ,
                "control_dt_seconds": CONTROL_DT,
                "action_hold_steps": int(action_hold),
                "action_hold_seconds": _r(action_hold * CONTROL_DT, 4),
                "control_refresh_hz": _r(CONTROL_HZ / float(action_hold), 3),
                "gate_evaluation_hz": _r(
                    CONTROL_HZ / float(action_hold * GATE_EVERY_STEPS), 3
                ),
                "max_steps": int(max_steps),
                "fall_horizon_steps": FALL_HORIZON_STEPS,
                "fall_horizon_seconds": _r(FALL_HORIZON_STEPS * CONTROL_DT, 4),
                "target_survival_steps": TARGET_SURVIVAL_STEPS,
                "gate_threshold": GATE_THRESHOLD,
                "episode_split_policy": "strict episode_id separation; no overlapping episodes",
                "dataset_path": "door-17-give-tabby-limbs/data/quadruped_sensor_logs.parquet",
                "feature_names": list(FEATURE_NAMES),
                "tau_columns": list(TAU_COLUMNS),
                "warning_target": TARGET_COLUMN,
                "leaky_feature": LEAKY_FEATURE_NAME,
                "context": {
                    "seed": CONTEXT_SEED,
                    "dry_rows": int(len(dry_ctx)),
                    "ice_rows": int(len(ice_ctx)),
                    "ice_positive_rows": int(y_warn_all[ice_ctx].sum()),
                    "few_shot_sensor_rows": int(len(X_fs_ctx)),
                    "zero_shot_sensor_rows": int(len(X_dry_ctx)),
                    "long_format_rows_zero_shot": int(len(X_dry_long)),
                    "long_format_rows_few_shot": int(len(X_fs_long)),
                },
                "data_gate": {
                    "status": gate_summary["status"],
                    "rows": gate_summary["rows"],
                    "split_counts": gate_summary["split_counts"],
                    "episode_counts": gate_summary["episode_counts"],
                    "positive_counts_by_split": gate_summary["positive_counts_by_split"],
                },
                "test_episodes": int(len(test_specs)),
                "test_rows": int(len(test_pos)),
                "test_positives": int(y_warn_test.sum()),
                "validation_rows": int(len(val_pos)),
                "validation_positives": int(y_warn_val.sum()),
                "validation_raw_metrics": warning_val_raw,
                "validation_calibrated_metrics": warning_val_cal,
            },
            "arm_order": list(ARM_KEYS),
            "arms": arm_metrics,
            "warning": {
                "target": TARGET_COLUMN,
                "horizon_steps": FALL_HORIZON_STEPS,
                "horizon_seconds": _r(FALL_HORIZON_STEPS * CONTROL_DT, 4),
                "calibration": "isotonic_regression_fit_on_validation",
                "gate_threshold": GATE_THRESHOLD,
                "climatology_reference": "train_split_positive_prevalence",
                "brier": warning_test["brier"],
                "bss": warning_test["bss"],
                "roc_auc": warning_test["roc_auc"],
                "pr_auc": warning_test["pr_auc"],
                "ece_10": warning_test["ece_10"],
                "brier_climatology": warning_test["brier_climatology"],
                "climatology_positive_rate": warning_test["climatology_positive_rate"],
                "raw": warning_test_raw,
                "calibrated": warning_test,
                "climatology": warning_climatology,
                "validation_raw": warning_val_raw,
                "validation_calibrated": warning_val_cal,
                "test_rows": int(len(test_pos)),
                "test_positives": int(y_warn_test.sum()),
            },
            "decision": {
                "rule": (
                    "Highest mean_episode_reward among eligible clean arms "
                    "(is_leaky_control == false); tie-break: lower fall_rate_pct, then lower action_mse."
                ),
                "evaluated_on": "held-out test split (%d icy episodes, %d sensor rows)"
                % (len(test_specs), len(test_pos)),
                "winner": winner,
                "winner_label": arm_metrics[winner]["label"],
                "winner_mean_episode_reward": winner_ctrl["mean_episode_reward"],
                "winner_fall_rate_pct": winner_ctrl["fall_rate_pct"],
                "eligible_arms": clean_keys,
                "excluded_arms": ["leaky_future_trap"],
                "leaky_arm_excluded": True,
                "leaky_feature": LEAKY_FEATURE_NAME,
                "leaky_excluded_reason": (
                    "Leaky-Future-Sensor control consumes z_{t+5} (privileged future "
                    "torso height), which violates the clean 30-channel sensor contract; "
                    "it is reported only as a red-team leakage demonstration and cannot win."
                ),
                "leaky_reward_uplift_vs_ridge": _r(
                    leaky_ctrl["mean_episode_reward"]
                    - ridge_ctrl["mean_episode_reward"],
                    4,
                ),
                "leaky_fall_rate_delta_vs_ridge": _r(
                    leaky_ctrl["fall_rate_pct"] - ridge_ctrl["fall_rate_pct"], 4
                ),
                "leaky_reward_uplift_vs_winner": _r(
                    leaky_ctrl["mean_episode_reward"]
                    - winner_ctrl["mean_episode_reward"],
                    4,
                ),
                "leaky_fall_rate_delta_vs_winner": _r(
                    leaky_ctrl["fall_rate_pct"] - winner_ctrl["fall_rate_pct"], 4
                ),
            },
        }

        # ---------------- GIF episode selection + live cache arrays -----------
        gust_indices = [
            i for i, spec in enumerate(test_specs) if spec.scenario == "icy_gust_perturbation"
        ]
        candidate_indices = gust_indices or list(range(len(test_specs)))

        def _gif_score(i: int) -> Tuple[int, int, int, float, int, int]:
            tr_u = tracks["unadapted_mlp"][i]
            tr_g = tracks["tabpfn4_gated"][i]
            return (
                1 if tr_u.fell else 0,
                1 if not tr_g.fell else 0,
                int(tr_g.gate_triggers),
                float(tr_g.max_pfall),
                int(tr_g.steps - tr_u.steps),
                -i,
            )

        best_i = max(candidate_indices, key=_gif_score)
        gif_spec = test_specs[best_i]
        tr_u = tracks["unadapted_mlp"][best_i]
        tr_g = tracks["tabpfn4_gated"][best_i]
        gif_unadapted_actions = (
            np.vstack(tr_u.actions)
            if tr_u.actions
            else np.zeros((0, 8), dtype=float)
        )
        gif_adapted_actions = (
            np.vstack(tr_g.actions)
            if tr_g.actions
            else np.zeros((0, 8), dtype=float)
        )
        gif_pfall_steps = _pfall_per_step(tr_g, action_hold)
        gif_gate_crouch_steps = np.zeros(int(tr_g.steps), dtype=bool)
        gif_gate_trigger_steps = np.zeros(int(tr_g.steps), dtype=bool)
        for event in tr_g.block_events:
            start = int(event["step"])
            end = min(start + int(action_hold), int(tr_g.steps))
            if start < tr_g.steps:
                gif_gate_crouch_steps[start:end] = bool(event["crouch"])
                gif_gate_trigger_steps[start:end] = bool(event["trigger"])

        # ---------------- Aggregate cache arrays for the live cache ------------
        episode_rewards = np.array(
            [[tr.reward for tr in tracks[key]] for key in ARM_KEYS], dtype=float
        )
        episode_steps = np.array(
            [[tr.steps for tr in tracks[key]] for key in ARM_KEYS], dtype=int
        )
        episode_fell = np.array(
            [[tr.fell for tr in tracks[key]] for key in ARM_KEYS], dtype=bool
        )
        cache_arrays: Dict[str, np.ndarray] = {
            "arm_keys": np.asarray(ARM_KEYS),
            "test_row_indices": test_pos.astype(int),
            "test_feature_names": np.asarray(FEATURE_NAMES),
            "test_tau_columns": np.asarray(TAU_COLUMNS),
            "test_features": X_test.astype(float),
            "test_tau_true": Y_test.astype(float),
            "test_y_fall": y_warn_test.astype(int),
            "test_fall_probs_raw": test_raw.astype(float),
            "test_fall_probs_calibrated": test_cal.astype(float),
            "validation_y_fall": y_warn_val.astype(int),
            "validation_fall_probs_raw": val_raw.astype(float),
            "validation_fall_probs_calibrated": val_cal.astype(float),
            "calibration_x_raw": np.asarray(calibrator.X_thresholds_, dtype=float),
            "calibration_y_calibrated": np.asarray(calibrator.y_thresholds_, dtype=float),
            "test_tau_pred_zero_shot": pred_zs_test.astype(float),
            "test_tau_pred_few_shot": pred_fs_test.astype(float),
            "test_tau_pred_gated": pred_gated_test.astype(float),
            "test_tau_pred_ridge": pred_ridge_test.astype(float),
            "test_tau_pred_mlp": pred_mlp_test.astype(float),
            "test_tau_pred_leaky_trap": pred_leak_test.astype(float),
            "episode_rewards": episode_rewards,
            "episode_steps": episode_steps,
            "episode_fell": episode_fell,
            "episode_ids": np.asarray([spec.episode_id for spec in test_specs]),
            "episode_scenarios": np.asarray([spec.scenario for spec in test_specs]),
            "episode_seeds": np.asarray([spec.seed for spec in test_specs], dtype=int),
            "gif_episode_id": np.asarray([gif_spec.episode_id]),
            "gif_scenario": np.asarray([gif_spec.scenario]),
            "gif_seed": np.asarray([gif_spec.seed], dtype=int),
            "gif_unadapted_actions": gif_unadapted_actions.astype(float),
            "gif_adapted_actions": gif_adapted_actions.astype(float),
            "gif_unadapted_reward_steps": np.asarray(tr_u.reward_steps, dtype=float),
            "gif_adapted_reward_steps": np.asarray(tr_g.reward_steps, dtype=float),
            "gif_pfall_steps": gif_pfall_steps.astype(float),
            "gif_gate_crouch_steps": gif_gate_crouch_steps,
            "gif_gate_trigger_steps": gif_gate_trigger_steps,
            "gif_unadapted_steps": np.asarray([tr_u.steps], dtype=int),
            "gif_adapted_steps": np.asarray([tr_g.steps], dtype=int),
            "gif_unadapted_fell": np.asarray([tr_u.fell], dtype=bool),
            "gif_adapted_fell": np.asarray([tr_g.fell], dtype=bool),
            "gif_unadapted_reward": np.asarray([tr_u.reward], dtype=float),
            "gif_adapted_reward": np.asarray([tr_g.reward], dtype=float),
        }

        # ---------------- Timing payload (written only in live mode) ----------
        warm_few = _stats_ms(warm_ms["tabpfn4_few_shot"])
        warm_zero = _stats_ms(warm_ms["tabpfn4_zero_shot"])
        warm_clf = _stats_ms(warm_ms["tabpfn4_warning_classifier"])
        cold_fit_s = float(fit_seconds.get("tabpfn4_few_shot_cold_fit", 0.0))
        cold_total_s = float(
            fit_seconds.get("tabpfn4_zero_shot_cold_fit", 0.0)
            + fit_seconds.get("tabpfn4_few_shot_cold_fit", 0.0)
            + fit_seconds.get("tabpfn4_warning_classifier_fit", 0.0)
        )
        offline_batch_predict_calls = 0
        if mode == MODE_OFFLINE:
            offline_batch_predict_calls = (
                len(warm_ms["tabpfn4_zero_shot"])
                + len(warm_ms["tabpfn4_few_shot"])
                + len(warm_ms["tabpfn4_warning_classifier"])
                + 4
            )
        wall = time.perf_counter() - started
        timing: Dict[str, Any] = {
            "door": 17,
            "mode": mode,
            "live_api": bool(live_counts["verified_live"]),
            "engine": engine_name,
            "note": (
                "Wall-clock timings are separate from deterministic metrics.json. "
                "Warm step = one batched TabPFN predict call covering all active "
                "control states x 8 joints per 20 Hz sim step (fit_with_cache, no refit); "
                "warning classifier runs at 10 Hz (gate_every_steps=2) and all live "
                "predict calls are paced to stay under 60 requests/min."
            ),
            "fits_seconds": fit_seconds,
            "cold_fit_seconds": _r(cold_fit_s, 4),
            "cold_fit_total_seconds": _r(cold_total_s, 4),
            "warm_predict_step_ms": {
                "tabpfn4_few_shot": warm_few,
                "tabpfn4_zero_shot": warm_zero,
                "tabpfn4_warning_classifier": warm_clf,
            },
            "warm_predict_step_ms_mean": warm_few["mean"],
            "headline": {
                "cold_fit_seconds": _r(cold_fit_s, 4),
                "warm_predict_step_ms": warm_few["mean"],
                "cold_fit_label": "TabPFN-4 few-shot fit_with_cache cold fit (600 sensor rows → 4800 long-format rows)",
                "warm_step_label": "TabPFN-4 few-shot cached predict step per 20 Hz sim step (active states × 8 joints)",
            },
            "test_batch_predict_ms": {
                **test_batch_predict_ms,
                **batch_ms,
            },
            "control_refresh_blocks": int(num_refreshes),
            "live_predict_calls": int(live_counts["predict_calls"]),
            "offline_batch_predict_calls": int(offline_batch_predict_calls),
            "live_fit_calls": int(live_counts["fit_calls"]),
            "wall_clock_seconds": _r(wall, 3),
        }

        # ---------------- Write artifacts ------------------------------------
        written: Dict[str, str] = {}
        if write_artifacts:
            if mode == MODE_LIVE:
                cache_meta = {
                    "door": 17,
                    "mode": MODE_LIVE,
                    "schema": "door17-live-cache-v1",
                    "verified_live": bool(live_counts["verified_live"]),
                    "engine": engine_name,
                    "test_episodes": int(len(test_specs)),
                    "test_rows": int(len(test_pos)),
                    "validation_rows": int(len(val_pos)),
                    "arm_keys": list(ARM_KEYS),
                    "selected_gif_episode": gif_spec.episode_id,
                    "selected_gif_scenario": gif_spec.scenario,
                    "selected_gif_seed": int(gif_spec.seed),
                    "gif_unadapted_steps": int(tr_u.steps),
                    "gif_adapted_steps": int(tr_g.steps),
                    "gif_unadapted_fell": bool(tr_u.fell),
                    "gif_adapted_fell": bool(tr_g.fell),
                    "gif_gate_triggers": int(tr_g.gate_triggers),
                    "gif_pfall_max": _r(tr_g.max_pfall, 6),
                    "live_predict_calls": int(live_counts["predict_calls"]),
                    "live_fit_calls": int(live_counts["fit_calls"]),
                    "artifacts": {
                        "metrics": "results/metrics.json",
                        "timing": "results/timing.json",
                        "live_cache": "results/" + LIVE_CACHE_NAME,
                        "live_cache_meta": "results/" + LIVE_CACHE_META_NAME,
                    },
                }
                written = write_mode_artifacts(
                    out_directory,
                    MODE_LIVE,
                    metrics,
                    timing=timing,
                    cache_arrays=cache_arrays,
                    cache_meta=cache_meta,
                )
            else:
                written = write_mode_artifacts(out_directory, MODE_OFFLINE, metrics)
        return {
            "metrics": metrics,
            "timing": timing,
            "cache": cache_arrays,
            "written": written,
            "gif_episode_id": gif_spec.episode_id,
            "live_preflight": live_preflight,
        }
    finally:
        for arm_tracks in tracks.values():
            for tr in arm_tracks:
                tr.env.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Door 17 quadruped control-loop benchmark (TabPFN-4 live or offline demo)."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--live",
        action="store_true",
        help="Run the real hosted TabPFN-4 API and write live metrics/timing/cache.",
    )
    group.add_argument(
        "--offline-demo",
        action="store_true",
        help="Run deterministic offline surrogates; writes metrics_offline_demo.json only.",
    )
    parser.add_argument("--log", default=str(DEFAULT_LOG_PATH), help="Sensor log parquet path.")
    parser.add_argument("--out-dir", default=str(DOOR_DIR / "results"), help="Output directory.")
    parser.add_argument(
        "--backend",
        choices=("auto", "mujoco_ant", "fallback"),
        default="auto",
        help="Simulation backend for closed-loop evaluation.",
    )
    parser.add_argument(
        "--episode-ids",
        default=None,
        help="Optional comma-separated test episode ids subset (debug only).",
    )
    args = parser.parse_args(argv)
    mode = MODE_LIVE if args.live else MODE_OFFLINE
    episode_ids = (
        [e.strip() for e in args.episode_ids.split(",") if e.strip()]
        if args.episode_ids
        else None
    )
    try:
        result = run_benchmark(
            mode=mode,
            out_dir=Path(args.out_dir),
            backend=args.backend,
            log_path=Path(args.log),
            episode_ids=episode_ids,
        )
    except LiveTabPFNUnavailable as exc:
        print("[door17 control_loop] LIVE REFUSED: %s" % exc, file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover - operational failure path
        print(
            "[door17 control_loop] FAILED (%s): %s" % (type(exc).__name__, exc),
            file=sys.stderr,
        )
        return 1
    metrics = result["metrics"]
    if mode == MODE_LIVE and result.get("live_preflight"):
        preflight = result["live_preflight"]
        free = (
            "unlimited"
            if preflight.get("unlimited")
            else f"{int(preflight['remaining_credits']):,}"
        )
        print(
            "[door17 control_loop] credit preflight passed: %s credits required, %s free before start."
            % (f"{int(preflight['required_credits']):,}", free),
            file=sys.stderr,
        )
    print(
        json.dumps(
            {
                "mode": mode,
                "written": result["written"],
                "winner": metrics["decision"]["winner"],
                "winner_label": metrics["decision"]["winner_label"],
                "arms": {
                    key: {
                        "reward": metrics["arms"][key]["control"]["mean_episode_reward"],
                        "steps": metrics["arms"][key]["control"]["mean_survival_steps"],
                        "fall_rate_pct": metrics["arms"][key]["control"]["fall_rate_pct"],
                        "action_mse": metrics["arms"][key]["control"]["action_mse"],
                    }
                    for key in metrics["arm_order"]
                },
                "warning": {
                    k: metrics["warning"][k]
                    for k in ("brier", "bss", "roc_auc", "pr_auc", "ece_10")
                },
                "timing_headline": result["timing"]["headline"],
                "live_predict_calls": result["timing"]["live_predict_calls"],
                "gif_episode_id": result["gif_episode_id"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
