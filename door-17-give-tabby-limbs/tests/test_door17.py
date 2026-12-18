"""Door 17 — Give Tabby Limbs: end-to-end validation tests.

Covers the fail-closed episode-split data gate, leakage isolation, simulation
contracts (MuJoCo Ant-v5 + deterministic planar fallback), TabPFN-4 long-format
multi-output adapter and fail-closed live credentials, offline-demo artifact
separation, the red-team leakage trap, committed live metrics/cache/timing,
KC ECharts and GIF artifacts, and final documentation.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
SRC_DIR = DOOR_DIR / "src"

# Door 17's src modules import each other as top-level modules (`live_client`,
# `data_gate`, `sim_env`). When the whole repo is collected in one pytest
# process those generic names collide with other doors (Door 01 also imports a
# `live_client`), so load Door 17's copies and then remove the generic names
# from sys.modules; the module objects below stay alive via local references.
_GENERIC_SRC_MODULES = (
    "data_gate",
    "sim_env",
    "live_client",
    "control_loop",
    "plot_door17",
    "render_gif",
)
_saved_modules = {name: sys.modules.pop(name, None) for name in _GENERIC_SRC_MODULES}
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)
# Put Door 17's src first so its modules win during this import block.
sys.path.remove(str(SRC_DIR))
sys.path.insert(0, str(SRC_DIR))

import control_loop  # noqa: E402
import data_gate  # noqa: E402
import live_client  # noqa: E402
import plot_door17  # noqa: E402
import render_gif  # noqa: E402
import sim_env  # noqa: E402
from data_gate import DataGateError  # noqa: E402
from live_client import LiveTabPFNUnavailable  # noqa: E402
from sim_env import SimEnv  # noqa: E402

for _name in _GENERIC_SRC_MODULES:
    sys.modules.pop(_name, None)
    _previous = _saved_modules[_name]
    if _previous is not None:
        sys.modules[_name] = _previous

RESULTS_DIR = DOOR_DIR / "results"
METRICS_PATH = RESULTS_DIR / "metrics.json"
TIMING_PATH = RESULTS_DIR / "timing.json"
CACHE_PATH = RESULTS_DIR / "live_cache.npz"
CACHE_META_PATH = RESULTS_DIR / "live_cache_meta.json"
GIF_PATH = RESULTS_DIR / "tabby_quadruped_control.gif"


@pytest.fixture(scope="module")
def logs_df() -> pd.DataFrame:
    path = DOOR_DIR / "data" / "quadruped_sensor_logs.parquet"
    assert path.is_file(), "committed sensor log parquet is missing"
    return pd.read_parquet(path)


@pytest.fixture(scope="module")
def live_metrics() -> dict:
    assert METRICS_PATH.is_file(), "live metrics.json is missing; run control_loop.py --live"
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def live_timing() -> dict:
    assert TIMING_PATH.is_file(), "live timing.json is missing; run control_loop.py --live"
    return json.loads(TIMING_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def live_cache() -> dict:
    assert CACHE_PATH.is_file(), "live_cache.npz is missing; run control_loop.py --live"
    with np.load(CACHE_PATH, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Package metadata & dataset gate
# ---------------------------------------------------------------------------


def test_pyproject_license_and_dependencies() -> None:
    text = (DOOR_DIR / "pyproject.toml").read_text(encoding="utf-8")
    assert 'name = "door-17-give-tabby-limbs"' in text
    assert 'license = { text = "Apache-2.0" }' in text
    for dep in ("gymnasium[mujoco]", "mujoco", "imageio", "pillow", "scikit-learn", "numpy", "pandas"):
        assert dep in text
    assert "matplotlib" not in text.lower()
    assert "seaborn" not in text.lower()
    assert not (DOOR_DIR / "OPENING_DAY_PLAYBOOK.md").exists()
    assert not (DOOR_DIR / "src" / "plot_template.py").exists()


def test_committed_logs_pass_fail_closed_data_gate(logs_df: pd.DataFrame) -> None:
    summary = data_gate.validate_log_file()
    assert summary["status"] == "passed"
    assert summary["rows"] == len(logs_df) == 3685
    assert summary["feature_count"] == 30
    assert summary["torque_target_count"] == 8
    assert summary["episode_counts"] == {"train": 17, "validation": 12, "test": 16}
    assert summary["split_counts"] == {"train": 1516, "validation": 988, "test": 1181}
    assert summary["positive_counts_by_split"] == {"train": 30, "validation": 30, "test": 60}
    assert summary["scenarios_by_split"]["validation"] == [
        "icy_floor_parcel",
        "icy_gust_perturbation",
    ]
    assert summary["scenarios_by_split"]["test"] == [
        "icy_floor_parcel",
        "icy_gust_perturbation",
    ]
    assert "dry_floor" in summary["scenarios_by_split"]["train"]
    assert set(logs_df["scenario"]) == set(sim_env.ALL_SCENARIOS)
    assert set(logs_df["split"]) == {"train", "validation", "test"}
    assert list(logs_df.columns) == list(sim_env.META_COLUMNS) + list(sim_env.FEATURE_NAMES) + list(sim_env.TAU_COLUMNS) + [sim_env.TARGET_COLUMN]
    assert sorted(logs_df["episode_role"].unique()) == sorted(
        ["dry_train", "adaptation", "validation", "test"]
    )


def test_episode_splits_are_disjoint_and_no_overlap(logs_df: pd.DataFrame) -> None:
    split_eps = data_gate.split_episode_ids(logs_df)
    sets = {k: set(v) for k, v in split_eps.items()}
    assert sets["train"].isdisjoint(sets["validation"])
    assert sets["train"].isdisjoint(sets["test"])
    assert sets["validation"].isdisjoint(sets["test"])
    assert len(sets["test"]) == 16
    # Every episode_id appears under exactly one split.
    per_ep = logs_df.groupby("episode_id")["split"].nunique()
    assert (per_ep == 1).all()


def test_data_gate_rejects_episode_overlap(logs_df: pd.DataFrame) -> None:
    bad = logs_df.copy()
    # Move one train episode into test while keeping its dry_floor scenario/role.
    bad.loc[bad["episode_id"] == "train_dry_1000", "split"] = "test"
    with pytest.raises(DataGateError) as excinfo:
        data_gate.validate_episode_logs(bad)
    assert "fail-closed data gate rejected input" in str(excinfo.value).lower()
    # Direct helper also raises on an episode that spans two splits.
    crafted = pd.DataFrame(
        {
            "episode_id": ["ep1", "ep1"],
            "split": ["train", "test"],
            "step": [0, 1],
        }
    )
    with pytest.raises(DataGateError):
        data_gate.split_episode_ids(crafted)


def test_data_gate_rejects_leaky_feature_and_bad_schema(logs_df: pd.DataFrame) -> None:
    with_leak = logs_df.copy()
    with_leak[sim_env.LEAKY_FEATURE_NAME] = with_leak["torso_z"]
    with pytest.raises(DataGateError) as excinfo:
        data_gate.validate_episode_logs(with_leak)
    msg = str(excinfo.value).lower()
    assert "leak" in msg or "unexpected columns" in msg or "forbidden" in msg

    schema = data_gate.default_schema()
    leaky_schema = dataclasses.replace(
        schema, features=tuple(schema.features) + (sim_env.LEAKY_FEATURE_NAME,)
    )
    # Same extra future column in both the frame and schema: the explicit
    # leakage guard (not just the unexpected-column check) must reject it.
    with pytest.raises(DataGateError) as excinfo2:
        data_gate.validate_episode_logs(with_leak, leaky_schema)
    assert "leakage guard" in str(excinfo2.value).lower()

    # Non-contiguous steps inside an episode must fail closed.
    bad_steps = logs_df.copy()
    drop_idx = bad_steps.index[
        (bad_steps["episode_id"] == "test_gust_3100") & (bad_steps["step"] == 1)
    ][0]
    bad_steps = bad_steps.drop(index=drop_idx).reset_index(drop=True)
    with pytest.raises(DataGateError) as excinfo3:
        data_gate.validate_episode_logs(bad_steps)
    assert "contiguous" in str(excinfo3.value).lower()

    # Non-binary target and missing target class must fail.
    bad_target = logs_df.copy()
    bad_target.iloc[0, bad_target.columns.get_loc(sim_env.TARGET_COLUMN)] = 2
    with pytest.raises(DataGateError):
        data_gate.validate_episode_logs(bad_target)
    no_pos = logs_df.copy()
    no_pos.loc[no_pos["split"] == "test", sim_env.TARGET_COLUMN] = 0
    with pytest.raises(DataGateError) as excinfo4:
        data_gate.validate_episode_logs(no_pos)
    assert "target" in str(excinfo4.value).lower()


# ---------------------------------------------------------------------------
# Simulation, expert logs and fall-warning labels
# ---------------------------------------------------------------------------


def test_fallback_quadruped_is_deterministic_and_planar() -> None:
    for scenario in sim_env.ALL_SCENARIOS:
        env = SimEnv(scenario, backend="fallback", max_steps=100)
        assert env.backend == "planar_quadruped_fallback"
        f0 = env.reset(seed=3100)
        f0_again = env.reset(seed=3100)
        assert f0.shape == (sim_env.N_FEATURES,) == (30,)
        assert np.all(np.isfinite(f0))
        np.testing.assert_allclose(f0, f0_again)
        env.reset(seed=3100)
        out = env.step(np.zeros(sim_env.N_ACTIONS))
        assert out["features"].shape == (30,)
        assert np.all(np.isfinite(out["features"]))
        assert np.isfinite(out["reward"])
        assert isinstance(out["fell"], bool)
        assert isinstance(out["done"], bool)
        with pytest.raises(ValueError):
            env.step(np.zeros(7))
        env.close()


def test_fallback_shows_dry_gait_slip_vs_ice_gait_stability() -> None:
    def rollout(scenario: str, profile: dict, seed: int, max_steps: int = 100) -> tuple[int, bool]:
        env = SimEnv(scenario, backend="fallback", max_steps=max_steps)
        feat = env.reset(seed)
        fell = False
        steps = 0
        for t in range(max_steps):
            action = sim_env.expert_action(t, feat, profile, reflex=False)
            out = env.step(action)
            steps += 1
            feat = out["features"]
            if out["done"]:
                fell = bool(out["fell"])
                break
        env.close()
        return steps, fell

    for scenario in sim_env.ICE_SCENARIOS:
        dry_steps, dry_fell = rollout(scenario, sim_env.DRY_PROFILE, 3000)
        assert dry_fell and dry_steps < 100
        ice_steps, ice_fell = rollout(scenario, sim_env.ICE_PROFILE, 3000)
        assert not ice_fell and ice_steps == 100
    dry_slip_steps, dry_slip_fell = rollout("dry_floor", sim_env.DRY_PROFILE, 3000)
    assert not dry_slip_fell and dry_slip_steps == 100


def test_expert_rollout_contract_and_fall_labels() -> None:
    res = sim_env.rollout_expert_episode(
        "icy_gust_perturbation", 1202, max_steps=60, backend="fallback"
    )
    n = res["steps"]
    assert 1 <= n <= 60
    assert res["features"].shape == (n, 30)
    assert res["actions"].shape == (n, 8)
    assert res["labels"].shape == (n,)
    assert res["z_trace"].shape == (n,)
    assert np.all(np.isfinite(res["features"]))
    assert np.all(np.abs(res["actions"]) <= 1.0 + 1e-9)
    labels = sim_env.fall_within_horizon_labels(100, True, 10)
    assert labels.shape == (100,)
    assert labels[:90].sum() == 0 and labels[90:].sum() == 10
    assert sim_env.fall_within_horizon_labels(100, False, 10).sum() == 0
    short = sim_env.fall_within_horizon_labels(5, True, 10)
    assert short.tolist() == [1, 1, 1, 1, 1]
    assert not sim_env.is_fall([0.65, 0.0, 0.0, 0.0] + [0.0] * 26)
    assert sim_env.is_fall([0.2, 0.0, 0.0, 0.0] + [0.0] * 26)
    assert sim_env.is_fall([0.65, 1.0, 0.0, 0.0] + [0.0] * 26)


def test_scenario_parameters_and_gusts() -> None:
    assert sim_env.SCENARIOS["dry_floor"]["friction"] == 1.0
    assert sim_env.SCENARIOS["dry_floor"]["torso_mass_scale"] == 1.0
    assert sim_env.SCENARIOS["icy_floor_parcel"]["friction"] == 0.25
    assert sim_env.SCENARIOS["icy_floor_parcel"]["torso_mass_scale"] == 1.25
    assert sim_env.SCENARIOS["icy_gust_perturbation"]["gust"] is True
    assert sim_env.SCENARIOS["icy_gust_perturbation"]["friction"] == 0.25
    assert sim_env.gust_for_step("dry_floor", 25, 3100) == (0.0, 0.0)
    assert sim_env.gust_for_step("icy_floor_parcel", 25, 3100) == (0.0, 0.0)
    assert sim_env.gust_for_step("icy_gust_perturbation", 24, 3100) == (0.0, 0.0)
    g1 = sim_env.gust_for_step("icy_gust_perturbation", 25, 3100)
    assert abs(g1[0]) == 60.0 and abs(g1[1]) == 36.0
    assert sim_env.gust_for_step("icy_gust_perturbation", 50, 3100) == (-g1[0], -g1[1])
    # Fallback supports the gust scenarios with finite stepping.
    env = SimEnv("icy_gust_perturbation", backend="fallback", max_steps=35)
    feat = env.reset(seed=3100)
    for _ in range(35):
        out = env.step(sim_env.recovery_crouch_action(feat))
        feat = out["features"]
        assert np.all(np.isfinite(feat))
        if out["done"]:
            break
    env.close()


# ---------------------------------------------------------------------------
# Context selection, leakage trap and warning metrics
# ---------------------------------------------------------------------------


def test_context_selection_is_stratified_and_train_only(logs_df: pd.DataFrame) -> None:
    idx = control_loop.find_context_indices(logs_df)
    dry = idx["dry_context"]
    ice = idx["ice_context"]
    assert len(dry) == control_loop.DRY_CONTEXT_ROWS == 400
    assert len(ice) == control_loop.ICE_CONTEXT_ROWS == 200
    assert len(np.unique(dry)) == 400 and len(np.unique(ice)) == 200
    assert set(dry).isdisjoint(set(ice))
    train = logs_df[logs_df["split"] == "train"]
    assert (train.iloc[dry]["scenario"] == "dry_floor").all()
    assert train.iloc[ice]["scenario"].isin(sim_env.ICE_SCENARIOS).all()
    # k=200 ice context keeps all 30 adaptation positives plus 170 negatives.
    ice_targets = train.iloc[ice][sim_env.TARGET_COLUMN]
    assert int(ice_targets.sum()) == 30
    assert int((ice_targets == 0).sum()) == 170
    full_ice_pos = int(
        logs_df[
            (logs_df["split"] == "train") & logs_df["scenario"].isin(sim_env.ICE_SCENARIOS)
        ][sim_env.TARGET_COLUMN].sum()
    )
    assert full_ice_pos == 30
    # Test and validation rows never enter context selection.
    test_pos = idx["test"]
    val_pos = idx["validation"]
    assert (logs_df.iloc[test_pos]["split"] == "test").all()
    assert (logs_df.iloc[val_pos]["split"] == "validation").all()
    assert set(test_pos).isdisjoint(set(val_pos))


def test_future_z_leak_feature_is_explicit_and_differs(logs_df: pd.DataFrame) -> None:
    future = control_loop.build_future_z_feature(logs_df, 5)
    ep = logs_df[logs_df["episode_id"] == "test_gust_3110"].reset_index(drop=True)
    z = ep["torso_z"].to_numpy()
    fz = future[logs_df["episode_id"].to_numpy() == "test_gust_3110"]
    for i in range(0, len(ep), 7):
        assert np.isclose(fz[i], z[min(i + 5, len(z) - 1)])
    assert not np.allclose(fz, z)
    assert sim_env.LEAKY_FEATURE_NAME == "z_future_5"
    assert sim_env.LEAKY_FEATURE_NAME not in sim_env.FEATURE_NAMES
    assert all("future" not in f and "leak" not in f for f in sim_env.FEATURE_NAMES)


def test_warning_metrics_math() -> None:
    y = np.array([0, 0, 1, 1], dtype=int)
    perfect = control_loop.compute_warning_metrics(y, np.array([0.0, 0.0, 1.0, 1.0]), 0.5)
    assert perfect["brier"] == 0.0
    assert perfect["bss"] == 1.0
    assert perfect["roc_auc"] == 1.0
    assert perfect["pr_auc"] == 1.0
    assert perfect["ece_10"] == 0.0
    clim = control_loop.compute_warning_metrics(y, np.full(4, 0.5), 0.5)
    assert clim["brier"] == 0.25
    assert abs(clim["bss"]) < 1e-9
    assert control_loop.compute_ece_10(np.array([0, 1]), np.array([0.05, 0.95])) == pytest.approx(0.05)
    assert control_loop.compute_ece_10(np.array([0, 0, 1, 1]), np.array([0.5, 0.5, 0.5, 0.5])) == 0.0


# ---------------------------------------------------------------------------
# TabPFN-4 adapter, fail-closed credentials and offline demo isolation
# ---------------------------------------------------------------------------


class _FakeRegressor:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.fit_calls = 0
        self.predict_calls = 0
        self.last_predict_shape: tuple[int, ...] | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_FakeRegressor":
        self.fit_calls += 1
        assert X.ndim == 2 and y.ndim == 1
        assert X.shape[0] == y.shape[0]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.predict_calls += 1
        self.last_predict_shape = tuple(X.shape)
        arr = np.asarray(X, dtype=float)
        return np.tanh(np.mean(arr[:, :30], axis=1))


class _FakeClassifier:
    classes_ = np.array([0, 1])

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.fit_calls = 0
        self.predict_calls = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_FakeClassifier":
        self.fit_calls += 1
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.predict_calls += 1
        arr = np.asarray(X, dtype=float)
        p = 0.5 + 0.4 * np.tanh(np.mean(arr, axis=1))
        return np.column_stack([1.0 - p, p])


def _assert_counter(
    counter: live_client.LiveCallCounter,
    *,
    verified: bool,
    called: bool,
    fits: int,
    predicts: int,
    client: int,
) -> None:
    assert counter.snapshot() == {
        "verified_live": verified,
        "live_api_called": called,
        "fit_calls": fits,
        "predict_calls": predicts,
        "client_predict_calls": client,
    }


def test_long_format_multi_output_is_one_predict_call() -> None:
    fake = _FakeRegressor()
    X = np.arange(6 * 30, dtype=float).reshape(6, 30) / 1800.0
    tau = np.arange(6 * 8, dtype=float).reshape(6, 8) / 100.0
    X_long, y_long = live_client.make_long_context(X, tau)
    assert X_long.shape == (48, 38)
    assert y_long.shape == (48,)
    np.testing.assert_allclose(X_long[8:16, :30], np.repeat(X, 8, axis=0)[8:16])
    np.testing.assert_allclose(X_long[0:8, 30:38], np.eye(8))
    fake.fit(X_long, y_long)
    pred = live_client.predict_torques_batch(fake, X)
    assert pred.shape == (6, 8)
    assert fake.predict_calls == 1
    assert fake.last_predict_shape == (48, 38)
    assert np.all(pred >= -1.0) and np.all(pred <= 1.0)


def test_live_wrappers_count_only_real_hosted_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    tabpfn_client = pytest.importorskip("tabpfn_client")
    monkeypatch.setattr(live_client, "configure_live_client", lambda *args, **kwargs: None)
    monkeypatch.setattr(tabpfn_client, "TabPFNRegressor", _FakeRegressor)
    monkeypatch.setattr(tabpfn_client, "TabPFNClassifier", _FakeClassifier)

    counter = live_client.LiveCallCounter()
    reg = live_client.build_live_regressor(42, counter=counter)
    clf = live_client.build_live_classifier(44, counter=counter)
    assert isinstance(reg, live_client.InstrumentedLiveModel)
    assert isinstance(clf, live_client.InstrumentedLiveModel)
    # Building or wrapping a model alone is not evidence of a live API call.
    _assert_counter(counter, verified=False, called=False, fits=0, predicts=0, client=0)

    X = np.arange(8 * 30, dtype=float).reshape(8, 30) / 300.0
    reg.fit(X, np.zeros(8))
    clf.fit(X, np.array([0, 1, 0, 1, 0, 1, 0, 1]))
    snap = counter.snapshot()
    assert snap["live_api_called"] is True
    assert snap["fit_calls"] == 2
    assert snap["predict_calls"] == 0
    assert snap["verified_live"] is False  # fits alone are not a live proof.

    assert control_loop._live_predict(lambda: reg.predict(X), None, counter).shape == (8,)
    snap = counter.snapshot()
    assert snap["predict_calls"] == 1
    assert snap["client_predict_calls"] == 1
    assert snap["verified_live"] is False  # the classifier has not predicted yet.
    proba = control_loop._live_predict(
        lambda: live_client.predict_positive_proba(clf, X), None, counter
    )
    assert proba.shape == (8,)
    snap = counter.snapshot()
    assert snap["fit_calls"] == 2
    assert snap["predict_calls"] == 2
    assert snap["client_predict_calls"] == 2
    assert snap["verified_live"] is True

    # A model call that bypasses the client wrapper breaks the proof.
    reg.predict(X)
    snap = counter.snapshot()
    assert snap["predict_calls"] == 3
    assert snap["client_predict_calls"] == 2
    assert snap["verified_live"] is False
    assert snap["live_api_called"] is True

    # A failing hosted call must not count as a successful live or client call.
    class _FailingModel:
        def fit(self, X, y):
            raise RuntimeError("fit failed")

        def predict(self, X):
            raise RuntimeError("predict failed")

        def predict_proba(self, X):
            raise RuntimeError("predict_proba failed")

    fail_counter = live_client.LiveCallCounter()
    failing = live_client.InstrumentedLiveModel(_FailingModel(), counter=fail_counter)
    with pytest.raises(RuntimeError):
        failing.fit(X, np.zeros(8))
    with pytest.raises(RuntimeError):
        control_loop._live_predict(lambda: failing.predict(X), None, fail_counter)
    with pytest.raises(RuntimeError):
        failing.predict_proba(X)
    _assert_counter(fail_counter, verified=False, called=False, fits=0, predicts=0, client=0)

    # A 429 retry counts only the successful round-trip and its model predict.
    sleeps: list[float] = []
    monkeypatch.setattr(control_loop.time, "sleep", lambda seconds: sleeps.append(float(seconds)))
    retry_counter = live_client.LiveCallCounter()
    retry_reg = live_client.InstrumentedLiveModel(_FakeRegressor(), counter=retry_counter)
    retry_reg.fit(X, np.zeros(8))
    attempts = {"n": 0}

    def _flaky_predict() -> np.ndarray:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("429 rate limit")
        return retry_reg.predict(X)

    assert control_loop._live_predict(_flaky_predict, None, retry_counter).shape == (8,)
    assert attempts["n"] == 2
    assert sleeps == [65.0]
    _assert_counter(retry_counter, verified=True, called=True, fits=1, predicts=1, client=1)

    # Every registered model must be fit and used; unknown slots fail closed.
    partial_counter = live_client.LiveCallCounter()
    first = live_client.InstrumentedLiveModel(_FakeRegressor(), counter=partial_counter)
    second = live_client.InstrumentedLiveModel(_FakeRegressor(), counter=partial_counter)
    first.fit(X, np.zeros(8))
    control_loop._live_predict(lambda: first.predict(X), None, partial_counter)
    assert partial_counter.snapshot()["verified_live"] is False
    second.fit(X, np.zeros(8))
    assert partial_counter.snapshot()["verified_live"] is False
    control_loop._live_predict(lambda: second.predict(X), None, partial_counter)
    assert partial_counter.snapshot()["verified_live"] is True
    with pytest.raises(RuntimeError):
        partial_counter.record_fit(object())
    with pytest.raises(RuntimeError):
        partial_counter.record_predict(object())
    with pytest.raises(RuntimeError):
        live_client.LiveCallCounter().record_client_predict()

    # An offline surrogate can never be wrapped as a live model.
    offline_counter = live_client.LiveCallCounter()
    with pytest.raises(LiveTabPFNUnavailable):
        live_client.InstrumentedLiveModel(
            live_client.build_offline_regressor(42), counter=offline_counter
        )
    offline_snap = offline_counter.snapshot()
    assert offline_snap["verified_live"] is False
    assert offline_snap["fit_calls"] == 0
    assert offline_snap["predict_calls"] == 0


def test_live_proof_fields_come_from_instrumented_call_counters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TABPFN_TOKEN", "tabpfn_sk_test_fake_token_counter_proof")
    monkeypatch.setattr(control_loop, "configure_live_client", lambda *args, **kwargs: None)
    monkeypatch.setattr(control_loop, "LIVE_MIN_REQUEST_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr("tabpfn_client.estimate_cost", _fake_estimate_cost)
    monkeypatch.setattr(
        live_client,
        "fetch_live_usage_raw",
        lambda: {
            "current_usage": 0,
            "usage_limit": 5_000_000,
            "monthly_tokens_used": 0,
            "monthly_limit": 5_000_000,
            "daily_tokens_used": 0,
            "daily_limit": 5_000_000,
        },
    )

    seen_counters: list = []
    underlying: list[object] = []

    def _wrap(model: object, *, counter: live_client.LiveCallCounter):
        seen_counters.append(counter)
        underlying.append(model)
        return live_client.InstrumentedLiveModel(model, counter=counter)

    def _build_regressor(
        random_state: int = 42, repo_root=None, *, counter: live_client.LiveCallCounter
    ):
        return _wrap(_FakeRegressor(), counter=counter)

    def _build_classifier(
        random_state: int = 44, repo_root=None, *, counter: live_client.LiveCallCounter
    ):
        return _wrap(_FakeClassifier(), counter=counter)

    monkeypatch.setattr(control_loop, "build_live_regressor", _build_regressor)
    monkeypatch.setattr(control_loop, "build_live_classifier", _build_classifier)

    out = tmp_path / "instrumented_live"
    result = control_loop.run_benchmark(
        mode=live_client.MODE_LIVE,
        out_dir=out,
        backend="fallback",
        episode_ids=["test_gust_3100"],
        max_steps=8,
    )
    assert len(seen_counters) == 3
    assert all(c is seen_counters[0] for c in seen_counters)
    counter = seen_counters[0]
    snap = counter.snapshot()
    independent_fits = sum(int(m.fit_calls) for m in underlying)
    independent_predicts = sum(int(m.predict_calls) for m in underlying)
    assert independent_fits == 3
    assert independent_predicts > 0
    assert snap["fit_calls"] == independent_fits
    assert snap["predict_calls"] == independent_predicts
    assert snap["client_predict_calls"] == independent_predicts
    assert snap["verified_live"] is True

    metrics = result["metrics"]
    timing = result["timing"]
    assert metrics["meta"]["mode"] == "live"
    assert metrics["meta"]["verified_live"] is True
    assert metrics["meta"]["live_api_called"] is True
    assert timing["live_api"] is True
    assert timing["live_fit_calls"] == snap["fit_calls"] == independent_fits
    assert timing["live_predict_calls"] == snap["predict_calls"] == independent_predicts
    cache_meta = json.loads((out / "live_cache_meta.json").read_text(encoding="utf-8"))
    assert cache_meta["verified_live"] is True
    assert cache_meta["live_fit_calls"] == timing["live_fit_calls"]
    assert cache_meta["live_predict_calls"] == timing["live_predict_calls"]

    # Mutation run: distinct counter snapshot values must drive every output
    # field, proving no mode-flag or list-length fallback remains.
    class _MutatedSnapshotCounter(live_client.LiveCallCounter):
        def snapshot(self):
            mutated = super().snapshot()
            mutated["fit_calls"] = int(mutated["fit_calls"]) + 17
            mutated["predict_calls"] = int(mutated["predict_calls"]) + 100
            mutated["verified_live"] = False
            mutated["live_api_called"] = False
            return mutated

    seen_counters.clear()
    underlying.clear()
    monkeypatch.setattr(control_loop, "LiveCallCounter", _MutatedSnapshotCounter)
    mutated_out = tmp_path / "mutated_snapshot_live"
    mutated = control_loop.run_benchmark(
        mode=live_client.MODE_LIVE,
        out_dir=mutated_out,
        backend="fallback",
        episode_ids=["test_gust_3100"],
        max_steps=8,
    )
    assert isinstance(seen_counters[0], _MutatedSnapshotCounter)
    mutated_fits = sum(int(m.fit_calls) for m in underlying)
    mutated_predicts = sum(int(m.predict_calls) for m in underlying)
    mutated_metrics = mutated["metrics"]
    mutated_timing = mutated["timing"]
    assert mutated_metrics["meta"]["mode"] == "live"
    assert mutated_metrics["meta"]["verified_live"] is False
    assert mutated_metrics["meta"]["live_api_called"] is False
    assert mutated_timing["live_api"] is False
    assert mutated_timing["live_fit_calls"] == mutated_fits + 17
    assert mutated_timing["live_predict_calls"] == mutated_predicts + 100
    assert mutated_timing["live_fit_calls"] != mutated_fits
    assert mutated_timing["live_predict_calls"] != mutated_predicts
    mutated_meta = json.loads(
        (mutated_out / "live_cache_meta.json").read_text(encoding="utf-8")
    )
    assert mutated_meta["verified_live"] is False
    assert mutated_meta["live_fit_calls"] == mutated_fits + 17
    assert mutated_meta["live_predict_calls"] == mutated_predicts + 100

    # Live mode refuses non-instrumented models instead of trusting the mode flag.
    monkeypatch.setattr(control_loop, "build_live_regressor", lambda *args, **kwargs: object())
    monkeypatch.setattr(control_loop, "build_live_classifier", lambda *args, **kwargs: object())
    refused_out = tmp_path / "uninstrumented_live"
    with pytest.raises(LiveTabPFNUnavailable):
        control_loop.run_benchmark(
            mode=live_client.MODE_LIVE,
            out_dir=refused_out,
            backend="fallback",
            episode_ids=["test_gust_3100"],
            max_steps=2,
        )
    assert not (refused_out / "metrics.json").exists()


def test_live_credentials_fail_closed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("TABPFN_TOKEN", raising=False)
    monkeypatch.delenv("TABPFN_API_KEY", raising=False)
    assert live_client.load_token(repo_root=tmp_path) is None
    with pytest.raises(LiveTabPFNUnavailable):
        live_client.require_live_token(repo_root=tmp_path)
    with pytest.raises(LiveTabPFNUnavailable):
        live_client.build_live_regressor(
            42, repo_root=tmp_path, counter=live_client.LiveCallCounter()
        )
    with pytest.raises(LiveTabPFNUnavailable):
        live_client.build_live_classifier(
            42, repo_root=tmp_path, counter=live_client.LiveCallCounter()
        )
    # Missing mode artifacts must not be created by a refused live run.
    with pytest.raises(LiveTabPFNUnavailable):
        control_loop.run_benchmark(
            mode=live_client.MODE_LIVE,
            out_dir=tmp_path,
            backend="fallback",
            repo_root=tmp_path,
            episode_ids=["test_gust_3100"],
        )
    assert list(tmp_path.iterdir()) == []


def test_live_single_instance_lock_blocks_parallel_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock_path = live_client.LIVE_LOCK_DIR / live_client.LIVE_LOCK_NAME
    with live_client.acquire_live_lock() as lock:
        assert lock.acquired
        assert lock.path == lock_path
        assert lock_path.is_file()
        holder = json.loads(lock_path.read_text(encoding="utf-8"))
        assert holder["pid"] == os.getpid()
        # A second open + flock (as another process would do) must fail fast.
        with pytest.raises(live_client.LiveRunLocked) as excinfo:
            live_client.acquire_live_lock().acquire()
        message = str(excinfo.value).lower()
        assert "single-instance lock" in message
        assert "parallel live run" in message
        # The live runner must refuse before loading data or touching the API,
        # even when it writes to a different --out-dir.
        monkeypatch.setenv("TABPFN_TOKEN", "tabpfn_sk_test_fake_token_for_lock_only")
        with pytest.raises(live_client.LiveRunLocked):
            control_loop.run_benchmark(
                mode=live_client.MODE_LIVE,
                out_dir=tmp_path,
                backend="fallback",
            )
        for name in (
            "metrics.json",
            "timing.json",
            "live_cache.npz",
            "live_cache_meta.json",
            "metrics_offline_demo.json",
        ):
            assert not (tmp_path / name).exists()
    assert not lock.acquired
    # Released lock can be acquired again by the next live run.
    with live_client.acquire_live_lock() as again:
        assert again.acquired


def _fake_estimate_cost(
    X_train: np.ndarray,
    X_test: np.ndarray | None = None,
    *,
    model_version: str | None = None,
    operation: str = "predict",
) -> SimpleNamespace:
    assert model_version == "v4"
    if operation == "predict":
        assert X_test is None
        return SimpleNamespace(estimated_cost=12000, pricing_version="test_v4")
    assert X_test is not None
    assert X_test.shape[1] == X_train.shape[1]
    return SimpleNamespace(estimated_cost=10000, pricing_version="test_v4")


def _full_cost_kwargs() -> dict:
    return dict(
        zero_shot_train_rows=3200,
        few_shot_train_rows=4800,
        classifier_train_rows=600,
        torque_feature_count=38,
        classifier_feature_count=30,
        n_joints=8,
        n_test_episodes=16,
        n_test_rows=1181,
        n_validation_rows=988,
        max_steps=100,
        action_hold=1,
        gate_every_steps=2,
    )


def test_live_cost_plan_uses_full_estimated_run_cost() -> None:
    calls: list[tuple] = []

    def counting_estimate(
        X_train: np.ndarray,
        X_test: np.ndarray | None = None,
        *,
        model_version: str | None = None,
        operation: str = "predict",
    ) -> SimpleNamespace:
        calls.append((operation, X_train.shape, None if X_test is None else X_test.shape, model_version))
        return _fake_estimate_cost(X_train, X_test, model_version=model_version, operation=operation)

    plan = live_client.estimate_live_run_cost(
        **_full_cost_kwargs(), estimate_fn=counting_estimate
    )
    assert plan["total_estimated_credits"] == 2_576_000
    assert plan["fit_calls"] == 3
    assert plan["predict_calls"] == 254
    assert plan["pricing_version"] == ["test_v4"]
    assert len(calls) == len(plan["line_items"]) == 10
    assert sum(item["subtotal_estimated_credits"] for item in plan["line_items"]) == 2_576_000
    by_name = {item["name"]: item for item in plan["line_items"]}
    for fit in (
        "tabpfn4_zero_shot_cold_fit",
        "tabpfn4_few_shot_cold_fit",
        "tabpfn4_warning_classifier_fit",
    ):
        assert by_name[fit]["calls"] == 1
        assert by_name[fit]["subtotal_estimated_credits"] == 12_000
    assert by_name["zero_shot_warm_predict_steps"]["calls"] == 100
    assert by_name["zero_shot_warm_predict_steps"]["test_rows"] == 16 * 8
    assert by_name["zero_shot_warm_predict_steps"]["subtotal_estimated_credits"] == 1_000_000
    assert by_name["few_shot_warm_predict_steps"]["calls"] == 100
    assert by_name["few_shot_warm_predict_steps"]["test_rows"] == 2 * 16 * 8
    assert by_name["few_shot_warm_predict_steps"]["subtotal_estimated_credits"] == 1_000_000
    assert by_name["warning_gate_predict_steps"]["calls"] == 50
    assert by_name["warning_gate_predict_steps"]["test_rows"] == 16
    assert by_name["warning_gate_predict_steps"]["subtotal_estimated_credits"] == 500_000
    assert by_name["validation_warning_batch"]["test_rows"] == 988
    assert by_name["test_torque_batch_zero_shot"]["test_rows"] == 1181 * 8
    assert by_name["test_torque_batch_few_shot"]["test_rows"] == 1181 * 8
    assert by_name["test_warning_batch"]["test_rows"] == 1181
    assert live_client.live_call_counts(100, 1, 2)["total_predict_calls"] == 254

    def broken_estimate(*args, **kwargs):
        raise RuntimeError("estimate endpoint down")

    with pytest.raises(live_client.LivePreflightError):
        live_client.estimate_live_run_cost(**_full_cost_kwargs(), estimate_fn=broken_estimate)


def test_live_credit_preflight_requires_full_cost_free() -> None:
    need = 2_576_000
    exhausted = {
        "current_usage": 4_997_476,
        "usage_limit": 5_000_000,
        "monthly_tokens_used": 4_997_476,
        "monthly_limit": 5_000_000,
        "daily_tokens_used": 4_340_000,
        "daily_limit": 5_000_000,
        "reset_time": "2027-01-01 00:00:00 UTC",
        "monthly_reset_time": "2027-01-01 00:00:00 UTC",
        "daily_reset_time": "2026-12-18 00:00:00 UTC",
    }
    with pytest.raises(live_client.InsufficientLiveCredits) as excinfo:
        live_client.preflight_live_credits(need, usage=exhausted)
    exc = excinfo.value
    assert isinstance(exc, live_client.LivePreflightError)
    assert isinstance(exc, LiveTabPFNUnavailable)
    assert exc.required_credits == need
    assert exc.remaining_credits == 2524
    message = str(exc)
    assert "2,576,000" in message and "2,524" in message
    assert "Refusing to start" in message
    assert "2027-01-01" in message

    plenty = {
        "current_usage": 1_000_000,
        "usage_limit": 5_000_000,
        "monthly_tokens_used": 1_000_000,
        "monthly_limit": 5_000_000,
        "daily_tokens_used": 0,
        "daily_limit": 5_000_000,
    }
    ok = live_client.preflight_live_credits(4_000_000, usage=plenty)
    assert ok["required_credits"] == 4_000_000
    assert ok["remaining_credits"] == 4_000_000
    with pytest.raises(live_client.InsufficientLiveCredits):
        live_client.preflight_live_credits(4_000_001, usage=plenty)

    # The daily allowance can bind even when the monthly allowance is large.
    daily_low = dict(plenty, daily_tokens_used=4_500_000)
    with pytest.raises(live_client.InsufficientLiveCredits) as excinfo2:
        live_client.preflight_live_credits(need, usage=daily_low)
    assert excinfo2.value.remaining_credits == 500_000

    unlimited = {
        "current_usage": 99_000_000,
        "usage_limit": -1,
        "monthly_tokens_used": 99_000_000,
        "monthly_limit": -1,
        "daily_tokens_used": 0,
        "daily_limit": -1,
    }
    ok_unlimited = live_client.preflight_live_credits(need, usage=unlimited)
    assert ok_unlimited["unlimited"] is True
    assert ok_unlimited["remaining_credits"] is None

    # Missing or unreadable usage data fails closed.
    with pytest.raises(live_client.LivePreflightError):
        live_client.preflight_live_credits(need, usage={"foo": "bar"})

    # Missing or partial/malformed daily counters fail closed instead of
    # falling back to the monthly allowance only.
    no_daily = {"current_usage": 0, "usage_limit": 5_000_000}
    with pytest.raises(live_client.LivePreflightError):
        live_client.preflight_live_credits(1_000_000, usage=no_daily)
    partial_usage = {"current_usage": 0, "usage_limit": 5_000_000, "daily_usage": 4_900_000}
    with pytest.raises(live_client.LivePreflightError):
        live_client.preflight_live_credits(1_000_000, usage=partial_usage)
    partial_limit = {"current_usage": 0, "usage_limit": 5_000_000, "daily_limit": 5_000_000}
    with pytest.raises(live_client.LivePreflightError):
        live_client.preflight_live_credits(1_000_000, usage=partial_limit)
    malformed_daily = {
        "current_usage": 0,
        "usage_limit": 5_000_000,
        "daily_tokens_used": "not-a-number",
        "daily_limit": 5_000_000,
    }
    with pytest.raises(live_client.LivePreflightError):
        live_client.preflight_live_credits(1_000_000, usage=malformed_daily)

    def broken_usage():
        raise RuntimeError("usage endpoint down")

    with pytest.raises(live_client.LivePreflightError):
        live_client.preflight_live_credits(need, usage_fn=broken_usage)


def test_live_runner_preflight_refuses_before_model_or_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TABPFN_TOKEN", "tabpfn_sk_test_fake_token_preflight")
    estimator_calls: list[str] = []

    def counting_estimate(
        X_train: np.ndarray,
        X_test: np.ndarray | None = None,
        *,
        model_version: str | None = None,
        operation: str = "predict",
    ) -> SimpleNamespace:
        estimator_calls.append(operation)
        return _fake_estimate_cost(X_train, X_test, model_version=model_version, operation=operation)

    monkeypatch.setattr("tabpfn_client.estimate_cost", counting_estimate)
    monkeypatch.setattr(
        live_client,
        "fetch_live_usage_raw",
        lambda: {
            "current_usage": 4_997_476,
            "usage_limit": 5_000_000,
            "monthly_tokens_used": 4_997_476,
            "monthly_limit": 5_000_000,
            "daily_tokens_used": 4_340_000,
            "daily_limit": 5_000_000,
            "reset_time": "2027-01-01 00:00:00 UTC",
            "monthly_reset_time": "2027-01-01 00:00:00 UTC",
        },
    )

    def _must_not_build(*args, **kwargs):
        raise AssertionError("live preflight must stop before building TabPFN models")

    monkeypatch.setattr(control_loop, "build_live_regressor", _must_not_build)
    monkeypatch.setattr(control_loop, "build_live_classifier", _must_not_build)
    out = tmp_path / "run"
    with pytest.raises(live_client.InsufficientLiveCredits) as excinfo:
        control_loop.run_benchmark(
            mode=live_client.MODE_LIVE,
            out_dir=out,
            backend="fallback",
        )
    assert excinfo.value.required_credits == 2_576_000
    assert excinfo.value.remaining_credits == 2524
    assert estimator_calls == ["predict"] * 3 + ["cache_predict"] * 7
    for name in (
        "metrics.json",
        "timing.json",
        "live_cache.npz",
        "live_cache_meta.json",
        "metrics_offline_demo.json",
    ):
        assert not (out / name).exists()
    # The lock was held during the refusal and released afterwards.
    with live_client.acquire_live_lock() as lock:
        assert lock.acquired
        assert lock.path == live_client.LIVE_LOCK_DIR / live_client.LIVE_LOCK_NAME


def test_offline_demo_writer_never_touches_live_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Seed sentinel live files and prove offline-demo leaves them byte-identical.
    sentinels = {
        "metrics.json": b'{"sentinel":"live-metrics"}',
        "timing.json": b'{"sentinel":"live-timing"}',
        "live_cache.npz": b"not-a-real-npz-sentinel",
        "live_cache_meta.json": b'{"sentinel":"live-meta"}',
    }
    for name, payload in sentinels.items():
        (tmp_path / name).write_bytes(payload)
    hashes_before = {name: _sha256(tmp_path / name) for name in sentinels}
    written = live_client.write_mode_artifacts(
        tmp_path,
        live_client.MODE_OFFLINE,
        {"door": 17, "meta": {"mode": "offline_demo"}},
    )
    assert Path(written["metrics"]).name == "metrics_offline_demo.json"
    for name in sentinels:
        assert _sha256(tmp_path / name) == hashes_before[name]
    with pytest.raises(ValueError):
        live_client.write_mode_artifacts(tmp_path, "live", {"x": 1})
    with pytest.raises(ValueError):
        live_client.resolve_metrics_path(tmp_path, "bogus")


def test_offline_demo_control_loop_writes_separate_metrics(tmp_path: Path) -> None:
    # Fast deterministic planar fallback keeps the full 6-arm structure.
    result = control_loop.run_benchmark(
        mode=live_client.MODE_OFFLINE,
        out_dir=tmp_path,
        backend="fallback",
    )
    written = result["written"]
    assert list(written.keys()) == ["metrics"]
    assert Path(written["metrics"]).name == "metrics_offline_demo.json"
    assert not (tmp_path / "metrics.json").exists()
    assert not (tmp_path / "timing.json").exists()
    assert not (tmp_path / "live_cache.npz").exists()
    offline = json.loads((tmp_path / "metrics_offline_demo.json").read_text(encoding="utf-8"))
    assert offline["meta"]["mode"] == "offline_demo"
    assert offline["meta"]["verified_live"] is False
    assert offline["meta"]["live_api_called"] is False
    assert "surrogate" in offline["meta"]["engine"].lower()
    assert offline["arm_order"] == list(control_loop.ARM_KEYS)
    assert len(offline["arms"]) == 6
    leaky = offline["arms"]["leaky_future_trap"]
    assert leaky["is_leaky_control"] is True
    assert leaky["eligible_for_decision"] is False
    assert offline["decision"]["winner"] != "leaky_future_trap"
    assert offline["decision"]["excluded_arms"] == ["leaky_future_trap"]
    assert offline["arms"]["tabpfn4_gated"]["gate"]["threshold"] == 0.55
    for key in ("brier", "bss", "roc_auc", "pr_auc", "ece_10"):
        assert isinstance(offline["warning"][key], (int, float))
    for key in offline["arm_order"]:
        ctrl = offline["arms"][key]["control"]
        for metric in ("mean_episode_reward", "mean_survival_steps", "fall_rate_pct", "action_mse"):
            assert np.isfinite(ctrl[metric])
        assert ctrl["episodes"] == 16
        assert len(ctrl["per_episode"]) == 16


# ---------------------------------------------------------------------------
# Live artifacts: metrics, timing, cache, leakage trap exclusion
# ---------------------------------------------------------------------------


def test_live_metrics_are_verified_and_complete(live_metrics: dict, live_timing: dict) -> None:
    metrics = live_metrics
    meta = metrics["meta"]
    assert metrics["door"] == 17
    assert meta["mode"] == "live"
    assert meta["verified_live"] is True
    assert meta["live_api_called"] is True
    assert "TabPFN-4" in meta["engine"]
    assert meta["tabpfn_model"] == "v4_default"
    assert meta["tabpfn_fit_mode"] == "fit_with_cache"
    assert meta["action_hold_steps"] == 1
    assert meta["control_hz"] == 20
    assert meta["fall_horizon_steps"] == 10
    assert meta["fall_horizon_seconds"] == 0.5
    assert meta["gate_threshold"] == 0.55
    assert meta["test_episodes"] == 16
    assert meta["test_rows"] == 1181
    assert meta["test_positives"] == 60
    assert len(meta["feature_names"]) == 30
    assert len(meta["tau_columns"]) == 8
    assert meta["data_gate"]["status"] == "passed"
    assert meta["context"]["dry_rows"] == 400
    assert meta["context"]["ice_rows"] == 200
    assert meta["context"]["ice_positive_rows"] == 30

    keys = list(control_loop.ARM_KEYS)
    assert metrics["arm_order"] == keys
    assert set(metrics["arms"]) == set(keys)
    for key in keys:
        arm = metrics["arms"][key]
        assert arm["key"] == key
        ctrl = arm["control"]
        for field in (
            "mean_episode_reward",
            "mean_survival_steps",
            "fall_rate_pct",
            "action_mse",
        ):
            assert np.isfinite(ctrl[field])
        assert ctrl["episodes"] == 16
        assert 0.0 <= ctrl["fall_rate_pct"] <= 100.0
        assert 0.0 < ctrl["mean_survival_steps"] <= 100.0
        assert ctrl["fall_count"] == sum(1 for e in ctrl["per_episode"] if e["fell"])
        assert abs(ctrl["fall_rate_pct"] - 100.0 * ctrl["fall_count"] / 16.0) < 1e-3

    leaky = metrics["arms"]["leaky_future_trap"]
    assert leaky["is_leaky_control"] is True
    assert leaky["eligible_for_decision"] is False
    assert leaky["model"]["uses_future_feature"] is True
    assert leaky["model"]["leaky_feature"] == sim_env.LEAKY_FEATURE_NAME
    assert sim_env.LEAKY_FEATURE_NAME not in meta["feature_names"]
    for key in keys:
        if key != "leaky_future_trap":
            assert metrics["arms"][key]["is_leaky_control"] is False
            assert metrics["arms"][key]["eligible_for_decision"] is True

    gate = metrics["arms"]["tabpfn4_gated"]["gate"]
    assert gate["threshold"] == 0.55
    assert gate["crouch_seconds"] == 0.5
    assert gate["gate_every_steps"] == 2
    assert gate["calibration"] == "isotonic_regression_fit_on_validation"
    assert gate["triggered_episodes"] <= 16
    assert gate["total_triggers"] >= gate["triggered_episodes"]

    warning = metrics["warning"]
    for field in ("brier", "bss", "roc_auc", "pr_auc", "ece_10"):
        assert np.isfinite(warning[field])
    assert warning["calibration"] == "isotonic_regression_fit_on_validation"
    assert warning["gate_threshold"] == 0.55
    assert warning["brier"] >= 0.0 and 0.0 <= warning["ece_10"] <= 1.0
    assert warning["raw"]["brier"] >= 0.0
    assert "climatology" in warning
    assert np.isfinite(warning["climatology"]["brier"])

    decision = metrics["decision"]
    assert decision["winner"] in decision["eligible_arms"]
    assert "leaky_future_trap" not in decision["eligible_arms"]
    assert decision["winner"] != "leaky_future_trap"
    assert decision["excluded_arms"] == ["leaky_future_trap"]
    assert decision["leaky_arm_excluded"] is True
    assert decision["leaky_feature"] == sim_env.LEAKY_FEATURE_NAME
    assert np.isclose(
        decision["leaky_reward_uplift_vs_ridge"],
        leaky["control"]["mean_episode_reward"]
        - metrics["arms"]["ridge_baseline"]["control"]["mean_episode_reward"],
        atol=1e-3,
    )

    # Timing is separate from deterministic metrics.json.
    assert "timing" not in metrics
    assert "wall_clock_seconds" not in json.dumps(meta)
    assert live_timing["live_api"] is True
    assert live_timing["mode"] == "live"
    assert live_timing["live_fit_calls"] == 3
    assert live_timing["live_predict_calls"] >= 200
    for key in (
        "tabpfn4_zero_shot_cold_fit",
        "tabpfn4_few_shot_cold_fit",
        "tabpfn4_warning_classifier_fit",
    ):
        assert live_timing["fits_seconds"][key] > 0.0
    head = live_timing["headline"]
    assert head["cold_fit_seconds"] > 0.0
    assert head["warm_predict_step_ms"] > 0.0
    warm = live_timing["warm_predict_step_ms"]
    for key in (
        "tabpfn4_zero_shot",
        "tabpfn4_few_shot",
        "tabpfn4_warning_classifier",
    ):
        entry = warm[key]
        assert entry["n_calls"] == len(entry["values"]) > 0
        assert entry["mean"] > 0.0
        assert entry["min"] <= entry["median"] <= entry["max"]
    assert warm["tabpfn4_few_shot"]["n_calls"] >= 90
    assert warm["tabpfn4_few_shot"]["n_calls"] > warm["tabpfn4_warning_classifier"]["n_calls"]
    assert live_timing["wall_clock_seconds"] > 0.0


def test_live_cache_reproduces_metrics_and_is_consistent(
    live_metrics: dict, live_cache: dict
) -> None:
    cache = live_cache
    expected_arms = list(live_metrics["arm_order"])
    assert list(cache["arm_keys"].astype(str)) == expected_arms
    n_test = live_metrics["meta"]["test_rows"]
    for key in (
        "test_y_fall",
        "test_fall_probs_raw",
        "test_fall_probs_calibrated",
        "test_tau_true",
        "test_tau_pred_zero_shot",
        "test_tau_pred_few_shot",
        "test_tau_pred_gated",
    ):
        assert key in cache
    assert cache["test_tau_true"].shape == (n_test, 8)
    for key in (
        "test_tau_pred_zero_shot",
        "test_tau_pred_few_shot",
        "test_tau_pred_gated",
        "test_tau_pred_ridge",
        "test_tau_pred_mlp",
        "test_tau_pred_leaky_trap",
    ):
        assert cache[key].shape == (n_test, 8)
        assert np.all(np.isfinite(cache[key]))
        assert float(np.max(np.abs(cache[key]))) <= 1.0 + 1e-6
    assert cache["test_y_fall"].shape == (n_test,)
    assert cache["test_y_fall"].sum() == 60
    probs = cache["test_fall_probs_calibrated"]
    assert probs.shape == (n_test,)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
    raw = cache["test_fall_probs_raw"]
    assert np.all(raw >= 0.0) and np.all(raw <= 1.0)
    # Calibration map is monotone.
    cal_x = cache["calibration_x_raw"]
    cal_y = cache["calibration_y_calibrated"]
    assert len(cal_x) == len(cal_y) > 0
    assert np.all(np.diff(cal_y) >= -1e-12)
    assert np.all(np.diff(cal_x) >= -1e-12)

    # Recompute warning proper scoring rules from cache.
    ref_rate = live_metrics["warning"]["climatology_positive_rate"]
    recomputed = control_loop.compute_warning_metrics(
        cache["test_y_fall"], probs, ref_rate
    )
    for field in ("brier", "bss", "roc_auc", "pr_auc", "ece_10"):
        assert recomputed[field] == pytest.approx(live_metrics["warning"][field], abs=1e-5)

    # Recompute Action MSE for each arm from cached test predictions.
    pred_key = {
        "unadapted_mlp": "test_tau_pred_mlp",
        "ridge_baseline": "test_tau_pred_ridge",
        "tabpfn4_zero_shot": "test_tau_pred_zero_shot",
        "tabpfn4_few_shot": "test_tau_pred_few_shot",
        "tabpfn4_gated": "test_tau_pred_gated",
        "leaky_future_trap": "test_tau_pred_leaky_trap",
    }
    y_true = cache["test_tau_true"]
    for arm_key, cache_key in pred_key.items():
        mse = float(np.mean((cache[cache_key] - y_true) ** 2))
        assert mse == pytest.approx(
            live_metrics["arms"][arm_key]["control"]["action_mse"], abs=1e-5
        )

    # Episode-level arrays line up with per-episode metrics.
    assert cache["episode_rewards"].shape == (6, 16)
    assert cache["episode_steps"].shape == (6, 16)
    assert cache["episode_fell"].shape == (6, 16)
    assert (cache["episode_ids"] == cache["episode_ids"]).all()
    assert set(cache["episode_scenarios"].astype(str)) == set(sim_env.ICE_SCENARIOS)

    # GIF cache trajectory consistency.
    u_steps = int(cache["gif_unadapted_steps"][0])
    a_steps = int(cache["gif_adapted_steps"][0])
    assert cache["gif_unadapted_actions"].shape == (u_steps, 8)
    assert cache["gif_adapted_actions"].shape == (a_steps, 8)
    assert cache["gif_pfall_steps"].shape == (a_steps,)
    assert np.all((cache["gif_pfall_steps"] >= 0.0) & (cache["gif_pfall_steps"] <= 1.0))
    assert cache["gif_gate_crouch_steps"].shape == (a_steps,)
    assert cache["gif_gate_trigger_steps"].shape == (a_steps,)
    assert str(cache["gif_scenario"][0]) in sim_env.ICE_SCENARIOS
    meta = json.loads(CACHE_META_PATH.read_text(encoding="utf-8"))
    assert meta["verified_live"] is True
    assert meta["selected_gif_episode"] == str(cache["gif_episode_id"][0])
    assert meta["test_rows"] == 1181
    assert meta["live_predict_calls"] == json.loads(TIMING_PATH.read_text(encoding="utf-8"))["live_predict_calls"]


def test_leaky_trap_flag_and_decision_rule(live_metrics: dict) -> None:
    decision = live_metrics["decision"]
    assert decision["leaky_arm_excluded"] is True
    assert decision["excluded_arms"] == ["leaky_future_trap"]
    assert decision["winner"] in decision["eligible_arms"]
    assert "leaky_future_trap" not in decision["eligible_arms"]
    assert "is_leaky_control == false" in decision["rule"]
    assert "z_{t+5}" in decision["leaky_excluded_reason"]
    leaky_ctrl = live_metrics["arms"]["leaky_future_trap"]["control"]
    ridge_ctrl = live_metrics["arms"]["ridge_baseline"]["control"]
    assert decision["leaky_reward_uplift_vs_ridge"] == pytest.approx(
        leaky_ctrl["mean_episode_reward"] - ridge_ctrl["mean_episode_reward"], abs=1e-3
    )


# ---------------------------------------------------------------------------
# KC ECharts + GIF artifacts
# ---------------------------------------------------------------------------


def test_committed_charts_validate_and_render_deterministically(
    live_metrics: dict, live_timing: dict, tmp_path: Path
) -> None:
    from PIL import Image

    for stem in ("sim_surface_adaptation", "fall_warning_calibration"):
        png = RESULTS_DIR / f"{stem}.png"
        html = RESULTS_DIR / f"{stem}.html"
        assert png.is_file() and html.is_file()
        assert png.stat().st_size < 2 * 1024 * 1024
        with Image.open(png) as img:
            assert img.size == (1400, 820)
        text = html.read_text(encoding="utf-8")
        assert "KRUPP CAPITAL · ADVENT OF TABPFN-4" in text
        assert "rgba(6,12,17,0.95)" in text
        assert "1,181 rows" in text or "1,181" in text
        assert "TAKEAWAY" in text.upper()
        assert "SOURCE" in text.upper()
        assert "kc-legend-item" in text

    surface_html = (RESULTS_DIR / "sim_surface_adaptation.html").read_text(encoding="utf-8")
    for label in (
        "Unadapted MLP",
        "Ridge baseline",
        "TabPFN-4 zero-shot",
        "TabPFN-4 few-shot",
        "TabPFN-4 + gate",
        "Leaky TRAP (excluded)",
        "Fall rate % (right)",
        "TARGET 90 STEPS",
    ):
        assert label in surface_html
    warning_html = (RESULTS_DIR / "fall_warning_calibration.html").read_text(encoding="utf-8")
    for label in (
        "Calibration · TabPFN-4 warning",
        "Calibration · Climatology",
        "Latency (seconds)",
        "Warm cached step",
        "ZERO SKILL BSS 0.00",
    ):
        assert label in warning_html
    # Both cards show the verified-live tag only because meta.verified_live is true.
    assert "verified live" in surface_html
    assert "verified live" in warning_html

    # Option builders enforce semantics, thresholds and colours.
    option = plot_door17.build_surface_option(live_metrics)
    assert option["yAxis"][0]["max"] == 100
    bar_series, line_series = option["series"][0], option["series"][1]
    assert bar_series["type"] == "bar" and line_series["type"] == "line"
    assert len(bar_series["data"]) == 6 and len(line_series["data"]) == 6
    assert bar_series["markLine"]["data"][0]["yAxis"] == 90.0
    assert bar_series["markLine"]["data"][0]["lineStyle"]["color"] == plot_door17.KC_TOKENS["gold"]
    assert bar_series["markLine"]["data"][0]["lineStyle"]["type"] == "dashed"
    # Leaky TRAP bar is red; TabPFN-4 few-shot is cyan.
    assert plot_door17._rgba(plot_door17.KC_TOKENS["red"], 0.62) in str(bar_series["data"][5])
    assert plot_door17._rgba(plot_door17.KC_TOKENS["cyan"], 0.62) in str(bar_series["data"][3])
    warning_option = plot_door17.build_warning_option(live_metrics, live_timing)
    assert len(warning_option["grid"]) == 2
    assert len(warning_option["series"]) == 3
    assert plot_door17._mode_label({"meta": {"mode": "live", "verified_live": True}}) == "live"
    assert (
        plot_door17._mode_label({"meta": {"mode": "live", "verified_live": False}})
        == "live (unverified)"
    )
    assert (
        plot_door17._mode_label({"meta": {"mode": "offline_demo", "verified_live": False}})
        == "offline demo"
    )

    # Re-render twice via render_kc_chart: deterministic PNG within the
    # environment, and committed HTML matches the current generator byte-for-byte
    # (PNG bytes itself depends on OS fonts/Chrome rasterisation).
    out_a, out_b = tmp_path / "a", tmp_path / "b"
    result = plot_door17.render_charts(metrics=live_metrics, timing=live_timing, out_dir=out_a)
    assert result["title_subtitle_lengths"]["sim_surface_adaptation"][0] <= 50
    assert result["title_subtitle_lengths"]["sim_surface_adaptation"][1] <= 85
    assert result["title_subtitle_lengths"]["fall_warning_calibration"][0] <= 50
    assert result["title_subtitle_lengths"]["fall_warning_calibration"][1] <= 85
    plot_door17.render_charts(metrics=live_metrics, timing=live_timing, out_dir=out_b)
    for stem in ("sim_surface_adaptation", "fall_warning_calibration"):
        fresh_png = out_a / f"{stem}.png"
        with Image.open(fresh_png) as img:
            assert img.size == (1400, 820)
        assert _sha256(fresh_png) == _sha256(out_b / f"{stem}.png")
        assert (out_a / f"{stem}.html").read_bytes() == (RESULTS_DIR / f"{stem}.html").read_bytes()


def test_committed_gif_is_compact_valid_and_reproducible(tmp_path: Path) -> None:
    from PIL import Image, ImageSequence

    assert GIF_PATH.is_file()
    size = GIF_PATH.stat().st_size
    assert 100_000 < size < 8 * 1024 * 1024
    with Image.open(GIF_PATH) as gif:
        assert gif.format == "GIF"
        assert gif.size == (render_gif.CANVAS_W, render_gif.CANVAS_H)
        duration_ms = 0
        n_frames = 0
        for frame in ImageSequence.Iterator(gif):
            duration_ms += int(frame.info.get("duration", 0))
            n_frames += 1
        assert n_frames >= 80
        assert 6000 <= duration_ms <= 8000, duration_ms
    # Re-render from the live cache into a temp path and validate constraints.
    info = render_gif.render_control_gif(
        cache_dir=RESULTS_DIR,
        out_path=tmp_path / "replay.gif",
        backend="auto",
    )
    assert info["frames"] == 100
    assert info["frame_ms"] == 70
    assert info["duration_seconds"] == 7.0
    assert info["size_bytes"] < 8 * 1024 * 1024
    assert (tmp_path / "replay.gif").stat().st_size == info["size_bytes"]
    meta = json.loads((RESULTS_DIR / "live_cache_meta.json").read_text(encoding="utf-8"))
    assert info["gif_episode_id"] == meta["selected_gif_episode"]
    assert info["gif_scenario"] == meta["selected_gif_scenario"]
    assert info["adapted_steps"] == meta["gif_adapted_steps"]
    assert 0.0 <= info["gate_max_pfall"] <= 1.0
    if info["unadapted_fell"] and not info["adapted_fell"]:
        assert info["unadapted_steps"] < info["adapted_steps"]


def test_gif_selection_prefers_unadapted_failure(live_cache: dict) -> None:
    meta = json.loads(CACHE_META_PATH.read_text(encoding="utf-8"))
    assert meta["selected_gif_scenario"] == "icy_gust_perturbation"
    assert "test_gust_" in meta["selected_gif_episode"]
    # Selection score prioritises an unadapted fall over an adapted survival;
    # on the live run the chosen gust episode must reflect that ordering if any
    # gust episode has this contrast.
    rewards = live_cache["episode_rewards"]
    arm_keys = list(live_cache["arm_keys"].astype(str))
    u_idx = arm_keys.index("unadapted_mlp")
    a_idx = arm_keys.index("tabpfn4_gated")
    eps = live_cache["episode_ids"].astype(str)
    sel = meta["selected_gif_episode"]
    j = int(np.where(eps == sel)[0][0])
    u_fell = bool(live_cache["episode_fell"][u_idx, j])
    a_fell = bool(live_cache["episode_fell"][a_idx, j])
    any_contrast = any(
        live_cache["episode_fell"][u_idx, i] and not live_cache["episode_fell"][a_idx, i]
        for i in range(len(eps))
    )
    if any_contrast:
        assert u_fell and not a_fell
    assert bool(live_cache["gif_unadapted_fell"][0]) == u_fell
    assert bool(live_cache["gif_adapted_fell"][0]) == a_fell


# ---------------------------------------------------------------------------
# Documentation & root README
# ---------------------------------------------------------------------------


def test_door_docs_embed_artifacts_and_live_numbers(live_metrics: dict, live_timing: dict) -> None:
    readme = (DOOR_DIR / "README.md").read_text(encoding="utf-8")
    assert "# Door 17 — Give Tabby Limbs" in readme
    assert "Ready · Verified (Live TabPFN-4)" in readme
    assert "results/tabby_quadruped_control.gif" in readme
    assert "results/sim_surface_adaptation.png" in readme
    assert "results/fall_warning_calibration.png" in readme
    assert "results/sim_surface_adaptation.html" in readme
    assert "results/fall_warning_calibration.html" in readme
    assert "Apache-2.0" in readme
    assert "fit_with_cache" in readme
    assert "z_future_5" in readme or "z_{t+5}" in readme
    for needle in (
        "Live-run provenance",
        "single-instance lock",
        "2,576,000",
        "4,997,476",
        "2,524",
        "3 cold fits + 254 cached predict calls",
        "341.3 s",
        "verified_live",
        "live_api_called",
        "client_predict_calls",
        "1.25×",
        "29 tests",
        "Live-proof counters",
        "instrumented model and client call counters",
        "No validation or test row enters the context or any TabPFN fit",
        "applied to test raw probabilities",
        "results committed at 00:13 UTC",
    ):
        assert needle in readme
    assert "test log probabilities" not in readme
    winner = live_metrics["decision"]["winner"]
    winner_ctrl = live_metrics["arms"][winner]["control"]
    assert winner_ctrl["mean_survival_steps"] and f"{winner_ctrl['mean_survival_steps']:.1f}" in readme
    assert f"{live_metrics['warning']['brier']:.3f}" in readme
    assert f"{live_metrics['warning']['bss']:+.3f}" in readme
    cold_s = live_timing["headline"]["cold_fit_seconds"]
    warm_ms = live_timing["headline"]["warm_predict_step_ms"]
    assert f"{cold_s:.2f}" in readme
    assert f"{warm_ms:.0f}" in readme

    script = (DOOR_DIR / "VIDEO_SCRIPT.md").read_text(encoding="utf-8")
    assert "90" in script and "Give Tabby Limbs" in script
    assert "results/tabby_quadruped_control.gif" in script
    assert "results/sim_surface_adaptation.png" in script
    assert "results/fall_warning_calibration.png" in script
    assert f"{live_metrics['warning']['brier']:.3f}" in script
    assert f"{live_timing['headline']['warm_predict_step_ms']:.0f} ms" in script
    assert "Leaky" in script or "TRAP" in script
    assert "29 tests" in script
    assert "27 tests" not in script
    assert "verified live" in script

    root_readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "door-17-give-tabby-limbs/" in root_readme
    assert "door-17-upcoming/" not in root_readme
    assert "door-17-give-tabby-limbs/data/quadruped_sensor_logs.parquet" in root_readme
    row17 = [line for line in root_readme.splitlines() if line.startswith("| **17** |")]
    assert row17, "Door 17 row missing in root README"
    assert any("Ready · Verified (Live TabPFN-4)" in line for line in row17)
    assert "## Full verified results" in root_readme
    full_table = root_readme.split("## Full verified results")[1].split("## Repository layout")[0]
    assert "| **17** |" in full_table
    assert "175 tests" not in root_readme
    assert "Live-run provenance" in root_readme
    assert "2,576,000-credit" in root_readme
    assert "unchanged from the completed guarded run" in root_readme
    assert "instrumented model and client call counters" in root_readme
    assert "`verified_live`, `live_fit_calls` and `live_predict_calls`" in root_readme
    assert "`results/timing.json` for Doors 03b, 08, 15 and 17" in root_readme
    assert "(Door 03b, Door 08, Door 15 and Door 17 `results/timing.json`)" in root_readme
    assert "Door 15 `results/predictions_test.csv` and offline-check" not in root_readme
    assert "vs clean winner Manual PIT + TabPFN-4" in root_readme
    assert "## Start Here for Judges (2-Minute Overview)" in root_readme
    assert root_readme.index("## Start Here for Judges (2-Minute Overview)") < root_readme.index(
        "## The six-door story"
    )
    for needle in (
        "Verified Live Counters",
        "Red-Team Leakage Traps",
        "Honest Negative Results",
        "tabby_quadruped_control.gif",
        "gate7_veto_and_uncertainty.png",
    ):
        assert needle in root_readme
    for submission in (
        "door-01-go-big-tabpfn4/README.md",
        "door-03-impress-grandmaster/README.md",
        "door-03b-mdqo-gate7-monitor/README.md",
        "door-08-tabpfn4-thinking/README.md",
        "door-10-best-predictive-agent/README.md",
        "door-15-tabpfn-rel/README.md",
        "door-17-give-tabby-limbs/README.md",
    ):
        assert submission in root_readme

    workflow = (REPO_ROOT / ".github/workflows/security-scan.yml").read_text(
        encoding="utf-8"
    )
    assert "pytest:" in workflow
    assert "python -m pytest -q" in workflow
    assert "secrets." not in workflow

    provenance = json.loads(
        (RESULTS_DIR / "live_run_provenance.json").read_text(encoding="utf-8")
    )
    assert provenance["kind"] == "operator_log"
    observations = provenance["observations"]
    assert observations[0]["monthly_credits_free"] == 58_524
    assert observations[1]["monthly_credits_free"] == 2_524
    assert observations[2]["required_credits"] == 2_576_000
    assert observations[-1]["live_fit_calls"] == 3
    assert observations[-1]["live_predict_calls"] == 254
    assert observations[-1]["wall_clock_seconds"] == 341.263
    assert observations[-1]["results_commit"] == "c12f747"
    assert observations[-1]["results_committed_at_utc"] == "2026-12-18T00:13:33Z"
    assert "live_run_provenance.json" in readme
