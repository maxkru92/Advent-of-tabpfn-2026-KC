#!/usr/bin/env python3
"""Door 03b — Unit tests for the MDQO Gate-7 engine and desk monitor."""
from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(DOOR_DIR / "src") not in sys.path:
    sys.path.insert(0, str(DOOR_DIR / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mdqo_gate7_engine as engine  # noqa: E402
from mdqo_gate7_engine import (  # noqa: E402
    ControlMode,
    DataGateError,
    DeskMonitorConfig,
    Gate7Verdict,
    LiveTabPFNUnavailable,
    RegimeState,
    RegimeStateMachine,
    RegimeTelemetry,
    TabPFN4Adapter,
    check_live_backend,
    compute_binary_metrics,
    expected_calibration_error,
    gate7_evaluate,
    load_reference,
    max_drawdown,
    normalized_binary_entropy,
    run_data_gate,
    run_desk_monitor,
    serialize_results,
)


class TestNormalizedBinaryEntropy:
    def test_extremes(self):
        assert normalized_binary_entropy(0.0) == 0.0
        assert normalized_binary_entropy(1.0) == 0.0

    def test_half_is_one(self):
        assert math.isclose(normalized_binary_entropy(0.5), 1.0, rel_tol=1e-9)

    def test_symmetry(self):
        for p in (0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9):
            assert math.isclose(
                normalized_binary_entropy(p),
                normalized_binary_entropy(1 - p),
                rel_tol=1e-9,
            )

    def test_known_values(self):
        assert math.isclose(normalized_binary_entropy(0.58), 0.980, abs_tol=0.002)
        assert math.isclose(normalized_binary_entropy(0.75), 0.811, abs_tol=0.002)
        assert math.isclose(normalized_binary_entropy(0.9), 0.469, abs_tol=0.002)
        assert math.isclose(normalized_binary_entropy(0.97), 0.194, abs_tol=0.005)

    def test_invalid_probability_raises(self):
        for bad in (-0.01, 1.01, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                normalized_binary_entropy(bad)


class TestGate7Veto:
    def test_pass_requires_p_and_low_entropy(self):
        result = gate7_evaluate(0.98)
        assert result.verdict == Gate7Verdict.PASS
        assert result.size_cap == 1.0
        assert result.entropy_u <= 0.25

    def test_veto_at_p_threshold_high_entropy(self):
        result = gate7_evaluate(0.58)
        assert result.verdict == Gate7Verdict.VETO
        assert result.size_cap == 0.0

    def test_veto_half_probability(self):
        result = gate7_evaluate(0.50)
        assert result.verdict == Gate7Verdict.VETO
        assert result.size_cap == 0.0

    def test_veto_low_probability(self):
        result = gate7_evaluate(0.30)
        assert result.verdict == Gate7Verdict.VETO
        assert result.size_cap == 0.0

    def test_invalid_probability_fails_closed_no_trade(self):
        for bad in (float("nan"), float("inf"), -0.1, 1.1):
            result = gate7_evaluate(bad)
            assert result.verdict == Gate7Verdict.NO_TRADE
            assert result.size_cap == 0.0

    def test_result_is_frozen(self):
        result = gate7_evaluate(0.98)
        with pytest.raises(Exception):
            result.p_win = 0.5


class TestRegimeStateMachine:
    def test_default_p6(self):
        sm = RegimeStateMachine()
        state, cap = sm.evaluate(RegimeTelemetry(p_win=0.3, entropy_u=0.1), 0)
        assert state == RegimeState.P6_REGIME_GAMMA_CORRIDOR
        assert cap == 1.0

    def test_p1_hard_lock(self):
        sm = RegimeStateMachine()
        state, cap = sm.evaluate(RegimeTelemetry(p_win=0.3, entropy_u=0.10, hard_lock=True), 0)
        assert state == RegimeState.P1_REGIME_LOCKED
        assert cap == 0.0
        # Hard lock releases when the failure flag clears.
        state, _ = sm.evaluate(RegimeTelemetry(p_win=0.3, entropy_u=0.10, hard_lock=False), 1)
        assert state != RegimeState.P1_REGIME_LOCKED

    def test_p2_macro_alarm_and_hysteresis(self):
        sm = RegimeStateMachine()
        state, cap = sm.evaluate(RegimeTelemetry(p_win=0.3, entropy_u=0.40), 0)
        assert state == RegimeState.P2_REGIME_MACRO_ALARM
        assert cap == 0.5
        # U in [0.30, 0.35] keeps P2 active (Schmitt hysteresis).
        state, cap = sm.evaluate(RegimeTelemetry(p_win=0.3, entropy_u=0.32), 1)
        assert state == RegimeState.P2_REGIME_MACRO_ALARM
        assert cap == 0.5
        # U < 0.30 releases P2.
        state, _ = sm.evaluate(RegimeTelemetry(p_win=0.3, entropy_u=0.25), 2)
        assert state != RegimeState.P2_REGIME_MACRO_ALARM

    def test_p3_auto_flip_crossing(self):
        sm = RegimeStateMachine()
        state, _ = sm.evaluate(RegimeTelemetry(p_win=0.4, entropy_u=0.1), 0)
        assert state == RegimeState.P6_REGIME_GAMMA_CORRIDOR
        state, cap = sm.evaluate(RegimeTelemetry(p_win=0.6, entropy_u=0.1), 1)
        assert state == RegimeState.P3_REGIME_FLIP_TRANSITION
        assert cap == 0.5

    def test_p3_deadband_hold(self):
        sm = RegimeStateMachine()
        sm.evaluate(RegimeTelemetry(p_win=0.4, entropy_u=0.1), 0)
        state, _ = sm.evaluate(RegimeTelemetry(p_win=0.6, entropy_u=0.1), 1)
        assert state == RegimeState.P3_REGIME_FLIP_TRANSITION
        state, cap = sm.evaluate(RegimeTelemetry(p_win=0.51, entropy_u=0.1), 2)
        assert state == RegimeState.P3_REGIME_FLIP_TRANSITION
        assert cap == 0.5

    def test_p3_explicit_flag(self):
        sm = RegimeStateMachine()
        state, cap = sm.evaluate(RegimeTelemetry(p_win=0.49, entropy_u=0.1, regime_flip=True), 0)
        assert state == RegimeState.P3_REGIME_FLIP_TRANSITION
        assert cap == 0.5

    def test_p4_accel_neg(self):
        sm = RegimeStateMachine()
        state, cap = sm.evaluate(RegimeTelemetry(p_win=0.3, entropy_u=0.1, accel_negative=True), 0)
        assert state == RegimeState.P4_REGIME_ACCEL_NEG
        assert cap == 0.0

    def test_p5_flow_pressure(self):
        sm = RegimeStateMachine()
        state, cap = sm.evaluate(RegimeTelemetry(p_win=0.6, entropy_u=0.1, flow_pressure=True), 0)
        assert state == RegimeState.P5_REGIME_FLOW_PRESSURE
        assert cap == 0.5

    def test_priority_order(self):
        # P1 over P2/P3/P4/P5
        sm = RegimeStateMachine()
        state, _ = sm.evaluate(
            RegimeTelemetry(
                p_win=0.5,
                entropy_u=0.40,
                hard_lock=True,
                macro_alarm=True,
                regime_flip=True,
                accel_negative=True,
                flow_pressure=True,
            ),
            0,
        )
        assert state == RegimeState.P1_REGIME_LOCKED
        # P2 over P3/P4/P5
        sm = RegimeStateMachine()
        state, _ = sm.evaluate(
            RegimeTelemetry(
                p_win=0.5,
                entropy_u=0.40,
                macro_alarm=True,
                regime_flip=True,
                accel_negative=True,
                flow_pressure=True,
            ),
            0,
        )
        assert state == RegimeState.P2_REGIME_MACRO_ALARM
        # P3 over P4/P5
        sm = RegimeStateMachine()
        state, _ = sm.evaluate(
            RegimeTelemetry(
                p_win=0.5,
                entropy_u=0.1,
                regime_flip=True,
                accel_negative=True,
                flow_pressure=True,
            ),
            0,
        )
        assert state == RegimeState.P3_REGIME_FLIP_TRANSITION
        # P4 over P5
        sm = RegimeStateMachine()
        state, _ = sm.evaluate(
            RegimeTelemetry(
                p_win=0.3,
                entropy_u=0.1,
                accel_negative=True,
                flow_pressure=True,
            ),
            0,
        )
        assert state == RegimeState.P4_REGIME_ACCEL_NEG
        # P5 over P6
        sm = RegimeStateMachine()
        state, _ = sm.evaluate(
            RegimeTelemetry(
                p_win=0.6,
                entropy_u=0.1,
                flow_pressure=True,
            ),
            0,
        )
        assert state == RegimeState.P5_REGIME_FLOW_PRESSURE

    def test_size_cap_mapping(self):
        assert RegimeStateMachine.SIZE_CAPS == {
            RegimeState.P1_REGIME_LOCKED: 0.0,
            RegimeState.P2_REGIME_MACRO_ALARM: 0.5,
            RegimeState.P3_REGIME_FLIP_TRANSITION: 0.5,
            RegimeState.P4_REGIME_ACCEL_NEG: 0.0,
            RegimeState.P5_REGIME_FLOW_PRESSURE: 0.5,
            RegimeState.P6_REGIME_GAMMA_CORRIDOR: 1.0,
        }

    def test_history_recorded(self):
        sm = RegimeStateMachine()
        sm.evaluate(RegimeTelemetry(p_win=0.3, entropy_u=0.1), 0)
        sm.evaluate(RegimeTelemetry(p_win=0.5, entropy_u=0.4), 1)
        assert sm.get_history() == [
            (0, RegimeState.P6_REGIME_GAMMA_CORRIDOR),
            (1, RegimeState.P2_REGIME_MACRO_ALARM),
        ]


@pytest.fixture(scope="module")
def datasets():
    door15 = pd.read_parquet(REPO_ROOT / "shared/datasets/door15_rel_vol_regime.parquet")
    door08 = pd.read_parquet(REPO_ROOT / "shared/datasets/door08_tabpfn4_thinking.parquet")
    return door15, door08


class TestDataGate:
    def test_official_datasets_pass(self, datasets):
        door15, door08 = datasets
        summary = run_data_gate(door15, door08, reference=load_reference())
        assert summary["status"] == "passed"
        assert summary["door15"]["rows"] == 4164
        assert summary["door15"]["split_counts"] == {"train": 2915, "validation": 625, "test": 624}
        assert summary["door08"]["rows"] == 4344
        assert len(summary["door08"]["native_nan_contract_features"]) == 12

    def test_target_nan_rejected(self, datasets):
        door15, door08 = datasets
        bad = door15.copy()
        bad.loc[bad.index[0], "target"] = np.nan
        with pytest.raises(DataGateError, match="target contract"):
            run_data_gate(bad, door08, reference=load_reference())

    def test_unsorted_timestamps_rejected(self, datasets):
        door15, door08 = datasets
        bad = door15.copy()
        first = bad.index[0]
        second = bad.index[1]
        bad.loc[[first, second], "ts_utc"] = bad.loc[[second, first], "ts_utc"].to_numpy()
        with pytest.raises(DataGateError, match="PIT violation"):
            run_data_gate(bad, door08, reference=load_reference())

    def test_chronological_split_blocks_rejected(self, datasets):
        door15, door08 = datasets
        bad = door15.copy()
        train_idx = bad.index[bad["split"] == "train"][0]
        test_idx = bad.index[bad["split"] == "test"][-1]
        bad.loc[train_idx, "split"] = "test"
        bad.loc[test_idx, "split"] = "train"
        with pytest.raises(DataGateError, match="split blocks are not chronological"):
            run_data_gate(bad, door08, reference=load_reference())

    def test_door08_native_nan_contract_rejected(self, datasets):
        door15, door08 = datasets
        bad = door08.copy()
        bad["fragility"] = 0.5
        with pytest.raises(DataGateError, match="native|NaN drift"):
            run_data_gate(door15, bad, reference=load_reference())


class TestFailClosedLive:
    def test_missing_credential_raises(self, monkeypatch):
        monkeypatch.setattr(engine, "load_env_credentials", lambda: None)
        with pytest.raises(LiveTabPFNUnavailable):
            check_live_backend()

    def test_live_adapter_never_returns_surrogate_without_token(self, monkeypatch):
        monkeypatch.setattr(engine, "load_env_credentials", lambda: None)
        adapter = TabPFN4Adapter(live=True, use_cache=False)
        X = np.random.RandomState(42).randn(20, 2)
        y = np.array([0, 1] * 10)
        with pytest.raises(LiveTabPFNUnavailable):
            adapter.fit_predict(X, y, X[:5], X[5:])

    def test_runner_live_exit_code_2_without_backend(self, monkeypatch):
        import run_desk_monitor as runner

        def _raise():
            raise LiveTabPFNUnavailable("no credential")

        monkeypatch.setattr(runner, "check_live_backend", _raise)
        assert runner.main(["--live"]) == 2

    def test_live_adapter_wraps_backend_errors(self, monkeypatch):
        class _Broken:
            def __init__(self, **kwargs):
                pass

            def fit(self, X, y):
                raise RuntimeError("backend boom")

        class _FakeClient:
            TabPFNClassifier = _Broken

            @staticmethod
            def set_access_token(value):
                return None

        monkeypatch.setitem(sys.modules, "tabpfn_client", _FakeClient())
        monkeypatch.setattr(engine, "load_env_credentials", lambda: "dummy")
        adapter = TabPFN4Adapter(live=True, use_cache=False)
        X = np.random.RandomState(42).randn(20, 2)
        y = np.array([0, 1] * 10)
        with pytest.raises(LiveTabPFNUnavailable, match="backend call failed"):
            adapter.fit_predict(X, y, X[:5], X[5:])


class TestMetrics:
    def test_brier_skill_score_uses_train_prevalence(self):
        y = np.array([0, 1, 1, 0])
        p = np.array([0.2, 0.8, 0.7, 0.3])
        train_prev = 0.25
        brier = float(np.mean((y - p) ** 2))
        clim = float(np.mean((y - train_prev) ** 2))
        expected = 1.0 - brier / clim
        m = compute_binary_metrics(y, p, train_prev)
        assert math.isclose(m["brier_skill_score"], expected, rel_tol=1e-9)

    def test_compute_binary_metrics_fields(self):
        y = np.array([0, 0, 1, 1, 1, 0])
        p = np.array([0.1, 0.2, 0.7, 0.8, 0.6, 0.3])
        m = compute_binary_metrics(y, p, 0.25)
        for key in ("n", "roc_auc", "pr_auc", "brier", "brier_climatology", "brier_skill_score", "log_loss", "ece"):
            assert key in m
        assert m["n"] == 6
        assert 0.0 <= m["ece"] <= 1.0

    def test_expected_calibration_error(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([0.1, 0.2, 0.8, 0.9])
        ece = expected_calibration_error(y, p, n_bins=2)
        assert 0.0 <= ece <= 1.0

    def test_max_drawdown(self):
        assert max_drawdown([0.01, 0.02, -0.05, 0.03, -0.02]) <= 0.0
        assert max_drawdown([0.01, 0.02, 0.03]) == 0.0
        assert max_drawdown([]) == 0.0


def _sample_df(train_n=80, val_n=20, test_n=30):
    rng = np.random.RandomState(42)
    n = train_n + val_n + test_n
    target = np.array([i % 3 == 0 for i in range(n)], dtype=int)
    return pd.DataFrame(
        {
            "f1": rng.randn(n),
            "f2": rng.randn(n),
            "f3": rng.randn(n),
            "rv_4h": rng.uniform(0.005, 0.03, n),
            "rv_24h": rng.uniform(0.005, 0.03, n),
            "volume_z_120": rng.randn(n),
            "target": target,
            "split": ["train"] * train_n + ["validation"] * val_n + ["test"] * test_n,
        }
    )


@pytest.fixture(scope="module")
def offline_results():
    df = _sample_df()
    config = DeskMonitorConfig(
        feature_cols=["f1", "f2", "f3", "rv_4h", "rv_24h", "volume_z_120"],
        live=False,
        random_state=42,
        use_cache=False,
    )
    return run_desk_monitor(config, df)


class TestDeskMonitor:
    def test_four_modes_returned(self, offline_results):
        assert len(offline_results) == 4
        assert set(offline_results) == {
            ControlMode.UNFILTERED,
            ControlMode.POINT_ESTIMATE,
            ControlMode.GBDT_META,
            ControlMode.MDQO_GATE7,
        }

    def test_result_structure_and_lengths(self, offline_results):
        for res in offline_results.values():
            assert len(res.gate7_results) == 30
            assert len(res.regime_states) == 30
            assert len(res.size_caps) == 30
            assert len(res.regime_caps) == 30
            assert 0.0 <= res.pass_rate <= 1.0
            assert 0.0 <= res.trade_rate <= 1.0
            assert res.max_drawdown <= 0.0
            assert "roc_auc" in res.full_metrics

    def test_unfiltered_is_full_exposure(self, offline_results):
        res = offline_results[ControlMode.UNFILTERED]
        assert math.isclose(res.pass_rate, 1.0, rel_tol=1e-9)
        assert math.isclose(res.trade_rate, 1.0, rel_tol=1e-9)
        assert np.all(res.size_caps == 1.0)

    def test_mdqo_effective_cap_respects_gate_and_regime(self, offline_results):
        res = offline_results[ControlMode.MDQO_GATE7]
        for i, gate in enumerate(res.gate7_results):
            expected = min(gate.size_cap, res.regime_caps[i])
            assert math.isclose(res.size_caps[i], expected, abs_tol=1e-12)
            if gate.verdict != Gate7Verdict.PASS:
                assert res.size_caps[i] == 0.0
        if res.n_trades == 0:
            assert res.selected_metrics is None
        else:
            assert res.selected_metrics is not None

    def test_mdqo_pass_implies_p_and_entropy_contract(self, offline_results):
        res = offline_results[ControlMode.MDQO_GATE7]
        for gate in res.gate7_results:
            if gate.verdict == Gate7Verdict.PASS:
                assert gate.p_win >= 0.58
                assert gate.entropy_u <= 0.25
                assert gate.size_cap == 1.0

    def test_serialize_results_strict_json(self, offline_results):
        payload = serialize_results(
            offline_results,
            live=False,
            split_counts={"train": 80, "validation": 20, "test": 30},
            test_timestamps=["2026-01-01"] * 30,
            cache_file="live_cache_offline_demo.npz",
        )
        text = json.dumps(payload, allow_nan=False)
        parsed = json.loads(text)
        assert parsed["meta"]["execution_mode"] == "offline_demo"
        assert parsed["meta"]["live_tabpfn_used"] is False
        assert "timestamp_utc" not in parsed["meta"]
        assert set(parsed["modes"]) == {m.value for m in ControlMode}
        for mode_data in parsed["modes"].values():
            assert "full_test" in mode_data
            assert "selected" in mode_data
            assert "gate7_distribution" in mode_data
            assert "regime_distribution" in mode_data
            assert "timing_ms" not in mode_data
            assert "brier" not in mode_data
            assert "roc_auc" not in mode_data
        assert parsed["latest_signal"] is not None


class TestCharts:
    def _sample_metrics(self):
        return {
            "meta": {"live_tabpfn_used": True, "test_rows": 624},
            "modes": {
                "Unfiltered Raw Signals (No Gate 7)": {
                    "n_test": 624,
                    "n_pass": 624,
                    "n_trades": 624,
                    "pass_rate": 1.0,
                    "selective_win_rate": 0.238782,
                    "full_test": {"brier_skill_score": 0.077272},
                    "gate7_distribution": {"PASS": 624, "VETO": 0, "NO_TRADE": 0},
                    "regime_distribution": {"P1_REGIME_LOCKED": 584},
                },
                "Point-Estimate Filter Only (P >= 0.58, no U)": {
                    "n_test": 624,
                    "n_pass": 8,
                    "n_trades": 8,
                    "pass_rate": 0.012821,
                    "selective_win_rate": 0.875,
                    "full_test": {"brier_skill_score": 0.077272},
                    "gate7_distribution": {"PASS": 8, "VETO": 616, "NO_TRADE": 0},
                    "regime_distribution": {"P1_REGIME_LOCKED": 584},
                },
                "GBDT Meta-Labeling Gate (HistGradientBoosting)": {
                    "n_test": 624,
                    "n_pass": 28,
                    "n_trades": 28,
                    "pass_rate": 0.044872,
                    "selective_win_rate": 0.642857,
                    "full_test": {"brier_skill_score": 0.012262},
                    "gate7_distribution": {"PASS": 28, "VETO": 596, "NO_TRADE": 0},
                    "regime_distribution": {"P1_REGIME_LOCKED": 469},
                },
                "MDQO Gate-7 TabPFN-4 Live (P >= 0.58 & U <= 0.25 + P1..P6)": {
                    "n_test": 624,
                    "n_pass": 0,
                    "n_trades": 0,
                    "pass_rate": 0.0,
                    "selective_win_rate": None,
                    "full_test": {"brier_skill_score": 0.077272},
                    "gate7_distribution": {"PASS": 0, "VETO": 624, "NO_TRADE": 0},
                    "regime_distribution": {"P1_REGIME_LOCKED": 584},
                },
            },
        }

    def test_chart1_option_and_copy(self):
        from plot_mdqo_gate7 import build_chart1_option

        option, copy, legend = build_chart1_option(self._sample_metrics())
        assert len(option["series"]) == 3
        assert len(option["xAxis"]["data"]) == 4
        assert len(legend) == 3
        assert len(copy["title"]) <= 50
        assert len(copy["subtitle"]) <= 85
        assert "vetoes all 624" in copy["takeaway"]

    def test_chart2_option_with_flat_cache(self, tmp_path):
        from plot_mdqo_gate7 import build_chart2_option

        n = 40
        cache = tmp_path / "cache.npz"
        probas = np.linspace(0.2, 0.8, n)
        entropy = np.array([normalized_binary_entropy(p) for p in probas])
        states = np.array(["P1_REGIME_LOCKED"] * 20 + ["P6_REGIME_GAMMA_CORRIDOR"] * 20)
        np.savez_compressed(
            cache,
            mdqo_gate7_probas=probas,
            mdqo_gate7_entropy=entropy,
            mdqo_gate7_size_caps=np.zeros(n),
            mdqo_gate7_regime_caps=np.ones(n),
            mdqo_gate7_regime_states=states,
            mdqo_gate7_timestamps=np.array(["2026-01-01"] * n),
        )
        option, copy, legend = build_chart2_option(self._sample_metrics(), cache_path=cache)
        p_series = option["series"][0]
        assert "markArea" in p_series
        assert "markArea" not in option
        assert len(p_series["markArea"]["data"]) == 2
        assert len(option["series"]) == 4
        assert len(legend) == 6
        assert len(copy["title"]) <= 50
        assert len(copy["subtitle"]) <= 85
        assert "0%" in copy["takeaway"]

    def test_chart2_missing_cache_fails_closed(self, tmp_path):
        from plot_mdqo_gate7 import build_chart2_option

        with pytest.raises(FileNotFoundError, match="flat telemetry cache"):
            build_chart2_option(self._sample_metrics(), cache_path=tmp_path / "missing.npz")


class TestOutputArtifacts:
    def test_live_artifacts_and_chart_copy_lengths(self):
        metrics_path = DOOR_DIR / "results" / "metrics.json"
        if not metrics_path.exists():
            pytest.skip("live metrics.json not present")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        assert metrics["meta"]["live_tabpfn_used"] is True
        assert metrics["meta"]["execution_mode"] == "live"
        assert metrics["meta"]["data_gate"]["status"] == "passed"
        assert metrics["meta"]["test_rows"] == 624
        assert len(metrics["modes"]) == 4
        cache_path = DOOR_DIR / "results" / metrics["meta"]["cache_file"]
        with np.load(cache_path, allow_pickle=False) as cache:
            assert "mdqo_gate7_probas" in cache
            assert "mdqo_p_win" not in cache
        from plot_mdqo_gate7 import build_chart1_option, build_chart2_option

        _, copy1, _ = build_chart1_option(metrics)
        _, copy2, _ = build_chart2_option(metrics)
        assert len(copy1["title"]) <= 50 and len(copy1["subtitle"]) <= 85
        assert len(copy2["title"]) <= 50 and len(copy2["subtitle"]) <= 85
