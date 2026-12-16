"""Unit tests for Door 08 — TabPFN-4 Thinking (offline demo + mocked live path)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
RESULTS_DIR = DOOR_DIR / "results"
METRICS_PATH = RESULTS_DIR / "metrics.json"

for path in (str(REPO_ROOT),):
    if path not in sys.path:
        sys.path.insert(0, path)


def _load_door08_package():
    """Load this door's src package under a unique name (no collision with other doors)."""
    name = "door08_thinking_pkg"
    if name in sys.modules:
        return sys.modules[name]
    init_path = DOOR_DIR / "src" / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        name, str(init_path), submodule_search_locations=[str(DOOR_DIR / "src")]
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_load_door08_package()
from door08_thinking_pkg import adaptive_thinking_gate as gate  # noqa: E402
from door08_thinking_pkg import benchmark_thinking as bt  # noqa: E402
from door08_thinking_pkg import data as d08data  # noqa: E402
from door08_thinking_pkg import plot_pareto as plot  # noqa: E402
from door08_thinking_pkg import tabpfn_adapter as adapter  # noqa: E402


# ---------------------------------------------------------------------------
# Dataset contract & splits
# ---------------------------------------------------------------------------


def test_dataset_contract_and_official_splits():
    frame = d08data.load_dataset()
    assert frame.shape == (4344, 33)  # 32 dataset columns + horizon_key
    features = d08data.feature_columns(frame)
    assert len(features) == 26
    assert "target" not in features and "split" not in features
    assert sorted(frame["horizon_key"].unique().tolist()) == ["0dte", "short_swing", "swing"]
    assert frame["context"].nunique() == 9

    train, validation, test = d08data.split_frames(frame)
    assert (len(train), len(validation), len(test)) == (3042, 654, 648)
    assert train["horizon_key"].value_counts().to_dict() == {
        "0dte": 1050,
        "short_swing": 1029,
        "swing": 963,
    }
    assert validation["horizon_key"].value_counts().to_dict() == {
        "0dte": 225,
        "short_swing": 222,
        "swing": 207,
    }
    assert test["horizon_key"].value_counts().to_dict() == {
        "0dte": 225,
        "short_swing": 219,
        "swing": 204,
    }
    # Row order stays chronological inside every context.
    for _, group in frame.groupby("context"):
        assert group["row_order"].is_monotonic_increasing


def test_native_nan_preservation_and_effective_missingness():
    frame = d08data.load_dataset()
    train, validation, test = d08data.split_frames(frame)
    features = d08data.feature_columns(frame)
    all_nan = d08data.structural_all_nan_features(frame, features)
    assert len(all_nan) == 12
    for col in all_nan:
        assert frame[col].isna().all()
    # Native NaNs are untouched by loading/splitting.
    assert int(frame["us10y"].isna().sum()) == sum(int(part["us10y"].isna().sum()) for part in (train, validation, test))
    assert train["us10y"].isna().all()  # observed only later; must stay NaN in train
    active = d08data.active_missingness_features(frame, features)
    assert len(active) == 14
    assert "us10y" in active and "net_gex_norm" not in active

    raw = d08data.raw_missingness(test, features)
    eff = d08data.effective_missingness(test, active)
    assert 0.45 < float(raw.mean()) < 0.55
    assert 0.05 < float(eff.mean()) < 0.10
    assert 0.20 < float(eff.max()) < 0.25


# ---------------------------------------------------------------------------
# Adaptive gate policy
# ---------------------------------------------------------------------------


def test_should_use_thinking_boundaries():
    policy = gate.GatePolicy()
    # 0dte + uncertainty (strict |p_off - 0.5| < margin)
    assert gate.should_use_thinking("0dte", 0.50, 0.0, policy) is True
    assert gate.should_use_thinking("0dte", 0.60, 0.0, policy) is True
    assert gate.should_use_thinking("0dte", 0.39, 0.0, policy) is True
    assert gate.should_use_thinking("0dte", 0.62, 0.0, policy) is False  # exactly 0.12 -> OFF
    assert gate.should_use_thinking("0dte", 0.38, 0.0, policy) is False  # exactly 0.12 -> OFF
    assert gate.should_use_thinking("0dte", 0.37, 0.0, policy) is False
    # Routine ticks (non-0dte, confident) stay OFF
    assert gate.should_use_thinking("swing", 0.50, 0.05, policy) is False
    assert gate.should_use_thinking("short_swing", 0.49, 0.12, policy) is False
    assert gate.should_use_thinking("swing", 0.95, 0.07, policy) is False
    # High effective missingness always escalates (strict > threshold)
    assert gate.should_use_thinking("swing", 0.95, 0.20, policy) is False
    assert gate.should_use_thinking("swing", 0.95, 0.2001, policy) is True
    assert gate.should_use_thinking("short_swing", 0.05, 0.25, policy) is True
    assert gate.should_use_thinking("0dte", 0.62, 0.25, policy) is True
    # Custom thresholds
    strict = gate.GatePolicy(uncertainty_margin=0.05, missingness_threshold=0.30)
    assert gate.should_use_thinking("0dte", 0.56, 0.0, strict) is False
    assert gate.should_use_thinking("0dte", 0.54, 0.0, strict) is True
    assert gate.should_use_thinking("0dte", 0.50, 0.29, strict) is True  # uncertainty still triggers
    assert gate.should_use_thinking("swing", 0.95, 0.29, strict) is False
    assert gate.should_use_thinking("swing", 0.95, 0.31, strict) is True


def test_route_predictions_and_validation_only_tuning():
    horizons = ["0dte"] * 10 + ["swing"] * 10
    p_off = np.array([0.48, 0.49, 0.50, 0.51] + [0.90] * 6 + [0.90] * 10)
    p_on = np.full(20, 0.70)
    miss = np.zeros(20)
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0] + [1, 1, 0, 0, 1, 0, 1, 0, 1, 0])
    policy = gate.GatePolicy(uncertainty_margin=0.05)
    hybrid, mask, share = gate.route_predictions(horizons, p_off, p_on, miss, policy)
    assert mask[:4].all() and not mask[4:].any()
    assert np.allclose(hybrid[:4], 0.70) and np.allclose(hybrid[4:], p_off[4:])
    assert share == pytest.approx(0.20)

    chosen, info = gate.tune_gate_on_validation(
        horizons, p_off, p_on, y, miss,
        margin_grid=(0.02, 0.05, 0.10, 0.20),
        share_band_min=0.20, share_band_max=0.30, share_target=0.25,
    )
    assert chosen.uncertainty_margin == 0.05  # only margin whose share lies in [0.20, 0.30]
    assert info["chosen"]["routed_share"] == pytest.approx(0.20)
    assert len(info["search"]) == 4
    assert info["selection_rule"].startswith("lowest validation Brier")
    # Deterministic re-run gives the identical policy.
    chosen2, info2 = gate.tune_gate_on_validation(
        horizons, p_off, p_on, y, miss,
        margin_grid=(0.02, 0.05, 0.10, 0.20),
        share_band_min=0.20, share_band_max=0.30, share_target=0.25,
    )
    assert chosen.uncertainty_margin == chosen2.uncertainty_margin
    assert info["chosen"] == info2["chosen"]


# ---------------------------------------------------------------------------
# metrics.json contract
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def metrics():
    assert METRICS_PATH.is_file(), "Run benchmark_thinking.py --offline-demo first"
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def test_metrics_json_contract(metrics):
    meta = metrics["meta"]
    assert meta["execution_mode"] == "offline_demo"
    assert meta["live_tabpfn_used"] is False
    assert meta["seed"] == 42
    assert meta["latency_budget_ms"] == 200.0
    assert len(meta["all_nan_features"]) == 12
    assert len(meta["active_missingness_features"]) == 14
    ds = metrics["dataset"]
    assert ds["rows"] == 4344 and ds["features"] == 26 and ds["n_contexts"] == 9
    assert ds["splits"]["test"]["rows"] == 648
    assert ds["horizons"] == ["0dte", "short_swing", "swing"]

    required = {"roc_auc", "pr_auc", "brier", "log_loss", "bss", "n_rows", "positive_rate"}
    for split in ("validation", "test"):
        for variant in ("thinking_off", "thinking_on", "hybrid"):
            cell = metrics["metrics"]["pooled"][split][variant]
            assert required.issubset(cell.keys())
            assert cell["n_rows"] == (654 if split == "validation" else 648)
            assert all(np.isfinite([cell["roc_auc"], cell["pr_auc"], cell["brier"], cell["log_loss"], cell["bss"]]))
        assert set(metrics["metrics"]["by_horizon"][split].keys()) == {"0dte", "short_swing", "swing"}
        total = sum(
            metrics["metrics"]["by_horizon"][split][h]["thinking_off"]["n_rows"]
            for h in ("0dte", "short_swing", "swing")
        )
        assert total == (654 if split == "validation" else 648)
        for h in ("0dte", "short_swing", "swing"):
            cell = metrics["metrics"]["by_horizon"][split][h]
            for variant in ("thinking_off", "thinking_on", "hybrid"):
                assert required.issubset(cell[variant].keys())
            assert set(cell["delta_brier_positive_better"].keys()) == {"thinking_on", "hybrid"}
            assert cell["delta_brier_positive_better"]["thinking_on"] == pytest.approx(
                cell["thinking_off"]["brier"] - cell["thinking_on"]["brier"], abs=1e-6
            )

    for variant in ("thinking_off", "thinking_on", "hybrid"):
        assert variant in metrics["models"]
        assert "offline demo" in metrics["models"][variant]["display_name"]
    assert "OFFLINE DEMO ONLY" in meta["surrogate_notice"]
    assert isinstance(metrics["limitations"], list) and len(metrics["limitations"]) >= 4
    assert str(REPO_ROOT) not in METRICS_PATH.read_text(encoding="utf-8")


def test_metrics_bss_and_gate_consistency(metrics):
    frame = d08data.load_dataset()
    train, validation, test = d08data.split_frames(frame)
    climatology = float(train["target"].mean())
    off_test = metrics["metrics"]["pooled"]["test"]["thinking_off"]
    reference = float(np.mean((test["target"].to_numpy() - climatology) ** 2))
    expected_bss = 1.0 - off_test["brier"] / reference
    assert off_test["bss"] == pytest.approx(expected_bss, abs=2e-5)

    gate_block = metrics["gate"]
    policy_meta = gate_block["policy"]
    tuning = gate_block["tuning"]
    chosen = tuning["chosen"]
    assert policy_meta["uncertainty_margin"] == chosen["uncertainty_margin"]
    assert policy_meta["missingness_threshold"] == 0.20
    assert policy_meta["uncertain_horizon"] == "0dte"
    assert 0.20 <= gate_block["validation"]["routed_share"] <= 0.30
    assert gate_block["validation"]["routed_share"] == pytest.approx(chosen["routed_share"], abs=1e-6)
    assert gate_block["validation"]["routed_on_rows"] == int(round(chosen["routed_share"] * len(validation)))
    assert gate_block["test"]["routed_on_rows"] == int(round(gate_block["test"]["routed_share"] * len(test)))
    assert set(gate_block["test"]["routed_share_by_horizon"].keys()) == {"0dte", "short_swing", "swing"}
    by_h = gate_block["test"]["routed_share_by_horizon"]
    assert by_h["0dte"] > 0.30
    assert by_h["short_swing"] <= 0.02 and by_h["swing"] <= 0.02  # only rare high-missingness rows
    for split in ("validation", "test"):
        gain = gate_block["gain_capture"][split]
        pooled = metrics["metrics"]["pooled"][split]
        assert gain["brier_gain_thinking_on_vs_off"] == pytest.approx(
            pooled["thinking_off"]["brier"] - pooled["thinking_on"]["brier"], abs=1e-6
        )
        assert gain["brier_gain_hybrid_vs_off"] == pytest.approx(
            pooled["thinking_off"]["brier"] - pooled["hybrid"]["brier"], abs=1e-6
        )
        assert gain["capture_target_ratio"] == 0.90
        assert gain["extra_latency_target_share"] == 0.25


def _refit_and_route(metrics):
    frame = d08data.load_dataset()
    train, validation, test = d08data.split_frames(frame)
    features = d08data.feature_columns(frame)
    active = d08data.active_missingness_features(frame, features)
    off, on = bt.build_offline_estimators()
    off.fit(train[features], train["target"])
    on.fit(train[features], train["target"])
    p_off = bt._positive_proba(off, test[features])
    p_on = bt._positive_proba(on, test[features])
    policy = gate.GatePolicy(
        uncertainty_margin=metrics["gate"]["policy"]["uncertainty_margin"],
        missingness_threshold=metrics["gate"]["policy"]["missingness_threshold"],
    )
    hybrid, mask, share = gate.route_predictions(
        test["horizon_key"], p_off, p_on, d08data.effective_missingness(test, active), policy
    )
    return train, test, p_off, p_on, hybrid, mask, share


def test_hybrid_metrics_recompute(metrics):
    _, test, _, _, hybrid, _, share = _refit_and_route(metrics)
    climatology = float(d08data.split_frames(d08data.load_dataset())[0]["target"].mean())
    recomputed = d08data.classification_metrics(hybrid, test["target"], climatology)
    saved = metrics["metrics"]["pooled"]["test"]["hybrid"]
    for key in ("roc_auc", "pr_auc", "brier", "log_loss", "bss"):
        assert saved[key] == pytest.approx(recomputed[key], abs=1e-6)
    assert share == pytest.approx(metrics["gate"]["test"]["routed_share"], abs=1e-6)


def test_latency_and_ablation_blocks(metrics):
    lat = metrics["latency"]
    assert lat["protocol"]["budget_ms"] == 200.0
    assert lat["protocol"]["sample_rows"] == bt.LATENCY_SAMPLE_ROWS
    for variant in ("thinking_off", "thinking_on", "hybrid"):
        block = lat[variant]
        assert block["p50_ms"] > 0 and block["p99_ms"] >= block["p50_ms"]
        assert block["mean_ms"] > 0
        assert block["within_200ms_budget"] is True
        assert block["relative_compute_cost"] > 0
    assert lat["thinking_off"]["relative_compute_cost"] == 1.0
    assert lat["thinking_on"]["relative_compute_cost"] > lat["thinking_off"]["relative_compute_cost"]
    assert lat["hybrid"]["routed_on_share"] == pytest.approx(metrics["gate"]["test"]["routed_share"], abs=1e-9)

    ablation = metrics["ablation_nan_handling"]
    native = ablation["hgb_native_nan"]["test"]["brier"]
    imputed = ablation["hgb_median_imputed"]["test"]["brier"]
    assert ablation["test_brier_delta_imputed_minus_native"] == pytest.approx(imputed - native, abs=1e-6)
    assert "validation" in ablation["hgb_native_nan"] and "test" in ablation["hgb_median_imputed"]


# ---------------------------------------------------------------------------
# CLI, charts, mocked live path
# ---------------------------------------------------------------------------


def test_offline_cli_writes_metrics_under_15s(tmp_path):
    out = tmp_path / "metrics.json"
    start = time.perf_counter()
    proc = subprocess.run(
        [
            sys.executable,
            str(DOOR_DIR / "src" / "benchmark_thinking.py"),
            "--offline-demo",
            "--out",
            str(out),
            "--quiet",
        ],
        cwd=str(DOOR_DIR),
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )
    elapsed = time.perf_counter() - start
    assert proc.returncode == 0, proc.stderr
    assert elapsed < 15.0, "offline demo took %.2fs" % elapsed
    assert out.is_file()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["meta"]["execution_mode"] == "offline_demo"
    assert payload["meta"]["live_tabpfn_used"] is False
    assert payload["metrics"]["pooled"]["test"]["thinking_off"]["n_rows"] == 648
    # CLI must work from the repo root too (direct script path).
    out2 = tmp_path / "metrics_from_root.json"
    proc2 = subprocess.run(
        [sys.executable, str(DOOR_DIR / "src" / "benchmark_thinking.py"), "--offline-demo", "--out", str(out2), "--quiet"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr
    assert out2.is_file()


def test_charts_exist_and_have_kc_terminal_chrome(metrics):
    from PIL import Image

    expected = {
        "pareto_thinking_tradeoff.png": 4,
        "pareto_thinking_tradeoff.html": 4,
        "regime_thinking_delta.png": 3,
        "regime_thinking_delta.html": 3,
    }
    for name in expected:
        path = RESULTS_DIR / name
        assert path.is_file(), "missing chart %s" % path
        if name.endswith(".png"):
            with Image.open(path) as image:
                assert image.size == (1400, 820)
        else:
            html = path.read_text(encoding="utf-8")
            assert "KRUPP CAPITAL · ADVENT OF TABPFN-4" in html
            assert "rgba(6,12,17,0.95)" in html
            assert "border-top: 1px solid var(--kc-border)" in html
            assert "background: var(--kc-panel2)" in html
            assert html.count('class="kc-legend-item"') >= expected[name]
            assert "Offline-demo" in html or "OFFLINE-DEMO" in html
            assert "shared/datasets/door08_tabpfn4_thinking.parquet" in html

    option, kwargs = plot.build_pareto_option(metrics)
    assert len(option["series"]) == 3
    mark_lines = option["series"][0]["markLine"]["data"]
    assert any(entry.get("xAxis") == 200 for entry in mark_lines)
    budget = [entry for entry in mark_lines if entry.get("xAxis") == 200][0]
    assert budget["lineStyle"]["color"] == plot.KC_TOKENS["gold"]
    assert budget["lineStyle"]["type"] == "dashed"
    assert len(kwargs["legend"]) == 4
    assert kwargs["rows"] == 648 and "Offline-demo" in kwargs["subtitle"]

    option2, kwargs2 = plot.build_delta_option(metrics)
    assert [s["name"] for s in option2["series"][:2]] == [
        "Thinking ON vs OFF · offline demo",
        "Adaptive KC Hybrid vs OFF · offline demo",
    ]
    assert option2["xAxis"]["data"] == ["0dte", "short_swing", "swing"]
    assert len(kwargs2["legend"]) == 3
    assert "Offline-demo" in kwargs2["subtitle"]
    for series in option2["series"]:
        assert series["data"] == [] or len(series["data"]) == 3


class _FakeClassifier:
    instances = []

    def __init__(self, thinking=False, model=None):
        self.thinking = thinking
        self.model = model
        self.fit_called = False
        _FakeClassifier.instances.append(self)

    def fit(self, x, y):
        self.fit_called = True
        return self

    def predict_proba(self, x):
        n = len(x)
        value = 0.7 if self.thinking else 0.4
        return np.column_stack([np.full(n, 1.0 - value), np.full(n, value)])


class _FakeRunner:
    def __init__(self):
        self.calls = []

    def status(self):
        return {"backend": "fake_runner"}

    def fit_predict(self, x_train, y_train, x_eval, thinking):
        self.calls.append(bool(thinking))
        n = len(x_eval)
        value = 0.30 if thinking else 0.58
        return np.full(n, value, dtype=float)


def test_live_adapter_with_mocked_client():
    _FakeClassifier.instances.clear()
    runner = adapter.LiveTabPFNRunner(credential="placeholder", client_factory=_FakeClassifier)
    x = np.zeros((4, 2))
    y = np.array([0, 1, 0, 1])
    p_off = runner.fit_predict(x, y, x, thinking=False)
    p_on = runner.fit_predict(x, y, x, thinking=True)
    assert np.allclose(p_off, 0.4) and np.allclose(p_on, 0.7)
    assert [c.thinking for c in _FakeClassifier.instances] == [False, True]
    assert all(c.fit_called for c in _FakeClassifier.instances)
    assert runner.status()["credential_present"] is True

    class _NoThinkingFlag:
        def __init__(self):
            pass

        def fit(self, x, y):
            return self

        def predict_proba(self, x):
            return np.column_stack([np.full(len(x), 0.5), np.full(len(x), 0.5)])

    runner_flagless = adapter.LiveTabPFNRunner(credential="placeholder", client_factory=_NoThinkingFlag)
    assert np.allclose(runner_flagless.fit_predict(x, y, x, thinking=False), 0.5)
    with pytest.raises(adapter.LiveTabPFNUnavailable):
        runner_flagless.fit_predict(x, y, x, thinking=True)

    runner_no_key = adapter.LiveTabPFNRunner(credential="", client_factory=_FakeClassifier)
    with pytest.raises(adapter.LiveTabPFNUnavailable) as excinfo:
        runner_no_key.fit_predict(x, y, x, thinking=True)
    assert "TABPFN_API_KEY" in str(excinfo.value)


def test_live_benchmark_path_with_fake_runner(tmp_path):
    fake = _FakeRunner()
    out = tmp_path / "live_metrics.json"
    result = bt.run_live_benchmark(runner=fake, out_path=out)
    assert fake.calls == [False, False, True, True]
    assert result["meta"]["execution_mode"] == "live"
    assert result["meta"]["live_tabpfn_used"] is True
    assert result["latency"] is None
    assert out.is_file()
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["metrics"]["pooled"]["test"]["thinking_on"]["brier"] < saved["metrics"]["pooled"]["test"]["thinking_off"]["brier"]
    assert saved["metrics"]["pooled"]["validation"]["thinking_off"]["n_rows"] == 654


def test_live_cli_fails_loudly_without_credentials(tmp_path):
    out = tmp_path / "live_cli.json"
    proc = subprocess.run(
        [sys.executable, str(DOOR_DIR / "src" / "benchmark_thinking.py"), "--live", "--out", str(out), "--quiet"],
        cwd=str(DOOR_DIR),
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )
    assert proc.returncode == 2
    assert "LIVE MODE UNAVAILABLE" in proc.stderr
    assert not out.exists()
