"""Unit tests for Door 08 — TabPFN-4 Thinking (live metrics + offline/mocked paths)."""
from __future__ import annotations

import importlib.util
import json
import os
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
TIMING_PATH = RESULTS_DIR / "timing.json"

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
    for _, group in frame.groupby("context"):
        assert group["row_order"].is_monotonic_increasing


def test_native_nan_preservation_active_features_and_missingness():
    frame = d08data.load_dataset()
    train, validation, test = d08data.split_frames(frame)
    features = d08data.feature_columns(frame)
    all_nan = d08data.structural_all_nan_features(frame, features)
    assert len(all_nan) == 12
    for col in all_nan:
        assert frame[col].isna().all()
    # Native NaNs are untouched by loading/splitting.
    assert int(frame["us10y"].isna().sum()) == sum(
        int(part["us10y"].isna().sum()) for part in (train, validation, test)
    )
    assert train["us10y"].isna().all()  # observed only later; must stay NaN in train
    active = d08data.active_missingness_features(frame, features)
    assert len(active) == 14
    assert "us10y" in active and "net_gex_norm" not in active

    train_active = d08data.train_active_features(train, features)
    assert len(train_active) == 13
    assert "us10y" not in train_active
    assert all(col in train_active for col in all_nan) is False

    raw = d08data.raw_missingness(test, features)
    eff = d08data.effective_missingness(test, active)
    assert 0.45 < float(raw.mean()) < 0.55
    assert 0.05 < float(eff.mean()) < 0.10
    assert 0.20 < float(eff.max()) < 0.25


# ---------------------------------------------------------------------------
# Validation-derived gate policy
# ---------------------------------------------------------------------------


def test_should_use_thinking_and_route_predictions():
    policy = gate.GatePolicy(enabled_horizons=("swing", "short_swing"))
    assert gate.should_use_thinking("swing", 0.5, 0.0, policy) is True
    assert gate.should_use_thinking("short_swing", 0.9, 0.1, policy) is True
    assert gate.should_use_thinking("0dte", 0.5, 0.0, policy) is False
    # Default fail-safe policy keeps everything OFF.
    assert gate.should_use_thinking("swing", 0.5, 0.0) is False
    with pytest.raises(ValueError):
        gate.should_use_thinking("swing", float("nan"), 0.0, policy)
    with pytest.raises(ValueError):
        gate.should_use_thinking("swing", 0.5, float("nan"), policy)

    horizons = ["0dte"] * 4 + ["swing"] * 4
    p_off = np.full(8, 0.40)
    p_on = np.full(8, 0.70)
    miss = np.zeros(8)
    hybrid, mask, share = gate.route_predictions(horizons, p_off, p_on, miss, policy)
    assert not mask[:4].any() and mask[4:].all()
    assert np.allclose(hybrid[:4], 0.40) and np.allclose(hybrid[4:], 0.70)
    assert share == pytest.approx(0.5)


def test_derive_gate_on_validation_only():
    horizons = ["0dte"] * 6 + ["short_swing"] * 6 + ["swing"] * 6
    y = np.array([0, 0, 1, 1, 0, 1] * 3)
    # ON is better on swing only, worse on 0dte, equal on short_swing.
    p_off = np.array([0.4, 0.6, 0.4, 0.6, 0.4, 0.6] * 3)
    p_on = np.concatenate(
        [
            np.array([0.9, 0.1, 0.9, 0.1, 0.9, 0.1]),  # 0dte: much worse
            p_off[6:12],  # short_swing: equal -> disabled (strict)
            np.where(y[12:] == 1, 0.9, 0.1),  # swing: much better
        ]
    )
    policy, info = gate.derive_gate_on_validation(horizons, p_off, p_on, y)
    assert policy.enabled_horizons == ("swing",)
    assert info["enabled_horizons"] == ["swing"]
    assert info["disabled_horizons"] == ["0dte", "short_swing"]
    assert info["horizons"]["swing"]["validation_delta_brier_off_minus_on"] > 0
    assert info["horizons"]["0dte"]["validation_delta_brier_off_minus_on"] < 0
    assert info["horizons"]["short_swing"]["enabled"] is False
    # Deterministic re-derivation.
    policy2, info2 = gate.derive_gate_on_validation(horizons, p_off, p_on, y)
    assert policy2 == policy and info2 == info
    # min_gain filter can disable a marginally better horizon.
    policy3, _ = gate.derive_gate_on_validation(
        ["swing", "swing"], [0.5, 0.5], [0.5, 0.5], [0, 1], min_gain=0.01
    )
    assert policy3.enabled_horizons == ()


def test_cluster_bootstrap_metrics_deterministic_and_bounded():
    frame = d08data.load_dataset()
    _, _, test = d08data.split_frames(frame)
    rng = np.random.default_rng(7)
    probs = {
        "thinking_off": np.clip(rng.normal(0.45, 0.1, len(test)), 0.01, 0.99),
        "thinking_on": np.clip(rng.normal(0.47, 0.1, len(test)), 0.01, 0.99),
        "hybrid": np.clip(rng.normal(0.46, 0.1, len(test)), 0.01, 0.99),
    }
    out1 = d08data.cluster_bootstrap_metrics(test, probs, 0.546, n_boot=60, seed=123)
    out2 = d08data.cluster_bootstrap_metrics(test, probs, 0.546, n_boot=60, seed=123)
    assert out1 == out2
    pooled = out1["pooled"]
    assert pooled["n_boot"] == 60 and pooled["n_rows"] == 648 and pooled["n_clusters"] == 216
    for variant in ("thinking_off", "thinking_on", "hybrid"):
        for metric in ("brier", "bss", "roc_auc", "pr_auc", "log_loss"):
            cell = pooled["variants"][variant][metric]
            assert cell["ci95_low"] <= cell["ci95_high"]
            assert np.isfinite(cell["point"])
    for horizon in ("0dte", "short_swing", "swing"):
        cell = out1["by_horizon"][horizon]["variants"]["thinking_off"]["brier"]
        assert cell["ci95_low"] <= cell["ci95_high"]
        assert "roc_auc" not in out1["by_horizon"][horizon]["variants"]["thinking_off"]
    delta = pooled["delta_brier_off_minus_variant"]["thinking_on"]
    assert delta["ci95_low"] <= delta["ci95_high"]


# ---------------------------------------------------------------------------
# Committed live metrics.json / timing.json contract
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def metrics():
    assert METRICS_PATH.is_file(), "Run benchmark_thinking.py --live first"
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def timing():
    assert TIMING_PATH.is_file(), "Run benchmark_thinking.py --live first"
    return json.loads(TIMING_PATH.read_text(encoding="utf-8"))


def test_live_metrics_contract(metrics):
    meta = metrics["meta"]
    assert meta["execution_mode"] == "live"
    assert meta["live_tabpfn_used"] is True
    assert meta["model_path"] == "v4_default"
    assert meta["seed"] == 42
    assert meta["latency_budget_ms"] == 200.0
    assert meta["thinking_efforts_evaluated"] == ["micro", "mini"]
    assert meta["thinking_effort_selected"] in ("micro", "mini")
    assert len(meta["all_nan_features"]) == 12
    assert len(meta["active_missingness_features"]) == 14
    assert len(meta["train_active_features"]) == 13
    assert meta["thinking_contract"] == {
        "thinking_metric": "log_loss",
        "group_col": "context",
        "group_time_col": "row_order",
        "fit_with_cache": False,
        "sample_weight": False,
        "time_col": False,
    }
    assert "medium" in meta["thinking_efforts_skipped"]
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
            assert all(
                np.isfinite([cell["roc_auc"], cell["pr_auc"], cell["brier"], cell["log_loss"], cell["bss"]])
            )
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
        assert "live API" in metrics["models"][variant]["display_name"]
    sweep = metrics["thinking_effort_sweep"]
    assert sweep["selected"] == meta["thinking_effort_selected"]
    assert set(sweep["efforts"].keys()) == {"micro", "mini"}
    assert sum(1 for row in sweep["efforts"].values() if row["selected"]) == 1
    assert isinstance(metrics["limitations"], list) and len(metrics["limitations"]) >= 6
    raw = METRICS_PATH.read_text(encoding="utf-8")
    assert str(REPO_ROOT) not in raw
    assert "/Users/" not in raw
    # Wall-clock fields are strictly outside metrics.json.
    assert "latency" not in metrics
    assert "fit_seconds" not in raw
    assert "predict_seconds" not in raw


def test_live_gate_bss_and_ablation_consistency(metrics):
    train, validation, test = d08data.split_frames(d08data.load_dataset())
    climatology = float(train["target"].mean())
    for split_name, part in (("validation", validation), ("test", test)):
        pooled = metrics["metrics"]["pooled"][split_name]
        reference = float(np.mean((part["target"].to_numpy() - climatology) ** 2))
        for variant in ("thinking_off", "thinking_on", "hybrid"):
            expected_bss = 1.0 - pooled[variant]["brier"] / reference
            assert pooled[variant]["bss"] == pytest.approx(expected_bss, abs=2e-5)

    gate_block = metrics["gate"]
    policy_meta = gate_block["policy"]
    tuning = gate_block["tuning"]
    # Enabled horizons must equal validation per-horizon Brier winners.
    expected_enabled = sorted(
        h
        for h in ("0dte", "short_swing", "swing")
        if metrics["metrics"]["by_horizon"]["validation"][h]["thinking_off"]["brier"]
        > metrics["metrics"]["by_horizon"]["validation"][h]["thinking_on"]["brier"]
    )
    assert sorted(policy_meta["enabled_horizons"]) == expected_enabled
    assert tuning["enabled_horizons"] == expected_enabled
    assert policy_meta["min_validation_brier_gain"] == 0.0

    for split_name, part in (("validation", validation), ("test", test)):
        share = gate_block[split_name]["routed_share"]
        expected_share = float(part["horizon_key"].isin(policy_meta["enabled_horizons"]).mean())
        assert share == pytest.approx(expected_share, abs=1e-6)
        assert gate_block[split_name]["routed_on_rows"] == int(
            part["horizon_key"].isin(policy_meta["enabled_horizons"]).sum()
        )
        by_h = gate_block[split_name]["routed_share_by_horizon"]
        for h in ("0dte", "short_swing", "swing"):
            assert by_h[h] == (1.0 if h in policy_meta["enabled_horizons"] else 0.0)
        gain = gate_block["gain_capture"][split_name]
        pooled = metrics["metrics"]["pooled"][split_name]
        assert gain["brier_gain_thinking_on_vs_off"] == pytest.approx(
            pooled["thinking_off"]["brier"] - pooled["thinking_on"]["brier"], abs=1e-6
        )
        assert gain["brier_gain_hybrid_vs_off"] == pytest.approx(
            pooled["thinking_off"]["brier"] - pooled["hybrid"]["brier"], abs=1e-6
        )

    ablation = metrics["ablation_nan_handling"]
    arms = ablation["arms"]
    assert set(arms.keys()) == {"native_nan_26", "active_13", "median_imputed_keep_empty_26"}
    assert arms["native_nan_26"]["n_features"] == 26
    assert arms["active_13"]["n_features"] == 13
    assert arms["median_imputed_keep_empty_26"]["n_features"] == 26
    assert len(ablation["features_active_13"]) == 13 and "us10y" not in ablation["features_active_13"]
    assert arms["native_nan_26"]["test"]["brier"] == pytest.approx(
        metrics["metrics"]["pooled"]["test"]["thinking_off"]["brier"], abs=1e-6
    )
    delta = ablation["test_brier_delta_vs_native"]
    assert delta["active_13_minus_native"] == pytest.approx(
        arms["active_13"]["test"]["brier"] - arms["native_nan_26"]["test"]["brier"], abs=1e-6
    )
    assert delta["imputed_minus_native"] == pytest.approx(
        arms["median_imputed_keep_empty_26"]["test"]["brier"]
        - arms["native_nan_26"]["test"]["brier"],
        abs=1e-6,
    )


def test_cluster_bootstrap_block(metrics):
    boot = metrics["cluster_bootstrap"]
    assert boot["n_boot"] == 1000
    assert boot["seed"] == 42
    assert boot["n_test_rows"] == 648
    assert boot["n_test_clusters"] == 216
    pooled = boot["pooled"]
    assert pooled["n_boot"] == 1000 and pooled["n_clusters"] == 216
    for variant in ("thinking_off", "thinking_on", "hybrid"):
        for metric in ("brier", "bss", "roc_auc", "pr_auc", "log_loss"):
            cell = pooled["variants"][variant][metric]
            assert cell["ci95_low"] <= cell["ci95_high"]
            assert np.isfinite(cell["point"])
        assert pooled["variants"][variant]["brier"]["point"] == pytest.approx(
            metrics["metrics"]["pooled"]["test"][variant]["brier"], abs=1e-6
        )
    for horizon in ("0dte", "short_swing", "swing"):
        cell = boot["by_horizon"][horizon]["variants"]["thinking_off"]["brier"]
        assert cell["ci95_low"] <= cell["ci95_high"]
        assert cell["point"] == pytest.approx(
            metrics["metrics"]["by_horizon"]["test"][horizon]["thinking_off"]["brier"], abs=1e-6
        )
    delta = pooled["delta_brier_off_minus_variant"]["thinking_on"]
    assert delta["point"] == pytest.approx(
        metrics["metrics"]["pooled"]["test"]["thinking_off"]["brier"]
        - metrics["metrics"]["pooled"]["test"]["thinking_on"]["brier"],
        abs=1e-6,
    )


def test_live_timing_block_and_wall_clock_separation(timing, metrics):
    assert timing["mode"] == "live" and timing["live_tabpfn_used"] is True
    assert timing["selected_thinking_effort"] == metrics["meta"]["thinking_effort_selected"]
    expected_variants = {
        "thinking_off",
        "thinking_on_micro",
        "thinking_on_mini",
        "ablation_active_13",
        "ablation_median_imputed_keep_empty_26",
    }
    assert expected_variants.issubset(set(timing["variants"].keys()))
    for key in ("thinking_off", "thinking_on_micro", "thinking_on_mini"):
        block = timing["variants"][key]
        assert block["fit_seconds"] > 0
        assert block["predict_seconds"]["validation"] > 0
        assert block["predict_seconds"]["test"] > 0
        assert block["wall_ms_per_test_row"] > 0
    pareto = timing["pareto_x"]
    assert set(pareto.keys()) == {"thinking_off", "thinking_on", "hybrid"}
    for variant in ("thinking_off", "thinking_on", "hybrid"):
        assert pareto[variant]["wall_ms_per_test_row"] > 0
        assert "formula" in pareto[variant]
    assert pareto["thinking_on"]["thinking_effort"] == metrics["meta"]["thinking_effort_selected"]
    assert pareto["hybrid"]["routed_share_test"] == pytest.approx(
        metrics["gate"]["test"]["routed_share"], abs=1e-9
    )
    raw_timing = TIMING_PATH.read_text(encoding="utf-8")
    assert str(REPO_ROOT) not in raw_timing
    assert "tabpfn_sk_" not in raw_timing


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------


def test_charts_exist_and_have_kc_terminal_chrome(metrics, timing):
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
            assert "Live TabPFN-4 API" in html or "LIVE TABPFN-4 API" in html
            assert "shared/datasets/door08_tabpfn4_thinking.parquet" in html

    option, kwargs = plot.build_pareto_option(metrics, timing)
    assert len(option["series"]) == 3
    assert option["series"][0]["itemStyle"]["color"] == plot.KC_TOKENS["cyan"]
    assert option["series"][1]["itemStyle"]["color"] == plot.KC_TOKENS["green"]
    mark_lines = option["series"][0]["markLine"]["data"]
    budget = [entry for entry in mark_lines if entry.get("xAxis") == 200]
    assert len(budget) == 1 and budget[0]["lineStyle"]["color"] == plot.KC_TOKENS["gold"]
    assert budget[0]["lineStyle"]["type"] == "dashed"
    assert len(kwargs["legend"]) == 4
    assert kwargs["rows"] == 648
    assert len(kwargs["title"]) <= 50
    assert len(kwargs["subtitle"]) <= 85
    assert "Live TabPFN-4 API" in kwargs["subtitle"]
    for series in option["series"]:
        x_val = series["data"][0][0]
        y_val = series["data"][0][1]
        assert x_val > 0 and np.isfinite(y_val)
    assert [s["data"][0][0] for s in option["series"]] == pytest.approx(
        [
            timing["pareto_x"]["thinking_off"]["wall_ms_per_test_row"],
            timing["pareto_x"]["thinking_on"]["wall_ms_per_test_row"],
            timing["pareto_x"]["hybrid"]["wall_ms_per_test_row"],
        ],
        rel=1e-3,
    )

    option2, kwargs2 = plot.build_delta_option(metrics)
    assert [s["name"] for s in option2["series"][:2]] == [
        "Thinking ON vs OFF · live API",
        "Adaptive KC Hybrid vs OFF · live API",
    ]
    assert option2["xAxis"]["data"] == ["0dte", "short_swing", "swing"]
    assert len(kwargs2["legend"]) == 3
    assert len(kwargs2["title"]) <= 50 and len(kwargs2["subtitle"]) <= 85
    assert "Live TabPFN-4 API" in kwargs2["subtitle"]
    for series in option2["series"]:
        assert series["data"] == [] or len(series["data"]) == 3


# ---------------------------------------------------------------------------
# Offline demo path (must stay deterministic, fast and non-destructive)
# ---------------------------------------------------------------------------


def test_offline_run_schema_and_determinism(tmp_path):
    out_a = tmp_path / "offline_a.json"
    out_b = tmp_path / "offline_b.json"
    start = time.perf_counter()
    result_a = bt.run_offline_benchmark(out_path=out_a)
    elapsed = time.perf_counter() - start
    assert elapsed < 15.0, "offline benchmark took %.2fs" % elapsed
    result_b = bt.run_offline_benchmark(out_path=out_b)
    assert out_a.read_text(encoding="utf-8") == out_b.read_text(encoding="utf-8")
    assert result_a["meta"]["execution_mode"] == "offline_demo"
    assert result_a["meta"]["live_tabpfn_used"] is False
    assert "latency" not in result_a
    assert "OFFLINE DEMO ONLY" in result_a["meta"]["surrogate_notice"]
    assert result_a["metrics"]["pooled"]["test"]["thinking_off"]["n_rows"] == 648
    assert set(result_a["ablation_nan_handling"]["arms"].keys()) == {
        "native_nan_26",
        "active_13",
        "median_imputed_keep_empty_26",
    }
    assert result_a["cluster_bootstrap"]["n_boot"] == 1000
    gate_block = result_a["gate"]
    expected_enabled = sorted(
        h
        for h in ("0dte", "short_swing", "swing")
        if result_a["metrics"]["by_horizon"]["validation"][h]["thinking_off"]["brier"]
        > result_a["metrics"]["by_horizon"]["validation"][h]["thinking_on"]["brier"]
    )
    assert sorted(gate_block["policy"]["enabled_horizons"]) == expected_enabled
    assert len(result_a["limitations"]) >= 5


def test_offline_cli_writes_metrics_under_15s_and_keeps_mode(tmp_path):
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
    assert elapsed < 15.0, "offline CLI took %.2fs" % elapsed
    assert out.is_file()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["meta"]["execution_mode"] == "offline_demo"
    assert payload["meta"]["live_tabpfn_used"] is False
    # CLI must work from the repo root too.
    out2 = tmp_path / "metrics_from_root.json"
    proc2 = subprocess.run(
        [
            sys.executable,
            str(DOOR_DIR / "src" / "benchmark_thinking.py"),
            "--offline-demo",
            "--out",
            str(out2),
            "--quiet",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr
    assert out2.is_file()


def test_offline_default_redirect_protects_live_metrics(tmp_path, monkeypatch):
    # Simulate a live metrics.json at the default path and verify offline CLI redirects.
    live_like = tmp_path / "results" / "metrics.json"
    live_like.parent.mkdir()
    live_like.write_text(json.dumps({"meta": {"execution_mode": "live"}}), encoding="utf-8")
    captured = {}

    def fake_run_offline(out_path=None):
        captured["out_path"] = Path(out_path)
        captured["out_path"].write_text(json.dumps({"meta": {"execution_mode": "offline_demo"}}), encoding="utf-8")
        return {"meta": {"execution_mode": "offline_demo"}, "metrics": {"pooled": {"test": {}}}, "gate": {}}

    monkeypatch.setattr(bt, "DEFAULT_METRICS_PATH", live_like)
    monkeypatch.setattr(bt, "RESULTS_DIR", live_like.parent)
    monkeypatch.setattr(bt, "run_offline_benchmark", fake_run_offline)
    rc = bt.main(["--offline-demo", "--quiet"])
    assert rc == 0
    assert captured["out_path"] == live_like.parent / "metrics_offline_demo.json"
    assert json.loads(live_like.read_text(encoding="utf-8"))["meta"]["execution_mode"] == "live"


# ---------------------------------------------------------------------------
# Mocked live path (no real API calls in pytest)
# ---------------------------------------------------------------------------


class _FakeClassifier:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.fit_called = False
        _FakeClassifier.instances.append(self)

    def fit(self, x, y):
        self.fit_called = True
        return self

    def predict_proba(self, x):
        n = len(x)
        value = 0.7 if self.kwargs.get("thinking_mode") else 0.4
        return np.column_stack([np.full(n, 1.0 - value), np.full(n, value)])


def test_live_adapter_with_mocked_client():
    _FakeClassifier.instances.clear()
    runner = adapter.LiveTabPFNRunner(credential="placeholder", client_factory=_FakeClassifier)
    x = pd.DataFrame(
        {
            "f1": [0.0, 1.0, 2.0, 3.0],
            "context": ["A", "A", "B", "B"],
            "row_order": [0, 1, 0, 1],
        }
    )
    y = np.array([0, 1, 0, 1])
    p_off = runner.fit_predict(x[["f1"]], y, x[["f1"]], thinking=False)
    p_on = runner.fit_predict(x, y, x, thinking=True, thinking_effort="micro")
    assert np.allclose(p_off, 0.4) and np.allclose(p_on, 0.7)
    off_kwargs = _FakeClassifier.instances[0].kwargs
    on_kwargs = _FakeClassifier.instances[1].kwargs
    assert off_kwargs == {"model_path": "v4_default", "random_state": 42}
    assert on_kwargs == {
        "model_path": "v4_default",
        "random_state": 42,
        "thinking_mode": True,
        "thinking_effort": "micro",
        "thinking_metric": "log_loss",
        "group_col": "context",
        "group_time_col": "row_order",
    }
    for forbidden in ("fit_mode", "sample_weight", "time_col"):
        assert forbidden not in on_kwargs
    assert all(c.fit_called for c in _FakeClassifier.instances)
    status = runner.status()
    assert status["credential_present"] is True
    assert status["model_path"] == "v4_default"
    assert status["fit_with_cache_used"] is False
    assert "tabpfn_sk_" not in json.dumps(status)

    class _NoThinkingFlag:
        def __init__(self, model_path=None, random_state=None):
            pass

        def fit(self, x, y):
            return self

        def predict_proba(self, x):
            return np.column_stack([np.full(len(x), 0.5), np.full(len(x), 0.5)])

    runner_flagless = adapter.LiveTabPFNRunner(credential="placeholder", client_factory=_NoThinkingFlag)
    assert np.allclose(runner_flagless.fit_predict(x[["f1"]], y, x[["f1"]], thinking=False), 0.5)
    with pytest.raises(adapter.LiveTabPFNUnavailable):
        runner_flagless.fit(x, y, thinking=True, thinking_effort="micro")

    runner_no_key = adapter.LiveTabPFNRunner(credential="", client_factory=_FakeClassifier)
    with pytest.raises(adapter.LiveTabPFNUnavailable) as excinfo:
        runner_no_key.fit(x[["f1"]], y, thinking=False)
    assert "TABPFN_TOKEN" in str(excinfo.value) or "TABPFN_API_KEY" in str(excinfo.value)

    # Thinking mode requires context/row_order columns.
    with pytest.raises(ValueError):
        runner.fit(x[["f1"]], y, thinking=True, thinking_effort="micro")


def test_env_credential_loading_without_printing_secret(monkeypatch):
    monkeypatch.setenv("TABPFN_DISABLE_DOTENV", "1")
    monkeypatch.delenv("TABPFN_TOKEN", raising=False)
    monkeypatch.delenv("TABPFN_API_KEY", raising=False)
    assert adapter._env_credential() == ""
    monkeypatch.setenv("TABPFN_TOKEN", "test-value-not-real")
    assert adapter._env_credential() == "test-value-not-real"
    monkeypatch.delenv("TABPFN_TOKEN", raising=False)
    monkeypatch.setenv("TABPFN_API_KEY", "fallback-value-not-real")
    assert adapter._env_credential() == "fallback-value-not-real"


class _FakeLiveRunner:
    def __init__(self):
        self.calls = []

    def status(self):
        return {"backend": "fake_runner"}

    def fit(self, x_train, y_train, thinking=False, thinking_effort=None):
        self.calls.append(
            {
                "op": "fit",
                "thinking": bool(thinking),
                "effort": thinking_effort,
                "n_rows": len(x_train),
                "columns": list(x_train.columns),
            }
        )
        return {
            "classifier": object(),
            "fit_seconds": 0.5 if not thinking else (2.0 if thinking_effort == "micro" else 4.0),
            "server_fit_timings": {"fit_s": 0.25},
        }

    def predict_proba(self, bundle, x_eval):
        self.calls.append({"op": "predict", "n_rows": len(x_eval)})
        values = x_eval.select_dtypes(include=[np.number]).to_numpy(dtype=float)
        base = 0.5 + 0.05 * np.tanh(np.nan_to_num(values[:, 0], nan=0.0))
        return np.clip(base, 0.05, 0.95), 0.25


def _fit_calls(runner, thinking):
    return [c for c in runner.calls if c["op"] == "fit" and c["thinking"] is thinking]


def test_live_benchmark_path_with_fake_runner(tmp_path):
    fake = _FakeLiveRunner()
    out = tmp_path / "live_metrics.json"
    timing_out = tmp_path / "timing.json"
    result = bt.run_live_benchmark(runner=fake, out_path=out, timing_path=timing_out)
    assert result["meta"]["execution_mode"] == "live"
    assert result["meta"]["live_tabpfn_used"] is True
    assert "latency" not in result
    assert out.is_file() and timing_out.is_file()
    saved = json.loads(out.read_text(encoding="utf-8"))
    timing = json.loads(timing_out.read_text(encoding="utf-8"))
    assert saved["meta"]["thinking_effort_selected"] in ("micro", "mini")
    assert set(saved["thinking_effort_sweep"]["efforts"].keys()) == {"micro", "mini"}
    assert "fit_seconds" not in out.read_text(encoding="utf-8")
    assert timing["variants"]["thinking_off"]["fit_seconds"] == pytest.approx(0.5)
    assert timing["variants"]["thinking_on_micro"]["fit_seconds"] == pytest.approx(2.0)
    assert timing["variants"]["thinking_on_mini"]["fit_seconds"] == pytest.approx(4.0)
    assert timing["pareto_x"]["thinking_on"]["thinking_effort"] == saved["meta"]["thinking_effort_selected"]

    thinking_fits = _fit_calls(fake, True)
    assert [c["effort"] for c in thinking_fits] == ["micro", "mini"]
    for call in thinking_fits:
        assert call["columns"][-2:] == ["context", "row_order"]
        assert call["n_rows"] == 3042
    off_fits = _fit_calls(fake, False)
    # base OFF + active-13 ablation + imputed-26 ablation
    assert len(off_fits) == 3
    assert "context" not in off_fits[0]["columns"]
    assert len(off_fits[1]["columns"]) == 13
    assert len(off_fits[2]["columns"]) == 26
    # 5 fits (off, micro, mini, 2 ablations) x 2 predict calls
    assert len([c for c in fake.calls if c["op"] == "predict"]) == 10
    assert saved["ablation_nan_handling"]["arms"]["active_13"]["n_features"] == 13


def test_live_cli_fails_loudly_without_credentials(tmp_path):
    out = tmp_path / "live_cli.json"
    timing_out = tmp_path / "live_cli_timing.json"
    env = os.environ.copy()
    env.pop("TABPFN_TOKEN", None)
    env.pop("TABPFN_API_KEY", None)
    env["TABPFN_DISABLE_DOTENV"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            str(DOOR_DIR / "src" / "benchmark_thinking.py"),
            "--live",
            "--out",
            str(out),
            "--timing-out",
            str(timing_out),
            "--quiet",
        ],
        cwd=str(DOOR_DIR),
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
        env=env,
    )
    assert proc.returncode == 2, (proc.returncode, proc.stdout, proc.stderr)
    assert "LIVE MODE UNAVAILABLE" in proc.stderr
    assert not out.exists()
    assert not timing_out.exists()
