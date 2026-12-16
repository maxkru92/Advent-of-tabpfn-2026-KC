"""Tests for Door 03 — Track B "In the Wild" autofit loop, briefing and chart."""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

# Isolate this door's `src` package when pytest collects several doors together.
DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
for _name in [n for n in list(sys.modules) if n == "src" or n.startswith("src.")]:
    del sys.modules[_name]
for _path in (str(REPO_ROOT), str(DOOR_DIR)):
    while _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

from src import autofit_pipeline as ap  # noqa: E402
from src import model_adapter as ma  # noqa: E402
from src import plot_autofit as pa  # noqa: E402
from src import telegram_dispatcher as td  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def reference() -> Dict[str, Dict[str, Any]]:
    return ap.load_reference()


@pytest.fixture(scope="module")
def datasets():
    return pd.read_parquet(ap.DEFAULT_DOOR15), pd.read_parquet(ap.DEFAULT_DOOR08)


@pytest.fixture(scope="module")
def offline_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("door03_results")
    started = time.perf_counter()
    rc = ap.main(["--offline-demo", "--out-dir", str(out), "--quiet"])
    elapsed = time.perf_counter() - started
    assert rc == 0
    return {
        "out": out,
        "metrics_path": out / "metrics.json",
        "report_path": out / "autofit_session_report.json",
        "metrics": json.loads((out / "metrics.json").read_text(encoding="utf-8")),
        "report": json.loads((out / "autofit_session_report.json").read_text(encoding="utf-8")),
        "elapsed": elapsed,
    }


# ---------------------------------------------------------------------------
# Metrics & feature engineering
# ---------------------------------------------------------------------------


def test_metrics_math_and_bounds():
    y = np.array([0, 0, 1, 1, 1, 0, 1, 0])
    p = np.array([0.1, 0.2, 0.8, 0.9, 0.7, 0.4, 0.6, 0.3])
    m = ap.compute_binary_metrics(y, p, train_positive_rate=0.5)
    for key in ("roc_auc", "pr_auc", "brier", "log_loss", "ece", "positive_rate"):
        assert 0.0 <= m[key] <= 1.0, key
    assert m["brier_skill_score"] <= 1.0
    assert m["brier_skill_score"] == pytest.approx(1.0 - m["brier"] / m["brier_climatology"], abs=1e-5)
    assert m["brier"] == pytest.approx(float(np.mean((y - p) ** 2)), abs=1e-6)
    assert m["n"] == 8 and m["positives"] == 4

    perfect = ap.compute_binary_metrics([0, 1, 0, 1], [0.001, 0.999, 0.001, 0.999], train_positive_rate=0.5)
    assert perfect["brier_skill_score"] > 0.99
    assert perfect["roc_auc"] == pytest.approx(1.0)
    assert perfect["ece"] < 0.01

    # Constant climatology prediction has BSS == 0 by construction.
    y_clim = np.array([0, 1, 1, 0, 1])
    clim = ap.compute_binary_metrics(y_clim, np.full(len(y_clim), float(np.mean(y_clim))), train_positive_rate=None)
    assert clim["brier_skill_score"] == pytest.approx(0.0, abs=1e-6)


def test_domain_features_are_pit_and_train_only(datasets):
    df15 = datasets[0]
    train = df15[df15["split"] == "train"].copy()
    val = df15[df15["split"] == "validation"].copy()
    stats = ap.fit_domain_stats(train)
    assert stats["fit_rows"] == len(train) and stats["fit_split"] == "train"
    assert stats["iv_rv_ratio_std"] > 0

    val_mut = val.copy()
    val_mut["iv_rv_ratio"] = val_mut["iv_rv_ratio"] * 1000.0
    val_mut["vix"] = val_mut["vix"] * 5.0
    # Stats are fitted on train only; transforming validation rows cannot move them.
    assert ap.fit_domain_stats(train) == stats

    out = ap.transform_domain_features(val, stats)
    out_mut = ap.transform_domain_features(val_mut, stats)
    row = val.iloc[0]
    assert out["slope_3m_9d"].iloc[0] == pytest.approx(float(row["vix3m"] - row["vix9d"]), abs=1e-12)
    expected_vrp = (float(row["iv_rv_ratio"]) - stats["iv_rv_ratio_mean"]) / stats["iv_rv_ratio_std"]
    assert out["vrp_z"].iloc[0] == pytest.approx(expected_vrp, abs=1e-9)
    expected_curv = (float(row["vix3m"]) - 2.0 * float(row["vix"]) + float(row["vix9d"])) / float(row["vix"])
    assert out["ts_curvature"].iloc[0] == pytest.approx(expected_curv, abs=1e-9)
    expected_butterfly = float(row["vix"]) - 0.5 * (float(row["vix9d"]) + float(row["vix3m"]))
    assert out["vix_butterfly"].iloc[0] == pytest.approx(expected_butterfly, abs=1e-12)
    expected_rv_accel = float(row["rv_4h"]) / float(row["rv_24h"])
    assert out["rv_accel_4_24"].iloc[0] == pytest.approx(expected_rv_accel, abs=1e-12)
    assert ap.DOMAIN_FEATURES == ("slope_3m_9d", "vrp_z", "ts_curvature", "vix_butterfly", "rv_accel_4_24")
    # Per-row transform: mutated inputs change outputs (no stale cached values).
    assert out_mut["vrp_z"].iloc[0] != pytest.approx(out["vrp_z"].iloc[0], abs=1e-6)
    # NaNs are preserved, never silently filled.
    na_mask = val["iv_rv_ratio"].isna()
    if na_mask.any():
        assert out.loc[na_mask, "vrp_z"].isna().all()


# ---------------------------------------------------------------------------
# Fail-closed data gate & OOS deployment gate
# ---------------------------------------------------------------------------


def test_data_gate_passes_and_fails_closed(datasets, reference):
    df15, df08 = datasets[0].copy(), datasets[1].copy()
    summary = ap.run_data_gate(df15, df08, reference)
    assert summary["status"] == "passed" and summary["policy"] == "fail_closed"
    assert summary["door15"]["rows"] == 4164 and summary["door15"]["features"] == 21
    assert summary["door15"]["split_counts"] == {"train": 2915, "validation": 625, "test": 624}
    assert summary["door08"]["rows"] == 4344 and summary["door08"]["features"] == 26
    assert len(summary["door08"]["native_nan_contract_features"]) == 12

    # 1) Schema drift
    bad_schema = df15.drop(columns=["vix"])
    with pytest.raises(ap.DataGateError) as exc:
        ap.run_data_gate(bad_schema, df08, reference)
    assert any("schema drift" in reason and "vix" in reason for reason in exc.value.reasons)

    # 2) PIT violation: duplicate timestamp
    bad_dup = df15.copy()
    ts_col = bad_dup.columns.get_loc("ts_utc")
    bad_dup.iloc[1, ts_col] = bad_dup.iloc[0, ts_col]
    with pytest.raises(ap.DataGateError) as exc:
        ap.run_data_gate(bad_dup, df08, reference)
    assert any("PIT violation" in reason and "duplicate timestamp" in reason for reason in exc.value.reasons)

    # 3) PIT violation: non-monotonic timestamps
    bad_order = df15.copy()
    a = bad_order.iloc[10, ts_col]
    b = bad_order.iloc[11, ts_col]
    bad_order.iloc[10, ts_col] = b
    bad_order.iloc[11, ts_col] = a
    with pytest.raises(ap.DataGateError) as exc:
        ap.run_data_gate(bad_order, df08, reference)
    assert any("PIT violation" in reason for reason in exc.value.reasons)

    # 4) NaN drift on Door 15
    bad_nan = df15.copy()
    bad_nan.loc[bad_nan.index[: len(bad_nan) // 10], "vix"] = np.nan
    with pytest.raises(ap.DataGateError) as exc:
        ap.run_data_gate(bad_nan, df08, reference)
    assert any("NaN drift" in reason and "vix" in reason for reason in exc.value.reasons)

    # 5) Door 08 native-NaN contract breach
    bad08 = df08.copy()
    bad08.loc[bad08.index[:100], "net_gex_norm"] = 0.0
    with pytest.raises(ap.DataGateError) as exc:
        ap.run_data_gate(df15, bad08, reference)
    assert any("NaN drift" in reason or "native_nan" in reason or "net_gex_norm" in reason for reason in exc.value.reasons)

    # 6) Door 08 PIT violation: split blocks out of order within a context
    bad08_order = df08.copy()
    ctx_rows = bad08_order.index[bad08_order["context"] == "ES_0dte"]
    row_order_col = bad08_order.columns.get_loc("row_order")
    bad08_order.iloc[ctx_rows[0], row_order_col] = 999
    with pytest.raises(ap.DataGateError) as exc:
        ap.run_data_gate(df15, bad08_order, reference)
    assert any("PIT violation" in reason for reason in exc.value.reasons)


def test_oos_deployment_gate_requires_both_improvements():
    champion = {"brier": 0.180, "pr_auc": 0.450}
    both = ap.evaluate_deployment_gate({"brier": 0.179, "pr_auc": 0.451}, champion)
    assert both["passed"] is True and both["brier_delta"] < 0 and both["pr_auc_delta"] > 0

    only_brier = ap.evaluate_deployment_gate({"brier": 0.179, "pr_auc": 0.449}, champion)
    assert only_brier["passed"] is False

    only_pr = ap.evaluate_deployment_gate({"brier": 0.181, "pr_auc": 0.460}, champion)
    assert only_pr["passed"] is False

    equal = ap.evaluate_deployment_gate({"brier": 0.180, "pr_auc": 0.450}, champion)
    assert equal["passed"] is False and equal["brier_delta"] == 0 and equal["pr_auc_delta"] == 0


def test_caruana_greedy_ensemble_selection_unit():
    y_val = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    perfect = np.array([0.1, 0.9, 0.1, 0.9, 0.1, 0.9, 0.1, 0.9])
    noisy = 1.0 - perfect
    mid = np.full(8, 0.5)
    ensemble = ap.GreedyEnsembleSelection(["perfect", "mid", "noisy"], n_iterations=20, with_replacement=True)
    ensemble.fit({"perfect": perfect, "mid": mid, "noisy": noisy}, y_val)
    assert ensemble.weights["perfect"] == 1.0
    assert ensemble.weights["mid"] == 0.0 and ensemble.weights["noisy"] == 0.0
    assert sum(ensemble.weights.values()) == pytest.approx(1.0)
    assert len(ensemble.selection_trace) == 20
    assert np.allclose(ensemble.predict({"perfect": perfect, "mid": mid, "noisy": noisy}), perfect)

    y4 = np.array([0, 1, 0, 1])
    complements = {"m1": np.array([0.1, 0.9, 0.9, 0.1]), "m2": np.array([0.9, 0.1, 0.1, 0.9])}
    e1 = ap.GreedyEnsembleSelection(["m1", "m2"], n_iterations=5).fit(complements, y4)
    e2 = ap.GreedyEnsembleSelection(["m1", "m2"], n_iterations=5).fit(complements, y4)
    assert e1.weights == e2.weights
    assert e1.weights["m1"] > 0 and e1.weights["m2"] > 0
    assert sum(e1.weights.values()) == pytest.approx(1.0, abs=1e-6)
    assert sum(e1.counts.values()) == 5
    with pytest.raises(ValueError):
        ap.GreedyEnsembleSelection(["missing"], n_iterations=20).fit(complements, y4)


# ---------------------------------------------------------------------------
# Pipeline, rounds, report and CLI
# ---------------------------------------------------------------------------


def test_offline_run_complete_and_honest(offline_run, reference):
    assert offline_run["elapsed"] < 15.0
    metrics = offline_run["metrics"]
    report = offline_run["report"]

    meta = metrics["meta"]
    assert meta["execution_mode"] == "offline-demo"
    assert meta["live_tabpfn_used"] is False
    assert meta["engine_tabpfn"] == "tabpfn4_offline_surrogate"
    assert "offline demo" in meta["engine_tabpfn_display"]
    assert meta["primary_dataset"] == "shared/datasets/door15_rel_vol_regime.parquet"
    assert meta["supporting_dataset"] == "shared/datasets/door08_tabpfn4_thinking.parquet"

    rounds = metrics["rounds"]
    assert [r["round_id"] for r in rounds] == ["R0", "R1", "R2", "R3", "R4"]
    assert len(report["rounds"]) == 5
    for rnd in rounds:
        for split_name in ("validation", "test"):
            m = rnd[split_name]
            for key in ("roc_auc", "pr_auc", "brier", "log_loss", "ece", "brier_climatology"):
                assert 0.0 <= m[key] <= 1.0, (rnd["round_id"], split_name, key)
            assert m["brier_skill_score"] <= 1.0
            assert m["brier_skill_score"] == pytest.approx(
                1.0 - m["brier"] / m["brier_climatology"], abs=1e-5
            )
            assert m["n"] == (625 if split_name == "validation" else 624)

    # OOS gate replay: strict validation Brier + PR-AUC improvement, champion bookkeeping.
    champion = None
    for rnd in rounds:
        gate = rnd["gate"]
        assert gate["rule"] == ap.GATE_RULE
        if rnd["round_id"] == "R0":
            assert gate["seed_champion"] is True and gate["passed"] is True
            champion = "R0"
        else:
            assert gate["compared_to"] == champion
            expected_pass = bool(gate["brier_delta"] < 0.0 and gate["pr_auc_delta"] > 0.0)
            assert gate["passed"] is expected_pass
            if expected_pass:
                champion = rnd["round_id"]
            assert gate["champion_after"] == champion
        assert rnd["becomes_champion"] is (gate["champion_after"] == rnd["round_id"])
    assert metrics["champion_round"] == champion
    assert report["champion_round"] == champion
    assert metrics["champion_test"] == next(r for r in rounds if r["round_id"] == champion)["test"]
    assert sum(1 for r in rounds if r["gate"]["passed"]) >= 2
    assert any(not r["gate"]["passed"] for r in rounds if r["round_id"] != "R0")

    # Ablation: native NaN vs median imputation on identical engineered features.
    ablation = metrics["ablation_native_nan_vs_imputation"]
    assert ablation["native_nan"]["validation"] == rounds[3]["validation"]
    assert ablation["median_imputation"]["validation"] == rounds[2]["validation"]
    assert ablation["native_nan_wins_validation_brier"] is bool(
        ablation["native_nan"]["validation"]["brier"] < ablation["median_imputation"]["validation"]["brier"]
    )
    assert ablation["native_nan_wins_validation_pr_auc"] is bool(
        ablation["native_nan"]["validation"]["pr_auc"] > ablation["median_imputation"]["validation"]["pr_auc"]
    )
    assert rounds[2]["feature_count"] == rounds[3]["feature_count"] == 26

    # R4 Caruana greedy forward ensemble selection ledger.
    r4 = rounds[4]
    assert r4["engine"] == "caruana_greedy_ensemble"
    assert r4["ensemble_method"] == "caruana_greedy_forward_with_replacement"
    assert r4["selection_split"] == "validation" and r4["n_iterations"] == 20
    assert r4["with_replacement"] is True
    candidates = set(r4["candidate_members"])
    assert {
        "tabpfn4_raw_native",
        "tabpfn4_domain_imputed",
        "tabpfn4_domain_native",
        "logistic_raw",
        "lightgbm_domain_native",
        "logistic_domain_imputed",
    }.issubset(candidates)
    weights = r4["weights"]
    assert set(weights) == candidates
    assert sum(weights.values()) == pytest.approx(1.0, abs=1e-5)
    assert sum(r4["selection_counts"].values()) == 20
    assert len(r4["selection_trace"]) == 20
    assert report["ensemble_selection"]["weights"] == weights
    assert metrics["ensemble_selection"]["n_iterations"] == 20

    # Supporting Door 08 native-NaN benchmark really uses the second dataset.
    d08 = metrics["supporting_benchmarks"]["door08_nan_ablation"]
    assert d08["rows"] == 4344 and d08["features"] == 26
    contract = {
        feature
        for feature, fraction in reference["door08_tabpfn4_thinking"]["missing_fraction_by_feature"].items()
        if fraction >= 0.999
    }
    assert len(contract) == 12
    assert contract.issubset(set(d08["native_nan_features_fully_missing"]))
    assert d08["metrics_engine"] == "tabpfn4_offline_surrogate"
    for group in ("native_nan", "median_imputation_with_indicators"):
        for split_name in ("validation", "test"):
            for key in ("roc_auc", "pr_auc", "brier", "brier_skill_score", "log_loss"):
                assert key in d08[group][split_name]

    # JSON contract: no NaN/Infinity tokens, data gate passed.
    assert metrics["data_gate"]["status"] == "passed"
    for path in (offline_run["metrics_path"], offline_run["report_path"]):
        text = path.read_text(encoding="utf-8")
        json.loads(text, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def test_latest_signal_and_decision_rule(offline_run):
    metrics = offline_run["metrics"]
    signal = metrics["latest_signal"]
    assert signal["as_of_utc"] == "2026-09-18T16:00:00+00:00"
    assert signal["source"] == "shared/datasets/door15_rel_vol_regime.parquet"
    assert signal["champion_round"] == metrics["champion_round"]
    assert 0.0 <= signal["regime_probability"] <= 1.0
    assert 0.0 <= signal["decision_threshold"] <= 1.0
    expected_label = (
        "ELEVATED VOL EXPANSION RISK"
        if signal["regime_probability"] >= signal["decision_threshold"]
        else "CALM / NO EXPANSION SIGNAL"
    )
    assert signal["regime_label"] == expected_label
    assert len(signal["drivers"]) == 5
    allowed = set(metrics["meta"]["domain_features"]) | set(
        ap.load_reference()["door15_rel_vol_regime"]["features"]
    )
    for driver in signal["drivers"]:
        assert driver["feature"] in allowed
        assert -1.0 <= driver["spearman_rho"] <= 1.0
    order = [abs(d["spearman_rho"]) for d in signal["drivers"]]
    assert order == sorted(order, reverse=True)


def test_cli_offline_demo_subprocess_under_15s(tmp_path):
    started = time.perf_counter()
    proc = subprocess.run(
        [
            sys.executable,
            str(DOOR_DIR / "src" / "autofit_pipeline.py"),
            "--offline-demo",
            "--out-dir",
            str(tmp_path),
            "--quiet",
        ],
        cwd=str(DOOR_DIR),
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - started
    assert proc.returncode == 0, proc.stderr
    assert elapsed < 15.0, elapsed
    assert (tmp_path / "metrics.json").is_file()
    assert (tmp_path / "autofit_session_report.json").is_file()


def test_cli_fail_closed_on_bad_input(tmp_path, datasets):
    bad = datasets[0].copy()
    bad.loc[bad.index[:100], "vix"] = np.nan
    bad_path = tmp_path / "bad_door15.parquet"
    bad.to_parquet(bad_path, index=False)
    out_dir = tmp_path / "out"
    rc = ap.main(
        ["--offline-demo", "--out-dir", str(out_dir), "--door15", str(bad_path), "--quiet"]
    )
    assert rc == 3
    assert not (out_dir / "metrics.json").exists()


def test_offline_demo_does_not_overwrite_live_metrics(tmp_path):
    out = tmp_path / "results"
    out.mkdir()
    live_payload = {
        "meta": {"execution_mode": "live", "live_tabpfn_used": True},
        "sentinel": "preserve-live-artifact",
    }
    (out / "metrics.json").write_text(json.dumps(live_payload), encoding="utf-8")
    before = (out / "metrics.json").read_text(encoding="utf-8")
    rc = ap.main(["--offline-demo", "--out-dir", str(out), "--quiet"])
    assert rc == 0
    assert (out / "metrics.json").read_text(encoding="utf-8") == before
    offline = json.loads((out / "metrics_offline_demo.json").read_text(encoding="utf-8"))
    assert offline["meta"]["execution_mode"] == "offline-demo"
    assert offline["meta"]["live_tabpfn_used"] is False
    assert offline["meta"]["output_files"]["live_metrics_preserved"] is True
    assert (out / "autofit_session_report_offline_demo.json").is_file()


# ---------------------------------------------------------------------------
# Dual-mode adapter / live path
# ---------------------------------------------------------------------------


class _FakeLiveBackend:
    last_kwargs: dict = {}

    def __init__(self, model_path=None, random_state=None):
        self.model_path = model_path
        self.random_state = random_state
        self.fitted_rows = 0
        type(self).last_kwargs = {"model_path": model_path, "random_state": random_state}

    def fit(self, X, y):
        self.fitted_rows = len(y)
        return self

    def predict_proba(self, X):
        n = len(X)
        return np.column_stack([np.full(n, 0.3), np.full(n, 0.7)])


def test_live_adapter_uses_backend_when_available(monkeypatch):
    monkeypatch.setattr(ma, "load_live_tabpfn_class", lambda: _FakeLiveBackend)
    model = ma.make_tabpfn4("live", seed=7)
    assert isinstance(model, ma.LiveTabPFN4Classifier)
    assert model.model_path == "v4_default"
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    model.fit(X, [0, 1, 0])
    assert _FakeLiveBackend.last_kwargs == {"model_path": "v4_default", "random_state": 7}
    proba = ma.predict_positive_proba(model, X)
    assert proba.shape == (3,)
    assert np.allclose(proba, 0.7)
    assert model.backend == __name__
    assert model.seed == 7


def test_live_loader_fails_closed_without_credentials(monkeypatch, tmp_path):
    monkeypatch.setattr(ma, "ENV_PATH", tmp_path / "absent-env-file")
    monkeypatch.delenv("TABPFN_TOKEN", raising=False)
    monkeypatch.delenv("TABPFN_API_KEY", raising=False)
    with pytest.raises(ma.LiveTabPFNUnavailable):
        ma.load_live_tabpfn_class()


def test_env_credentials_loader_reads_dotenv_without_logging(monkeypatch, tmp_path):
    import os

    env_file = tmp_path / "test.env"
    lines = [
        "TABPFN_TOKEN" + chr(61) + "unit-fixture-value",
        "KC_LOG_LEVEL" + chr(61) + "INFO",
    ]
    env_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(ma, "ENV_PATH", env_file)
    monkeypatch.delenv("TABPFN_TOKEN", raising=False)
    monkeypatch.delenv("TABPFN_API_KEY", raising=False)
    try:
        loaded = ma.load_env_credentials()
        assert loaded == "unit-fixture-value"
    finally:
        os.environ.pop("TABPFN_TOKEN", None)
    monkeypatch.setattr(ma, "ENV_PATH", tmp_path / "missing.env")
    monkeypatch.setenv("TABPFN_API_KEY", "fallback-fixture")
    assert ma.load_env_credentials() == "fallback-fixture"


def test_offline_adapter_is_labelled_and_deterministic():
    X = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0, np.nan, 5.0], "b": [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]})
    y = [0, 0, 1, 1, 0, 1]
    m1 = ma.make_tabpfn4("offline-demo", seed=42).fit(X, y)
    m2 = ma.make_tabpfn4("offline-demo", seed=42).fit(X, y)
    p1 = ma.predict_positive_proba(m1, X)
    p2 = ma.predict_positive_proba(m2, X)
    assert np.allclose(p1, p2)
    assert m1.engine_name == "tabpfn4_offline_surrogate"
    assert "offline demo" in m1.display_name
    assert isinstance(ma.load_live_tabpfn_class, object)  # loader exists
    with pytest.raises(ValueError):
        ma.make_tabpfn4("invalid-mode")


def test_live_mode_fails_loud_without_backend(monkeypatch, tmp_path):
    def _raise():
        raise ma.LiveTabPFNUnavailable("no live backend available in test")

    monkeypatch.setattr(ma, "load_live_tabpfn_class", _raise)
    rc = ap.main(["--live", "--out-dir", str(tmp_path), "--quiet"])
    assert rc == 2
    assert not (tmp_path / "metrics.json").exists()


def test_live_mode_with_mocked_backend_and_live_chart(monkeypatch, tmp_path):
    monkeypatch.setattr(ma, "load_live_tabpfn_class", lambda: _FakeLiveBackend)
    out = tmp_path / "live_results"
    rc = ap.main(["--live", "--out-dir", str(out), "--quiet"])
    assert rc == 0
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    report = json.loads((out / "autofit_session_report.json").read_text(encoding="utf-8"))
    assert metrics["meta"]["execution_mode"] == "live"
    assert metrics["meta"]["live_tabpfn_used"] is True
    assert metrics["meta"]["engine_tabpfn"] == "tabpfn4_live"
    assert metrics["meta"]["live_model_path"] == "v4_default"
    assert "live" in metrics["meta"]["engine_tabpfn_display"].lower()
    assert report["meta"]["live_tabpfn_used"] is True
    assert metrics["supporting_benchmarks"]["door08_nan_ablation"]["metrics_engine"] == "tabpfn4_live"
    option, copy = pa.build_option(metrics)
    assert "Live TabPFN-4" in copy["title"]
    assert "live tabpfn-4" in copy["subtitle"].lower()
    assert "offline" not in copy["title"].lower()
    assert copy["takeaway"].endswith(".") and ". " not in copy["takeaway"]
    out_png, out_html = tmp_path / "live.png", tmp_path / "live.html"
    rc = pa.main(
        [
            "--metrics",
            str(out / "metrics.json"),
            "--out-png",
            str(out_png),
            "--out-html",
            str(out_html),
            "--quiet",
        ]
    )
    assert rc == 0
    html = out_html.read_text(encoding="utf-8")
    assert "LIVE TABPFN-4" in html.upper()
    assert out_png.is_file()


# ---------------------------------------------------------------------------
# Telegram briefing dispatcher (dry-run, hash, no network)
# ---------------------------------------------------------------------------


def test_dry_run_briefing_is_deterministic_and_offline(offline_run, monkeypatch, capsys):
    metrics = offline_run["metrics"]
    p1 = td.build_briefing_payload(metrics)
    p2 = td.build_briefing_payload(metrics)
    assert p1 == p2
    assert len(p1["audit_sha256"]) == 64
    assert p1["audit_sha256"] == td.compute_audit_sha256(p1)
    assert p1["execution_mode"] == "offline-demo" and p1["live_tabpfn_used"] is False
    assert p1["champion_round"] == metrics["champion_round"]
    assert len(p1["top_feature_drivers"]) == 5

    text1 = td.render_briefing_text(p1, dry_run=True)
    text2 = td.render_briefing_text(p2, dry_run=True)
    assert text1 == text2
    assert text1.startswith("[DRY-RUN] KRUPP CAPITAL · INSTITUTIONAL PRE-MARKET BRIEFING")
    assert text1.count("[DRY-RUN]") >= 2
    assert "offline-demo" in text1 and "Live TabPFN-4 used: no" in text1
    assert "Audit SHA-256: " + p1["audit_sha256"] in text1
    for driver in p1["top_feature_drivers"]:
        assert driver["feature"] in text1

    # Changing the payload changes the audit hash.
    mutated = dict(p1)
    mutated["regime_probability"] = round(float(p1["regime_probability"]) + 0.1, 6)
    assert td.compute_audit_sha256(mutated) != p1["audit_sha256"]

    def _forbidden_network(*args, **kwargs):
        raise AssertionError("dry-run must never touch the network")

    monkeypatch.setattr(td.urllib.request, "urlopen", _forbidden_network)
    rc = td.main(["--dry-run", "--metrics", str(offline_run["metrics_path"])])
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("[DRY-RUN] KRUPP CAPITAL")
    assert p1["audit_sha256"] in captured.out
    assert "[DRY-RUN]" in captured.err or captured.err == "" or "No network call" in captured.out


def test_send_requires_env_credentials_and_does_not_leak(offline_run, monkeypatch, capsys):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    rc = td.main(["--send", "--metrics", str(offline_run["metrics_path"])])
    assert rc == 2
    captured = capsys.readouterr()
    assert "TELEGRAM_BOT_TOKEN" in captured.err and "TELEGRAM_CHAT_ID" in captured.err
    assert "nothing was sent" in captured.err.lower()


def test_dispatch_send_with_mock_transport(offline_run, monkeypatch):
    captured = {}

    class _FakeResponse:
        status = 200

        def read(self):
            return b'{"ok": true, "result": {"message_id": 1}}'

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    def _fake_urlopen(request, timeout=10.0):
        captured["url"] = request.full_url
        captured["data"] = json.loads(request.data.decode("utf-8"))
        return _FakeResponse()

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "unit-test-placeholder")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "unit-test-chat")
    monkeypatch.setattr(td.urllib.request, "urlopen", _fake_urlopen)
    payload = td.build_briefing_payload(offline_run["metrics"])
    text = td.render_briefing_text(payload, dry_run=False)
    result = td.dispatch_telegram(text)
    assert result == {"http_status": 200, "ok": True}
    assert captured["url"].startswith("https://api.telegram.org/bot")
    assert captured["data"]["chat_id"] == "unit-test-chat"
    assert payload["audit_sha256"] in captured["data"]["text"]


# ---------------------------------------------------------------------------
# KC ECharts chart
# ---------------------------------------------------------------------------


def test_chart_contract_and_renderer_outputs(offline_run, tmp_path):
    out_png = tmp_path / "autofit_progression.png"
    out_html = tmp_path / "autofit_progression.html"
    rc = pa.main(
        [
            "--metrics",
            str(offline_run["metrics_path"]),
            "--out-png",
            str(out_png),
            "--out-html",
            str(out_html),
            "--quiet",
        ]
    )
    assert rc == 0
    data = out_png.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", data[16:24])
    assert (width, height) == (1400, 820)

    html = out_html.read_text(encoding="utf-8")
    assert "KRUPP CAPITAL · ADVENT OF TABPFN-4" in html
    assert "rgba(6,12,17,0.95)" in html
    assert "border-top: 1px solid var(--kc-border)" in html
    assert 'class="kc-legend-item"' in html
    assert html.count('class="kc-legend-item"') == 5
    assert "OFFLINE DEMO" in html.upper()
    assert "GATE FLOOR" in html
    assert "shared/datasets/door15_rel_vol_regime.parquet" in html
    assert "4,164 rows" in html
    assert "Takeaway" in html or "TAKEAWAY" in html

    option, copy = pa.build_option(offline_run["metrics"])
    series_names = [s["name"] for s in option["series"]]
    assert series_names[:4] == ["Validation BSS", "Test BSS", "Validation ROC-AUC", "Test ROC-AUC"]
    assert len(option["yAxis"]) == 2 and option["yAxis"][1]["position"] == "right"
    marker = option["series"][-1]["markLine"]["data"][0]
    assert marker["lineStyle"]["color"] == "#d4af37" and marker["lineStyle"]["type"] == "dashed"
    assert marker["yAxis"] == pytest.approx(
        offline_run["metrics"]["rounds"][0]["validation"]["brier_skill_score"], abs=1e-4
    )
    assert "offline demo" in copy["title"].lower()
    assert copy["takeaway"].endswith(".") and ". " not in copy["takeaway"]


def test_committed_artifacts_are_live_tabpfn4():
    metrics = json.loads((DOOR_DIR / "results" / "metrics.json").read_text(encoding="utf-8"))
    report = json.loads((DOOR_DIR / "results" / "autofit_session_report.json").read_text(encoding="utf-8"))
    meta = metrics["meta"]
    assert meta["execution_mode"] == "live"
    assert meta["live_tabpfn_used"] is True
    assert meta["engine_tabpfn"] == "tabpfn4_live"
    assert meta["live_model_path"] == "v4_default"
    assert meta["engine_ensemble"] == "caruana_greedy_ensemble"
    assert metrics["supporting_benchmarks"]["door08_nan_ablation"]["metrics_engine"] == "tabpfn4_live"
    assert report["champion_round"] == metrics["champion_round"]
    r4 = next(item for item in metrics["rounds"] if item["round_id"] == "R4")
    assert r4["n_iterations"] == 20 and sum(r4["selection_counts"].values()) == 20
    option, copy = pa.build_option(metrics)
    assert "Live TabPFN-4" in copy["title"]
    assert copy["takeaway"].endswith(".") and ". " not in copy["takeaway"]
