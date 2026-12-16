"""Smoke tests for the reusable Door 22 skeleton (schema, split, leakage, live/plot)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

DOOR_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = DOOR_DIR / "src"
PREFIX = DOOR_DIR.name.replace("-", "_") + "__smoke__"


def _load(stem: str):
    path = SRC_DIR / (stem + ".py")
    spec = importlib.util.spec_from_file_location(PREFIX + stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


data_gate = _load("data_gate")
live_client = _load("live_client")
plot_template = _load("plot_template")


def _schema():
    return data_gate.DatasetSchema(
        features=("ret_1", "rv_5"),
        meta_columns=("ts_utc", "symbol"),
        target="target",
        split="split",
        time_column="ts_utc",
    )


def _frame():
    timestamps = pd.date_range("2026-01-01", periods=12, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "ts_utc": timestamps,
            "symbol": ["ES"] * 12,
            "ret_1": np.linspace(-0.02, 0.03, 12),
            "rv_5": np.linspace(0.10, 0.90, 12),
            "target": [0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0],
            "split": ["train"] * 6 + ["validation"] * 3 + ["test"] * 3,
        }
    )


def test_data_gate_passes_clean_chronological_frame():
    summary = data_gate.run_data_gate(_frame(), _schema())
    assert summary["status"] == "passed"
    assert summary["rows"] == 12
    assert summary["split_counts"] == {"train": 6, "validation": 3, "test": 3}
    assert set(summary["checks"]) >= {
        "schema_exact_columns",
        "numeric_features",
        "binary_target",
        "official_splits",
        "chronological_split",
        "leakage_feature_isolation",
    }


def test_data_gate_rejects_schema_violations():
    cases = []
    missing = _frame().drop(columns=["rv_5"])
    cases.append((missing, "missing columns"))
    extra = _frame()
    extra["unexpected_col"] = 1.0
    cases.append((extra, "unexpected columns"))
    non_numeric = _frame()
    non_numeric["ret_1"] = non_numeric["ret_1"].astype(str)
    cases.append((non_numeric, "non-numeric feature"))
    bad_target = _frame()
    bad_target.loc[0, "target"] = 2
    cases.append((bad_target, "binary"))
    nan_target = _frame()
    nan_target.loc[0, "target"] = np.nan
    cases.append((nan_target, "NaN"))
    bad_split = _frame()
    bad_split.loc[0, "split"] = "holdout"
    cases.append((bad_split, "split contract violated"))
    for frame, message in cases:
        with pytest.raises(data_gate.DataGateError, match=message):
            data_gate.run_data_gate(frame, _schema())


def test_leakage_guard_rejects_forbidden_feature_names():
    frame = _frame()
    frame["future_ret"] = frame["ret_1"]
    leaky_schema = data_gate.DatasetSchema(
        features=("ret_1", "rv_5", "future_ret"),
        meta_columns=("ts_utc", "symbol"),
        target="target",
        split="split",
        time_column="ts_utc",
    )
    with pytest.raises(data_gate.DataGateError, match="forbidden feature"):
        data_gate.run_data_gate(frame, leaky_schema)


def test_chronological_split_leakage_is_rejected():
    frame = _frame()
    frame.loc[frame["split"] == "test", "ts_utc"] = pd.date_range(
        "2025-12-01", periods=3, freq="h", tz="UTC"
    )
    with pytest.raises(data_gate.DataGateError, match="chronologic"):
        data_gate.run_data_gate(frame, _schema())


def test_grouped_row_order_split_contract():
    frame = _frame().drop(columns=["ts_utc", "symbol"]).copy()
    frame["context"] = "ES_0dte"
    frame["row_order"] = list(range(len(frame)))
    schema = data_gate.DatasetSchema(
        features=("ret_1", "rv_5"),
        meta_columns=("context", "row_order"),
        target="target",
        split="split",
        order_column="row_order",
        group_column="context",
    )
    assert data_gate.run_data_gate(frame, schema)["status"] == "passed"
    leaked = frame.copy()
    leaked.loc[6, "split"] = "test"
    with pytest.raises(data_gate.DataGateError, match="chronologic"):
        data_gate.run_data_gate(leaked, schema)


def test_manifest_contract_selection_and_real_dataset_gate():
    candidates = data_gate.candidate_datasets()
    ids = {str(item["id"]) for item in candidates}
    assert {"door01_go_big", "door08_tabpfn4_thinking", "door15_rel_vol_regime"} <= ids
    for dataset_id in ("door01_go_big", "door08_tabpfn4_thinking", "door15_rel_vol_regime"):
        schema = data_gate.contract_from_manifest(dataset_id)
        assert schema.features and schema.target == "target"
        assert schema.split == "split"
    for dataset_id in ("door08_tabpfn4_thinking", "door15_rel_vol_regime"):
        summary = data_gate.validate_manifest_dataset(dataset_id)
        assert summary["status"] == "passed"
        assert summary["dataset_id"] == dataset_id
    assert data_gate.main(["--list-candidates"]) == 0


def test_live_mode_fails_closed_without_tabpfn_token(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("TABPFN_DISABLE_DOTENV", "1")
    monkeypatch.delenv("TABPFN_TOKEN", raising=False)
    with pytest.raises(live_client.LiveTabPFNUnavailable):
        live_client.require_live_token()
    with pytest.raises(live_client.LiveTabPFNUnavailable):
        live_client.build_live_classifier()
    rc = live_client.main(["--live", "--out-dir", str(tmp_path)])
    assert rc == 2
    captured = capsys.readouterr()
    assert "TABPFN_TOKEN" in captured.err
    assert list(tmp_path.iterdir()) == []


def test_offline_demo_never_overwrites_live_artifacts(tmp_path, capsys):
    metrics = tmp_path / "metrics.json"
    cache = tmp_path / "live_cache.npz"
    timing = tmp_path / "timing.json"
    metrics.write_text('{"live": true}\n', encoding="utf-8")
    cache.write_bytes(b"live-cache")
    timing.write_text('{"elapsed_seconds": 1.0}\n', encoding="utf-8")

    assert live_client.resolve_metrics_path(tmp_path, "offline_demo").name == "metrics_offline_demo.json"
    assert live_client.resolve_metrics_path(tmp_path, "live").name == "metrics.json"
    out = live_client.write_metrics(tmp_path, {"execution_mode": "offline_demo"}, mode="offline_demo")
    assert out.name == "metrics_offline_demo.json" and out.is_file()
    assert metrics.read_text(encoding="utf-8") == '{"live": true}\n'
    assert cache.read_bytes() == b"live-cache"
    assert timing.read_text(encoding="utf-8") == '{"elapsed_seconds": 1.0}\n'

    with pytest.raises(ValueError):
        live_client.write_timing(tmp_path, {"elapsed_seconds": 2.0}, mode="offline_demo")
    with pytest.raises(ValueError):
        live_client.write_live_cache(tmp_path, {"proba": np.zeros(1)}, mode="offline_demo")
    assert timing.read_text(encoding="utf-8") == '{"elapsed_seconds": 1.0}\n'
    assert cache.read_bytes() == b"live-cache"

    rc = live_client.main(["--offline-demo", "--out-dir", str(tmp_path)])
    assert rc == 0
    status = json.loads(capsys.readouterr().out)
    assert status["mode"] == "offline_demo"
    assert status["offline_surrogate"] is True
    assert status["skeleton_smoke_only"] is True
    assert status["metrics_path"].endswith("metrics_offline_demo.json")
    offline = json.loads((tmp_path / "metrics_offline_demo.json").read_text(encoding="utf-8"))
    assert offline["meta"]["execution_mode"] == "offline_demo"
    assert offline["meta"]["live_tabpfn_used"] is False
    assert offline["meta"]["skeleton_smoke_only"] is True
    assert offline["smoke"]["n_scored_rows"] == 12
    assert metrics.read_text(encoding="utf-8") == '{"live": true}\n'
    assert cache.read_bytes() == b"live-cache"
    assert timing.read_text(encoding="utf-8") == '{"elapsed_seconds": 1.0}\n'


def test_offline_surrogate_is_deterministic_and_labelled():
    rng = np.random.default_rng(0)
    features = pd.DataFrame({"f1": rng.normal(size=80), "f2": rng.normal(size=80)})
    labels = (features["f1"] + 0.5 * features["f2"] > 0).astype(int)
    first = live_client.OfflineDemoSurrogate(seed=42).fit(features, labels)
    second = live_client.OfflineDemoSurrogate(seed=42).fit(features, labels)
    np.testing.assert_allclose(
        first.predict_positive_proba(features), second.predict_positive_proba(features)
    )
    assert first.offline_surrogate is True
    assert "offline" in first.display_name.lower()


def test_live_cache_and_timing_roundtrip(tmp_path):
    written = live_client.write_live_cache(
        tmp_path, {"pred": np.array([0.2, 0.8])}, {"backend": "test"}
    )
    assert written["npz"].name == "live_cache.npz"
    assert written["meta"].name == "live_cache_meta.json"
    arrays, meta = live_client.load_live_cache(tmp_path)
    np.testing.assert_allclose(arrays["pred"], [0.2, 0.8])
    assert meta["backend"] == "test"
    timing_path = live_client.write_timing(tmp_path, {"elapsed_seconds": 1.25})
    assert timing_path.name == "timing.json"
    assert json.loads(timing_path.read_text(encoding="utf-8"))["elapsed_seconds"] == 1.25


def test_live_runner_uses_injected_client_without_network():
    class FakeClassifier:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.fitted = False

        def fit(self, X, y):
            self.fitted = True
            return self

        def predict_proba(self, X):
            return np.column_stack([np.full(len(X), 0.4), np.full(len(X), 0.6)])

    runner = live_client.LiveTabPFN4Runner(
        seed=7,
        credential_loader=lambda: "test-placeholder",
        client_factory=FakeClassifier,
    )
    features = np.zeros((4, 2))
    labels = np.array([0, 1, 0, 1])
    runner.fit(features, labels)
    assert runner.backend == "injected_client:v4_default"
    assert runner.model.kwargs == {"model_path": "v4_default", "random_state": 7}
    np.testing.assert_allclose(runner.predict_positive_proba(features), 0.6)


def test_plot_template_renders_kc_card_html_only(tmp_path):
    result = plot_template.render_template_chart(
        out_dir=tmp_path,
        title="Door %d · skeleton smoke chart" % data_gate.DOOR_NUMBER,
        subtitle="template contract check",
        takeaway="This smoke-test card verifies the shared KC renderer wiring.",
        rows=12,
        metric="smoke metric (test)",
        baseline_label="Naive baseline",
        baseline_value=0.50,
        tabpfn_label="TabPFN-4",
        tabpfn_value=0.55,
        y_axis_name="Score",
        threshold=0.50,
        threshold_label="BASELINE 0.50",
        html_only=True,
    )
    assert result["png_path"] is None
    assert (result["width_px"], result["height_px"]) == (1400, 820)
    html = (tmp_path / "benchmark.html").read_text(encoding="utf-8")
    assert "KRUPP CAPITAL · ADVENT OF TABPFN-4" in html
    assert "Naive baseline" in html and "TabPFN-4" in html
    assert "This smoke-test card verifies the shared KC renderer wiring." in html
    assert [item["name"] for item in result["legend_items"]] == [
        "Naive baseline",
        "TabPFN-4",
        "BASELINE 0.50",
    ]
