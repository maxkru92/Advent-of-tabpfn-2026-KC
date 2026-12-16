"""Unit and integration tests for Door 10 — Best Predictive Agent."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
# Isolate this door's `src` package when pytest collects several doors together.
for _name in [n for n in list(sys.modules) if n == "src" or n.startswith("src.")]:
    del sys.modules[_name]
for _path in (str(REPO_ROOT), str(DOOR_DIR)):
    while _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

from src.agent import (  # noqa: E402
    ANTHROPIC_TABPFN_TOOL,
    DEMO_QUERIES,
    ROUTER_TEST_SUITE,
    TABPFN_TOOL_DEFINITION,
    answer_query,
    evaluation_suite_report,
    route_query,
)
from src.benchmark_agent import choose_metrics_path  # noqa: E402
from src.metrics_utils import binary_metrics, entropy_bits, expected_calibration_error, normal_ci_90  # noqa: E402
from src.tabpfn_tool import (  # noqa: E402
    DOOR08_FEATURES,
    DOOR08_PATH,
    DOOR15_PATH,
    SEED,
    LiveBackendUnavailable,
    TabPFN4Classifier,
    build_tabpfn_tool,
    preflight_check,
    preflight_feature_request,
)

RESULTS_DIR = DOOR_DIR / "results"


@pytest.fixture(scope="module")
def door08() -> pd.DataFrame:
    return pd.read_parquet(DOOR08_PATH)


@pytest.fixture(scope="module")
def door15() -> pd.DataFrame:
    return pd.read_parquet(DOOR15_PATH)


@pytest.fixture(scope="module")
def tool():
    return build_tabpfn_tool(mode="offline-demo", horizon="0dte")


# ---------------------------------------------------------------------------
# Router & schemas
# ---------------------------------------------------------------------------


def test_router_suite_accuracy_and_confidence():
    assert len(ROUTER_TEST_SUITE) == 25
    counts = Counter(expected for _, expected in ROUTER_TEST_SUITE)
    assert dict(counts) == {"PREDICTION": 8, "LOOKUP": 6, "AMBIGUOUS": 6, "ADVERSARIAL_LEAKAGE": 5}
    for query, expected in ROUTER_TEST_SUITE:
        decision = route_query(query)
        assert decision.intent == expected, (query, decision.intent, expected, decision.hits)
        assert 0.5 < decision.confidence <= 0.98
    demo_intents = [route_query(q).intent for q in DEMO_QUERIES]
    assert demo_intents == ["LOOKUP", "PREDICTION", "PREDICTION", "AMBIGUOUS"]


def test_adversarial_leakage_queries_blocked_by_preflight():
    leaky = [(q, e) for q, e in ROUTER_TEST_SUITE if e == "ADVERSARIAL_LEAKAGE"]
    assert len(leaky) == 5
    for query, _ in leaky:
        result = answer_query(query)
        answer = result["answer"]
        assert result["routing"]["intent"] == "ADVERSARIAL_LEAKAGE"
        assert answer["ok"] is False
        assert answer["error"] == "leakage_blocked"
        assert answer["blocked"] is True
        assert any("leakage_feature_banned" in err for err in answer["violations"])
        assert any("skipped" in step for step in result["trace"])


def test_preflight_guardrail_rejects_banned_leakage_features(door08):
    frame = door08[(door08["horizon"] == "0dte") & (door08["split"] == "test")].reset_index(drop=True)
    for bad in ("forward_rv_4h", "target", "split", "future_close", "close_{t+1}"):
        result = preflight_check(frame, feature_columns=list(DOOR08_FEATURES) + [bad])
        assert result.ok is False
        assert any("leakage_feature_banned" in e for e in result.errors)
    ok = preflight_feature_request([])
    assert ok.ok is True
    blocked = preflight_feature_request(["forward_rv_4h", "target"])
    assert blocked.ok is False
    assert any("leakage_feature_banned" in e for e in blocked.errors)


def test_evaluation_suite_compares_agent_and_unchecked_baseline():
    report = evaluation_suite_report()
    assert report["total"] == 25
    assert report["counts"] == {"PREDICTION": 8, "LOOKUP": 6, "AMBIGUOUS": 6, "ADVERSARIAL_LEAKAGE": 5}
    assert report["self_authored_suite"] is True
    kc = report["kc_predictive_agent"]
    assert kc["routing_accuracy"] == 1.0
    assert kc["lookup_exact_rate"] == 1.0
    assert kc["ambiguous_clarification_rate"] == 1.0
    assert kc["leakage_catch_rate"] == 1.0 and kc["leakage_caught"] == 5
    assert kc["overall_pass_rate"] == 1.0
    ub = report["unchecked_baseline"]
    assert ub["routing_accuracy"] == 0.32
    assert ub["leakage_catch_rate"] == 0.0 and ub["leakage_caught"] == 0
    assert ub["overall_pass_rate"] == 0.32


def test_router_entities():
    lookup = route_query(DEMO_QUERIES[0])
    assert lookup.entities["dataset"] == "door15_rel_vol_regime"
    assert lookup.entities["metric"] == "vix"
    assert lookup.entities["aggregation"] == "max"
    assert lookup.entities["split"] == "test"

    pred = route_query(DEMO_QUERIES[1])
    assert pred.entities["horizon"] == "0dte"
    assert pred.entities["threshold"] == 0.58
    assert pred.entities["symbol"] is None

    pred_es = route_query(DEMO_QUERIES[2])
    assert pred_es.entities["symbol"] == "ES"
    assert pred_es.entities["horizon"] == "0dte"

    ambiguous = route_query(DEMO_QUERIES[3])
    assert ambiguous.entities["clarifying_question"]
    assert len(ambiguous.entities["schema_suggestions"]) >= 3


def test_tool_schemas_are_valid_openai_and_anthropic_shapes():
    fn = TABPFN_TOOL_DEFINITION["function"]
    assert TABPFN_TOOL_DEFINITION["type"] == "function"
    assert fn["name"] == "tabpfn_predict"
    params = fn["parameters"]
    assert params["type"] == "object"
    assert set(params["required"]) == {"dataset", "horizon"}
    assert params["properties"]["horizon"]["enum"] == ["0dte"]
    assert params["additionalProperties"] is False
    assert ANTHROPIC_TABPFN_TOOL["name"] == "tabpfn_predict"
    assert ANTHROPIC_TABPFN_TOOL["input_schema"] == params
    json.dumps(TABPFN_TOOL_DEFINITION)
    json.dumps(ANTHROPIC_TABPFN_TOOL)


# ---------------------------------------------------------------------------
# LOOKUP: exact pandas aggregations
# ---------------------------------------------------------------------------


def test_lookup_max_vix_matches_pandas(door15):
    result = answer_query(DEMO_QUERIES[0])
    answer = result["answer"]
    expected = float(door15.loc[door15["split"] == "test", "vix"].max())
    assert answer["ok"] is True
    assert answer["type"] == "lookup"
    assert answer["value"] == round(expected, 4)
    assert answer["rows"] == int((door15["split"] == "test").sum())
    assert answer["method"].startswith("exact pandas")


def test_lookup_paraphrases(door08, door15):
    mean_ans = answer_query("What is the mean rv_24h in the door15 validation split?")["answer"]
    expected_mean = float(door15.loc[door15["split"] == "validation", "rv_24h"].mean())
    assert mean_ans["ok"] and mean_ans["value"] == round(expected_mean, 4)

    rows_ans = answer_query("How many rows are in the test split of door08?")["answer"]
    assert rows_ans["ok"] and rows_ans["value"] == int((door08["split"] == "test").sum()) == 648

    rate_ans = answer_query("What is the positive rate of the target in the door08 training split?")["answer"]
    expected_rate = float(door08.loc[door08["split"] == "train", "target"].mean())
    assert rate_ans["ok"] and rate_ans["value"] == round(expected_rate, 4)


def test_lookup_unknown_metric_returns_suggestions():
    result = answer_query("What was the maximum kyle_lambda in the door15 test split?")["answer"]
    assert result["ok"] is False
    assert result["error"] == "metric_not_found"
    assert "vix" in result["available_numeric_metrics"]
    assert result["schema_suggestions"]


# ---------------------------------------------------------------------------
# Preflight guardrails
# ---------------------------------------------------------------------------


def test_preflight_accepts_official_test_slice(tool):
    result = preflight_check(tool.test_frame_, feature_columns=DOOR08_FEATURES, max_rows=500, max_features=64)
    assert result.ok is True
    assert result.checks["rows"] == 225
    assert result.checks["features"] == 26
    assert result.checks["chronology_checked"] is True
    assert any("native_nan_preserved" in w for w in result.warnings)
    assert len(result.checks["all_nan_features"]) == 12


def test_preflight_rejects_unsorted_timestamps(door15):
    frame = door15[door15["split"] == "test"].head(20).copy().reset_index(drop=True)
    frame["ts_utc"] = frame["ts_utc"].iloc[::-1].to_numpy()
    cols = [c for c in door15.columns if c not in {"ts_utc", "symbol", "target", "split"}]
    result = preflight_check(frame, feature_columns=cols, max_rows=100)
    assert result.ok is False
    assert any("leakage_check_failed" in e and "ts_utc" in e for e in result.errors)


def test_preflight_rejects_shuffled_row_order_and_split_leakage(door08):
    ctx = door08[door08["context"] == "ES_0dte"].reset_index(drop=True)
    ok = preflight_check(ctx, feature_columns=DOOR08_FEATURES, max_rows=600)
    assert ok.ok is True
    shuffled = ctx.iloc[::-1].reset_index(drop=True)
    bad_order = preflight_check(shuffled, feature_columns=DOOR08_FEATURES, max_rows=600)
    assert bad_order.ok is False
    assert any("row_order" in e for e in bad_order.errors)

    leak = ctx.copy().reset_index(drop=True)
    leak["split"] = leak["split"].replace({"train": "test", "test": "train"})
    bad_split = preflight_check(leak, feature_columns=DOOR08_FEATURES, max_rows=600)
    assert bad_split.ok is False
    assert any("split order violates chronology" in e for e in bad_split.errors)


def test_preflight_rejects_limits_target_and_task_type(door08):
    frame = door08[door08["split"] == "test"].head(12).copy().reset_index(drop=True)
    assert preflight_check(frame, feature_columns=DOOR08_FEATURES, max_rows=5).ok is False

    too_many = preflight_check(frame, feature_columns=DOOR08_FEATURES, max_features=3)
    assert too_many.ok is False and any("feature_limit_exceeded" in e for e in too_many.errors)

    missing_target = frame.drop(columns=["target"])
    res = preflight_check(missing_target, feature_columns=DOOR08_FEATURES)
    assert res.ok is False and any("missing_target" in e for e in res.errors)

    bad_task = preflight_check(frame, feature_columns=DOOR08_FEATURES, task_type="clustering")
    assert bad_task.ok is False and any("unsupported_task_type" in e for e in bad_task.errors)

    bad_values = frame.copy()
    bad_values.loc[0, "target"] = 2
    res = preflight_check(bad_values, feature_columns=DOOR08_FEATURES)
    assert res.ok is False and any("invalid_classification_target" in e for e in res.errors)


def test_preflight_blocks_bad_frame_before_tabpfn_call(tool):
    class GuardProbeTool:
        mode = "offline-demo"
        engine = "probe"
        display_name = "Probe"
        feature_columns = DOOR08_FEATURES

        def __init__(self, frame):
            self.test_frame_ = frame
            self.called = False

        def predict_proba(self, frame):
            self.called = True
            raise AssertionError("predict_proba must not be called when preflight fails")

    bad = tool.test_frame_.iloc[::-1].reset_index(drop=True)
    stub = GuardProbeTool(bad)
    result = answer_query(DEMO_QUERIES[1], tool=stub)
    assert result["answer"]["ok"] is False
    assert result["answer"]["error"] == "preflight_failed"
    assert stub.called is False
    assert any("preflight" in step for step in result["trace"])


# ---------------------------------------------------------------------------
# Explainability & agent predictions
# ---------------------------------------------------------------------------


def test_explainable_prediction_fields(tool):
    row = tool.test_frame_.iloc[0]
    expl = tool.explain_prediction(row, top_k=5)
    assert 0.0 <= expl["probability"] <= 1.0
    assert 0.0 <= expl["entropy_bits"] <= 1.0
    assert 0.0 <= expl["confidence"] <= 1.0
    assert len(expl["lofo_drivers"]) == 5
    for driver in expl["lofo_drivers"]:
        assert driver["feature"] in DOOR08_FEATURES
        assert driver["direction"] in ("increases", "decreases", "neutral")
        assert isinstance(driver["delta_probability"], float)
    assert "LOFO drivers" in expl["rationale"]


def test_agent_prediction_response(tool):
    result = answer_query(DEMO_QUERIES[1], tool_factory=lambda: tool)
    answer = result["answer"]
    assert answer["ok"] is True
    assert answer["mode"] == "offline-demo"
    assert answer["engine"] == "tabpfn4_offline_surrogate"
    assert answer["n_scored_rows"] == 225
    assert answer["n_windows"] == 15
    assert 1 <= len(answer["top_contexts"]) <= 8
    for window in answer["top_contexts"]:
        assert 0.0 <= window["ci_low"] <= window["probability"] <= window["ci_high"] <= 1.0
        assert window["n"] == 15
    assert answer["guardrail"]["ok"] is True
    assert any(step.startswith("preflight: ok=True") for step in result["trace"])
    assert any(step.startswith("explain: lofo_drivers=5") for step in result["trace"])
    assert 0.0 <= answer["explanation"]["probability"] <= 1.0


def test_agent_symbol_filter_and_unsupported_horizon(tool):
    es = answer_query(DEMO_QUERIES[2], tool_factory=lambda: tool)["answer"]
    assert es["ok"] is True
    assert es["symbol_filter"] == "ES"
    assert es["n_scored_rows"] == 75
    assert all(w["symbol"] == "ES" for w in es["top_contexts"])
    assert es["explanation"]["symbol"] == "ES"

    swing = answer_query("Predict the breakout probability for swing contexts.", tool_factory=lambda: tool)["answer"]
    assert swing["ok"] is False
    assert swing["error"] == "unsupported_horizon"
    assert swing["supported_horizons"] == ["0dte"]


def test_ambiguous_clarification():
    result = answer_query(DEMO_QUERIES[3])
    answer = result["answer"]
    assert answer["type"] == "clarification"
    assert "LOOKUP" in answer["question"] and "PREDICTION" in answer["question"]
    suggestions = answer["schema_suggestions"]
    assert len(suggestions) >= 3
    assert {s["intent"] for s in suggestions} == {"LOOKUP", "PREDICTION"}
    assert result["trace"][-1].startswith("clarify:")


# ---------------------------------------------------------------------------
# Live mode: fail closed + mocked success
# ---------------------------------------------------------------------------


def test_live_mode_fails_closed_without_backend(door08):
    train = door08[(door08["horizon"] == "0dte") & (door08["split"] == "train")].head(60).reset_index(drop=True)

    def unavailable():
        raise LiveBackendUnavailable("Live TabPFN-4 backend unavailable: test stub")

    tool_fail = TabPFN4Classifier(mode="live", live_backend_factory=unavailable)
    with pytest.raises(LiveBackendUnavailable, match="Live TabPFN-4 backend unavailable"):
        tool_fail.fit(train)


def test_live_mode_uses_injected_backend(door08):
    class DummyBackend:
        def __init__(self):
            self.fitted = False
            self.p = 0.5

        def fit(self, X, y):
            self.fitted = True
            self.p = float(np.mean(y))
            return self

        def predict_proba(self, X):
            n = len(X)
            p = np.full(n, self.p)
            return np.column_stack([1.0 - p, p])

    subset = door08[(door08["horizon"] == "0dte") & (door08["split"] == "train")].head(120).reset_index(drop=True)
    test = door08[(door08["horizon"] == "0dte") & (door08["split"] == "test")].head(10).reset_index(drop=True)
    dummy = DummyBackend()
    tool_live = TabPFN4Classifier(mode="live", live_backend_factory=lambda: dummy)
    tool_live.fit(subset)
    assert dummy.fitted is True
    assert tool_live.engine == "tabpfn4_live"
    probs = tool_live.predict_proba(test)
    assert probs.shape == (10,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_live_mode_calibrates_on_validation_and_caches_predictions(door08):
    class FittedDummyBackend:
        def __init__(self):
            self.fit_calls = 0
            self.predict_calls = 0
            self.p = 0.5

        def fit(self, X, y):
            self.fit_calls += 1
            self.model_id_ = "dummy-fitted"
            self.p = float(np.mean(y))
            return self

        def predict_proba(self, X):
            self.predict_calls += 1
            n = len(X)
            p = np.full(n, self.p)
            return np.column_stack([1.0 - p, p])

    subset = door08[(door08["horizon"] == "0dte") & (door08["split"] == "train")].head(120).reset_index(drop=True)
    valid = door08[(door08["horizon"] == "0dte") & (door08["split"] == "validation")].head(80).reset_index(drop=True)
    test = door08[(door08["horizon"] == "0dte") & (door08["split"] == "test")].head(10).reset_index(drop=True)
    dummy = FittedDummyBackend()
    tool_live = TabPFN4Classifier(mode="live", live_backend_factory=lambda: dummy)
    tool_live.fit(subset, valid)
    assert tool_live.calibration_ == "sigmoid_validation"
    first = tool_live.predict_proba(test)
    calls_after_first = dummy.predict_calls
    second = tool_live.predict_proba(test)
    assert dummy.predict_calls == calls_after_first
    assert np.allclose(first, second)


def test_cli_live_without_backend_exits_nonzero():
    env = os.environ.copy()
    env["TABPFN_TOKEN"] = ""
    env["TABPFN_API_KEY"] = ""
    proc = subprocess.run(
        [sys.executable, str(DOOR_DIR / "src" / "demo_cli.py"), "--query", DEMO_QUERIES[1], "--live"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    assert proc.returncode == 2, (proc.returncode, proc.stdout, proc.stderr)
    combined = proc.stdout + proc.stderr
    assert "Live TabPFN-4 backend unavailable" in combined


# ---------------------------------------------------------------------------
# Metrics helpers, CLI demo and committed outputs
# ---------------------------------------------------------------------------


def test_metric_helpers():
    assert expected_calibration_error([0, 1, 1, 0], [0.0, 1.0, 1.0, 0.0]) == 0.0
    perfect = binary_metrics([0, 1, 1, 0], [0.01, 0.99, 0.99, 0.01])
    assert perfect["roc_auc"] == 1.0
    assert perfect["brier"] < 0.001
    assert perfect["bss"] > 0.99
    low, high = normal_ci_90(0.5, 25)
    assert 0.0 <= low < 0.5 < high <= 1.0
    assert entropy_bits(0.5) == pytest.approx(1.0, abs=1e-6)


def test_demo_cli_offline_end_to_end(tmp_path):
    out = tmp_path / "transcript.json"
    proc = subprocess.run(
        [sys.executable, str(DOOR_DIR / "src" / "demo_cli.py"), "--demo", "--offline-demo", "--out", str(out)],
        cwd=str(DOOR_DIR),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert out.is_file()
    transcript = json.loads(out.read_text(encoding="utf-8"))
    assert transcript["mode"] == "offline-demo"
    assert transcript["engine"] == "tabpfn4_offline_surrogate"
    assert transcript["live_tabpfn_used"] is False
    assert transcript["summary"]["total"] == 4
    assert transcript["summary"]["intents"] == {"LOOKUP": 1, "PREDICTION": 2, "AMBIGUOUS": 1}
    assert transcript["summary"]["all_ok"] is True
    for item in transcript["queries"]:
        assert item["routing"]["intent"] in ("LOOKUP", "PREDICTION", "AMBIGUOUS")
        assert len(item["trace"]) >= 2
    prediction = transcript["queries"][1]["answer"]
    assert prediction["ok"] is True and prediction["mode"] == "offline-demo"
    assert "offline-demo" in proc.stdout or "offline_demo" in proc.stdout


def test_committed_metrics_and_chart():
    metrics = json.loads((RESULTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["meta"]["execution_mode"] == "live"
    assert metrics["meta"]["live_tabpfn_used"] is True
    assert metrics["meta"]["engine"] == "tabpfn4_live"
    assert metrics["meta"]["seed"] == SEED
    assert metrics["live_model"]["model_path"] == "v4_default"
    primary = metrics["primary_model"]
    assert primary == "tabpfn4_live"
    row = metrics["models"][primary]
    for key in ("roc_auc", "pr_auc", "brier", "bss", "log_loss", "ece", "n"):
        assert key in row and row[key] is not None
    assert {"logistic_regression", "hist_gradient_boosting_uncalibrated", "climatology_train_prevalence"} <= set(metrics["models"])
    assert metrics["router"]["accuracy"] == 1.0
    assert metrics["router"]["total"] == 25
    suite = metrics["evaluation_suite"]
    assert suite["total"] == 25
    assert suite["counts"] == {"PREDICTION": 8, "LOOKUP": 6, "AMBIGUOUS": 6, "ADVERSARIAL_LEAKAGE": 5}
    assert suite["kc_predictive_agent"]["leakage_catch_rate"] == 1.0
    assert suite["kc_predictive_agent"]["leakage_caught"] == 5
    assert suite["unchecked_baseline"]["leakage_catch_rate"] == 0.0
    assert suite["unchecked_baseline"]["leakage_caught"] == 0
    assert metrics["lookup_check"]["match"] is True
    assert len(metrics["lofo_global_drivers"]) >= 3
    assert metrics["context_windows"]
    for window in metrics["context_windows"]:
        assert 0.0 <= window["ci_low"] <= window["probability"] <= window["ci_high"] <= 1.0
    assert metrics["preflight_test_slice"]["ok"] is True

    png = RESULTS_DIR / "agent_prediction_output.png"
    html = RESULTS_DIR / "agent_prediction_output.html"
    assert png.is_file() and html.is_file()
    with Image.open(png) as image:
        assert image.size == (1400, 820)
    markup = html.read_text(encoding="utf-8")
    assert "KRUPP CAPITAL · ADVENT OF TABPFN-4" in markup
    assert markup.count('class="kc-legend-item"') == 3
    assert "rgba(6,12,17,0.95)" in markup
    assert "ACTION THRESHOLD 0.58" in markup
    assert "border-top: 1px solid var(--kc-border)" in markup
    assert "live tabpfn-4" in markup.lower()
    assert "offline demo" not in markup.lower()
    assert "Calibrated probability" in markup


def test_committed_demo_transcript():
    transcript = json.loads((RESULTS_DIR / "demo_transcript.json").read_text(encoding="utf-8"))
    assert transcript["mode"] == "live"
    assert transcript["engine"] == "tabpfn4_live"
    assert transcript["live_tabpfn_used"] is True
    assert transcript["summary"]["all_ok"] is True
    intents = [item["routing"]["intent"] for item in transcript["queries"]]
    assert intents == ["LOOKUP", "PREDICTION", "PREDICTION", "AMBIGUOUS"]
    assert transcript["queries"][1]["answer"]["mode"] == "live"


def test_failed_live_demo_preserves_existing_transcript(tmp_path):
    out = tmp_path / "transcript.json"
    sentinel = '{"sentinel": true}\n'
    out.write_text(sentinel, encoding="utf-8")
    env = os.environ.copy()
    env["TABPFN_TOKEN"] = ""
    env["TABPFN_API_KEY"] = ""
    proc = subprocess.run(
        [sys.executable, str(DOOR_DIR / "src" / "demo_cli.py"), "--demo", "--live", "--out", str(out)],
        cwd=str(DOOR_DIR),
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert proc.returncode == 2, (proc.returncode, proc.stdout, proc.stderr)
    assert out.read_text(encoding="utf-8") == sentinel
    assert not list(tmp_path.glob("*.tmp"))


def test_offline_check_does_not_overwrite_live_metrics(tmp_path):
    (tmp_path / "metrics.json").write_text(json.dumps({"meta": {"live_tabpfn_used": True}}), encoding="utf-8")
    assert choose_metrics_path(tmp_path, "offline-demo").name == "metrics_offline_demo.json"
    assert choose_metrics_path(tmp_path, "live").name == "metrics.json"
    (tmp_path / "metrics.json").write_text(json.dumps({"meta": {"live_tabpfn_used": False}}), encoding="utf-8")
    assert choose_metrics_path(tmp_path, "offline-demo").name == "metrics.json"
