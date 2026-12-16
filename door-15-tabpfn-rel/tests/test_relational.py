"""Unit tests for Door 15 relational schema, benchmark and KC chart."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
SRC_DIR = DOOR_DIR / "src"
for _path in (str(SRC_DIR), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from glue_loc import count_glue_loc, count_glue_loc_source  # noqa: E402
from leaky_join import build_leaky_naive_join  # noqa: E402
from live_backends import (  # noqa: E402
    LiveModeUnavailable,
    build_tabpfn_rel_spec,
    configure_live_auth,
)
from manual_flattening import (  # noqa: E402
    MANUAL_FEATURE_NAMES,
    MANUAL_SETUP_STEPS,
    build_manual_flattened,
)
from plot_rel_results import build_chart_option, render_chart  # noqa: E402
from relational_loader import RelationalJoinError, auto_join_relational  # noqa: E402
from relational_schema import (  # noqa: E402
    DEFAULT_SOURCE,
    GEX_PROXY_FORMULAS,
    build_relational_tables,
    build_schema,
    write_relational_tables,
)
from run_relational_benchmark import (  # noqa: E402
    ARM_KEYS,
    ELIGIBLE_ARM_KEYS,
    LEAKY_ARM_KEY,
    LeakageError,
    LiveModeUnavailable as RunLiveModeUnavailable,
    TabPFNRelAdapter,
    _make_gbdt,
    assert_chronological_split,
    assert_no_target_leakage,
    brier_skill_score,
    compute_metrics,
    expected_calibration_error,
    run_benchmark,
)

assert LiveModeUnavailable is RunLiveModeUnavailable

BENCHMARK_SCRIPT = SRC_DIR / "run_relational_benchmark.py"
PLOT_SCRIPT = SRC_DIR / "plot_rel_results.py"
EXPECTED_SPLITS = {"train": 2915, "validation": 625, "test": 624}


@pytest.fixture(scope="session")
def source_frame() -> pd.DataFrame:
    return pd.read_parquet(DEFAULT_SOURCE)


@pytest.fixture(scope="session")
def built_tables(tmp_path_factory: pytest.TempPathFactory):
    out_dir = tmp_path_factory.mktemp("relational")
    tables = build_relational_tables(out_dir=out_dir, write=True)
    return tables, out_dir


def _write_py(path: Path, line: str) -> None:
    path.write_text(line + "\n", encoding="utf-8")


def test_four_tables_rows_keys_and_joins(built_tables, source_frame):
    tables, out_dir = built_tables
    assert set(tables) == {
        "market_sessions",
        "es_hourly_bars",
        "vix_term_structure",
        "gex_microstructure",
    }
    n = len(source_frame)
    assert len(tables["es_hourly_bars"]) == n == 4164
    assert len(tables["vix_term_structure"]) == n
    assert len(tables["gex_microstructure"]) == n
    assert len(tables["market_sessions"]) == source_frame["ts_utc"].dt.date.nunique() == 601

    for name in ("es_hourly_bars", "vix_term_structure", "gex_microstructure"):
        frame = tables[name]
        assert not frame.duplicated(subset=["session_id", "ts_utc"]).any()
        assert frame["ts_utc"].is_monotonic_increasing
        assert set(frame["session_id"]).issubset(set(tables["market_sessions"]["session_id"]))
    sessions = tables["market_sessions"]
    assert not sessions["session_id"].duplicated().any()
    assert sessions["session_date"].str.match(r"^\d{4}-\d{2}-\d{2}$").all()
    assert set(sessions["vix_regime"]).issubset({"low", "normal", "elevated", "stress", "unknown"})

    # NaN preservation (no imputation, no zero filling)
    assert int(tables["vix_term_structure"]["vix_chg_24h"].isna().sum()) == 910
    assert int(tables["es_hourly_bars"]["ret_24h"].isna().sum()) == 5
    assert int(tables["gex_microstructure"]["flow_imbalance_proxy"].isna().sum()) == 5
    assert set(tables["gex_microstructure"].columns) >= set(GEX_PROXY_FORMULAS)

    # Parquet files and schema JSON exist
    schema = json.loads((out_dir / "schema.json").read_text(encoding="utf-8"))
    for name, spec in schema["tables"].items():
        assert (out_dir / spec["file"]).is_file()
        assert out_dir.joinpath(spec["file"]).stat().st_size > 0
    assert schema["row_count"] == n
    assert "gex_microstructure" in schema["gex_proxy_disclosure"].lower() or "no raw" in schema["gex_proxy_disclosure"].lower()


def test_schema_generation_is_deterministic(tmp_path):
    tables_a = build_relational_tables(out_dir=tmp_path / "a", write=True)
    tables_b = build_relational_tables(out_dir=tmp_path / "b", write=True)
    for name in tables_a:
        pd.testing.assert_frame_equal(tables_a[name].reset_index(drop=True), tables_b[name].reset_index(drop=True))
        bytes_a = (tmp_path / "a" / (name + ".parquet")).read_bytes()
        bytes_b = (tmp_path / "b" / (name + ".parquet")).read_bytes()
        assert bytes_a == bytes_b, "Parquet output for %s is not deterministic" % name
    assert (tmp_path / "a" / "schema.json").read_bytes() == (tmp_path / "b" / "schema.json").read_bytes()


def test_auto_join_preserves_rows_and_excludes_target(built_tables):
    tables, _ = built_tables
    schema = build_schema(tables)
    joined, features, trace = auto_join_relational(tables, schema)
    assert len(joined) == 4164
    assert len(trace) == 3
    assert [step["rows_after"] for step in trace] == [4164, 4164, 4164]
    assert all(step["rows_before"] == step["rows_after"] for step in trace)
    assert "target" not in features and "split" not in features
    assert "session_id" not in features and "ts_utc" not in features
    assert all(pd.api.types.is_numeric_dtype(joined[c]) for c in features)
    assert len(features) == 31
    for expected in ("gamma_exposure_proxy", "vix_regime_code", "slope_3m_9d", "rv_24h"):
        assert expected in features

    # duplicate right-hand keys must be rejected, not fan out rows
    broken = {name: frame.copy() for name, frame in tables.items()}
    broken["vix_term_structure"] = pd.concat(
        [broken["vix_term_structure"], broken["vix_term_structure"].iloc[[0]]], ignore_index=True
    )
    with pytest.raises(RelationalJoinError):
        auto_join_relational(broken, schema)


def test_manual_flattening_has_18_engineered_features_and_preserves_rows(built_tables):
    tables, _ = built_tables
    flat, feature_columns, engineered = build_manual_flattened(tables)
    assert len(engineered) == len(MANUAL_FEATURE_NAMES) == 18
    assert set(engineered) == set(MANUAL_FEATURE_NAMES)
    assert len(flat) == 4164
    assert len(feature_columns) == 44
    assert len(MANUAL_SETUP_STEPS) == 6
    assert not flat["ts_utc"].duplicated().any()
    assert flat["ts_utc"].is_monotonic_increasing
    assert "target" not in feature_columns and "split" not in feature_columns
    assert all(col in flat.columns for col in feature_columns)
    # NaN stays NaN in manual features too
    assert flat["volume_roll_std_24"].isna().any()


def test_manual_rolling_features_are_point_in_time(built_tables):
    tables, _ = built_tables
    cutoff = 2500
    truncated = {
        name: (frame.iloc[:cutoff].copy().reset_index(drop=True) if name != "market_sessions" else frame.copy())
        for name, frame in tables.items()
    }
    # market_sessions is a dimension table (metadata only); rows after cutoff do not affect earlier sessions
    full_flat, _, _ = build_manual_flattened(tables)
    part_flat, _, _ = build_manual_flattened(truncated)
    row = cutoff - 1
    for column in ("volume_roll_std_24", "rv24_roll_mean_24", "vix_range_pos_120", "vrp_ratio_vs_mean_120"):
        a = full_flat.loc[row, column]
        b = part_flat.loc[row, column]
        if pd.isna(a) and pd.isna(b):
            continue
        assert a == pytest.approx(b, rel=1e-9, abs=1e-12), column
    # Future rows changed after cutoff must not affect earlier proxy values
    tables_mut = {name: frame.copy() for name, frame in tables.items()}
    future_mask = tables_mut["es_hourly_bars"]["ts_utc"] > full_flat.loc[row, "ts_utc"]
    tables_mut["es_hourly_bars"].loc[future_mask, "ret_1h"] = 9.0
    tables_mut["vix_term_structure"].loc[future_mask, "vix"] = 99.0
    gex_ts = tables_mut["gex_microstructure"]["ts_utc"]
    tables_mut["gex_microstructure"].loc[gex_ts > full_flat.loc[row, "ts_utc"], "flow_imbalance_proxy"] = 9.0
    unchanged, _, _ = build_manual_flattened(tables_mut)
    assert unchanged.loc[row, "vix_range_pos_120"] == pytest.approx(full_flat.loc[row, "vix_range_pos_120"])
    assert unchanged.loc[row, "vix_chg_contango_interaction"] == pytest.approx(
        full_flat.loc[row, "vix_chg_contango_interaction"]
    )


def test_pit_and_leakage_guards(built_tables):
    tables, _ = built_tables
    counts = assert_chronological_split(tables["es_hourly_bars"])
    assert counts == EXPECTED_SPLITS
    assert_no_target_leakage(["ret_1h", "vix"])
    with pytest.raises(LeakageError):
        assert_no_target_leakage(["ret_1h", "target"])
    with pytest.raises(LeakageError):
        assert_no_target_leakage(["split"])

    shuffled = tables["es_hourly_bars"].sample(frac=0.2, random_state=7)
    with pytest.raises(LeakageError):
        assert_chronological_split(shuffled)

    # move a late training row into the validation period -> overlap detected
    overlapping = tables["es_hourly_bars"].copy()
    val_ts = overlapping.loc[overlapping["split"] == "validation", "ts_utc"].min()
    first_train_idx = overlapping.index[overlapping["split"] == "train"][0]
    overlapping.loc[first_train_idx, "ts_utc"] = val_ts
    with pytest.raises(LeakageError):
        assert_chronological_split(overlapping)


def test_metric_math_known_values():
    y = np.array([0, 0, 1, 1])
    perfect = np.array([0.01, 0.02, 0.98, 0.99])
    m = compute_metrics(y, perfect, p_climatology=0.5)
    assert m["roc_auc"] == 1.0 and m["pr_auc"] == 1.0
    assert m["brier"] < 0.01 and m["brier_skill_score"] > 0.9
    assert 0.0 <= m["ece"] <= 1.0
    assert m["log_loss"] < 0.1
    assert pytest.approx(brier_skill_score(0.2, 0.25)) == 0.2
    with pytest.raises(ValueError):
        brier_skill_score(0.2, 0.0)
    # ECE of perfectly calibrated constant predictor equals its bias
    y_const = np.array([0, 0, 0, 1])
    ece = expected_calibration_error(y_const, np.full(4, 0.25))
    assert ece == pytest.approx(0.0)
    # Anti-calibrated: predicts 0.9 when all outcomes are 0 -> ECE 0.9
    assert expected_calibration_error(np.zeros(10), np.full(10, 0.9)) == pytest.approx(0.9)
    # Constant predictions: no ranking metrics, BSS vs climatology approx 0
    clim = compute_metrics(y, np.full(4, 0.5), 0.5)
    assert clim["roc_auc"] is None and clim["pr_auc"] is None
    assert clim["brier_skill_score"] == pytest.approx(0.0, abs=1e-6)


def test_glue_loc_counter(tmp_path):
    sample = tmp_path / "sample.py"
    _write_py(sample, "# comment only\nimport os\n\nx = 1  # trailing\n")
    assert count_glue_loc(sample) == 2
    assert count_glue_loc_source("a = 1\n\n# c\nb = 2\n") == 2
    assert count_glue_loc(SRC_DIR / "manual_flattening.py") >= 60


def test_offline_adapter_and_live_unavailable(monkeypatch, tmp_path):
    adapter = TabPFNRelAdapter(mode="offline-demo", seed=123)
    assert adapter.live_used is False
    assert "offline demo" in adapter.display_name.lower()
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.normal(size=(60, 4)), columns=list("abcd"))
    X.iloc[0, 0] = np.nan
    y = (X["a"].fillna(0) > 0).astype(int).to_numpy()
    adapter.fit(X.iloc[:40], y[:40])
    proba = adapter.predict_proba(X.iloc[40:])
    assert proba.shape == (20,)
    assert ((proba >= 0) & (proba <= 1)).all()

    with pytest.raises(ValueError):
        TabPFNRelAdapter(mode="nonsense")

    # fail closed when no credential is available anywhere
    monkeypatch.delenv("TABPFN_TOKEN", raising=False)
    monkeypatch.delenv("TABPFN_API_KEY", raising=False)
    monkeypatch.setenv("KC_ENV_FILE", str(tmp_path / "missing.env"))
    with pytest.raises(LiveModeUnavailable):
        configure_live_auth()
    with pytest.raises(LiveModeUnavailable):
        TabPFNRelAdapter(mode="live")


def test_auth_fail_closed_without_env(monkeypatch, tmp_path):
    monkeypatch.delenv("TABPFN_TOKEN", raising=False)
    monkeypatch.delenv("TABPFN_API_KEY", raising=False)
    monkeypatch.setenv("KC_ENV_FILE", str(tmp_path / "absent.env"))
    with pytest.raises(LiveModeUnavailable) as excinfo:
        configure_live_auth()
    assert "TABPFN_TOKEN" in str(excinfo.value) or "TABPFN_API_KEY" in str(excinfo.value)


def test_leaky_controls_inflate_metrics(built_tables):
    tables, _ = built_tables
    clean_frame, clean_features, _ = build_manual_flattened(tables)
    leaky_frame, leaky_features, engineered = build_leaky_naive_join(tables)
    assert len(engineered) == 62
    assert len(leaky_features) == len(clean_features) + 62
    assert any(col.startswith("next_") for col in leaky_features)
    assert any(col.startswith("sess_") for col in leaky_features)
    assert "target" not in leaky_features and "split" not in leaky_features
    clean_frame = clean_frame.sort_values("ts_utc", kind="mergesort").reset_index(drop=True)
    leaky_frame = leaky_frame.sort_values("ts_utc", kind="mergesort").reset_index(drop=True)
    train = clean_frame["split"] == "train"
    test = clean_frame["split"] == "test"
    y_train = clean_frame.loc[train, "target"].to_numpy(dtype=int)
    y_test = clean_frame.loc[test, "target"].to_numpy(dtype=int)
    clean_prob = _make_gbdt(20261216).fit(clean_frame.loc[train, clean_features], y_train).predict_proba(
        clean_frame.loc[test, clean_features]
    )[:, 1]
    leaky_prob = _make_gbdt(20261216).fit(leaky_frame.loc[train, leaky_features], y_train).predict_proba(
        leaky_frame.loc[test, leaky_features]
    )[:, 1]
    clean_m = compute_metrics(y_test, clean_prob, float(y_train.mean()))
    leaky_m = compute_metrics(y_test, leaky_prob, float(y_train.mean()))
    assert leaky_m["roc_auc"] > clean_m["roc_auc"] + 0.08
    assert leaky_m["pr_auc"] > clean_m["pr_auc"] + 0.15


def test_rpi_schema_context_counts_and_cutoffs(built_tables, tmp_path):
    pytest.importorskip("relarena_core")
    from relarena_core.userdb import PredictiveContext

    tables, _ = built_tables
    spec, meta = build_tabpfn_rel_spec(tables, tmp_path / "rpi")
    assert len(meta["test_bar_ids"]) == 624
    assert meta["anchor_offset_seconds"] == 1
    assert meta["test_timestamp"].endswith("16:00:01")
    ctx = PredictiveContext(spec, data_version="door15-rpi-test")
    assert len(ctx._source._tables["train"].df) == 2915
    assert len(ctx._source._tables["val"].df) == 625
    assert len(ctx._source._tables["test"].df) == 1
    assert ctx._source._tables["val"].df["target"].mean() == pytest.approx(0.2688, abs=1e-4)


class _FakeLiveAdapter:
    """Mock live TabPFN adapter used to test the live injection path offline."""

    display_name = "TabPFN-Rel · mock live"
    engine = "mock_live_tabpfn"
    live_used = True

    def __init__(self) -> None:
        self._p = None

    def fit(self, X_train: pd.DataFrame, y_train: np.ndarray):
        # deterministic mock: train prevalence + small feature signal
        base = float(np.mean(y_train))
        self._p = (base, X_train["vix"].fillna(X_train["vix"].median()).mean() if "vix" in X_train else 0.0)
        return self

    def predict_proba(self, X_test: pd.DataFrame) -> np.ndarray:
        base, _ = self._p
        signal = np.zeros(len(X_test))
        if "vix" in X_test:
            v = X_test["vix"].fillna(18.0).to_numpy(dtype=float)
            signal = 0.05 * np.tanh((v - 18.0) / 8.0)
        return np.clip(base + signal, 0.02, 0.98)


def test_benchmark_offline_and_mocked_live(tmp_path):
    metrics_path = tmp_path / "metrics.json"
    rel_dir = tmp_path / "relational"
    started = time.perf_counter()
    doc = run_benchmark(
        execution_mode="offline-demo",
        rel_dir=rel_dir,
        out_path=metrics_path,
        write=True,
    )
    elapsed = time.perf_counter() - started
    assert elapsed < 15.0, "offline benchmark took %.2fs" % elapsed
    assert metrics_path.is_file()
    loaded = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert loaded["meta"]["execution_mode"] == "offline_demo"
    assert loaded["meta"]["live_tabpfn_used"] is False
    assert loaded["meta"]["seed"] == 20261216
    assert set(loaded["arms"]) == set(ARM_KEYS)
    assert len(ARM_KEYS) == 5 and len(ELIGIBLE_ARM_KEYS) == 4
    for key in ARM_KEYS:
        arm = loaded["arms"][key]
        assert arm["rows_test"] == 624
        assert arm["rows_train"] == 2915
        m = arm["metrics"]
        for metric in ("roc_auc", "pr_auc", "brier", "brier_skill_score", "log_loss", "ece"):
            assert m[metric] is not None
            assert -10.0 <= float(m[metric]) <= 2.0
        # compact metrics: no raw probability/target arrays and no wall-clock fields
        assert "probabilities" not in arm
        assert "test_targets" not in arm
        assert "runtime_ms" not in arm
        assert "probability_summary" in arm
    assert loaded["baselines"]["climatology"]["metrics"]["brier_skill_score"] == 0.0
    assert loaded["decision_rule"]["chosen_arm"] in ELIGIBLE_ARM_KEYS
    assert loaded["decision_rule"]["chosen_arm"] != LEAKY_ARM_KEY
    assert loaded["arms"][LEAKY_ARM_KEY]["is_leaky_control"] is True
    assert loaded["arms"][LEAKY_ARM_KEY]["eligible_for_decision"] is False
    inflation = loaded["leakage_inflation"]
    assert inflation["roc_auc_delta"] > 0.10
    assert inflation["pr_auc_delta"] > 0.15
    assert loaded["relational_schema"]["row_counts"] == {
        "es_hourly_bars": 4164,
        "gex_microstructure": 4164,
        "market_sessions": 601,
        "vix_term_structure": 4164,
    }
    complexity = loaded["complexity"]
    assert complexity["manual_flattening_gbdt"]["engineered_features"] == 18
    assert complexity["manual_flattening_gbdt"]["lines_of_glue_code"] > complexity["tabpfn_rel"]["lines_of_glue_code"]
    assert complexity[LEAKY_ARM_KEY]["lines_of_glue_code"] > complexity["manual_flattening_gbdt"]["lines_of_glue_code"]
    assert "feature_engineering_time_ms" not in complexity["manual_flattening_gbdt"]
    # timing + predictions artifacts are separate from metrics.json
    timing = json.loads((tmp_path / "timing.json").read_text(encoding="utf-8"))
    assert timing["feature_engineering_ms"] > 0.0
    assert set(timing["arm_runtime_ms"]) == set(ARM_KEYS)
    predictions = pd.read_csv(tmp_path / "predictions_test.csv")
    assert len(predictions) == 624
    for key in ARM_KEYS:
        assert key + "_p" in predictions.columns
    # no absolute local paths or timing fields in saved metrics JSON
    raw_text = metrics_path.read_text(encoding="utf-8")
    assert str(tmp_path) not in raw_text
    assert str(DOOR_DIR) not in raw_text
    assert "site-packages" not in raw_text
    for forbidden in ("runtime_ms", "calculation_runtime_ms", "fit_seconds", "predict_seconds", "feature_engineering_time_ms"):
        assert forbidden not in raw_text

    # mocked live branch: marks live usage and uses injected adapters (no network)
    live_doc = run_benchmark(
        execution_mode="live",
        rel_dir=rel_dir,
        write=False,
        adapter=_FakeLiveAdapter(),
        tabpfn4_adapter=_FakeLiveAdapter(),
        env_path=str(tmp_path / "missing.env"),
    )
    assert live_doc["meta"]["execution_mode"] == "live"
    assert live_doc["meta"]["live_tabpfn_used"] is True
    assert live_doc["meta"]["live_arms"] == ["manual_flattening_tabpfn4", "tabpfn_rel"]
    assert live_doc["arms"]["tabpfn_rel"]["engine"] == "mock_live_tabpfn"
    assert live_doc["arms"]["tabpfn_rel"]["label"] == "TabPFN-Rel · mock live"
    assert live_doc["arms"]["manual_flattening_tabpfn4"]["engine"] == "mock_live_tabpfn"
    assert live_doc["arms"]["manual_flattening_tabpfn4"]["label"] == "TabPFN-Rel · mock live"


def test_offline_benchmark_cli_fast_and_live_cli_fails_cleanly(tmp_path):
    out = tmp_path / "metrics.json"
    started = time.perf_counter()
    proc = subprocess.run(
        [
            sys.executable,
            str(BENCHMARK_SCRIPT),
            "--offline-demo",
            "--out",
            str(out),
            "--rel-dir",
            str(tmp_path / "relational"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=15,
    )
    elapsed = time.perf_counter() - started
    assert proc.returncode == 0, proc.stderr
    assert elapsed < 15.0
    assert out.is_file()
    assert "offline_demo" in proc.stdout
    assert "metrics written" in proc.stdout

    env = os.environ.copy()
    env.pop("TABPFN_TOKEN", None)
    env.pop("TABPFN_API_KEY", None)
    env["KC_ENV_FILE"] = str(tmp_path / "missing.env")
    live_proc = subprocess.run(
        [
            sys.executable,
            str(BENCHMARK_SCRIPT),
            "--live",
            "--out",
            str(tmp_path / "live.json"),
            "--rel-dir",
            str(tmp_path / "relational"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    assert live_proc.returncode == 2, (live_proc.returncode, live_proc.stdout, live_proc.stderr)
    assert "LIVE MODE UNAVAILABLE" in live_proc.stderr
    assert "TABPFN_TOKEN" in live_proc.stderr
    assert not (tmp_path / "live.json").exists()


def test_committed_live_metrics_compact_and_wall_clock_free():
    metrics_path = DOOR_DIR / "results" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["meta"]["execution_mode"] == "live"
    assert metrics["meta"]["live_tabpfn_used"] is True
    assert metrics["meta"]["live_arms"] == ["manual_flattening_tabpfn4", "tabpfn_rel"]
    assert metrics["arms"]["manual_flattening_tabpfn4"]["engine"] == "tabpfn_client_v4_default"
    assert metrics["arms"]["tabpfn_rel"]["engine"] == "tabpfn_rel_client_v4_rpi"
    assert metrics["arms"]["tabpfn_rel"]["is_leaky_control"] is False
    assert metrics["arms"][LEAKY_ARM_KEY]["is_leaky_control"] is True
    assert metrics["decision_rule"]["chosen_arm"] in ELIGIBLE_ARM_KEYS
    assert LEAKY_ARM_KEY in metrics["decision_rule"]["excluded_arms"]
    assert metrics["leakage_inflation"]["roc_auc_delta"] > 0.10
    raw = metrics_path.read_text(encoding="utf-8")
    for arm in metrics["arms"].values():
        assert "probabilities" not in arm and "test_targets" not in arm
        assert "runtime_ms" not in arm
    for forbidden in (
        "runtime_ms",
        "calculation_runtime_ms",
        "fit_seconds",
        "predict_seconds",
        "feature_engineering_time_ms",
        "/Users/",
        "tabpfn_sk_",
    ):
        assert forbidden not in raw, forbidden
    timing = json.loads((DOOR_DIR / "results" / "timing.json").read_text(encoding="utf-8"))
    assert timing["execution_mode"] == "live"
    assert set(timing["arm_runtime_ms"]) == set(ARM_KEYS)
    assert timing["tabpfn_rel_live"]["fit_seconds"] > 0.0
    assert timing["tabpfn_rel_live"]["predict_seconds"] > 0.0
    predictions = pd.read_csv(DOOR_DIR / "results" / "predictions_test.csv")
    assert len(predictions) == 624
    assert 140 <= int(predictions["target"].sum()) <= 160
    assert all(key + "_p" in predictions.columns for key in ARM_KEYS)


def test_chart_option_and_render(tmp_path):
    metrics = json.loads((DOOR_DIR / "results" / "metrics.json").read_text(encoding="utf-8"))
    option = build_chart_option(metrics)
    assert [s["name"] for s in option["series"]] == [
        "PR-AUC (test)",
        "Brier Skill Score (test)",
        "Lines of glue code (right)",
    ]
    assert len(option["xAxis"]["data"]) == 5
    mark = option["series"][0]["markLine"]["data"][0]
    assert mark["yAxis"] == 0
    assert "NO-SKILL" in mark["label"]["formatter"]
    assert all(s["name"] != "legend" for s in option["series"])

    result = render_chart(metrics=metrics, out_dir=tmp_path)
    png = Path(result["png_path"])
    html = Path(result["html_path"])
    assert png.is_file() and html.is_file()
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    width = int.from_bytes(png.read_bytes()[16:20], "big")
    height = int.from_bytes(png.read_bytes()[20:24], "big")
    assert (width, height) == (1400, 820)
    assert result["png_size"] == [1400, 820]
    markup = html.read_text(encoding="utf-8")
    assert "KRUPP CAPITAL · ADVENT OF TABPFN-4" in markup
    assert "rgba(6,12,17,0.95)" in markup
    assert "border-top: 1px solid var(--kc-border)" in markup
    assert "background: var(--kc-panel2)" in markup
    assert 'class="kc-legend-item"' in markup
    legend_count = markup.count('class="kc-legend-item"')
    assert legend_count == len(result["legend_items"]) == 7
    expected_mode = "live mode" if metrics["meta"].get("live_tabpfn_used") else "offline-demo mode"
    assert expected_mode in markup
    assert "TRAP" in markup or "Leaky" in markup
    assert "tabpfn-rel vs" in markup.lower() or "tabpfn-rel VS" in markup or "TABPFN-REL VS" in markup
    assert "results/metrics.json" in markup
    assert "624 rows" in markup
    # chart PNG deterministic for fixed metrics JSON
    result2 = render_chart(metrics=metrics, out_dir=tmp_path / "again")
    assert png.read_bytes() == Path(result2["png_path"]).read_bytes()


def test_plot_script_reads_saved_metrics(tmp_path):
    metrics_src = DOOR_DIR / "results" / "metrics.json"
    assert metrics_src.is_file(), "Run src/run_relational_benchmark.py --offline-demo first"
    proc = subprocess.run(
        [
            sys.executable,
            str(PLOT_SCRIPT),
            "--metrics",
            str(metrics_src),
            "--out-dir",
            str(tmp_path),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert (tmp_path / "rel_vs_flattened_gbdt.png").is_file()
    assert (tmp_path / "rel_vs_flattened_gbdt.html").is_file()
    assert "1400x820" in proc.stdout
