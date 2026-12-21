"""Door 01 tests: embargo, metrics, regime proxy, live/offline modes, CLI, charts."""
from __future__ import annotations

import hashlib
import json
import re
import struct
import subprocess
import sys
import time
import types
import wave
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def offline_run(tmp_path_factory):
    """Run the --offline-demo CLI once and return timing + output path."""
    out_dir = tmp_path_factory.mktemp("door01_offline")
    started = time.perf_counter()
    proc = subprocess.run(
        [
            sys.executable,
            str(DOOR_DIR / "src" / "benchmark_scaling.py"),
            "--offline-demo",
            "--out-dir",
            str(out_dir),
            "--quiet",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - started
    return {"proc": proc, "elapsed": elapsed, "out_dir": out_dir, "metrics_path": out_dir / "metrics.json"}


@pytest.fixture(scope="session")
def metrics_payload(offline_run):
    assert offline_run["proc"].returncode == 0, offline_run["proc"].stderr
    return json.loads(offline_run["metrics_path"].read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Data & embargo
# ---------------------------------------------------------------------------


def test_dataset_and_official_split(benchmark_module):
    frame = benchmark_module.load_dataset()
    assert len(frame) == 107969
    assert len(benchmark_module.FEATURE_COLUMNS) == 20
    for column in benchmark_module.FEATURE_COLUMNS:
        assert column in frame.columns
    counts = frame["split"].value_counts().to_dict()
    assert counts == {"train": 74969, "validation": 16200, "test": 16800}
    train = frame[frame["split"] == "train"]
    valid = frame[frame["split"] == "validation"]
    test = frame[frame["split"] == "test"]
    # Chronological split: train < validation < test, each sorted by timestamp.
    assert train["ts_utc"].max() < valid["ts_utc"].min()
    assert valid["ts_utc"].max() < test["ts_utc"].min()
    assert frame["ts_utc"].is_monotonic_increasing


def test_embargo_drops_last_session_and_respects_boundary(benchmark_module):
    train_ts = pd.to_datetime(
        [
            "2026-01-05 14:30:00+00:00",
            "2026-01-05 14:31:00+00:00",
            "2026-01-05 20:59:00+00:00",
            "2026-01-06 14:30:00+00:00",
            "2026-01-06 14:31:00+00:00",
        ]
    )
    train = pd.DataFrame({"ts_utc": train_ts, "x": range(len(train_ts))})
    validation = pd.DataFrame(
        {"ts_utc": pd.to_datetime(["2026-01-07 14:30:00+00:00"])}
    )
    eligible, meta = benchmark_module.apply_embargo(train, validation)
    # Entire final train session (2026-01-06) is dropped.
    assert len(eligible) == 3
    assert list(eligible["x"]) == [0, 1, 2]
    assert meta["last_train_session"] == "2026-01-06"
    assert meta["first_validation_session"] == "2026-01-07"
    assert meta["train_rows_total"] == 5
    assert meta["train_rows_dropped"] == 2
    assert meta["horizon_bars"] == 15
    assert meta["embargo_minutes"] == 15
    assert eligible["ts_utc"].max() < validation["ts_utc"].min()

    # A train row in the horizon window before the first validation timestamp
    # is removed even if it shares the validation date (no boundary overlap).
    train2 = pd.DataFrame(
        {
            "ts_utc": pd.to_datetime(
                [
                    "2026-01-05 14:30:00+00:00",
                    "2026-01-07 14:00:00+00:00",
                    "2026-01-07 14:20:00+00:00",
                ]
            ),
            "x": [0, 1, 2],
        }
    )
    validation2 = pd.DataFrame({"ts_utc": pd.to_datetime(["2026-01-07 14:30:00+00:00"])})
    eligible2, meta2 = benchmark_module.apply_embargo(train2, validation2)
    assert list(eligible2["x"]) == [0]
    assert meta2["train_rows_dropped"] == 2


def test_real_embargo_and_context_sampling(benchmark_module, metrics_payload):
    frame = benchmark_module.load_dataset()
    eligible, meta = benchmark_module.apply_embargo(
        frame[frame["split"] == "train"], frame[frame["split"] == "validation"]
    )
    assert meta["train_rows_total"] == 74969
    assert meta["train_rows_dropped"] == 390
    assert meta["train_rows_eligible"] == 74579
    assert meta["last_train_session"] == "2026-08-06"
    assert meta["first_validation_session"] == "2026-08-07"
    assert len(eligible) == 74579
    assert eligible["ts_utc"].is_monotonic_increasing
    assert eligible["ts_utc"].max() < pd.Timestamp(meta["embargo_cutoff_utc"])

    ctx10 = benchmark_module.sample_context(eligible, 10000)
    assert len(ctx10) == 10000
    assert ctx10["ts_utc"].is_monotonic_increasing
    assert ctx10["ts_utc"].iloc[0] == eligible["ts_utc"].iloc[-10000]
    assert ctx10["ts_utc"].iloc[-1] == eligible["ts_utc"].iloc[-1]
    assert np.array_equal(ctx10["target"].to_numpy(), eligible["target"].to_numpy()[-10000:])

    ctx_full = benchmark_module.sample_context(eligible, 74969)
    assert len(ctx_full) == 74579
    assert ctx_full["ts_utc"].iloc[0] == eligible["ts_utc"].iloc[0]
    assert metrics_payload["embargo"]["train_rows_eligible"] == 74579


# ---------------------------------------------------------------------------
# Metrics math
# ---------------------------------------------------------------------------


def test_metrics_math_and_bss_climatology(benchmark_module):
    y = np.array([0, 0, 1, 1])
    p_good = np.array([0.01, 0.02, 0.98, 0.99])
    m = benchmark_module.compute_metrics(y, p_good, reference_rate=0.5)
    assert m["n"] == 4
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["pr_auc"] == pytest.approx(1.0)
    assert m["bss"] > 0.99
    assert m["brier"] < 0.001
    assert m["ece"] < 0.02
    assert m["log_loss"] < 0.03

    # Climatology arm equal to the reference rate has BSS exactly 0 and Brier 0.25.
    m0 = benchmark_module.compute_metrics(y, np.full(4, 0.5), reference_rate=0.5)
    assert m0["brier"] == pytest.approx(0.25)
    assert m0["bss"] == pytest.approx(0.0, abs=1e-6)
    assert m0["ece"] == pytest.approx(0.0, abs=1e-6)

    # A worse-than-climatology model gets a negative BSS.
    m_bad = benchmark_module.compute_metrics(y, np.array([0.9, 0.9, 0.1, 0.1]), reference_rate=0.5)
    assert m_bad["bss"] < -1.0


def test_ece_and_reliability_bins_exact(benchmark_module):
    y = np.array([0.0, 0.0, 1.0, 1.0])
    p = np.array([0.1, 0.2, 0.3, 0.9])
    # 2 equal-count bins: [0.1, 0.2] -> |0.15-0| * 0.5; [0.3, 0.9] -> |0.6-1| * 0.5.
    assert benchmark_module.expected_calibration_error(y, p, n_bins=2) == pytest.approx(0.275)
    bins = benchmark_module.reliability_bins(y, p, n_bins=2)
    assert [b["count"] for b in bins] == [2, 2]
    assert bins[0]["mean_predicted"] == pytest.approx(0.15)
    assert bins[0]["observed_frequency"] == pytest.approx(0.0)
    assert bins[1]["mean_predicted"] == pytest.approx(0.6)
    assert bins[1]["observed_frequency"] == pytest.approx(1.0)
    all_bins = benchmark_module.reliability_bins(y, p, n_bins=4)
    assert sum(b["count"] for b in all_bins) == 4
    assert [b["bin"] for b in all_bins] == [1, 2, 3, 4]


# ---------------------------------------------------------------------------
# Regime proxy & model arms
# ---------------------------------------------------------------------------


def test_regime_proxy_fit_on_train_only_and_mask(benchmark_module):
    rng = np.random.RandomState(7)
    n = 400
    train = pd.DataFrame(
        {
            "vix_level": rng.normal(18.0, 3.0, n),
            "rv_60m": rng.normal(0.0003, 0.0001, n),
            "range_pct": rng.normal(0.001, 0.0003, n),
        }
    )
    train.loc[0, "vix_level"] = np.nan
    proxy = benchmark_module.fit_regime_proxy(train)
    assert proxy["name"] == "high_volatility_stress"
    assert proxy["quantile"] == 0.75
    assert np.isfinite(proxy["score_threshold"])
    assert proxy["medians"]["vix_level"] == pytest.approx(float(train["vix_level"].median()))
    mask = benchmark_module.high_vol_mask(train, proxy)
    assert mask.dtype == bool
    assert mask.sum() == pytest.approx(100, abs=2)  # top quartile of 400 rows
    # Missing VIX is imputed with the train median, never NaN in the score.
    scores = benchmark_module.regime_stress_score(train, proxy)
    assert np.isfinite(scores).all()

    shifted = train.copy()
    shifted["vix_level"] = shifted["vix_level"] + 10.0
    shifted["rv_60m"] = shifted["rv_60m"] * 3.0
    shifted["range_pct"] = shifted["range_pct"] * 3.0
    assert benchmark_module.high_vol_mask(shifted, proxy).sum() > mask.sum()


def test_arm_interfaces_and_nan_handling(benchmark_module):
    rng = np.random.RandomState(11)
    n = 80
    X = pd.DataFrame(
        {
            "f1": rng.normal(size=n),
            "f2": rng.normal(size=n),
            "f3": rng.normal(size=n),
        }
    )
    X.loc[0, "f1"] = np.nan
    X.loc[1, "f2"] = np.nan
    y = (X["f1"].fillna(0).to_numpy() + 0.5 * X["f3"].to_numpy() > 0).astype(int)
    arms = [
        benchmark_module.TabPFN4OfflineSurrogate(seed=7, params={"max_iter": 8}),
        benchmark_module.HistGradientBoostingArm(seed=7, params={"max_iter": 8}),
        benchmark_module.LogisticRegressionArm(seed=7),
    ]
    for arm in arms:
        arm.fit(X, y)
        proba = arm.predict_positive_proba(X)
        assert proba.shape == (n,)
        assert np.isfinite(proba).all()
        assert ((proba >= 0.0) & (proba <= 1.0)).all()
    # The logistic baseline uses train-only median imputation; NaN never reaches the model.
    assert np.isfinite(arms[2].predict_positive_proba(X)).all()


# ---------------------------------------------------------------------------
# Live / offline mode behaviour
# ---------------------------------------------------------------------------


def test_live_mode_fails_cleanly_without_backend(benchmark_module, tmp_path, monkeypatch, capsys):
    def _raise():
        raise RuntimeError("Live mode requires the `tabpfn` (local) or `tabpfn_client` package; none installed.")

    monkeypatch.setattr(benchmark_module, "_make_live_tabpfn_classifier", _raise)
    with pytest.raises(RuntimeError):
        benchmark_module.run_benchmark(mode="live", out_dir=tmp_path, quiet=True)
    assert not (tmp_path / "metrics.json").exists()
    rc = benchmark_module.main(["--live", "--out-dir", str(tmp_path), "--quiet"])
    assert rc == 2
    captured = capsys.readouterr()
    assert "ERROR" in captured.err and "Live mode requires" in captured.err


def test_live_mode_mocked_backend_wiring(benchmark_module, monkeypatch):
    class FakeTabPFNClassifier:
        def __init__(self):
            self.classes_ = np.array([0, 1])
            self.fit_shape = None

        def fit(self, X, y):
            self.fit_shape = (np.asarray(X).shape, len(y))
            return self

        def predict_proba(self, X):
            values = np.asarray(X, dtype=float)
            first = np.nan_to_num(values[:, 0], nan=0.0)
            p = 1.0 / (1.0 + np.exp(-first))
            return np.column_stack([1.0 - p, p])

    monkeypatch.setattr(
        benchmark_module,
        "_make_live_tabpfn_classifier",
        lambda: (FakeTabPFNClassifier(), "mocked_backend"),
    )
    factories, meta, primary = benchmark_module.build_arm_factories("live")
    assert primary == "tabpfn4_live"
    assert meta[primary]["display_name"] == "TabPFN-4 (live)"
    assert meta[primary]["backend"] == "mocked_backend"
    arm = factories[primary]()
    assert isinstance(arm, benchmark_module.TabPFN4LiveRunner)
    X = pd.DataFrame({"f1": [-1.0, 1.0], "f2": [0.0, 0.0]})
    y = np.array([0, 1])
    arm.fit(X, y)
    proba = arm.predict_positive_proba(X)
    assert proba.shape == (2,)
    assert proba[1] > 0.5 > proba[0]


# ---------------------------------------------------------------------------
# Offline CLI + metrics.json contract
# ---------------------------------------------------------------------------


def test_offline_cli_runtime_and_metrics_contract(offline_run, metrics_payload):
    proc = offline_run["proc"]
    assert proc.returncode == 0, proc.stderr
    assert offline_run["elapsed"] < 15.0
    assert offline_run["metrics_path"].is_file()

    meta = metrics_payload["meta"]
    assert meta["execution_mode"] == "offline_demo"
    assert meta["live_tabpfn_used"] is False
    assert meta["offline_surrogate"] is True
    assert meta["tabpfn_arm_id"] == "tabpfn4_offline_surrogate"
    assert "offline" in meta["tabpfn_engine_label"].lower()
    assert meta["dataset"] == "shared/datasets/door01_go_big.parquet"
    assert meta["seed"] == 20261216
    assert meta["split_rows"] == {"train": 74969, "validation": 16200, "test": 16800}
    assert meta["feature_count"] == 20
    assert len(meta["features"]) == 20

    raw = offline_run["metrics_path"].read_text(encoding="utf-8")
    assert not re.search(r"/Users/|/home/|[A-Za-z]:\\\\", raw)
    assert "file://" not in raw

    results = metrics_payload["results"]
    assert [row["context"]["label"] for row in results] == ["2k", "5k", "10k", "25k", "50k", "full"]
    assert [row["context"]["actual_rows"] for row in results] == [2000, 5000, 10000, 25000, 50000, 74579]
    assert [row["context"]["requested_rows"] for row in results] == [2000, 5000, 10000, 25000, 50000, 74969]
    for row in results:
        for arm_id in ("tabpfn4_offline_surrogate", "hist_gradient_boosting", "logistic_regression"):
            arm = row["metrics"][arm_id]
            assert arm["n"] == 16800
            for key in ("roc_auc", "pr_auc", "brier", "bss", "log_loss", "ece", "brier_reference"):
                assert arm[key] is not None
                assert np.isfinite(arm[key])
            latency = arm["inference_latency_ms"]
            assert latency["unit"] == "ms"
            assert latency["p50"] > 0 and latency["p99"] > 0
            assert latency["batch_1000_rows_ms"] > 0
            assert latency["p99"] >= latency["p50"]
            for regime in ("high_volatility_stress", "normal"):
                rm = row["regime_metrics"][arm_id][regime]
                assert rm["n"] > 0
                assert 0.0 <= rm["pr_auc"] <= 1.0
                assert rm["brier"] >= 0.0

    proxy = metrics_payload["regime_proxy"]
    assert proxy["test_high_vol_rows"] + proxy["test_normal_rows"] == 16800
    assert 0 < proxy["test_high_vol_rows"] < 16800
    assert len(proxy["components"]) == 3

    tail = metrics_payload["tail_subsample_analysis"]
    hi = tail["high_volatility_stress"]["tabpfn4"]
    five = tail["high_volatility_stress"]["hist_gradient_boosting"]
    assert hi["pr_auc_gain_full_vs_10k"] == pytest.approx(hi["pr_auc_full"] - hi["pr_auc_10k"], abs=1e-5)
    assert hi["bss_gain_full_vs_10k"] == pytest.approx(hi["bss_full"] - hi["bss_10k"], abs=1e-5)
    assert hi["ece_reduction_full_vs_10k"] == pytest.approx(hi["ece_10k"] - hi["ece_full"], abs=1e-5)
    assert hi["pr_auc_full"] > hi["pr_auc_10k"]
    assert hi["brier_full"] < hi["brier_10k"]
    assert five["pr_auc_full"] >= five["pr_auc_10k"]
    assert "pr_auc_10k" in tail["normal"]["tabpfn4"]
    assert "10k" in tail["headline"] and "full" in tail["headline"]

    reliability = metrics_payload["reliability_high_vol"]
    for key in (
        "tabpfn4_offline_surrogate::10k",
        "tabpfn4_offline_surrogate::full",
        "hist_gradient_boosting::10k",
        "hist_gradient_boosting::full",
    ):
        entry = reliability[key]
        assert entry["n"] == proxy["test_high_vol_rows"]
        assert len(entry["bins"]) == 6
        assert sum(b["count"] for b in entry["bins"]) == entry["n"]
        for b in entry["bins"]:
            assert 0.0 <= b["mean_predicted"] <= 1.0
            assert 0.0 <= b["observed_frequency"] <= 1.0


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------


def test_plot_options_follow_kc_guidelines(benchmark_module, plot_module, metrics_payload):
    from shared.kc_echarts_renderer import KC_TOKENS

    scaling = plot_module.build_scaling_option(metrics_payload)
    assert len(scaling["series"]) == 5
    names = [s["name"] for s in scaling["series"]]
    assert names[:4] == ["TabPFN-4 PR-AUC", "HistGB PR-AUC", "TabPFN-4 BSS", "HistGB BSS"]
    assert scaling["series"][0]["lineStyle"]["color"] == KC_TOKENS["cyan"]
    assert scaling["series"][1]["lineStyle"]["color"] == KC_TOKENS["red"]
    assert scaling["series"][2]["lineStyle"]["type"] == "dashed"
    assert scaling["series"][3]["lineStyle"]["type"] == "dashed"
    assert scaling["xAxis"]["data"] == ["2k", "5k", "10k", "25k", "50k", "full"]
    marker = scaling["series"][4]["markLine"]["data"][0]
    assert marker["xAxis"] == "10k"
    assert marker["lineStyle"]["color"] == KC_TOKENS["gold"]
    assert marker["lineStyle"]["type"] == "dashed"
    assert "10K" in marker["label"]["formatter"]
    assert all(s["name"] for s in scaling["series"])

    reliability = plot_module.build_reliability_option(metrics_payload)
    assert [s["name"] for s in reliability["series"]] == [
        "TabPFN-4 · full context",
        "TabPFN-4 · 10k subsample",
        "Perfect calibration",
    ]
    assert reliability["series"][0]["lineStyle"]["color"] == KC_TOKENS["cyan"]
    assert reliability["series"][1]["lineStyle"]["color"] == KC_TOKENS["red"]
    assert reliability["series"][2]["lineStyle"]["color"] == KC_TOKENS["gold"]
    assert reliability["series"][2]["data"] == [[0.0, 0.0], [1.0, 1.0]]
    assert len(reliability["series"][0]["data"]) == 6
    assert len(reliability["series"][1]["data"]) == 6

    copy1 = plot_module.scaling_copy(metrics_payload)
    copy2 = plot_module.reliability_copy(metrics_payload)
    assert "offline demo" in copy1["title"].lower()
    assert "offline demo" in copy2["title"].lower()
    assert "16,800" in copy1["subtitle"]
    assert "5,608" in copy2["subtitle"]
    assert copy1["takeaway"].strip().endswith(".") and "offline-demo surrogate" in copy1["takeaway"]
    assert copy2["takeaway"].strip().endswith(".") and "10k subsample" in copy2["takeaway"]
    assert copy1["source"] == "shared/datasets/door01_go_big.parquet"
    assert copy1["rows"] == 16800 and copy2["rows"] == int(metrics_payload["regime_proxy"]["test_high_vol_rows"])


def test_plot_cli_renders_retina_png_and_html(plot_module, metrics_payload, offline_run, tmp_path):
    out_dir = tmp_path / "charts"
    rc = plot_module.main(["--metrics", str(offline_run["metrics_path"]), "--out-dir", str(out_dir), "--quiet"])
    assert rc == 0
    expected_legends = {"scaling_auc_vs_rows": 5, "tail_calibration_reliability": 3}
    for stem, legend_count in expected_legends.items():
        png = out_dir / (stem + ".png")
        html = out_dir / (stem + ".html")
        assert png.is_file() and png.stat().st_size > 10000
        assert html.is_file() and html.stat().st_size > 500000
        header = png.read_bytes()[:24]
        assert header[:8] == b"\x89PNG\r\n\x1a\n"
        width, height = struct.unpack(">II", header[16:24])
        assert (width, height) == (1400, 820)
        text = html.read_text(encoding="utf-8")
        assert "KRUPP CAPITAL · ADVENT OF TABPFN-4" in text
        assert "rgba(6,12,17,0.95)" in text
        assert 'class="kc-legend-item"' in text
        assert text.count('class="kc-legend-item"') == legend_count
        assert "OFFLINE DEMO" in text
        assert "Takeaway" in text or "TAKEAWAY" in text
        assert "shared/datasets/door01_go_big.parquet" in text
        assert "letter-spacing: .08em" in text
        assert "border-top: 1px solid var(--kc-border)" in text
        assert "background: var(--kc-panel2)" in text


def test_plot_outputs_are_deterministic(plot_module, offline_run, tmp_path):
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    plot_module.plot_all(metrics_path=offline_run["metrics_path"], out_dir=dir_a, quiet=True)
    plot_module.plot_all(metrics_path=offline_run["metrics_path"], out_dir=dir_b, quiet=True)
    for name in (
        "scaling_auc_vs_rows.png",
        "scaling_auc_vs_rows.html",
        "tail_calibration_reliability.png",
        "tail_calibration_reliability.html",
    ):
        digest_a = hashlib.sha256((dir_a / name).read_bytes()).hexdigest()
        digest_b = hashlib.sha256((dir_b / name).read_bytes()).hexdigest()
        assert digest_a == digest_b, "%s is not deterministic" % name


def test_plot_missing_metrics_fails_cleanly(plot_module, tmp_path, capsys):
    rc = plot_module.main(["--metrics", str(tmp_path / "missing.json"), "--out-dir", str(tmp_path), "--quiet"])
    assert rc == 2
    assert "ERROR" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Gemini-4 upgrades: recency weights, bootstrap, step-15, selective, live auth
# ---------------------------------------------------------------------------


def test_recency_weights_and_selection(benchmark_module, metrics_payload):
    frame = pd.DataFrame(
        {
            "ts_utc": pd.to_datetime(
                [
                    "2026-01-05 14:30:00+00:00",
                    "2026-01-05 15:00:00+00:00",
                    "2026-01-06 14:30:00+00:00",
                    "2026-01-07 14:30:00+00:00",
                ]
            )
        }
    )
    weights, summary = benchmark_module.recency_weights(frame, 10.0)
    assert weights.shape == (4,)
    assert weights.mean() == pytest.approx(1.0, abs=1e-9)
    assert weights[3] > weights[2] > weights[0] == weights[1]  # newer sessions weigh more
    assert summary["n_sessions"] == 3
    assert summary["effective_sample_size"] > 0
    assert summary["mean_weight"] == pytest.approx(1.0, abs=1e-6)

    rec = metrics_payload["recency_weighting"]
    assert rec["selected_half_life_sessions"] in [float(v) for v in benchmark_module.RECENCY_HALF_LIFE_CANDIDATES]
    assert len(rec["validation_results"]) == 1 + len(benchmark_module.RECENCY_HALF_LIFE_CANDIDATES)
    selected = [row for row in rec["validation_results"] if row["selected"]]
    assert len(selected) == 1 and selected[0]["half_life_sessions"] == rec["selected_half_life_sessions"]
    candidates = [row for row in rec["validation_results"] if row["half_life_sessions"] is not None]
    best = min(candidates, key=lambda row: (row["brier"], -row["half_life_sessions"]))
    assert selected[0] is best
    test_metrics = rec["test_metrics"]
    for key in ("roc_auc", "pr_auc", "brier", "bss", "log_loss", "ece", "n"):
        assert test_metrics[key] is not None
    assert rec["regime_metrics"]["high_volatility_stress"]["n"] == metrics_payload["regime_proxy"]["test_high_vol_rows"]
    assert "pr_auc_delta" in rec["comparison_vs_unweighted_full"]
    assert rec["selected_weight_summary"]["mean_weight"] == pytest.approx(1.0, abs=1e-6)


def test_weighted_rank_metrics_matches_sklearn(benchmark_module):
    from sklearn.metrics import average_precision_score, roc_auc_score

    rng = np.random.default_rng(3)
    n = 400
    y = rng.integers(0, 2, n)
    p = np.round(rng.random(n), 2)  # includes ties
    weights = rng.integers(0, 4, n).astype(float)
    prep = benchmark_module._WeightedRankMetrics(y, p, 0.5)
    got = prep.compute(weights)
    assert got["roc_auc"] == pytest.approx(roc_auc_score(y, p, sample_weight=weights), abs=1e-9)
    assert got["pr_auc"] == pytest.approx(average_precision_score(y, p, sample_weight=weights), abs=1e-9)
    clipped = np.clip(p, 1e-6, 1.0 - 1e-6)
    assert got["brier"] == pytest.approx(
        np.average((y - clipped) ** 2, weights=weights), abs=1e-9
    )


def test_bootstrap_step15_and_selective_metrics_contract(benchmark_module, metrics_payload):
    boot = metrics_payload["session_cluster_bootstrap"]
    assert boot["n_replicates"] == 1000
    assert boot["n_sessions"] == 44
    for name in ("primary_10k", "primary_full", "hgb_full", "logreg_full", "recency_full"):
        entry = boot["series"][name]
        for metric in ("roc_auc", "pr_auc", "brier", "bss"):
            ci = entry["metrics"][metric]
            assert ci["point"] is not None
            assert ci["ci_low"] is not None and ci["ci_high"] is not None
            assert ci["ci_low"] <= ci["ci_high"]
    for key in ("full_minus_10k", "recency_minus_full", "primary_minus_hgb_full"):
        assert key in boot["deltas"]

    disjoint = metrics_payload["disjoint_step15"]
    assert disjoint["step_bars"] == 15
    assert disjoint["n_rows"] == 1120 and disjoint["n_sessions"] == 44
    frame = benchmark_module.load_dataset()
    test = frame[frame["split"] == "test"].reset_index(drop=True)
    idx = benchmark_module.disjoint_step15_indices(test)
    sessions = benchmark_module.session_ids(test).to_numpy()[idx]
    for name in np.unique(sessions):
        positions = idx[sessions == name]
        assert len(positions) >= 1
        assert np.all(np.diff(positions) >= 15)

    selective = metrics_payload["selective_prediction"]
    curves = selective["curves"]["full"]["tabpfn4_offline_surrogate"]
    assert curves[0]["tau"] == 0.0 and curves[0]["coverage"] == pytest.approx(1.0)
    coverages = [point["coverage"] for point in curves]
    assert all(a >= b for a, b in zip(coverages, coverages[1:]))
    assert all(point["brier"] is not None for point in curves if point["n_selected"] > 0)
    assert "full_recency" in selective["curves"]


def test_resolve_metrics_path_preserves_live(tmp_path, benchmark_module):
    live_dir = tmp_path / "live"
    live_dir.mkdir()
    (live_dir / "metrics.json").write_text('{"meta": {"live_tabpfn_used": true}}', encoding="utf-8")
    assert benchmark_module.resolve_metrics_path(live_dir, "offline_demo").name == "metrics_offline_demo.json"
    assert benchmark_module.resolve_metrics_path(live_dir, "live").name == "metrics.json"
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    assert benchmark_module.resolve_metrics_path(fresh, "offline_demo").name == "metrics.json"


def test_live_factory_reads_credential_and_uses_v4_default(benchmark_module, monkeypatch):
    tabpfn_client = pytest.importorskip("tabpfn_client")
    captured = {}

    class FakeClientClassifier:
        def __init__(self, **kwargs):
            captured["init_kwargs"] = kwargs

    monkeypatch.setattr(benchmark_module, "load_live_credential", lambda: "unit-test-credential")
    monkeypatch.setattr(tabpfn_client, "set_access_token", lambda value: captured.update(credential_value=value))
    monkeypatch.setattr(tabpfn_client, "TabPFNClassifier", FakeClientClassifier)
    classifier, backend = benchmark_module._make_live_tabpfn_classifier()
    assert isinstance(classifier, FakeClientClassifier)
    assert backend == "tabpfn_client:v4_default"
    assert captured["init_kwargs"]["model_path"] == "v4_default"
    assert captured["init_kwargs"]["random_state"] == benchmark_module.SEED
    assert captured["credential_value"] == "unit-test-credential"
    monkeypatch.setattr(benchmark_module, "load_live_credential", lambda: None)
    with pytest.raises(RuntimeError, match="Live mode requires"):
        benchmark_module._make_live_tabpfn_classifier()


def test_demo_video_script_metrics_deck_and_guard(video_module):
    metrics_path = DOOR_DIR / "results" / "metrics.json"
    payload = video_module.load_live_metrics(metrics_path)
    assert payload["meta"]["live_tabpfn_used"] is True
    assert len(video_module.SCENES) == 6
    assert all(len(scene) > 80 for scene in video_module.SCENES)

    html = video_module.build_deck_html(
        DOOR_DIR / "results" / "scaling_auc_vs_rows.png",
        DOOR_DIR / "results" / "tail_calibration_reliability.png",
    )
    for index in range(1, 7):
        assert 'id="s%d"' % index in html
    assert html.count('class="scene"') == 6
    assert "__CHART1__" not in html and "__CHART2__" not in html
    assert html.count("data:image/png;base64,") == 2
    assert "Live run:" in html and "Live cluster" not in html
    assert "Full context · 74,579 rows · live" in html
    assert "Baselines · full context · test" in html
    assert "raw BSS <b>+0.000016</b> · ECE <b>0.0242</b>" in html
    assert "/Users/" not in html and "/home/" not in html and "file://" not in html

    script_text = (DOOR_DIR / "VIDEO_SCRIPT.md").read_text(encoding="utf-8")
    narration_rows = re.findall(r'^\|\s*[^|]+\|[^|]+\|\s*"(.+)"\s*\|\s*$', script_text, flags=re.M)
    assert narration_rows == video_module.SCENES

    drift = json.loads(json.dumps(payload))
    drift["meta"]["offline_surrogate"] = True
    with pytest.raises(RuntimeError, match="offline-demo"):
        video_module.verify_metrics(drift)
    drift = json.loads(json.dumps(payload))
    full = [row for row in drift["results"] if row["context"]["label"] == "full"][0]
    full["metrics"]["tabpfn4_live"]["pr_auc"] = 0.49
    with pytest.raises(RuntimeError, match="no longer matches"):
        video_module.verify_metrics(drift)
    with pytest.raises(FileNotFoundError):
        video_module.load_live_metrics(DOOR_DIR / "results" / "does_not_exist.json")


def test_demo_video_script_timeline_assembly(video_module, tmp_path, monkeypatch):
    clips = []
    for index in range(6):
        clip = tmp_path / ("clip%d.wav" % index)
        pcm = b"\x01\x00" * (48000 // 2)  # 0.5 s tone-like PCM per scene
        video_module.write_wav_mono48k(clip, pcm)
        clips.append(clip)
    monkeypatch.setattr(video_module, "probe_duration", lambda path: 0.5)

    timeline, pcm = video_module.assemble_voice_track(clips)
    assert timeline["total_duration"] == pytest.approx(0.25 + 6 * 0.7)
    assert timeline["scene_starts"] == pytest.approx([0.25 + 0.7 * i for i in range(6)])
    assert timeline["voice_starts"] == pytest.approx([0.25 + 0.7 * i + 0.10 for i in range(6)])
    assert len(pcm) == round(timeline["total_duration"] * 48000) * 2
    assert pcm[: round(0.25 * 48000) * 2] == b"\x00" * (round(0.25 * 48000) * 2)
    assert pcm[round(0.35 * 48000) * 2 : round(0.35 * 48000) * 2 + 4] == b"\x01\x00\x01\x00"

    with pytest.raises(RuntimeError, match="hard cap"):
        video_module.assemble_voice_track(clips, max_duration=3.0)
    with pytest.raises(ValueError, match="Expected 6"):
        video_module.assemble_voice_track(clips[:5])

    frames = [tmp_path / ("scene%d.png" % i) for i in range(1, 7)]
    concat = tmp_path / "concat.txt"
    video_module.write_concat_file(frames, timeline["scene_durations"], concat)
    lines = concat.read_text(encoding="utf-8").splitlines()
    assert sum(line.startswith("file '") for line in lines) == 7
    assert sum(line.startswith("duration ") for line in lines) == 6
    assert lines[-1].startswith("file '") and lines[-1].endswith("scene6.png'")


def test_demo_video_script_cli_errors_are_clean(video_module, tmp_path, capsys, monkeypatch):
    not_a_dir = tmp_path / "workfile"
    not_a_dir.write_text("x", encoding="utf-8")
    rc = video_module.main(["--work-dir", str(not_a_dir)])
    assert rc == 2
    err = capsys.readouterr().err
    assert "ERROR:" in err and "Traceback" not in err and "not a directory" in err

    bad_metrics = tmp_path / "bad.json"
    bad_metrics.write_text(
        json.dumps({"meta": {"execution_mode": "live", "live_tabpfn_used": True, "offline_surrogate": False, "tabpfn_arm_id": "tabpfn4_live"}}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Unexpected dataset path"):
        video_module.load_live_metrics(bad_metrics)

    bad_nested = json.loads((DOOR_DIR / "results" / "metrics.json").read_text(encoding="utf-8"))
    ten_k = next(row for row in bad_nested["results"] if row["context"]["label"] == "10k")
    del ten_k["metrics"]["tabpfn4_live"]["pr_auc"]
    bad_nested_path = tmp_path / "bad_nested.json"
    bad_nested_path.write_text(json.dumps(bad_nested), encoding="utf-8")
    with pytest.raises(RuntimeError, match="missing or has malformed fields"):
        video_module.load_live_metrics(bad_nested_path)

    monkeypatch.setattr(video_module, "verify_metrics", lambda payload: None)

    def _preflight_fail(voice):
        raise RuntimeError("`kokoro-onnx` required for test")

    called = {"render": False}

    def _fake_render(html, work_dir):
        called["render"] = True
        return []

    monkeypatch.setattr(video_module, "preflight_environment", _preflight_fail)
    monkeypatch.setattr(video_module, "render_scene_frames", _fake_render)
    rc = video_module.main(["--work-dir", str(tmp_path / "preflight_work")])
    assert rc == 2
    err = capsys.readouterr().err
    assert "ERROR:" in err and "Traceback" not in err and called["render"] is False

    rc = video_module.main(["--speed", "0"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "ERROR:" in err and "--speed" in err


def test_demo_video_script_kokoro_voice_pipeline(video_module, tmp_path, monkeypatch):
    from shared import tts_voice

    normalized = tts_voice.normalize_narration(
        "TabPFN-4 beats HistGB on PR-AUC and ROC-AUC with Brier and recency weighting; TabPFN scales."
    )
    assert normalized == (
        "Tab P F N four beats Hist G B on P R A U C and R O C A U C with Bryer and reesency weighting; Tab P F N scales."
    )
    pcm = tts_voice.float_to_pcm16(np.array([0.0, 0.5, -0.5, 2.0], dtype=np.float32))
    assert len(pcm) == 8
    assert pcm[:2] == b"\x00\x00"
    resampled = tts_voice.resample_to_48k(np.ones(10, dtype=np.float32), 24000)
    assert len(resampled) == 20
    assert video_module.MAX_DURATION_SECONDS == 240.0
    assert video_module.DEFAULT_VOICE == "af_heart" == tts_voice.DEFAULT_VOICE
    assert video_module.DEFAULT_SPEED == 1.1 == tts_voice.DEFAULT_SPEED

    model_dir = tmp_path / "kokoro-model"
    model_dir.mkdir()
    model_path = model_dir / tts_voice.KOKORO_MODEL_NAME
    voices_path = model_dir / tts_voice.KOKORO_VOICES_NAME
    model_bytes, voices_bytes = b"model", b"voices"
    model_path.write_bytes(model_bytes)
    voices_path.write_bytes(voices_bytes)
    monkeypatch.setattr(tts_voice, "KOKORO_MODEL_SIZE", len(model_bytes))
    monkeypatch.setattr(tts_voice, "KOKORO_MODEL_SHA256", hashlib.sha256(model_bytes).hexdigest())
    monkeypatch.setattr(tts_voice, "KOKORO_VOICES_SIZE", len(voices_bytes))
    monkeypatch.setattr(tts_voice, "KOKORO_VOICES_SHA256", hashlib.sha256(voices_bytes).hexdigest())
    assert tts_voice.ensure_model(model_dir) == (model_path, voices_path)
    assert video_module.ensure_kokoro_model(model_dir) == (model_path, voices_path)

    # A corrupt cached file is replaced by a verified download; a failed download is a clean error.
    downloads = []

    def _fake_download(url, target, expected_size, expected_sha256):
        downloads.append(target.name)
        target.write_bytes(model_bytes if target.name == tts_voice.KOKORO_MODEL_NAME else voices_bytes)

    model_path.write_bytes(b"corrupt")
    monkeypatch.setattr(tts_voice, "_download_file", _fake_download)
    assert tts_voice.ensure_model(model_dir) == (model_path, voices_path)
    assert downloads == [tts_voice.KOKORO_MODEL_NAME]

    def _broken_download(url, target, expected_size, expected_sha256):
        raise RuntimeError("network down")

    model_path.write_bytes(b"corrupt")
    monkeypatch.setattr(tts_voice, "_download_file", _broken_download)
    with pytest.raises(RuntimeError, match="missing or corrupt"):
        tts_voice.ensure_model(model_dir)
    model_path.write_bytes(model_bytes)

    created = []

    class FakeKokoro:
        def __init__(self, model, voices):
            if model.endswith("bad.onnx"):
                raise ValueError("InvalidProtobuf")
            self.model, self.voices = model, voices

        def get_voices(self):
            return ["af_heart"]

        def create(self, text, voice, speed, lang, sentence_pause, clause_pause):
            created.append((text, voice, speed, lang, sentence_pause, clause_pause))
            return np.zeros(2400, dtype=np.float32), 24000

    fake_module = types.ModuleType("kokoro_onnx")
    fake_module.Kokoro = FakeKokoro
    monkeypatch.setitem(sys.modules, "kokoro_onnx", fake_module)
    real_preflight = tts_voice.preflight_environment
    monkeypatch.setattr(tts_voice, "preflight_environment", lambda voice: None)

    clips = video_module.synthesize_voice_clips(["one", "two"], tmp_path, "af_heart", 1.1, model_dir)
    assert [clip.name for clip in clips] == ["scene1.wav", "scene2.wav"]
    assert created[0] == ("one", "af_heart", 1.1, "en-us", tts_voice.SENTENCE_PAUSE, tts_voice.CLAUSE_PAUSE)
    for clip in clips:
        with wave.open(str(clip), "rb") as handle:
            assert handle.getframerate() == 48000
            assert handle.getnchannels() == 1
            assert handle.getsampwidth() == 2
            assert handle.getnframes() == 4800
    with pytest.raises(RuntimeError, match="Unknown Kokoro voice"):
        video_module.synthesize_voice_clips(["one"], tmp_path, "not_a_voice", 1.1, model_dir)

    monkeypatch.setattr(
        tts_voice,
        "ensure_model",
        lambda model_dir=None: (tmp_path / "bad.onnx", voices_path),
    )
    with pytest.raises(RuntimeError, match="Could not load the Kokoro model"):
        video_module.synthesize_voice_clips(["one"], tmp_path, "af_heart", 1.1, model_dir)

    real_find_spec = tts_voice.importlib.util.find_spec

    def _no_kokoro(name):
        return None if name == "kokoro_onnx" else real_find_spec(name)

    monkeypatch.setattr(tts_voice.importlib.util, "find_spec", _no_kokoro)
    monkeypatch.setattr(tts_voice.shutil, "which", lambda tool: "/usr/bin/" + tool)
    monkeypatch.setattr(tts_voice, "preflight_environment", real_preflight)
    with pytest.raises(RuntimeError, match="kokoro-onnx"):
        video_module.preflight_environment("af_heart")


def test_committed_metrics_are_live_tabpfn4(benchmark_module, plot_module):
    payload = json.loads((DOOR_DIR / "results" / "metrics.json").read_text(encoding="utf-8"))
    meta = payload["meta"]
    assert meta["execution_mode"] == "live"
    assert meta["live_tabpfn_used"] is True
    assert meta["offline_surrogate"] is False
    assert meta["tabpfn_arm_id"] == "tabpfn4_live"
    assert "live" in meta["tabpfn_engine_label"].lower()
    assert payload["live_api"]["client"] == "tabpfn_client"
    assert payload["live_api"]["estimated_credits_total_for_artifacts"] > 0
    full = [row for row in payload["results"] if row["context"]["label"] == "full"][0]
    assert full["metrics"]["tabpfn4_live"]["n"] == 16800
    assert payload["session_cluster_bootstrap"]["n_replicates"] == 1000
    assert payload["recency_weighting"]["selected_half_life_sessions"] in payload["recency_weighting"]["half_life_candidates_sessions"]
    copy1 = plot_module.scaling_copy(payload)
    copy2 = plot_module.reliability_copy(payload)
    assert "live" in copy1["title"].lower() and "live" in copy2["title"].lower()
    assert "live tabpfn-4 api" in copy1["takeaway"].lower()
