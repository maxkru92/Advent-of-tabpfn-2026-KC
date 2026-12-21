"""Tests for metrics, calibration, disjoint step-15 subsets and block bootstrap."""
from __future__ import annotations

import numpy as np
import pandas as pd


def test_compute_metrics_perfect_and_climatology(metrics_module):
    y = np.array([0, 0, 1, 1, 0, 1, 1, 0], dtype=int)
    perfect = np.where(y == 1, 0.99, 0.01)
    m = metrics_module.compute_metrics(y, perfect, reference_rate=0.5)
    assert m["accuracy"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["pr_auc"] == 1.0
    assert m["bss"] > 0.99
    assert m["ece"] <= 0.0101
    assert set(["accuracy", "roc_auc", "pr_auc", "brier", "bss", "log_loss", "ece"]).issubset(m)
    assert m["ece_bins"] == 10

    rate = float(y.mean())
    clim = metrics_module.compute_metrics(y, np.full(len(y), rate), reference_rate=rate)
    assert clim["roc_auc"] is None
    assert clim["pr_auc"] is None
    assert abs(clim["bss"]) < 1e-6


def test_ece_quantile_bins_and_reliability(metrics_module):
    y = (np.arange(200) % 2).astype(int)
    p = np.full(200, 0.5)
    m = metrics_module.compute_metrics(y, p, reference_rate=0.5)
    assert 0.0 <= m["ece"] <= 1.0
    bins = metrics_module.reliability_bins(y, p, n_bins=10)
    assert len(bins) >= 1
    assert sum(b["count"] for b in bins) == 200


def test_disjoint_step15_has_no_overlap(metrics_module):
    ts = pd.date_range("2026-01-01", periods=60, freq="1min", tz="UTC")
    idx = metrics_module.disjoint_step15_indices(ts, step_minutes=15)
    assert len(idx) == 4
    chosen = ts[idx]
    assert (chosen[1:] - chosen[:-1]).min() >= pd.Timedelta(minutes=15)


def test_day_block_bootstrap_paired_ci_deterministic(metrics_module):
    rng = np.random.default_rng(0)
    ts = pd.date_range("2026-01-01", periods=600, freq="1min", tz="UTC")
    days = (ts - ts[0]).days
    y = rng.integers(0, 2, size=600)
    p_good = np.clip(0.2 + 0.6 * y + rng.normal(0, 0.05, size=600), 0.01, 0.99)
    p_bad = np.clip(0.5 + rng.normal(0, 0.05, size=600), 0.01, 0.99)
    series = {"good": p_good, "bad": p_bad}
    refs = {"good": 0.5, "bad": 0.5}
    first = metrics_module.day_block_bootstrap(
        y, ts, series, refs, [("good_minus_bad", "good", "bad")], n_replicates=40, seed=1
    )
    second = metrics_module.day_block_bootstrap(
        y, ts, series, refs, [("good_minus_bad", "good", "bad")], n_replicates=40, seed=1
    )
    assert first == second
    assert first["n_replicates"] == 40
    assert first["block_unit"] == "UTC calendar day"
    comp = first["comparisons"]["good_minus_bad"]["metrics"]
    for metric in ("accuracy", "roc_auc", "pr_auc", "brier", "bss", "log_loss"):
        assert metric in comp
        assert comp[metric]["ci_low"] <= comp[metric]["ci_high"]
    assert comp["brier"]["delta"] < 0
    assert comp["bss"]["delta"] > 0
