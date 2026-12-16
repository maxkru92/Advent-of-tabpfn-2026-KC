#!/usr/bin/env python3
"""Door 15 relational benchmark: TabPFN-Rel vs single-table, manual PIT and leaky trap.

Modes
-----
* ``--offline-demo`` (default): seeded benchmark on the official splits using
  scikit-learn HistGradientBoosting surrogates for both TabPFN arms. No network,
  no credentials, < 15 s. When live results already exist in
  ``results/metrics.json``, the default offline check writes its artifacts to
  ``results/metrics_offline_demo.json`` so live artifacts are never overwritten.
* ``--live``: hosted TabPFN-4 (``tabpfn_client.TabPFNClassifier``,
  ``model_path="v4_default"``) for Manual PIT + TabPFN-4 and hosted TabPFN-Rel
  (``tabpfn_rel.TabPFNRel(model="client")`` with ``PredictiveContext`` and an
  ``at_timestamp`` cutoff) on the 4-table RPI star schema. Credentials come from
  the repository ``.env`` (or environment); missing credentials fail closed
  with exit code 2 before any network call.

Five comparison arms:
1. Single-Table (``es_hourly_bars`` only, HistGradientBoosting)
2. Manual PIT Flattening + GBDT (18 handcrafted PIT features, HistGradientBoosting)
3. Manual PIT Flattening + TabPFN-4 (hosted ``v4_default`` in live mode)
4. TabPFN-Rel (hosted ``TabPFNRel(model="client")`` RPI schema in live mode)
5. Red-team negative control: Leaky-Naive-SQL-Join (grouped on ``session_id``
   with NO ``ts_utc <= anchor_ts`` temporal cap; deliberately leaks future rows)

``results/metrics.json`` is compact (no raw probability arrays) and
wall-clock-free; timings go to ``results/timing.json`` and row-level test
probabilities to ``results/predictions_test.csv``.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

SRC_DIR = Path(__file__).resolve().parent
DOOR_DIR = SRC_DIR.parent
REPO_ROOT = DOOR_DIR.parent
for _path in (str(SRC_DIR), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from glue_loc import count_glue_loc, count_glue_loc_source  # noqa: E402
from leaky_join import build_leaky_naive_join  # noqa: E402
from live_backends import (  # noqa: E402
    LiveModeUnavailable,
    build_tabpfn_rel_spec,
    configure_live_auth,
    run_tabpfn4_live,
    run_tabpfn_rel_live,
)
from manual_flattening import (  # noqa: E402
    BASE_ES_FEATURES,
    MANUAL_FEATURE_NAMES,
    MANUAL_SETUP_STEPS,
    build_manual_flattened,
)
from relational_loader import (  # noqa: E402
    NON_FEATURE_COLUMNS,
    load_auto_joined,
)
from relational_schema import (  # noqa: E402
    DEFAULT_REL_DIR,
    DEFAULT_SOURCE,
    GEX_PROXY_DISCLOSURE,
    GEX_PROXY_FORMULAS,
    build_relational_tables,
    table_stats,
    write_relational_tables,
)

SEED = 20261216
DEFAULT_METRICS_PATH = DOOR_DIR / "results" / "metrics.json"
MANUAL_FLATTENING_PATH = SRC_DIR / "manual_flattening.py"
LEAKY_JOIN_PATH = SRC_DIR / "leaky_join.py"
RELATIONAL_LOADER_PATH = SRC_DIR / "relational_loader.py"
RELATIONAL_SCHEMA_PATH = SRC_DIR / "relational_schema.py"
SPLITS = ("train", "validation", "test")
ARM_KEYS = (
    "single_table",
    "manual_flattening_gbdt",
    "manual_flattening_tabpfn4",
    "tabpfn_rel",
    "leaky_naive_join",
)
ELIGIBLE_ARM_KEYS = (
    "single_table",
    "manual_flattening_gbdt",
    "manual_flattening_tabpfn4",
    "tabpfn_rel",
)
LEAKY_ARM_KEY = "leaky_naive_join"


class LeakageError(ValueError):
    """Raised when the PIT / chronological split contract is violated."""


# ---------------------------------------------------------------------------
# PIT / schema guards
# ---------------------------------------------------------------------------


def assert_chronological_split(frame: pd.DataFrame) -> Dict[str, int]:
    """Validate the official split contract and timestamp ordering."""
    for column in ("ts_utc", "split", "target"):
        if column not in frame.columns:
            raise LeakageError("Missing required column: %s" % column)
    if not frame["ts_utc"].is_monotonic_increasing:
        raise LeakageError("Rows are not in chronological ts_utc order")
    if frame["target"].isna().any():
        raise LeakageError("Target contains NaN")
    if not set(frame["target"].unique()).issubset({0, 1}):
        raise LeakageError("Target must be binary 0/1")
    counts: Dict[str, int] = {}
    boundaries: Dict[str, Tuple[pd.Timestamp, pd.Timestamp]] = {}
    for split in SPLITS:
        part = frame[frame["split"] == split]
        if part.empty:
            raise LeakageError("Split %r is empty" % split)
        counts[split] = int(len(part))
        boundaries[split] = (part["ts_utc"].min(), part["ts_utc"].max())
    if not boundaries["train"][1] < boundaries["validation"][0]:
        raise LeakageError("Train timestamps overlap/come after validation")
    if not boundaries["validation"][1] < boundaries["test"][0]:
        raise LeakageError("Validation timestamps overlap/come after test")
    return counts


def assert_no_target_leakage(feature_columns: Sequence[str]) -> None:
    forbidden = {"target", "split", "session_id", "ts_utc"}
    leaked = sorted(forbidden.intersection(feature_columns))
    if leaked:
        raise LeakageError("Forbidden leakage columns in features: %s" % ", ".join(leaked))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def expected_calibration_error(y_true: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Equal-width ECE over [0, 1], weighted by bin count."""
    y = np.asarray(y_true, dtype=float)
    probs = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    if len(y) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lower, upper = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lower) & (probs <= upper)
        else:
            mask = (probs >= lower) & (probs < upper)
        count = int(mask.sum())
        if count == 0:
            continue
        ece += (count / float(len(y))) * abs(float(probs[mask].mean()) - float(y[mask].mean()))
    return float(ece)


def brier_skill_score(brier: float, brier_reference: float) -> float:
    if brier_reference <= 0:
        raise ValueError("Reference Brier score must be positive")
    return float(1.0 - brier / brier_reference)


def compute_metrics(
    y_true: np.ndarray,
    p: np.ndarray,
    p_climatology: float,
) -> Dict[str, Optional[float]]:
    """Return ROC-AUC, PR-AUC, Brier, BSS (vs climatology), log-loss, ECE."""
    y = np.asarray(y_true, dtype=int)
    probs = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    brier = float(brier_score_loss(y, probs))
    ref = np.full(len(y), float(p_climatology))
    brier_ref = float(brier_score_loss(y, np.clip(ref, 1e-6, 1.0 - 1e-6)))
    roc: Optional[float]
    pr: Optional[float]
    if np.unique(probs).size > 1:
        roc = float(roc_auc_score(y, probs))
        pr = float(average_precision_score(y, probs))
    else:
        roc = None
        pr = None
    return {
        "roc_auc": round(roc, 6) if roc is not None else None,
        "pr_auc": round(pr, 6) if pr is not None else None,
        "brier": round(brier, 6),
        "brier_skill_score": round(brier_skill_score(brier, brier_ref), 6),
        "log_loss": round(float(log_loss(y, probs, labels=[0, 1])), 6),
        "ece": round(expected_calibration_error(y, probs), 6),
    }


# ---------------------------------------------------------------------------
# Arms: feature preparation
# ---------------------------------------------------------------------------


def prepare_single_table_frame(tables: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, List[str]]:
    es = tables["es_hourly_bars"].sort_values("ts_utc", kind="mergesort").reset_index(drop=True)
    return es, list(BASE_ES_FEATURES)


def prepare_manual_frame(tables: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, List[str]]:
    flat, feature_columns, _ = build_manual_flattened(tables)
    return flat, feature_columns


def prepare_relational_frame(
    rel_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, List[str], List[Dict[str, Any]], Dict[str, Any]]:
    joined, feature_columns, trace, schema = load_auto_joined(rel_dir=rel_dir)
    assert_no_target_leakage(feature_columns)
    joined = joined.sort_values("ts_utc", kind="mergesort").reset_index(drop=True)
    return joined, feature_columns, trace, schema


def prepare_leaky_frame(
    tables: Dict[str, pd.DataFrame],
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    frame, feature_columns, engineered = build_leaky_naive_join(tables)
    assert_no_target_leakage(feature_columns)
    frame = frame.sort_values("ts_utc", kind="mergesort").reset_index(drop=True)
    return frame, feature_columns, engineered


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def _make_gbdt(seed: int, max_iter: int = 100, max_leaf_nodes: int = 15) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=0.05,
        max_depth=4,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=seed,
    )


def _load_live_tabpfn_backend(seed: int) -> Tuple[Callable[[], Any], str]:
    """Return ``(classifier_factory, backend_name)`` for tabpfn-client v4_default."""
    configure_live_auth()
    try:
        from tabpfn_client import TabPFNClassifier  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on optional install
        raise LiveModeUnavailable(
            "Live TabPFN backend unavailable (tabpfn_client: %s: %s)"
            % (type(exc).__name__, exc)
        ) from None
    return (
        lambda: TabPFNClassifier(model_path="v4_default", random_state=int(seed)),
        "tabpfn_client_v4_default",
    )


class TabPFNRelAdapter:
    """Two-mode frame adapter with an identical predict_proba interface.

    Used as the deterministic offline surrogate and as the injection point for
    mocked live tests. The real live TabPFN-Rel arm in ``run_benchmark`` goes
    through the relational predictive interface (``run_tabpfn_rel_live``).
    """

    display_name = "TabPFN-Rel · offline demo"
    live_used = False

    def __init__(
        self,
        mode: str = "offline-demo",
        seed: int = SEED,
        classifier_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        normalized = str(mode).replace("_", "-")
        if normalized not in ("offline-demo", "live"):
            raise ValueError("mode must be 'offline-demo' or 'live', got %r" % mode)
        self.mode = normalized
        self.seed = seed
        self._model: Any = None
        if normalized == "live":
            if classifier_factory is None:
                classifier_factory, backend = _load_live_tabpfn_backend(seed)
            else:
                backend = "injected_live_tabpfn"
            self._classifier_factory = classifier_factory
            self.engine = backend
            self.display_name = "TabPFN-Rel · live"
            self.live_used = True
        else:
            self._classifier_factory = None
            self.engine = "sklearn_hist_gradient_boosting_surrogate"
            self.display_name = "TabPFN-Rel · offline demo"
            self.live_used = False

    def fit(self, X_train: pd.DataFrame, y_train: np.ndarray) -> "TabPFNRelAdapter":
        if self.mode == "live":
            assert self._classifier_factory is not None
            self._model = self._classifier_factory()
            self._model.fit(X_train, np.asarray(y_train, dtype=int))
        else:
            self._model = _make_gbdt(self.seed, max_iter=140, max_leaf_nodes=23)
            self._model.fit(X_train, np.asarray(y_train, dtype=int))
        return self

    def predict_proba(self, X_test: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("TabPFNRelAdapter must be fitted before predict_proba")
        proba = np.asarray(self._model.predict_proba(X_test), dtype=float)
        if proba.ndim == 2:
            proba = proba[:, 1]
        return np.clip(proba.ravel(), 1e-6, 1.0 - 1e-6)


def _evaluate_model(
    model: Any,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
) -> np.ndarray:
    model.fit(X_train, y_train)
    proba = np.asarray(model.predict_proba(X_test), dtype=float)
    if proba.ndim == 2:
        proba = proba[:, 1]
    return np.clip(proba.ravel(), 1e-6, 1.0 - 1e-6)


def _relative_repo_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def _artifact_paths(metrics_path: Path) -> Tuple[Path, Path]:
    name = metrics_path.name
    if name == "metrics.json":
        return metrics_path.parent / "timing.json", metrics_path.parent / "predictions_test.csv"
    if name == "metrics_offline_demo.json":
        return (
            metrics_path.parent / "timing_offline_demo.json",
            metrics_path.parent / "predictions_test_offline_demo.csv",
        )
    stem = metrics_path.with_suffix("").name
    return (
        metrics_path.parent / ("timing_" + stem + ".json"),
        metrics_path.parent / ("predictions_" + stem + ".csv"),
    )


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run_benchmark(
    execution_mode: str = "offline-demo",
    seed: int = SEED,
    rel_dir: Optional[Path] = None,
    out_path: Optional[Path] = None,
    adapter: Optional[Any] = None,
    tabpfn4_adapter: Optional[Any] = None,
    write: bool = True,
    env_path: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run the five-arm relational benchmark and return the metrics dict."""
    normalized = str(execution_mode).replace("_", "-")
    if normalized not in ("offline-demo", "live"):
        raise ValueError("execution_mode must be 'offline-demo' or 'live'")
    live = normalized == "live"
    wall_start = time.perf_counter()

    rel_target_dir = Path(rel_dir) if rel_dir is not None else DEFAULT_REL_DIR
    # With the default committed relational directory, avoid rewriting tracked
    # Parquet files (format metadata can churn across pyarrow versions). Write
    # only when an explicit rel_dir is requested or required files are missing.
    required_rel_files = (
        "market_sessions.parquet",
        "es_hourly_bars.parquet",
        "vix_term_structure.parquet",
        "gex_microstructure.parquet",
        "schema.json",
    )
    write_tables = (rel_dir is not None) or not all(
        (rel_target_dir / name).is_file() for name in required_rel_files
    )
    tables = build_relational_tables(out_dir=rel_target_dir, write=write_tables)
    schema_source = pd.read_parquet(DEFAULT_SOURCE)
    es_frame = tables["es_hourly_bars"]
    split_counts = assert_chronological_split(es_frame)
    if split_counts != {"train": 2915, "validation": 625, "test": 624}:
        raise LeakageError("Unexpected official split counts: %r" % split_counts)
    if len(es_frame) != len(schema_source):
        raise LeakageError("Relational schema row count differs from shared dataset")

    # --- Arm preparation ----------------------------------------------------
    single_frame, single_features = prepare_single_table_frame(tables)
    assert_no_target_leakage(single_features)

    fe_start = time.perf_counter()
    manual_frame, manual_features = prepare_manual_frame(tables)
    manual_feature_engineering_ms = (time.perf_counter() - fe_start) * 1000.0
    assert_no_target_leakage(manual_features)

    leaky_start = time.perf_counter()
    leaky_frame, leaky_features, leaky_engineered = prepare_leaky_frame(tables)
    leaky_feature_engineering_ms = (time.perf_counter() - leaky_start) * 1000.0

    rel_frame, rel_features, join_trace, schema = prepare_relational_frame(rel_target_dir)
    if len(rel_frame) != len(es_frame):
        raise LeakageError("Relational auto-join changed the row count")

    train_mask = es_frame["split"] == "train"
    valid_mask = es_frame["split"] == "validation"
    test_mask = es_frame["split"] == "test"
    y_train = es_frame.loc[train_mask, "target"].to_numpy(dtype=int)
    y_test = es_frame.loc[test_mask, "target"].to_numpy(dtype=int)
    climatology_p = float(y_train.mean())
    climatology_metrics = compute_metrics(y_test, np.full(len(y_test), climatology_p), climatology_p)

    arm_runtime_ms: Dict[str, float] = {}
    arm_probas: Dict[str, np.ndarray] = {}
    arms: Dict[str, Any] = {}
    tabpfn_rel_live_info: Optional[Dict[str, Any]] = None
    rpi_timing: Optional[Dict[str, float]] = None

    def _store_arm(
        key: str,
        label: str,
        engine: str,
        features: Sequence[str],
        proba: np.ndarray,
        runtime_ms: float,
        feature_count: Optional[int] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        metrics = compute_metrics(y_test, proba, climatology_p)
        arm_entry: Dict[str, Any] = {
            "label": label,
            "engine": engine,
            "is_leaky_control": key == LEAKY_ARM_KEY,
            "eligible_for_decision": key in ELIGIBLE_ARM_KEYS,
            "metrics": metrics,
            "feature_count": int(len(features) if feature_count is None else feature_count),
            "rows_train": int(train_mask.sum()),
            "rows_validation": int(valid_mask.sum()),
            "rows_test": int(test_mask.sum()),
            "probability_summary": {
                "min": round(float(np.min(proba)), 6),
                "mean": round(float(np.mean(proba)), 6),
                "max": round(float(np.max(proba)), 6),
            },
        }
        if extra:
            arm_entry.update(extra)
        arms[key] = arm_entry
        arm_probas[key] = np.asarray(proba, dtype=float)
        arm_runtime_ms[key] = round(float(runtime_ms), 3)

    # --- Arm 1: Single-Table -------------------------------------------------
    X_train = single_frame.loc[train_mask, single_features]
    X_test = single_frame.loc[test_mask, single_features]
    started = time.perf_counter()
    proba = _evaluate_model(_make_gbdt(seed), X_train, y_train, X_test)
    _store_arm(
        "single_table",
        "Single-Table",
        "sklearn_hist_gradient_boosting",
        single_features,
        proba,
        (time.perf_counter() - started) * 1000.0,
    )

    # --- Arm 2: Manual PIT Flattening + GBDT ---------------------------------
    X_train = manual_frame.loc[train_mask, manual_features]
    X_test = manual_frame.loc[test_mask, manual_features]
    started = time.perf_counter()
    proba = _evaluate_model(_make_gbdt(seed), X_train, y_train, X_test)
    _store_arm(
        "manual_flattening_gbdt",
        "Manual Flattening + GBDT",
        "sklearn_hist_gradient_boosting",
        manual_features,
        proba,
        (time.perf_counter() - started) * 1000.0,
    )

    # --- Arm 3: Manual PIT Flattening + TabPFN-4 -----------------------------
    X_train = manual_frame.loc[train_mask, manual_features]
    X_test = manual_frame.loc[test_mask, manual_features]
    started = time.perf_counter()
    if live:
        if tabpfn4_adapter is not None:
            proba = _evaluate_model(tabpfn4_adapter, X_train, y_train, X_test)
            engine = getattr(tabpfn4_adapter, "engine", "mock_live_tabpfn4")
            label = getattr(tabpfn4_adapter, "display_name", "Manual PIT + TabPFN-4 · mock live")
        else:
            proba = run_tabpfn4_live(X_train, y_train, X_test, seed=seed, env_path=env_path)
            engine = "tabpfn_client_v4_default"
            label = "Manual PIT + TabPFN-4 · live"
    else:
        proba = _evaluate_model(
            _make_gbdt(seed, max_iter=160, max_leaf_nodes=23), X_train, y_train, X_test
        )
        engine = "sklearn_hist_gradient_boosting_surrogate"
        label = "Manual PIT + TabPFN-4 · offline demo surrogate"
    _store_arm(
        "manual_flattening_tabpfn4",
        label,
        engine,
        manual_features,
        proba,
        (time.perf_counter() - started) * 1000.0,
    )

    # --- Arm 4: TabPFN-Rel ---------------------------------------------------
    started = time.perf_counter()
    if live and adapter is None:
        with tempfile.TemporaryDirectory(prefix="door15_rpi_") as tmp_dir:
            proba, info = run_tabpfn_rel_live(
                tables, work_dir=Path(tmp_dir), seed=seed, env_path=env_path
            )
        tabpfn_rel_live_info = {
            k: v for k, v in info.items() if k not in ("fit_seconds", "predict_seconds")
        }
        rpi_timing = {
            "fit_seconds": float(info.get("fit_seconds", 0.0)),
            "predict_seconds": float(info.get("predict_seconds", 0.0)),
        }
        _store_arm(
            "tabpfn_rel",
            "TabPFN-Rel · live RPI (tabpfn-rel client)",
            info["engine"],
            rel_features,
            proba,
            (time.perf_counter() - started) * 1000.0,
            feature_count=info.get("feature_count") or 30,
            extra={"rpi": tabpfn_rel_live_info},
        )
    else:
        rel_adapter = adapter if adapter is not None else TabPFNRelAdapter(mode=normalized, seed=seed)
        proba = _evaluate_model(
            rel_adapter,
            rel_frame.loc[train_mask, rel_features],
            y_train,
            rel_frame.loc[test_mask, rel_features],
        )
        _store_arm(
            "tabpfn_rel",
            getattr(rel_adapter, "display_name", "TabPFN-Rel"),
            getattr(rel_adapter, "engine", "tabpfn_rel_adapter"),
            rel_features,
            proba,
            (time.perf_counter() - started) * 1000.0,
        )

    # --- Arm 5: Leaky-Naive-SQL-Join negative control ------------------------
    X_train = leaky_frame.loc[train_mask, leaky_features]
    X_test = leaky_frame.loc[test_mask, leaky_features]
    started = time.perf_counter()
    proba = _evaluate_model(_make_gbdt(seed), X_train, y_train, X_test)
    _store_arm(
        LEAKY_ARM_KEY,
        "Leaky-Naive-SQL-Join (TRAP — future leakage)",
        "sklearn_hist_gradient_boosting_leaky_control",
        leaky_features,
        proba,
        (time.perf_counter() - started) * 1000.0,
        extra={"leakage_features": len(leaky_engineered)},
    )
    del leaky_engineered

    # --- Leakage trap summary ------------------------------------------------
    clean_ref = arms["manual_flattening_gbdt"]["metrics"]
    leak_m = arms[LEAKY_ARM_KEY]["metrics"]
    leakage_inflation = {
        "reference_arm": "manual_flattening_gbdt",
        "reference_label": arms["manual_flattening_gbdt"]["label"],
        "roc_auc_delta": round(float(leak_m["roc_auc"]) - float(clean_ref["roc_auc"]), 6),
        "pr_auc_delta": round(float(leak_m["pr_auc"]) - float(clean_ref["pr_auc"]), 6),
        "brier_delta": round(float(leak_m["brier"]) - float(clean_ref["brier"]), 6),
        "bss_delta": round(
            float(leak_m["brier_skill_score"]) - float(clean_ref["brier_skill_score"]), 6
        ),
        "note": (
            "Leaky-Naive-SQL-Join groups by session_id without a ts_utc <= anchor_ts cutoff and "
            "includes future within-session aggregates and next-bar values. The illusion is "
            "excluded from the deployment decision rule."
        ),
    }

    # --- Complexity accounting ------------------------------------------------
    single_loc = count_glue_loc_source(inspect.getsource(prepare_single_table_frame))
    rel_loc = count_glue_loc_source(inspect.getsource(prepare_relational_frame))
    rpi_loc = count_glue_loc_source(inspect.getsource(build_tabpfn_rel_spec))
    manual_loc = count_glue_loc(MANUAL_FLATTENING_PATH) + count_glue_loc_source(
        inspect.getsource(prepare_manual_frame)
    )
    leaky_loc = manual_loc + count_glue_loc(LEAKY_JOIN_PATH)
    generic_loader_loc = count_glue_loc(RELATIONAL_LOADER_PATH)
    schema_builder_loc = count_glue_loc(RELATIONAL_SCHEMA_PATH)

    complexity = {
        "definition": (
            "Lines of Glue Code = token-bearing physical lines of bespoke dataset-preparation "
            "code (blank/comment lines excluded). The reusable generic loader, schema builder "
            "and the RPI relational schema adapter are reported separately from arm glue LOC."
        ),
        "single_table": {
            "lines_of_glue_code": int(single_loc),
            "setup_steps": 2,
            "engineered_features": 0,
        },
        "manual_flattening_gbdt": {
            "lines_of_glue_code": int(manual_loc),
            "setup_steps": len(MANUAL_SETUP_STEPS),
            "setup_step_names": list(MANUAL_SETUP_STEPS),
            "engineered_features": len(MANUAL_FEATURE_NAMES),
        },
        "manual_flattening_tabpfn4": {
            "lines_of_glue_code": int(manual_loc),
            "setup_steps": len(MANUAL_SETUP_STEPS),
            "engineered_features": len(MANUAL_FEATURE_NAMES),
            "note": "Same manual PIT feature matrix as Manual Flattening + GBDT; model is hosted TabPFN-4 (live).",
        },
        "tabpfn_rel": {
            "lines_of_glue_code": int(rel_loc),
            "setup_steps": 3 if live and adapter is None else 2,
            "setup_step_names": (
                [
                    "declare 4-table PIT star schema for the relational predictive interface (reusable RPI adapter, reported separately)",
                    "fit hosted TabPFNRel(model='client') on PredictiveContext",
                    "score 624 test bars at the at_timestamp cutoff",
                ]
                if live and adapter is None
                else ["load 4-table star schema", "auto-join PK/FK declarations"]
            ),
            "engineered_features": 0,
            "auto_joined_tables": len(schema["tables"]),
            "generic_loader_lines": int(generic_loader_loc),
            "schema_builder_lines": int(schema_builder_loc),
            "rpi_schema_adapter_lines": int(rpi_loc),
            "offline_auto_join_lines": int(rel_loc),
        },
        LEAKY_ARM_KEY: {
            "lines_of_glue_code": int(leaky_loc),
            "setup_steps": len(MANUAL_SETUP_STEPS) + 1,
            "engineered_features": len(MANUAL_FEATURE_NAMES) + len(leaky_features) - len(manual_features),
            "leakage_features": len(leaky_features) - len(manual_features),
            "is_leaky_control": True,
        },
    }

    # --- Decision rule (clean arms only) --------------------------------------
    def _rank_key(key: str) -> Tuple[float, float, float]:
        m = arms[key]["metrics"]
        return (
            float(m["pr_auc"] if m["pr_auc"] is not None else -1.0),
            float(m["brier_skill_score"] if m["brier_skill_score"] is not None else -9.0),
            -float(m["ece"] if m["ece"] is not None else 9.0),
        )

    chosen = max(ELIGIBLE_ARM_KEYS, key=_rank_key)
    chosen_metrics = arms[chosen]["metrics"]
    decision_rule = {
        "primary_metric": "pr_auc",
        "tie_breakers": ["brier_skill_score", "lower_ece"],
        "chosen_arm": chosen,
        "chosen_label": arms[chosen]["label"],
        "eligible_arms": list(ELIGIBLE_ARM_KEYS),
        "excluded_arms": [LEAKY_ARM_KEY],
        "rule": "Deploy the clean arm with the highest official-test PR-AUC; break ties by BSS then lower ECE. The leaky negative control is excluded by design.",
        "reason": "Highest clean PR-AUC on the official test split (%s -> %.4f, BSS %.4f)."
        % (arms[chosen]["label"], chosen_metrics["pr_auc"], chosen_metrics["brier_skill_score"]),
    }

    live_used = bool(live)
    if live_used:
        engine_note = (
            "Live hosted run: Manual PIT + TabPFN-4 via tabpfn-client (model_path='v4_default') "
            "and TabPFN-Rel via tabpfn-rel TabPFNRel(model='client') on the 4-table point-in-time "
            "RPI star schema with at_timestamp cutoff; raw probabilities are in the predictions "
            "artifact, not in metrics.json."
        )
    else:
        engine_note = (
            "Offline demo: both TabPFN arms use seeded scikit-learn HistGradientBoosting "
            "surrogates; no TabPFN API was called. Run --live for hosted TabPFN-4/TabPFN-Rel numbers."
        )

    metrics_target = Path(out_path) if out_path is not None else DEFAULT_METRICS_PATH
    timing_path, predictions_path = _artifact_paths(metrics_target)
    total_runtime_ms = (time.perf_counter() - wall_start) * 1000.0
    timing_doc: Dict[str, Any] = {
        "door": "door-15-tabpfn-rel",
        "execution_mode": "live" if live_used else "offline_demo",
        "seed": int(seed),
        "feature_engineering_ms": round(float(manual_feature_engineering_ms), 3),
        "leaky_feature_engineering_ms": round(float(leaky_feature_engineering_ms), 3),
        "arm_runtime_ms": arm_runtime_ms,
        "total_runtime_ms": round(float(total_runtime_ms), 3),
        "note": "Single-run wall-clock measurements; excluded from metrics.json and from determinism claims.",
    }
    if rpi_timing is not None:
        timing_doc["tabpfn_rel_live"] = rpi_timing

    metrics_doc: Dict[str, Any] = {
        "door": "door-15-tabpfn-rel",
        "title": "Door 15 — TabPFN REL: relational TabPFN-Rel vs flattened GBDT",
        "dataset": {
            "path": "shared/datasets/door15_rel_vol_regime.parquet",
            "rows": int(len(schema_source)),
            "features": 21,
            "positive_rate": round(float(schema_source["target"].mean()), 6),
            "test_positive_rate": round(float(y_test.mean()), 6),
            "splits": split_counts,
            "split_policy": "Official chronological 70/15/15 split on timestamp from shared/datasets/MANIFEST.json.",
        },
        "meta": {
            "execution_mode": "live" if live_used else "offline_demo",
            "live_tabpfn_used": live_used,
            "live_arms": ["manual_flattening_tabpfn4", "tabpfn_rel"] if live_used else [],
            "seed": int(seed),
            "target": "target",
            "engine_note": engine_note,
            "surrogate_engine": None if live_used else "sklearn_hist_gradient_boosting_surrogate",
            "display_label_tabpfn_arm": arms["tabpfn_rel"]["label"],
            "generated_by": "door-15-tabpfn-rel/src/run_relational_benchmark.py",
            "determinism_note": (
                "Model outputs are deterministic given the seed and live predictions. metrics.json "
                "contains no wall-clock fields and no raw probability arrays; timings live in "
                "%s, row-level test probabilities in %s."
                % (timing_path.name, predictions_path.name)
            ),
            "timing_artifact": timing_path.name,
            "predictions_artifact": predictions_path.name,
        },
        "relational_schema": {
            "schema_path": _relative_repo_path(rel_target_dir / "schema.json"),
            "data_dir": _relative_repo_path(rel_target_dir),
            "tables": table_stats(tables),
            "row_counts": {name: int(len(frame)) for name, frame in tables.items()},
            "auto_join_trace": join_trace,
            "gex_proxy_columns": list(GEX_PROXY_FORMULAS.keys()),
            "gex_proxy_formulas": dict(GEX_PROXY_FORMULAS),
            "gex_proxy_disclosure": GEX_PROXY_DISCLOSURE,
        },
        "complexity": complexity,
        "baselines": {
            "climatology": {
                "label": "Climatology (train prevalence)",
                "probability": round(climatology_p, 6),
                "metrics": climatology_metrics,
            }
        },
        "arms": arms,
        "leakage_inflation": leakage_inflation,
        "decision_rule": decision_rule,
        "limitations": [
            (
                "Live mode uses hosted TabPFN-4 (v4_default) and hosted TabPFN-Rel (TabPFNRel "
                "model='client', default config, n_estimators=4, DFS depth 4) against the shared "
                "Door 15 dataset; results depend on the hosted service version and quota."
                if live_used
                else "Offline-demo mode evaluates seeded sklearn HistGradientBoosting surrogates for "
                "both TabPFN arms, not live TabPFN models; run --live for hosted numbers."
            ),
            "The Leaky-Naive-SQL-Join arm deliberately joins session-wide aggregates and next-bar "
            "values without a ts_utc <= anchor_ts cutoff; its inflated scores demonstrate a "
            "future-leakage trap and it is excluded from the deployment decision rule.",
            "The shared dataset contains no raw dealer-gamma or options-flow fields; "
            "gex_microstructure holds documented PIT proxy columns, not exchange-grade GEX.",
            "The TabPFN-Rel RPI schema uses one entity per hourly bar with 1:1 bar-keyed child "
            "tables; deep multi-hop temporal joins with rolling cross-bar history are not "
            "represented in this relational contract.",
            "TabPFN-Rel anchors sit one second after bar close so RelBench's strict < anchor DFS "
            "cutoff includes the bar's close-time features without admitting the next bar; "
            "session features are limited to weekday, vix_open and vix_regime_code (known at open).",
            "Test set has 624 rows (23.9% positive); PR-AUC/BSS differences carry binomial uncertainty.",
            "Wall-clock timings are single-run measurements in the timing artifact and are excluded "
            "from metrics.json; row-level probabilities live only in the predictions artifact.",
        ],
    }

    if write:
        _write_json_atomic(metrics_target, metrics_doc)
        _write_json_atomic(timing_path, timing_doc)
        predictions = pd.DataFrame(
            {
                "ts_utc": es_frame.loc[test_mask, "ts_utc"].astype(str).to_numpy(),
                "session_id": es_frame.loc[test_mask, "session_id"].astype(str).to_numpy(),
                "target": y_test.astype(int),
            }
        )
        for key in ARM_KEYS:
            predictions[key + "_p"] = np.round(arm_probas[key], 6)
        pred_tmp = predictions_path.with_name(predictions_path.name + ".tmp")
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(pred_tmp, index=False)
        os.replace(pred_tmp, predictions_path)
    return metrics_doc


def _print_summary(metrics_doc: Dict[str, Any]) -> None:
    mode = metrics_doc["meta"]["execution_mode"]
    print("[door15] mode=%s live_tabpfn=%s" % (mode, metrics_doc["meta"]["live_tabpfn_used"]))
    for key in ARM_KEYS:
        arm = metrics_doc["arms"][key]
        m = arm["metrics"]
        flag = " [LEAKY TRAP]" if arm.get("is_leaky_control") else ""
        print(
            "[door15] %-26s pr_auc=%.4f bss=%+.4f brier=%.4f roc=%.4f logloss=%.4f ece=%.4f features=%d%s"
            % (
                key,
                m["pr_auc"],
                m["brier_skill_score"],
                m["brier"],
                m["roc_auc"],
                m["log_loss"],
                m["ece"],
                arm["feature_count"],
                flag,
            )
        )
    complexity = metrics_doc["complexity"]
    print(
        "[door15] glue LOC: single=%d manual=%d tabpfn4=%d rel=%d leaky=%d | decision=%s"
        % (
            complexity["single_table"]["lines_of_glue_code"],
            complexity["manual_flattening_gbdt"]["lines_of_glue_code"],
            complexity["manual_flattening_tabpfn4"]["lines_of_glue_code"],
            complexity["tabpfn_rel"]["lines_of_glue_code"],
            complexity[LEAKY_ARM_KEY]["lines_of_glue_code"],
            metrics_doc["decision_rule"]["chosen_arm"],
        )
    )
    inflation = metrics_doc.get("leakage_inflation")
    if inflation:
        print(
            "[door15] leaky trap delta vs Manual+GBDT: roc_auc=%+.4f pr_auc=%+.4f (excluded from decision)"
            % (inflation["roc_auc_delta"], inflation["pr_auc_delta"])
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Door 15 relational benchmark (TabPFN-Rel vs baselines).")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--offline-demo",
        action="store_true",
        help="Seeded offline demo with sklearn surrogates (default).",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        help="Use hosted TabPFN-4 and TabPFN-Rel via tabpfn-client/tabpfn-rel.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", default=None, help="Metrics JSON output path.")
    parser.add_argument("--rel-dir", default=None, help="Relational tables directory (default: data/relational).")
    parser.add_argument("--env-file", default=None, help="Optional .env path override for live auth.")
    args = parser.parse_args(argv)
    execution_mode = "live" if args.live else "offline-demo"

    if args.out is not None:
        out_path = Path(args.out)
    else:
        out_path = DEFAULT_METRICS_PATH
        if execution_mode == "offline-demo" and out_path.is_file():
            try:
                existing = json.loads(out_path.read_text(encoding="utf-8"))
                if existing.get("meta", {}).get("live_tabpfn_used"):
                    out_path = DOOR_DIR / "results" / "metrics_offline_demo.json"
            except Exception:
                pass

    try:
        metrics_doc = run_benchmark(
            execution_mode=execution_mode,
            seed=args.seed,
            out_path=out_path,
            rel_dir=Path(args.rel_dir) if args.rel_dir else None,
            write=True,
            env_path=args.env_file,
        )
    except LiveModeUnavailable as exc:
        print("[door15] LIVE MODE UNAVAILABLE: %s" % exc, file=sys.stderr)
        return 2
    _print_summary(metrics_doc)
    print("[door15] metrics written: %s" % _relative_repo_path(out_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
