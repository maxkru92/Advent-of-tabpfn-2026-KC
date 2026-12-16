#!/usr/bin/env python3
"""Door 15 relational benchmark: TabPFN-Rel vs single-table and manual GBDT.

Modes
-----
* ``--offline-demo`` (default): deterministic, seeded benchmark on the official
  splits using a scikit-learn HistGradientBoosting surrogate for the TabPFN-Rel
  arm. No network, no credentials, < 15 s.
* ``--live``: genuinely uses ``tabpfn`` (local) or ``tabpfn_client`` with
  ``TABPFN_API_KEY`` from the environment. Exits non-zero with a clear message
  when no live backend is available; never fakes live results.

All metrics come from the official chronological ``split`` column
(train 2,915 / validation 625 / test 624). Results are written to
``results/metrics.json``; the plotting script reads that file.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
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
RELATIONAL_LOADER_PATH = SRC_DIR / "relational_loader.py"
RELATIONAL_SCHEMA_PATH = SRC_DIR / "relational_schema.py"
SPLITS = ("train", "validation", "test")
ARM_KEYS = ("single_table", "manual_flattening_gbdt", "tabpfn_rel")


class LeakageError(ValueError):
    """Raised when the PIT / chronological split contract is violated."""


class LiveModeUnavailable(RuntimeError):
    """Raised when --live is requested without a usable TabPFN backend."""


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
# Arms: feature preparation (bespoke glue functions counted for LOC)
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


def _load_live_tabpfn_backend() -> Tuple[Callable[[], Any], str]:
    """Return ``(classifier_factory, backend_name)`` or raise LiveModeUnavailable."""
    local_error = None
    try:
        from tabpfn import TabPFNClassifier  # type: ignore

        return TabPFNClassifier, "tabpfn_local"
    except Exception as exc:  # pragma: no cover - depends on optional install
        local_error = "%s: %s" % (type(exc).__name__, exc)
    if not os.environ.get("TABPFN_API_KEY"):
        raise LiveModeUnavailable(
            "Live mode requires the `tabpfn` package or a TABPFN_API_KEY environment "
            "variable for tabpfn_client; neither is available in this environment."
        )
    try:
        from tabpfn_client import TabPFNClassifier  # type: ignore

        return TabPFNClassifier, "tabpfn_api_client"
    except Exception as exc:  # pragma: no cover - depends on optional install
        raise LiveModeUnavailable(
            "Live TabPFN backend unavailable (tabpfn: %s; tabpfn_client: %s)"
            % (local_error, "%s: %s" % (type(exc).__name__, exc))
        )


class TabPFNRelAdapter:
    """Two-mode TabPFN-Rel adapter with an identical predict_proba interface.

    * live: real ``tabpfn`` / ``tabpfn_client`` classifier (or injected mock).
    * offline-demo: deterministic sklearn HistGradientBoosting surrogate on
      the auto-joined relational feature frame. Clearly labelled as surrogate.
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
                classifier_factory, backend = _load_live_tabpfn_backend()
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
        return proba[:, 1]


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------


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
    return proba.ravel()


def _relative_repo_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def run_benchmark(
    execution_mode: str = "offline-demo",
    seed: int = SEED,
    rel_dir: Optional[Path] = None,
    out_path: Optional[Path] = None,
    adapter: Optional[Any] = None,
    write: bool = True,
) -> Dict[str, Any]:
    """Run the three-arm relational benchmark and return the metrics dict."""
    normalized = str(execution_mode).replace("_", "-")
    if normalized not in ("offline-demo", "live"):
        raise ValueError("execution_mode must be 'offline-demo' or 'live'")
    live = normalized == "live"
    wall_start = time.perf_counter()

    rel_target_dir = Path(rel_dir) if rel_dir is not None else DEFAULT_REL_DIR
    tables = build_relational_tables(out_dir=rel_target_dir, write=True)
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

    # --- Arms ---------------------------------------------------------------
    arm_inputs: List[Tuple[str, str, pd.DataFrame, List[str], Callable[[], Any]]] = []
    arm_inputs.append(
        (
            "single_table",
            "Single-Table",
            single_frame,
            single_features,
            lambda: _make_gbdt(seed),
        )
    )
    arm_inputs.append(
        (
            "manual_flattening_gbdt",
            "Manual Flattening + GBDT",
            manual_frame,
            manual_features,
            lambda: _make_gbdt(seed),
        )
    )

    rel_adapter = adapter if adapter is not None else TabPFNRelAdapter(mode=normalized, seed=seed)
    arm_inputs.append(
        (
            "tabpfn_rel",
            getattr(rel_adapter, "display_name", "TabPFN-Rel"),
            rel_frame,
            rel_features,
            lambda: rel_adapter,
        )
    )

    arms: Dict[str, Any] = {}
    for key, label, frame, features, factory in arm_inputs:
        X_train = frame.loc[train_mask, features]
        X_test = frame.loc[test_mask, features]
        model = factory()
        started = time.perf_counter()
        proba = _evaluate_model(model, X_train, y_train, X_test)
        runtime_ms = (time.perf_counter() - started) * 1000.0
        metrics = compute_metrics(y_test, proba, climatology_p)
        engine = (
            getattr(rel_adapter, "engine", "tabpfn_rel_adapter")
            if key == "tabpfn_rel"
            else "sklearn_hist_gradient_boosting"
        )
        arms[key] = {
            "label": label,
            "engine": engine,
            "metrics": metrics,
            "feature_count": len(features),
            "rows_train": int(train_mask.sum()),
            "rows_validation": int(valid_mask.sum()),
            "rows_test": int(test_mask.sum()),
            "runtime_ms": round(runtime_ms, 3),
            "probability_summary": {
                "min": round(float(np.min(proba)), 6),
                "mean": round(float(np.mean(proba)), 6),
                "max": round(float(np.max(proba)), 6),
            },
            "probabilities": [round(float(p), 6) for p in proba],
            "test_targets": [int(v) for v in y_test],
        }

    # --- Complexity accounting ---------------------------------------------
    single_loc = count_glue_loc_source(inspect.getsource(prepare_single_table_frame))
    rel_loc = count_glue_loc_source(inspect.getsource(prepare_relational_frame))
    manual_loc = count_glue_loc(MANUAL_FLATTENING_PATH) + count_glue_loc_source(
        inspect.getsource(prepare_manual_frame)
    )
    generic_loader_loc = count_glue_loc(RELATIONAL_LOADER_PATH)
    schema_builder_loc = count_glue_loc(RELATIONAL_SCHEMA_PATH)

    complexity = {
        "definition": (
            "Lines of Glue Code = token-bearing physical lines of bespoke dataset-preparation "
            "code (blank/comment lines excluded). The reusable generic relational loader and "
            "schema builder are reported separately and excluded from arm glue LOC."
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
            "feature_engineering_time_ms": round(manual_feature_engineering_ms, 3),
        },
        "tabpfn_rel": {
            "lines_of_glue_code": int(rel_loc),
            "setup_steps": 2,
            "engineered_features": 0,
            "auto_joined_tables": len(schema["tables"]),
            "generic_loader_lines": int(generic_loader_loc),
            "schema_builder_lines": int(schema_builder_loc),
        },
    }

    # --- Decision rule ------------------------------------------------------
    def _rank_key(key: str) -> Tuple[float, float, float]:
        m = arms[key]["metrics"]
        return (
            float(m["pr_auc"] if m["pr_auc"] is not None else -1.0),
            float(m["brier_skill_score"] if m["brier_skill_score"] is not None else -9.0),
            -float(m["ece"] if m["ece"] is not None else 9.0),
        )

    chosen = max(ARM_KEYS, key=_rank_key)
    chosen_metrics = arms[chosen]["metrics"]
    decision_rule = {
        "primary_metric": "pr_auc",
        "tie_breakers": ["brier_skill_score", "lower_ece"],
        "chosen_arm": chosen,
        "chosen_label": arms[chosen]["label"],
        "rule": "Deploy the arm with the highest official-test PR-AUC; break ties by BSS then lower ECE.",
        "reason": "Highest PR-AUC on the official test split (%s -> %.4f, BSS %.4f)."
        % (arms[chosen]["label"], chosen_metrics["pr_auc"], chosen_metrics["brier_skill_score"]),
    }

    live_used = bool(getattr(rel_adapter, "live_used", live))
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
            "seed": int(seed),
            "target": "target",
            "engine_note": (
                "Live TabPFN-Rel backend used."
                if live_used
                else "Deterministic offline demo: the TabPFN-Rel arm uses a seeded "
                "scikit-learn HistGradientBoosting classifier on the auto-joined "
                "relational frame; no TabPFN API/GPU was called."
            ),
            "surrogate_engine": "sklearn_hist_gradient_boosting_surrogate",
            "display_label_tabpfn_arm": getattr(rel_adapter, "display_name", "TabPFN-Rel"),
            "generated_by": "door-15-tabpfn-rel/src/run_relational_benchmark.py",
            "determinism_note": (
                "Seeded and timestamp-free; only measured *_ms fields (runtime_ms, "
                "feature_engineering_time_ms) can vary between runs. Plot scripts read this file."
            ),
            "calculation_runtime_ms": round((time.perf_counter() - wall_start) * 1000.0, 3),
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
        "decision_rule": decision_rule,
        "limitations": [
            "Offline-demo mode evaluates a seeded sklearn HistGradientBoosting surrogate on the "
            "auto-joined relational frame, not a live TabPFN-4 model; run --live with the tabpfn "
            "package or TABPFN_API_KEY for model-serving numbers.",
            "The shared dataset contains no raw dealer-gamma or options-flow fields; "
            "gex_microstructure holds documented PIT proxy columns, not exchange-grade GEX.",
            "The generic auto-joiner handles declared star-schema PK/FK relationships; deep "
            "multi-hop temporal joins with fan-out still need window alignment and cardinality guards.",
            "Feature-engineering and runtime milliseconds are measured once per run and can vary slightly.",
            "Test set has 624 rows (23.9% positive); PR-AUC/BSS differences carry binomial uncertainty.",
        ],
    }

    if write:
        target = Path(out_path) if out_path is not None else DEFAULT_METRICS_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(json.dumps(metrics_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, target)
    return metrics_doc


def _print_summary(metrics_doc: Dict[str, Any]) -> None:
    mode = metrics_doc["meta"]["execution_mode"]
    print("[door15] mode=%s live_tabpfn=%s" % (mode, metrics_doc["meta"]["live_tabpfn_used"]))
    for key in ARM_KEYS:
        arm = metrics_doc["arms"][key]
        m = arm["metrics"]
        print(
            "[door15] %-24s pr_auc=%.4f bss=%+.4f brier=%.4f roc=%.4f logloss=%.4f ece=%.4f features=%d"
            % (
                key,
                m["pr_auc"],
                m["brier_skill_score"],
                m["brier"],
                m["roc_auc"],
                m["log_loss"],
                m["ece"],
                arm["feature_count"],
            )
        )
    complexity = metrics_doc["complexity"]
    print(
        "[door15] glue LOC: single=%d manual=%d relational=%d | decision=%s"
        % (
            complexity["single_table"]["lines_of_glue_code"],
            complexity["manual_flattening_gbdt"]["lines_of_glue_code"],
            complexity["tabpfn_rel"]["lines_of_glue_code"],
            metrics_doc["decision_rule"]["chosen_arm"],
        )
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Door 15 relational benchmark (TabPFN-Rel vs baselines).")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--offline-demo",
        action="store_true",
        help="Deterministic offline demo with sklearn surrogate (default).",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        help="Use a real TabPFN backend (tabpfn package or tabpfn_client + TABPFN_API_KEY).",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", default=str(DEFAULT_METRICS_PATH), help="Metrics JSON output path.")
    args = parser.parse_args(argv)
    execution_mode = "live" if args.live else "offline-demo"
    try:
        metrics_doc = run_benchmark(
            execution_mode=execution_mode,
            seed=args.seed,
            out_path=Path(args.out),
        )
    except LiveModeUnavailable as exc:
        print("[door15] LIVE MODE UNAVAILABLE: %s" % exc, file=sys.stderr)
        return 2
    _print_summary(metrics_doc)
    print("[door15] metrics written: %s" % _relative_repo_path(Path(args.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
