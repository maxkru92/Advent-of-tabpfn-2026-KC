#!/usr/bin/env python3
"""Atomic JSON/cache I/O, live-stage cache helpers and API usage snapshots for Door 08.

Extracted from ``benchmark_thinking.py``; the main script re-exports every symbol
for backward compatibility.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _stage_cache_load(cache_path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if cache_path is None:
        return None
    path = Path(cache_path)
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _stage_cache_save(cache_path: Optional[Path], cache: Optional[Dict[str, Any]]) -> None:
    if cache_path is None or cache is None:
        return
    _write_json(Path(cache_path), cache)


def _run_live_stage(
    runner: Any,
    x_train: Any,
    y_train: Any,
    x_val: Any,
    x_test: Any,
    thinking: bool,
    effort: Optional[str],
    cache: Optional[Dict[str, Any]],
    cache_path: Optional[Path],
    cache_key: str,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    if cache is not None and cache_key in cache and cache[cache_key].get("complete"):
        stage = cache[cache_key]
        timing = dict(stage["timing"])
        return (
            np.asarray(stage["val_probs"], dtype=float),
            np.asarray(stage["test_probs"], dtype=float),
            timing,
        )
    print(
        "[door08] live stage: %s (thinking=%s%s)"
        % (cache_key, bool(thinking), ", effort=%s" % effort if thinking else ""),
        flush=True,
    )
    bundle = runner.fit(x_train, y_train, thinking=thinking, thinking_effort=effort)
    val_probs, val_seconds = runner.predict_proba(bundle, x_val)
    test_probs, test_seconds = runner.predict_proba(bundle, x_test)
    timing = {
        "fit_seconds": round(float(bundle.get("fit_seconds", 0.0)), 6),
        "server_fit_timings": bundle.get("server_fit_timings"),
        "predict_seconds": {
            "validation": round(float(val_seconds), 6),
            "test": round(float(test_seconds), 6),
        },
        "rows": {"train": int(len(x_train)), "validation": int(len(x_val)), "test": int(len(x_test))},
    }
    timing["total_seconds"] = round(
        timing["fit_seconds"]
        + timing["predict_seconds"]["validation"]
        + timing["predict_seconds"]["test"],
        6,
    )
    if cache is not None:
        cache[cache_key] = {
            "complete": True,
            "thinking": bool(thinking),
            "thinking_effort": effort if thinking else None,
            "val_probs": [float(v) for v in np.asarray(val_probs, dtype=float)],
            "test_probs": [float(v) for v in np.asarray(test_probs, dtype=float)],
            "timing": timing,
        }
        _stage_cache_save(cache_path, cache)
    return (
        np.asarray(val_probs, dtype=float),
        np.asarray(test_probs, dtype=float),
        timing,
    )


def _api_usage_snapshot() -> Optional[Dict[str, Any]]:
    try:
        from tabpfn_client import get_api_usage  # type: ignore

        text = str(get_api_usage())
    except Exception:
        return None
    match = re.search(r"used\s+(\d+)\s+of\s+.*?(\d+)", text)
    if not match:
        return None
    return {"used_credits": int(match.group(1)), "limit_credits": int(match.group(2))}


__all__ = [
    "_write_json",
    "_stage_cache_load",
    "_stage_cache_save",
    "_run_live_stage",
    "_api_usage_snapshot",
]
