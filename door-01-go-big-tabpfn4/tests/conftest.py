"""Pytest helpers for the Door 01 Binance Vision rebuild."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

DOOR_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = DOOR_DIR / "src"
REPO_ROOT = DOOR_DIR.parent
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def load_door_module(module_name: str, relative_path: str) -> Any:
    path = DOOR_DIR / relative_path
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load module from %s" % path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def config_module() -> Any:
    return load_door_module("door01_config", "src/config.py")


@pytest.fixture(scope="session")
def binance_module() -> Any:
    return load_door_module("door01_binance_data", "src/binance_data.py")


@pytest.fixture(scope="session")
def features_module() -> Any:
    return load_door_module("door01_features", "src/features.py")


@pytest.fixture(scope="session")
def metrics_module() -> Any:
    return load_door_module("door01_metrics", "src/metrics.py")


@pytest.fixture(scope="session")
def guard_module() -> Any:
    return load_door_module("door01_credit_guard", "src/credit_guard.py")


@pytest.fixture(scope="session")
def baselines_module() -> Any:
    return load_door_module("door01_baselines", "src/baselines.py")


@pytest.fixture(scope="session")
def lse_module() -> Any:
    return load_door_module("door01_lse", "src/lse.py")


@pytest.fixture(scope="session")
def pipeline_module() -> Any:
    return load_door_module("door01_pipeline", "src/pipeline.py")
