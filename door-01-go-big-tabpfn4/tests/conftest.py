"""Pytest helpers for Door 01 — path-independent, collision-safe module loading."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = DOOR_DIR.parent
for _path in (str(REPO_ROOT), str(DOOR_DIR)):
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
def benchmark_module() -> Any:
    return load_door_module("door01_benchmark_scaling", "src/benchmark_scaling.py")


@pytest.fixture(scope="session")
def plot_module() -> Any:
    return load_door_module("door01_plot_scaling", "src/plot_scaling.py")


@pytest.fixture(scope="session")
def video_module() -> Any:
    return load_door_module("door01_record_demo_video", "src/record_demo_video.py")
