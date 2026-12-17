"""Pytest configuration for Door 03b tests."""
from __future__ import annotations

import sys
from pathlib import Path

DOOR_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(DOOR_DIR / "src") not in sys.path:
    sys.path.insert(0, str(DOOR_DIR / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


import pytest
import numpy as np
import pandas as pd


@pytest.fixture
def sample_probas():
    """Sample probabilities for testing."""
    return np.array([0.1, 0.3, 0.5, 0.58, 0.65, 0.75, 0.9, 0.95])


@pytest.fixture
def sample_targets():
    """Sample binary targets for testing."""
    return np.array([0, 0, 1, 0, 1, 1, 1, 1])


@pytest.fixture
def test_dataframe():
    """Create a minimal test dataframe with official splits."""
    np.random.seed(42)
    n = 100
    df = pd.DataFrame({
        "feature_1": np.random.randn(n),
        "feature_2": np.random.randn(n),
        "feature_3": np.random.randn(n),
        "target": np.random.randint(0, 2, n),
        "split": ["train"] * 70 + ["validation"] * 15 + ["test"] * 15,
    })
    return df
