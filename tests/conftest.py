"""Shared fixtures for the EduAccess test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FEATURES_CACHE, MODEL_BUNDLE  # noqa: E402


@pytest.fixture(scope="session")
def features_frame():
    """The cached feature table, built on first use (real dataset)."""
    from src.features import load_features

    return load_features()


@pytest.fixture(scope="session")
def client():
    """FastAPI test client with the lifespan (artifact loading) executed."""
    if not MODEL_BUNDLE.exists() or not FEATURES_CACHE.exists():
        pytest.skip("artifacts missing - run `python -m src.train` first")
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as test_client:
        yield test_client
