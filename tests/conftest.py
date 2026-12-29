"""Shared pytest fixtures. SYNTHETIC data only (seeded, labelled)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

# make src importable
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tests.fixtures.make_synthetic import make_synthetic_invoices  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_invoices() -> pd.DataFrame:
    """SYNTHETIC transaction data (never real)."""
    print("\n[SYNTHETIC DATA — deterministic, seeded; NOT real transactions]")
    return make_synthetic_invoices(seed=42)


@pytest.fixture(scope="session")
def config():
    import yaml
    with open(ROOT / "config" / "config.yaml") as f:
        return yaml.safe_load(f)
