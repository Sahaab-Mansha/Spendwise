import sys
import warnings
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=FutureWarning)

from spendwise import synthetic  # noqa: E402

DEMO_END = pd.Timestamp("2026-11-30")


@pytest.fixture(scope="session")
def demo_df() -> pd.DataFrame:
    """Deterministic synthetic dataset (fixed seed and end date)."""
    return synthetic.generate_synthetic(seed=7, end_date=DEMO_END)


@pytest.fixture(scope="session")
def demo_categorized(demo_df) -> pd.DataFrame:
    from spendwise import pipeline
    from spendwise.db import Repository

    repo = Repository(":memory:")
    pipeline.import_transactions(repo, demo_df, source="SYNTHETIC DEMO DATA")
    return repo.load_transactions()


def make_tx(rows) -> pd.DataFrame:
    """rows: (date, description, amount, type, category)"""
    df = pd.DataFrame(rows, columns=["date", "description", "amount", "type", "category"])
    df["date"] = pd.to_datetime(df["date"])
    df["amount"] = df["amount"].astype(float)
    return df
