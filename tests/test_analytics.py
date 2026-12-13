import pandas as pd
import pytest

from spendwise import analytics as an
from tests.conftest import make_tx


@pytest.fixture
def small():
    # Jan 2026: income 100,000; expenses 30,000 (Food 10k, Transport 20k)
    # Feb 2026: income 100,000; expenses 60,000 (Food 15k, Shopping 45k)
    return make_tx([
        ("2026-01-01", "SALARY", 100_000, "income", "Income"),
        ("2026-01-03", "KFC", 4_000, "expense", "Food"),            # Saturday
        ("2026-01-05", "KFC", 6_000, "expense", "Food"),            # Monday
        ("2026-01-20", "CAREEM", 20_000, "expense", "Transport"),
        ("2026-02-01", "SALARY", 100_000, "income", "Income"),
        ("2026-02-10", "KFC", 15_000, "expense", "Food"),
        ("2026-02-28", "DARAZ", 45_000, "expense", "Shopping"),     # Saturday
    ])


def test_kpis(small):
    k = an.compute_kpis(small, pd.Timestamp("2026-01-01"), pd.Timestamp("2026-02-28"))
    assert k.total_income == 200_000
    assert k.total_expenses == 90_000
    assert k.balance == 110_000
    assert k.savings_rate == pytest.approx(0.55)
    assert k.days == 59
    assert k.avg_daily_spend == pytest.approx(90_000 / 59)
    assert k.top_category == "Shopping" and k.top_category_amount == 45_000
    assert k.top_category_share == pytest.approx(0.5)


def test_kpis_without_income():
    df = make_tx([("2026-01-01", "KFC", 100, "expense", "Food")])
    k = an.compute_kpis(df)
    assert k.savings_rate is None and k.balance == -100 and k.days == 1


def test_monthly_summary(small):
    ms = an.monthly_summary(small)
    assert ms["expenses"].tolist() == [30_000, 60_000]
    assert ms["net"].tolist() == [70_000, 40_000]
    assert ms["savings_rate"].tolist() == pytest.approx([0.7, 0.4])


def test_monthly_summary_fills_gap_months():
    df = make_tx([("2026-01-05", "a", 10, "expense", "Food"), ("2026-03-05", "b", 20, "expense", "Food")])
    ms = an.monthly_summary(df)
    assert len(ms) == 3 and ms["expenses"].tolist() == [10, 0, 20]


def test_category_breakdown(small):
    cb = an.category_breakdown(small)
    assert cb["category"].tolist() == ["Shopping", "Food", "Transport"]
    assert cb["amount"].tolist() == [45_000, 25_000, 20_000]
    assert cb["share"].sum() == pytest.approx(1.0)
    assert cb.loc[cb["category"] == "Food", "avg_transaction"].iloc[0] == pytest.approx(25_000 / 3)


def test_month_over_month(small):
    mom = an.month_over_month(small).set_index("category")
    assert mom.loc["Food", "pct_change"] == pytest.approx(0.5)
    assert mom.loc["Transport", "change"] == -20_000
    assert pd.isna(mom.loc["Shopping", "pct_change"])   # new category, no previous spend


def test_descriptive_stats(small):
    s = an.descriptive_stats(small)
    assert s["count"] == 5 and s["total"] == 90_000
    assert s["median"] == 15_000 and s["min"] == 4_000 and s["max"] == 45_000


def test_weekday_weekend(small):
    ww = an.weekday_weekend(small, pd.Timestamp("2026-01-01"), pd.Timestamp("2026-02-28"))
    # 1 Jan – 28 Feb 2026: 17 weekend days (9 in Jan, 8 in Feb); weekend spend 4,000 + 45,000
    assert ww["weekend_days"] == 17 and ww["weekday_days"] == 42
    assert ww["weekend_total"] == 49_000
    assert ww["weekend_avg_daily"] == pytest.approx(49_000 / 17)
    assert ww["weekday_avg_daily"] == pytest.approx(41_000 / 42)


def test_daily_spend_includes_zero_days(small):
    d = an.daily_spend(small)
    assert len(d) == 59 and d.sum() == 90_000 and (d == 0).sum() == 54


def test_complete_months():
    df = make_tx([("2026-01-15", "a", 1, "expense", "Food"), ("2026-02-10", "b", 1, "expense", "Food"),
                  ("2026-03-28", "c", 1, "expense", "Food"), ("2026-04-10", "d", 1, "expense", "Food")])
    # Jan starts on the 15th (partial), Apr ends on the 10th (partial)
    assert [str(p) for p in an.complete_months(df)] == ["2026-02", "2026-03"]


def test_monthly_expense_series_category(demo_categorized):
    s = an.monthly_expense_series(demo_categorized, "Subscriptions")
    assert len(s) == 12 and (s > 0).all()
