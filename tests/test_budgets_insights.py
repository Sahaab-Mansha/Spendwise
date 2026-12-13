import pandas as pd
import pytest

from spendwise import budgets, insights
from spendwise.db import TOTAL_BUDGET_KEY
from tests.conftest import make_tx


@pytest.fixture
def month_df():
    return make_tx([
        ("2026-03-02", "KFC", 9_000, "expense", "Food"),
        ("2026-03-05", "CAREEM", 1_000, "expense", "Transport"),
        ("2026-03-09", "DARAZ", 12_000, "expense", "Shopping"),
        ("2026-02-09", "DARAZ", 99_000, "expense", "Shopping"),   # other month, ignored
    ])


def test_budget_utilization_statuses(month_df):
    limits = {TOTAL_BUDGET_KEY: 30_000, "Food": 10_000, "Transport": 5_000, "Shopping": 10_000}
    u = budgets.budget_utilization(month_df, limits, pd.Period("2026-03", "M"), today=pd.Timestamp("2026-06-01"))
    u = u.set_index("budget")
    assert u.loc["Total monthly budget", "spent"] == 22_000
    assert u.loc["Food", "utilization"] == pytest.approx(0.9) and u.loc["Food", "status"] == "Near limit"
    assert u.loc["Transport", "status"] == "On track"
    assert u.loc["Shopping", "status"] == "Exceeded" and u.loc["Shopping", "remaining"] == -2_000
    assert u.index[0] == "Total monthly budget"


def test_budget_projection_for_current_month(month_df):
    u = budgets.budget_utilization(month_df, {"Food": 20_000}, pd.Period("2026-03", "M"),
                                   today=pd.Timestamp("2026-03-10"))
    row = u.iloc[0]
    assert u.attrs["in_progress"] and u.attrs["elapsed_days"] == 10
    assert row["projected"] == pytest.approx(9_000 / 10 * 31)
    assert row["status"] == "On track" and row["projected_status"] == "Exceeded"


def test_budget_empty():
    assert budgets.budget_utilization(make_tx([]), {}, pd.Period("2026-01", "M")).empty


def test_suggest_budgets(demo_categorized):
    s = budgets.suggest_budgets(demo_categorized)
    assert TOTAL_BUDGET_KEY in s and all(v % 500 == 0 for v in s.values())


def _two_months():
    rows = []
    for d in pd.date_range("2026-01-01", "2026-02-28"):
        rows.append((d, "KFC", 1_000 if d.month == 1 else 1_500, "expense", "Food"))
        rows.append((d, "CAREEM", 500, "expense", "Transport"))
    rows.append(("2026-01-01", "SALARY", 200_000, "income", "Income"))
    rows.append(("2026-02-01", "SALARY", 200_000, "income", "Income"))
    return make_tx(rows)


def test_category_change_insight_uses_real_numbers():
    df = _two_months()
    items = insights.category_change_insights(df, "PKR")
    food = [i for i in items if i.data["category"] == "Food"][0]
    assert food.data["previous"] == 31_000 and food.data["current"] == 42_000
    assert food.value == pytest.approx(11_000 / 31_000)
    assert food.title == f"Food spending increased by {11_000 / 31_000:.0%}"
    assert not any(i.data["category"] == "Transport" for i in items)   # -9.7%: below 20% threshold


def test_top_category_and_savings_insights():
    df = _two_months()
    top = insights.top_category_insight(df, "PKR")[0]
    assert top.title == "Food is your highest expense"
    sav = insights.savings_insight(df, "PKR")[0]
    assert sav.severity == "positive" and "Healthy savings rate" in sav.title


def test_trend_insight_detects_increase():
    rows = []
    for i, m in enumerate(pd.period_range("2025-01", periods=8, freq="M")):
        rows.append((m.to_timestamp() + pd.Timedelta(days=5), "SHOP", 10_000 + 3_000 * i, "expense", "Shopping"))
        rows.append((m.to_timestamp() + pd.Timedelta(days=27), "KFC", 100, "expense", "Food"))
    rows.append(("2025-01-01", "x", 1, "expense", "Food"))
    tr = insights.trend_insight(make_tx(rows), "PKR")[0]
    assert tr.title == "Your monthly expenditure is increasing"
    assert tr.data["slope"] == pytest.approx(3_000, rel=0.01) and tr.data["p_value"] < 0.05


def test_generate_insights_on_demo(demo_categorized):
    from spendwise import anomaly

    scored = anomaly.detect_transaction_anomalies(demo_categorized)
    items = insights.generate_insights(demo_categorized, "PKR", anomalies=scored)
    titles = [i.title for i in items]
    assert any("unusual transaction" in t for t in titles)
    assert any("highest expense" in t for t in titles)
    sev = [insights.SEVERITY_ORDER[i.severity] for i in items]
    assert sev == sorted(sev)


def test_insights_empty():
    assert insights.generate_insights(make_tx([])) == []
