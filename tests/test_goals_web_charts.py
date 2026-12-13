import pandas as pd
import pytest

from spendwise import ai_categorizer as aic
from spendwise import analytics as an
from spendwise import goals as gl
from spendwise import insights
from spendwise.ai_agent import AIError
from spendwise.ai_tools import DataToolbox
from spendwise.db import Repository
from spendwise.ui import charts
from tests.conftest import make_tx


# ------------------------------------------------------------------ goals
@pytest.fixture
def repo(tmp_path):
    return Repository(tmp_path / "g.db")


def monthly_tx(months=4, income=100_000, spend=60_000):
    rows = []
    for m in range(1, months + 1):
        rows.append((f"2026-{m:02d}-01", "SALARY", income, "income", None))
        rows.append((f"2026-{m:02d}-15", "SHOP", spend, "expense", "Shopping"))
    return make_tx(rows)


def test_auto_goal_counts_net_savings(repo):
    gid = repo.add_goal("Laptop", 400_000, "2026-12-31", "2026-01-01", initial_amount=20_000, mode="auto")
    df = monthly_tx()                                   # 4 months × 40k net = 160k
    p = gl.goal_progress(repo.get_goals().iloc[0], df, repo.get_contributions(), today="2026-05-10")
    assert p.id == gid and p.saved == 180_000 and p.remaining == 220_000
    assert p.pct == pytest.approx(0.45)
    assert p.as_of == pd.Timestamp("2026-04-15")         # limited to the last imported transaction
    assert p.required_monthly > 0 and p.avg_monthly > 0
    assert p.status in ("on_track", "behind")
    assert "180,000" in gl.summary_sentence(p, lambda v: f"PKR {v:,.0f}")


def test_manual_goal_and_achieved(repo):
    gid = repo.add_goal("Umrah", 100_000, "2027-06-30", "2026-01-01", mode="manual")
    repo.add_contribution(gid, "2026-02-01", 60_000)
    repo.add_contribution(gid, "2026-03-01", 50_000)
    p = gl.goal_progress(repo.get_goals().iloc[0], None, repo.get_contributions(), today="2026-04-01")
    assert p.saved == 110_000 and p.remaining == 0 and p.pct == 1.0 and p.status == "achieved"
    ins = insights.goal_insights([p], "PKR")
    assert ins and ins[0].severity == "positive"


def test_goal_behind_and_overdue(repo):
    repo.add_goal("Car", 1_000_000, "2026-06-30", "2026-01-01", mode="manual")
    gid = int(repo.get_goals().iloc[0]["id"])
    repo.add_contribution(gid, "2026-02-01", 10_000)
    g = repo.get_goals().iloc[0]
    assert gl.goal_progress(g, None, repo.get_contributions(), today="2026-04-01").status == "behind"
    assert gl.goal_progress(g, None, repo.get_contributions(), today="2026-08-01").status == "overdue"


def test_goal_validation_and_delete(repo):
    with pytest.raises(ValueError):
        repo.add_goal("", 100, "2027-01-01", "2026-01-01")
    with pytest.raises(ValueError):
        repo.add_goal("X", 0, "2027-01-01", "2026-01-01")
    with pytest.raises(ValueError):
        repo.add_goal("X", 100, "2025-01-01", "2026-01-01")
    gid = repo.add_goal("X", 100, "2027-01-01", "2026-01-01", mode="manual")
    repo.add_contribution(gid, "2026-02-01", 10)
    repo.delete_goal(gid)
    assert repo.get_goals().empty and repo.get_contributions().empty
    with pytest.raises(ValueError):
        repo.add_contribution(gid, "2026-02-01", 10)


def test_goal_tool_for_ai(repo):
    repo.add_goal("Laptop", 400_000, "2026-12-31", "2026-01-01", mode="auto")
    df = monthly_tx()
    prog = gl.all_progress(repo.get_goals(), df, repo.get_contributions(), today="2026-05-01")
    tb = DataToolbox(df, goals=prog)
    import json
    out = json.loads(tb.call("goal_status", {}))["result"]
    assert out[0]["goal"] == "Laptop" and out[0]["saved"] == 160_000 and out[0]["still_to_save"] == 240_000


# ------------------------------------------------------------------ web lookup
class FakeSearch:
    def __init__(self, answers):
        self.answers = list(answers)
        self.queries = []

    def web_search(self, messages):
        self.queries.append(messages[-1]["content"])
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a


def sugg_table():
    return pd.DataFrame({
        "merchant": ["gourmet bakers", "xj pay", "foodpanda"],
        "description": ["GOURMET BAKERS DHA", "XJ-PAY 8812", "FOODPANDA"],
        "transactions": [3, 1, 5], "ids": [[1, 2, 3], [4], [5, 6, 7, 8, 9]],
        "suggested": ["Other", "Other", "Food"], "confidence": [0.2, 0.1, 0.95],
        "reason": ["", "", ""], "accept": [False, False, True]})


def test_web_lookup_updates_caches_and_sends_description_only(repo):
    client = FakeSearch(['{"business": "Bakery chain", "category": "Food", "confidence": 0.9} 【1†L2】',
                         'I could not find it. {"business": "Unknown", "category": "Other", "confidence": 0.1}'])
    run = aic.web_lookup(client, sugg_table(), repo)
    assert client.queries == ["GOURMET BAKERS DHA", "XJ-PAY 8812"]          # the confident row is not searched
    t = run.table
    assert t.loc[0, "suggested"] == "Food" and t.loc[0, "accept"] and t.loc[0, "reason"].startswith("Web:")
    assert t.loc[1, "suggested"] == "Other" and not t.loc[1, "accept"]
    assert run.searched == 2 and run.found == 1 and run.remaining == 0
    # second run uses the saved results: no new searches
    again = FakeSearch([])
    run2 = aic.web_lookup(again, sugg_table(), repo)
    assert again.queries == [] and run2.table.loc[0, "suggested"] == "Food"


def test_web_lookup_limit_and_error_keep_partial(repo):
    client = FakeSearch(['{"business": "Bakery", "category": "Food", "confidence": 0.8}',
                         AIError("Your Groq daily limit for this model is used up.")])
    run = aic.web_lookup(client, sugg_table(), repo)
    assert run.searched == 1 and "daily limit" in run.error and run.remaining == 1
    assert run.table.loc[0, "suggested"] == "Food"
    run = aic.web_lookup(FakeSearch(['{"business": "x", "category": "Food", "confidence": 0.7}']),
                         sugg_table().assign(merchant=["a", "b", "c"]), repo, limit=1)
    assert run.searched == 1 and run.remaining == 1


def test_parse_lookup_rejects_bad_answers():
    assert aic.parse_lookup("no json here") is None
    assert aic.parse_lookup('{"business": "x", "category": "Weapons", "confidence": 1}') is None
    assert aic.parse_lookup('{"business": "x", "category": "food", "confidence": 7}')["confidence"] == 1.0


# ------------------------------------------------------------------ new analytics + charts
def test_new_analytics_and_charts_build(demo_categorized):
    df = demo_categorized
    cms = an.cumulative_month_spend(df)
    assert len(cms) == 31 and cms.attrs["months_compared"] >= 1
    assert cms["current"].dropna().is_monotonic_increasing
    flow = an.money_flow(df)
    assert flow.iloc[-1]["amount"] == pytest.approx(flow.iloc[0]["amount"] + flow.iloc[1:-1]["amount"].sum())
    tree = an.merchant_tree(df)
    assert tree["amount"].sum() == pytest.approx(an.expenses(df)["amount"].sum())
    act = an.monthly_activity(df)
    assert act["transactions"].sum() == len(an.expenses(df))
    figs = [charts.cumulative_spend(cms, "PKR"), charts.money_flow_waterfall(flow, "PKR"),
            charts.merchant_treemap(tree, "PKR"), charts.activity_bars(act, "transactions"),
            charts.savings_rate_line(an.monthly_summary(df)),
            charts.calendar_heatmap(an.daily_spend(df), "PKR"),
            charts.top_merchant_bars(an.top_merchants(df, 10), "PKR"),
            charts.category_small_multiples(an.category_by_month(df), "PKR")]
    assert all(f.data for f in figs)


def test_fewer_other_with_new_categories(demo_categorized):
    exp = an.expenses(demo_categorized)
    share = exp.loc[exp["category"] == "Other", "amount"].sum() / exp["amount"].sum()
    assert share < 0.05
    assert {"Cash", "Transfers", "Charity"} <= set(exp["category"])


def test_report_includes_goals(repo, demo_categorized):
    from pypdf import PdfReader
    import io
    from spendwise import reports
    repo.add_goal("Emergency fund", 500_000, "2027-06-30", "2026-06-01", mode="auto")
    prog = gl.all_progress(repo.get_goals(), demo_categorized, repo.get_contributions())
    pdf = reports.build_report(demo_categorized, period_label="All", goals=prog, sections={"summary", "goals"})
    text = " ".join(p.extract_text() for p in PdfReader(io.BytesIO(pdf)).pages)
    assert "Savings goals" in text and "Emergency fund" in text
