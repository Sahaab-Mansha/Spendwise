import json
from pathlib import Path

import pytest

from spendwise import ai_agent
from spendwise.ai_agent import AIError, Reply, ToolCall
from spendwise.ai_tools import TOOL_NAMES, TOOL_SCHEMAS, DataToolbox


class FakeClient:
    """Plays back scripted replies and records every request."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def complete(self, messages, tools=None, json_mode=False):
        self.requests.append({"messages": [dict(m) for m in messages], "tools": tools, "json_mode": json_mode})
        r = self.replies.pop(0) if self.replies else Reply("done")
        if isinstance(r, Exception):
            raise r
        return r


def call(name, **args):
    return Reply(None, [ToolCall(id=f"c_{name}", name=name, arguments=json.dumps(args))])


@pytest.fixture
def tb(demo_categorized):
    return DataToolbox(demo_categorized, currency="PKR", budgets={"Food": 50_000})


# ---------------------------------------------------------------- tools
def test_schemas_match_implementations(tb):
    for name in TOOL_NAMES:
        assert hasattr(tb, f"_t_{name}")
    for s in TOOL_SCHEMAS:
        assert s["function"]["parameters"]["type"] == "object"


def test_overview_matches_analytics(tb, demo_categorized):
    from spendwise import analytics as an

    out = json.loads(tb.call("get_overview", {}))["result"]
    k = an.compute_kpis(demo_categorized)
    assert out["total_expenses"] == round(k.total_expenses)
    assert len(out["monthly"]) == 12 and out["by_category"][0]["category"] == k.top_category


def test_recurring_detects_price_increase(tb):
    rows = json.loads(tb.call("recurring_payments", {"min_months": 6}))["result"]
    netflix = next(r for r in rows if r["merchant"] == "NETFLIX.COM")
    assert netflix["first_amount"] == 1100 and netflix["latest_amount"] == 1450
    assert netflix["months_seen"] == 12


def test_breakdowns_and_filters(tb):
    by_wd = json.loads(tb.call("spend_breakdown", {"group_by": "weekday"}))["result"]
    assert [r["weekday"] for r in by_wd][0] == "Monday" and len(by_wd) == 7
    food = json.loads(tb.call("spend_breakdown", {"group_by": "merchant", "category": "food", "top_n": 3}))
    assert len(food["result"]) == 3
    tx = json.loads(tb.call("find_transactions", {"min_amount": 40000, "limit": 100}))["result"]
    assert tx["matches"] >= 3 and len(tx["rows"]) <= 30
    assert all(r["amount"] >= 40000 for r in tx["rows"])
    hist = json.loads(tb.call("merchant_history", {"merchant": "careem"}))["result"]
    assert hist["matches"] > 30 and hist["category"] == "Transport"
    cmp_ = json.loads(tb.call("compare_months", {"month_a": "2026-10", "month_b": "2026-11"}))["result"]
    assert "categories" in cmp_
    bud = json.loads(tb.call("budget_status", {}))["result"]
    assert bud[0]["budget"] == "Food"


def test_tool_errors_are_returned_not_raised(tb):
    assert "unknown category" in json.loads(tb.call("spend_breakdown", {"group_by": "category",
                                                                         "category": "Pets"}))["error"]
    assert "YYYY-MM" in json.loads(tb.call("compare_months", {"month_a": "last month", "month_b": "x"}))["error"]
    assert "unknown tool" in json.loads(tb.call("drop_tables", {}))["error"]
    assert "invalid arguments" in json.loads(tb.call("get_overview", {"bogus": 1}))["error"]
    assert "error" in json.loads(tb.call("find_transactions", "{not json"))
    assert len(tb.calls) == 5   # every call is logged for transparency


# ---------------------------------------------------------------- verification
def test_extract_amounts():
    text = "Spent PKR 48k on food (20% more), 1,450 on Netflix in 2026, 3 rides, Rs 2.5 lac, 120."
    assert ai_agent.extract_amounts(text) == [48_000, 1_450, 250_000, 120]


def test_verify_figures():
    matched, unmatched = ai_agent.verify_figures("PKR 48k and PKR 99,999", {48_123.0, 1_450.0})
    assert matched == [48_000] and unmatched == [99_999]


# ---------------------------------------------------------------- loop
def test_run_agent_executes_tools_and_returns_answer(tb):
    client = FakeClient([call("get_overview"), Reply("Your top category is Food.")])
    res = ai_agent.run_agent(client, tb, [{"role": "user", "content": "hi"}])
    assert res.content == "Your top category is Food." and res.steps == 2
    second = client.requests[1]["messages"]
    assert second[-2]["role"] == "assistant" and second[-2]["tool_calls"][0]["function"]["name"] == "get_overview"
    assert second[-1]["role"] == "tool" and second[-1]["tool_call_id"] == "c_get_overview"
    assert '"total_expenses"' in second[-1]["content"]


def test_run_agent_is_bounded(tb):
    client = FakeClient([call("get_overview")] * 50)
    res = ai_agent.run_agent(client, tb, [{"role": "user", "content": "loop forever"}])
    assert res.steps == ai_agent.MAX_STEPS + 1
    assert client.requests[-1]["tools"] is None          # final forced answer without tools
    assert len(tb.calls) <= ai_agent.MAX_TOOL_CALLS


def test_api_failure_becomes_user_error(tb):
    with pytest.raises(AIError):
        ai_agent.run_agent(FakeClient([RuntimeError("boom")]), tb, [{"role": "user", "content": "x"}])


def test_discover_flags_unsupported_figures(tb):
    findings = {"findings": [
        {"title": "Netflix rose from PKR 1,100 to 1,450", "detail": "Price increase mid-year.",
         "severity": "warning", "topic": "subscriptions", "action": "Review the plan."},
        {"title": "You spent PKR 99,999 on gold", "detail": "Invented.", "severity": "alert",
         "topic": "shopping", "action": "x"},
        {"title": "", "detail": "missing title is skipped"},
    ]}
    client = FakeClient([call("recurring_payments", min_months=6), Reply("explored"),
                         Reply(json.dumps(findings))])
    res = ai_agent.discover(client, tb)
    assert client.requests[-1]["json_mode"] is True
    assert [f.verified for f in res.findings] == [True, False]
    assert res.findings[1].unmatched == [99_999]
    assert res.findings[0].severity == "warning" and len(res.calls) == 1


def test_parse_findings_handles_fences_and_garbage():
    fenced = '```json\n{"findings": [{"title": "A", "detail": "b", "severity": "weird"}]}\n```'
    f = ai_agent.parse_findings(fenced, set())
    assert f[0].title == "A" and f[0].severity == "info"
    with pytest.raises(AIError):
        ai_agent.parse_findings("no json here", set())
    with pytest.raises(AIError):
        ai_agent.parse_findings('{"findings": []}', set())


def test_ask(tb):
    client = FakeClient([call("merchant_history", merchant="netflix"), Reply("Netflix now costs PKR 1,450.")])
    ans = ai_agent.ask(client, tb, "What does Netflix cost?",
                       history=[{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}])
    assert ans.verified and "1,450" in ans.text and ans.calls[0]["tool"] == "merchant_history"
    roles = [m["role"] for m in client.requests[0]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]
    with pytest.raises(AIError):
        ai_agent.ask(client, tb, "   ")


def test_groq_client_requires_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(AIError):
        ai_agent.groq_client()


# ---------------------------------------------------------------- page
APP = str(Path(__file__).resolve().parents[1] / "app.py")


def _app(monkeypatch, tmp_path, key: str | None):
    from streamlit.testing.v1 import AppTest

    from spendwise import config, pipeline, synthetic
    from spendwise.db import Repository

    db = tmp_path / "ai.db"
    monkeypatch.setenv("SPENDWISE_STORAGE", "persistent")
    monkeypatch.setenv("SPENDWISE_DB_PATH", str(db))
    if key:
        monkeypatch.setenv("GROQ_API_KEY", key)
    else:
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
    repo = Repository(db)
    pipeline.import_transactions(repo, synthetic.generate_synthetic(), config.SYNTHETIC_SOURCE, use_ml=False)
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    at.switch_page("views/ai_analyst.py")
    at.run()
    return at, repo


def test_page_without_key_shows_setup(monkeypatch, tmp_path):
    at, _ = _app(monkeypatch, tmp_path, None)
    assert not at.exception
    assert any("Connect an AI model" in m.value for m in at.markdown)


def test_page_requires_consent_then_runs_discovery(monkeypatch, tmp_path):
    at, repo = _app(monkeypatch, tmp_path, "test-key")
    assert not at.exception
    assert any("Tick the consent box" in i.value for i in at.info)
    repo.set_setting("ai_consent", "yes")
    findings = json.dumps({"findings": [{"title": "Netflix rose to PKR 1,450", "detail": "Up from 1,100.",
                                         "severity": "warning", "topic": "subscriptions", "action": "Review."}]})
    fake = FakeClient([call("recurring_payments"), Reply("ok"), Reply(findings)])
    monkeypatch.setattr(ai_agent, "groq_client", lambda: fake)
    at.run()
    next(b for b in at.button if b.label == "Run AI analysis").click().run()
    assert not at.exception, [e.message for e in at.exception]
    html = " ".join(m.value for m in at.markdown)
    assert "Netflix rose to PKR 1,450" in html and "Figures match your data" in html
