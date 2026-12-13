import streamlit as st

from spendwise import analytics as an
from spendwise import anomaly, budgets, insights, llm
from spendwise import goals as gl
from spendwise.ui import state, theme
from views._common import require_data

theme.page_header("Smart Insights", f"Automatic observations for {state.period_label()}, computed from your "
                  "own transactions", "Overview")
df = require_data()
cur = state.currency()
repo = state.get_repo()
start, end = state.period_bounds()

try:
    scored = state.memo("anomalies", (start, end, 0.02),
                        lambda: anomaly.detect_transaction_anomalies(df, currency=cur))
except ValueError:
    scored = None
limits = repo.get_budgets()
util = budgets.budget_utilization(df, limits, df["date"].max().to_period("M")) if limits else None
items = insights.generate_insights(df, cur, anomalies=scored, budget_util=util,
                                   goals=gl.all_progress(repo.get_goals(), state.all_transactions(),
                                                         repo.get_contributions()))

if not items:
    theme.empty_state("Not enough data", "Import more transactions to generate insights.")
    st.stop()

counts = {s: sum(1 for i in items if i.severity == s) for s in ("alert", "warning", "info", "positive")}
c = st.columns(4)
c[0].metric("✕ Needs attention", counts["alert"])
c[1].metric("▲ Watch", counts["warning"])
c[2].metric("i Information", counts["info"])
c[3].metric("✓ Positive", counts["positive"])

topics = sorted({i.topic for i in items})
sel = st.pills("Filter by topic", topics, selection_mode="multi", default=None)
left, right = st.columns([3, 2], gap="large")
with left:
    for it in items:
        if sel and it.topic not in sel:
            continue
        theme.insight_card(it.severity, it.title, it.detail)
    st.caption("Insights use complete calendar months for month-to-month comparisons and an OLS regression "
               "(p < 0.10) for trend detection.")
    st.page_link("views/ai_analyst.py", label="Let the AI Analyst look for patterns these rules miss",
                 icon=":material/auto_awesome:")

with right:
    with st.container(border=True):
        theme.section("AI summary (optional)", "Natural-language explanation powered by Groq")
        if not llm.is_configured():
            st.info("Set a `GROQ_API_KEY` environment variable or Streamlit secret to enable AI summaries. "
                    "All insights on this page work without it.")
        else:
            st.caption(f"Model: `{llm.model_name()}`. Only the aggregated figures and insight sentences shown "
                       "here are sent – never individual transactions or descriptions.")
            if st.button("Generate AI summary", type="primary", icon=":material/auto_awesome:"):
                k = an.compute_kpis(df, start, end)
                kpis = {
                    "Period": state.period_label(),
                    "Total income": theme.money(k.total_income, cur),
                    "Total expenses": theme.money(k.total_expenses, cur),
                    "Balance": theme.money(k.balance, cur),
                    "Savings rate": theme.pct(k.savings_rate),
                    "Average daily spending": theme.money(k.avg_daily_spend, cur),
                    "Highest category": f"{k.top_category} ({theme.money(k.top_category_amount, cur)})",
                }
                payload = [{"severity": i.severity, "title": i.title, "detail": i.detail} for i in items]
                try:
                    with st.spinner("Asking Groq…"):
                        st.session_state["ai_summary"] = llm.explain(kpis, payload, cur)
                except RuntimeError as exc:
                    st.session_state["ai_summary"] = None
                    st.error(str(exc))
            if st.session_state.get("ai_summary"):
                st.markdown(st.session_state["ai_summary"])
                st.caption("AI-generated text can contain mistakes. Check figures against the insights on the left.")
