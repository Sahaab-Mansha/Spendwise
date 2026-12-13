import pandas as pd
import streamlit as st

from spendwise import analytics as an
from spendwise import anomaly, insights
from spendwise import goals as gl
from spendwise.ui import charts, state, theme
from views._common import require_data, show

theme.page_header("Financial Dashboard", f"Overview for {state.period_label()}", "Overview")
df = require_data()
df_all = state.all_transactions()
cur = state.currency()
start, end = state.period_bounds()

k = an.compute_kpis(df, start, end)
goal_rows = state.get_repo().get_goals()

# Previous period of equal length (for deltas), only if fully covered by data
prev_k = None
if start is not None:
    length = end - start + pd.Timedelta(days=1)
    p_start, p_end = start - length, start - pd.Timedelta(days=1)
    if df_all["date"].min() <= p_start + pd.Timedelta(days=3):
        prev = an.filter_period(df_all, p_start, p_end)
        if not prev.empty:
            prev_k = an.compute_kpis(prev, p_start, p_end)


def delta(curv, prevv, higher_is_good: bool):
    if prev_k is None or prevv in (None, 0) or curv is None:
        return "", ""
    ch = (curv - prevv) / abs(prevv)
    up = ch >= 0
    good = up == higher_is_good
    cls = f"delta-{'up' if up else 'down'}-{'good' if good else 'bad'}"
    return f"{'▲' if up else '▼'} {abs(ch):.0%}", cls


c1, c2, c3 = st.columns(3)
with c1:
    d, cls = delta(k.total_income, prev_k.total_income if prev_k else None, True)
    theme.kpi_card("Total income", theme.money(k.total_income, cur),
                   "vs previous period" if d else f"{(df['type'] == 'income').sum()} credits", d, cls, theme.BLUE)
with c2:
    d, cls = delta(k.total_expenses, prev_k.total_expenses if prev_k else None, False)
    theme.kpi_card("Total expenses", theme.money(k.total_expenses, cur),
                   "vs previous period" if d else f"{(df['type'] == 'expense').sum()} debits", d, cls, theme.ORANGE)
with c3:
    theme.kpi_card("Remaining balance", theme.money(k.balance, cur), "Income − expenses in period",
                   dot=theme.GOOD if k.balance >= 0 else theme.CRITICAL)

c4, c5, c6 = st.columns(3)
with c4:
    sr = k.savings_rate
    note = "No income in period" if sr is None else ("Healthy (≥ 20%)" if sr >= 0.2 else
                                                    "Below 10% guideline" if sr < 0.1 else "Moderate")
    theme.kpi_card("Savings rate", theme.pct(sr), note)
with c5:
    d, cls = delta(k.avg_daily_spend, prev_k.avg_daily_spend if prev_k else None, False)
    theme.kpi_card("Avg daily spending", theme.money(k.avg_daily_spend, cur),
                   f"over {k.days} days" + (" · vs previous" if d else ""), d, cls)
with c6:
    theme.kpi_card("Highest category", k.top_category or "—",
                   f"{theme.money(k.top_category_amount, cur)} · {theme.pct(k.top_category_share, 0)} of spend"
                   if k.top_category else "No expenses")

st.write("")
left, right = st.columns([3, 2], gap="medium")
ms = an.monthly_summary(df)
with left:
    with st.container(border=True):
        theme.section("Monthly income vs expenses", f"Totals per calendar month ({cur})")
        if len(ms) >= 2:
            show(charts.monthly_trend(ms, cur), key="dash_trend")
        else:
            st.info("At least two months of data are needed for a trend chart.")
with right:
    with st.container(border=True):
        theme.section("Spending by category", "Share of total expenses")
        cb = an.category_breakdown(df)
        if cb.empty:
            st.info("No expenses in this period.")
        else:
            show(charts.category_bars(cb, cur, height=340), key="dash_cat")

left, right = st.columns([3, 2], gap="medium")
with left:
    with st.container(border=True):
        theme.section("Monthly net savings", "Income minus expenses; blue = saved, red = overspent")
        if len(ms) >= 1:
            show(charts.monthly_net(ms, cur), key="dash_net")
with right:
    with st.container(border=True):
        theme.section("Top insights", "Generated from your data")
        try:
            anomalies = state.memo("anomalies_dash", (start, end), lambda: anomaly.detect_transaction_anomalies(df, currency=cur))
        except ValueError:
            anomalies = None
        items = insights.generate_insights(df, cur, anomalies=anomalies, goals=gl.all_progress(
            goal_rows, df_all, state.get_repo().get_contributions()))
        for it in items[:4]:
            theme.insight_card(it.severity, it.title, it.detail)
        if not items:
            st.caption("Not enough data for insights yet.")
        st.page_link("views/insights.py", label="All insights", icon=":material/arrow_forward:")

left, right = st.columns([3, 2], gap="medium")
with left:
    with st.container(border=True):
        cms = an.cumulative_month_spend(df_all)
        theme.section("This month so far vs a typical month",
                      f"Running total of spending by day ({pd.Period(cms.attrs['month']).strftime('%b %Y')}, "
                      "latest month in your data)" if cms.attrs.get("month") else "Running total by day")
        if cms.empty:
            st.info("No expenses yet.")
        else:
            show(charts.cumulative_spend(cms, cur), key="dash_cum")
with right:
    with st.container(border=True):
        theme.section("Savings goals", "Saved so far out of each target")
        if goal_rows.empty:
            st.caption("No goals yet. Set a savings target and SpendWise tracks how much you have saved "
                       "and how much is left.")
        else:
            for p in gl.all_progress(goal_rows, df_all, state.get_repo().get_contributions())[:4]:
                st.markdown(f"**{p.name}** &nbsp;{theme.status_badge(p.status_label)}", unsafe_allow_html=True)
                theme.goal_bar(p.pct, None, f"{theme.money(p.saved, cur)} of {theme.money(p.target, cur)} · {p.pct:.0%}",
                               "Goal reached" if p.remaining == 0 else f"{theme.money(p.remaining, cur)} to go")
                st.write("")
        st.page_link("views/goals.py", label="Manage goals" if not goal_rows.empty else "Create a goal",
                     icon=":material/arrow_forward:")

with st.container(border=True):
    theme.section("Recent transactions")
    recent = df.sort_values(["date", "id"], ascending=False).head(8)
    view = pd.DataFrame({
        "Date": recent["date"].dt.date,
        "Description": recent["description"],
        "Category": recent["category"],
        "Amount": [(-a if t == "expense" else a) for a, t in zip(recent["amount"], recent["type"])],
    })
    st.dataframe(view, hide_index=True, width="stretch",
                 column_config={"Amount": st.column_config.NumberColumn(f"Amount ({cur})", format="localized")})
