import pandas as pd
import streamlit as st

from spendwise import budgets, config
from spendwise.db import TOTAL_BUDGET_KEY
from spendwise.ui import charts, state, theme
from views._common import require_data, show

theme.page_header("Budgets", "Set a monthly limit overall and per category, then track how much of each "
                  "you have used", "Planning")
df = require_data(filtered=False)
repo = state.get_repo()
cur = state.currency()
limits = repo.get_budgets()

KEYS = [TOTAL_BUDGET_KEY] + config.EXPENSE_CATEGORIES


def _wkey(k):
    return f"budget_input_{k}"


# initialize / apply suggestions before widgets are created
if st.session_state.pop("_apply_suggestion", False):
    for k, v in budgets.suggest_budgets(df).items():
        st.session_state[_wkey(k)] = float(v)
for k in KEYS:
    st.session_state.setdefault(_wkey(k), float(limits.get(k, 0.0)))

with st.expander("Set monthly budgets", expanded=not limits, icon=":material/edit:"):
    st.caption(f"Amounts in {cur} per month. Leave 0 for no budget.")
    s1, s2 = st.columns([1, 3])
    with s1:
        if st.button("Suggest from history", icon=":material/auto_fix_high:",
                     help="Average of your last 3 complete months, rounded up."):
            st.session_state["_apply_suggestion"] = True
            st.rerun()
    with st.form("budget_form", border=False):
        st.number_input("Total monthly budget", min_value=0.0, step=1000.0, format="%.0f", key=_wkey(TOTAL_BUDGET_KEY))
        cols = st.columns(5)
        for i, cat in enumerate(config.EXPENSE_CATEGORIES):
            with cols[i % 5]:
                st.number_input(cat, min_value=0.0, step=500.0, format="%.0f", key=_wkey(cat))
        if st.form_submit_button("Save budgets", type="primary", icon=":material/save:"):
            try:
                for k in KEYS:
                    v = float(st.session_state[_wkey(k)] or 0.0)
                    repo.set_budget(k, v if v > 0 else None)
                state.bump_version()
                st.toast("Budgets saved.", icon="✅")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

if not limits:
    theme.empty_state("No budgets yet", "Open “Set monthly budgets” above to create your first budget.")
    st.stop()

today = pd.Timestamp.today().normalize()
months = sorted(set(df["date"].dt.to_period("M")) | {today.to_period("M")}, reverse=True)
month = st.selectbox("Month", months, format_func=lambda p: p.strftime("%B %Y")
                     + (" (current)" if p == today.to_period("M") else ""), index=0 if
                     (df["date"].dt.to_period("M") == today.to_period("M")).any() else 1 if len(months) > 1 else 0)
util = budgets.budget_utilization(df, limits, month, today=today)

if util.attrs.get("in_progress"):
    st.caption(f"Month in progress: day {util.attrs['elapsed_days']} of {util.attrs['days_in_month']}. "
               "Projection assumes spending continues at the current daily pace.")

counts = util["status"].value_counts()
c = st.columns(4)
c[0].metric("Budgets", len(util))
c[1].metric("✓ On track", int(counts.get("On track", 0)))
c[2].metric("▲ Near limit (≥ 80%)", int(counts.get("Near limit", 0)))
c[3].metric("✕ Exceeded", int(counts.get("Exceeded", 0)))

l, r = st.columns([3, 2], gap="medium")
with l:
    with st.container(border=True):
        theme.section("Budget utilization", "Percent of each monthly limit used")
        show(charts.budget_bars(util, cur), key="bud_bars")
with r:
    with st.container(border=True):
        theme.section("Details")
        for row in util.itertuples():
            st.markdown(f"**{row.budget}** &nbsp; {theme.status_badge(row.status)}", unsafe_allow_html=True)
            st.progress(min(float(row.utilization), 1.0))
            extra = (f" · projected {theme.money(row.projected, cur)}" if util.attrs.get("in_progress") else "")
            left_txt = (f"{theme.money(row.remaining, cur)} left" if row.remaining >= 0
                        else f"{theme.money(-row.remaining, cur)} over")
            st.caption(f"{theme.money(row.spent, cur)} of {theme.money(row.limit, cur)} · {left_txt}{extra}")

with st.container(border=True):
    theme.section("Budget history", "Utilization of each budget in recent months")
    hist_months = sorted(set(df["date"].dt.to_period("M")))[-6:]
    rows = {}
    for m in hist_months:
        u = budgets.budget_utilization(df, limits, m, today=today)
        rows[m.strftime("%b %Y")] = dict(zip(u["budget"], u["utilization"]))
    hist = pd.DataFrame(rows)
    st.dataframe(hist, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="percent") for c in hist.columns})
