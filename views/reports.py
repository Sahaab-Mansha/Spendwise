from datetime import datetime

import streamlit as st

from spendwise import analytics as an
from spendwise import goals as gl
from spendwise import reports
from spendwise.ui import state, theme
from views._common import require_data

theme.page_header("Reports", "Download a PDF report with your summary, charts, insights, unusual transactions, "
                  "forecast, budgets and goals", "Planning")
df = require_data()
repo = state.get_repo()
cur = state.currency()

SECTIONS = {"summary": "Financial summary", "charts": "Charts & category breakdown", "insights": "Smart insights",
            "anomalies": "Unusual transactions", "forecast": "Expense forecast", "budgets": "Budget utilization", "goals": "Savings goals"}

with st.container(border=True):
    theme.section("Report options", f"Period: {state.period_label()} (change it in the sidebar)")
    chosen = st.multiselect("Sections", list(SECTIONS), default=list(SECTIONS), format_func=SECTIONS.get)
    horizon = st.slider("Forecast horizon (months)", 1, 6, 3, disabled="forecast" not in chosen)
    k = an.compute_kpis(df)
    st.caption(f"{k.n_transactions:,} transactions · income {theme.money(k.total_income, cur)} · "
               f"expenses {theme.money(k.total_expenses, cur)}")
    if st.button("Generate PDF report", type="primary", disabled=not chosen, icon=":material/picture_as_pdf:"):
        try:
            with st.spinner("Building report – computing models and rendering charts…"):
                pdf = reports.build_report(
                    df, period_label=state.period_label(), currency=cur, budget_limits=repo.get_budgets(),
                    is_synthetic=state.has_synthetic(df), sections=set(chosen), horizon=horizon,
                    goals=gl.all_progress(repo.get_goals(), state.all_transactions(), repo.get_contributions()))
            st.session_state["report_pdf"] = pdf
            st.session_state["report_name"] = f"SpendWise_Report_{datetime.now():%Y%m%d_%H%M}.pdf"
        except Exception as exc:
            st.session_state.pop("report_pdf", None)
            st.error(f"Could not generate the report: {exc}")

if st.session_state.get("report_pdf"):
    pdf = st.session_state["report_pdf"]
    st.success(f"Report ready ({len(pdf) / 1024:,.0f} KB).")
    st.download_button("Download PDF", data=pdf, file_name=st.session_state["report_name"],
                       mime="application/pdf", type="primary", icon=":material/download:")

with st.container(border=True):
    theme.section("Data exports")
    ms = an.monthly_summary(df).assign(month=lambda d: d["month"].astype(str))
    cb = an.category_breakdown(df)
    e1, e2 = st.columns(2)
    e1.download_button("Monthly summary (CSV)", ms.to_csv(index=False).encode("utf-8"),
                       file_name="spendwise_monthly_summary.csv", mime="text/csv", width="stretch")
    e2.download_button("Category breakdown (CSV)", cb.to_csv(index=False).encode("utf-8"),
                       file_name="spendwise_categories.csv", mime="text/csv", width="stretch")
