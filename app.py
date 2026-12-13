"""SpendWise – Personal Spending Intelligence (Streamlit entry point).

Run with:  streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from spendwise import config, llm  # noqa: F401  (importing llm loads the .env file)
from spendwise.ui import state, theme

st.set_page_config(page_title="SpendWise – Personal Spending Intelligence", page_icon="💳",
                   layout="wide", initial_sidebar_state="expanded")
theme.inject_css()

pages = {
    "Overview": [
        st.Page("views/dashboard.py", title="Dashboard", icon=":material/space_dashboard:", default=True),
        st.Page("views/insights.py", title="Smart Insights", icon=":material/lightbulb:"),
        st.Page("views/chat.py", title="Chat", icon=":material/forum:"),
        st.Page("views/ai_analyst.py", title="AI Analyst", icon=":material/auto_awesome:"),
    ],
    "Data": [
        st.Page("views/import_transactions.py", title="Import Transactions", icon=":material/upload_file:"),
        st.Page("views/transactions.py", title="Transactions", icon=":material/receipt_long:"),
    ],
    "Intelligence": [
        st.Page("views/analytics.py", title="Analytics", icon=":material/monitoring:"),
        st.Page("views/anomalies.py", title="Anomaly Detection", icon=":material/troubleshoot:"),
        st.Page("views/forecasting.py", title="Forecasting", icon=":material/trending_up:"),
    ],
    "Planning": [
        st.Page("views/budgets.py", title="Budgets", icon=":material/savings:"),
        st.Page("views/goals.py", title="Goals", icon=":material/flag:"),
        st.Page("views/reports.py", title="Reports", icon=":material/picture_as_pdf:"),
    ],
}

st.logo("assets/logo.svg", size="large", icon_image="assets/icon.svg")
nav = st.navigation(pages, position="sidebar")

try:
    repo = state.get_repo()
    df_all = state.all_transactions()
except Exception as exc:  # database unavailable / corrupted
    st.error(f"Could not open the local database: {exc}")
    st.stop()

start, end, label = state.period_selector(df_all)
st.session_state["period_bounds"] = (start, end)
st.session_state["period_label"] = label

with st.sidebar.expander("Settings & privacy", icon=":material/settings:"):
    cur = state.currency()
    new_cur = st.selectbox("Display currency", config.SUPPORTED_CURRENCIES,
                           index=config.SUPPORTED_CURRENCIES.index(cur) if cur in config.SUPPORTED_CURRENCIES else 0,
                           help="Label used for amounts. No conversion is applied – amounts are shown as imported.")
    if new_cur != cur:
        repo.set_setting("currency", new_cur)
        state.bump_version()
        st.rerun()
    if state.storage_mode() == "session":
        st.caption("🔒 **Private session storage.** Your data lives in a temporary database for this browser "
                   "session only and is never shared with other users.")
    else:
        st.caption("💾 **Persistent local storage** (`SPENDWISE_STORAGE=persistent`).")
    st.caption("SpendWise never asks for bank logins, card numbers or passwords – only exported statement files.")
    confirm = st.checkbox("I understand this permanently deletes all my data", key="confirm_wipe")
    if st.button("Delete all my data", type="secondary", disabled=not confirm, width="stretch"):
        repo.clear_all()
        state.bump_version()
        st.session_state.pop("confirm_wipe", None)
        st.toast("All transactions, rules, budgets, goals and settings were deleted.", icon="🗑️")
        st.rerun()

st.sidebar.caption(f"{len(df_all):,} transactions stored · v{__import__('spendwise').__version__}")

nav.run()
