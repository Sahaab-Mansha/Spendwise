"""Helpers shared by the page scripts."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from spendwise.ui import state, theme


def require_data(filtered: bool = True) -> pd.DataFrame:
    """Return transactions (period-filtered) or render an empty state and stop."""
    df_all = state.all_transactions()
    if df_all.empty:
        theme.empty_state("No transactions yet",
                          "Import a bank statement (CSV or Excel) or load the synthetic demo dataset "
                          "from the Import Transactions page to get started.")
        st.page_link("views/import_transactions.py", label="Go to Import Transactions",
                     icon=":material/upload_file:")
        st.stop()
    if state.has_synthetic(df_all):
        theme.synthetic_banner()
    if not filtered:
        return df_all
    df = state.filtered(df_all)
    if df.empty:
        st.info("No transactions fall inside the selected period. Choose a different period in the sidebar.")
        st.stop()
    return df


def show(fig, key: str | None = None) -> None:
    """Render a Plotly figure with the SpendWise styling (not Streamlit's theme)."""
    st.plotly_chart(fig, width="stretch", theme=None, key=key,
                    config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})
