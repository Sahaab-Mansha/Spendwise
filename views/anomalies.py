import pandas as pd
import streamlit as st

from spendwise import anomaly, config
from spendwise.ui import charts, state, theme
from views._common import require_data, show

theme.page_header("Anomaly Detection", "Unusual transactions and spending patterns found with an Isolation "
                  "Forest model trained on your own history", "Intelligence")
df = require_data()
cur = state.currency()
start, end = state.period_bounds()

st.warning(anomaly.DISCLAIMER, icon=":material/info:")

sens = st.select_slider("Sensitivity – expected share of unusual transactions",
                        options=[0.01, 0.02, 0.03, 0.05, 0.08, 0.10], value=0.02,
                        format_func=lambda v: f"{v:.0%}",
                        help="Isolation Forest 'contamination'. Higher = more transactions flagged.")
try:
    with st.spinner("Scoring transactions…"):
        scored = state.memo("anomalies", (start, end, sens),
                            lambda: anomaly.detect_transaction_anomalies(df, contamination=sens, currency=cur))
except ValueError as exc:
    st.info(str(exc))
    st.stop()

flagged = scored[scored["is_anomaly"]]
c = st.columns(4)
c[0].metric("Expenses analysed", f"{len(scored):,}")
c[1].metric("Unusual transactions", f"{len(flagged):,}")
c[2].metric("Value of unusual items", theme.money(flagged["amount"].sum(), cur))
share = flagged["amount"].sum() / scored["amount"].sum() if scored["amount"].sum() else 0
c[3].metric("Share of spending", f"{share:.1%}")

with st.container(border=True):
    theme.section("All expenses by date and amount", "Red diamonds = flagged for review; hover for details")
    show(charts.anomaly_scatter(scored, cur), key="anom_scatter")

with st.container(border=True):
    theme.section("Transactions to review", "Score 0–100: higher means more different from your usual pattern")
    if flagged.empty:
        st.success("No unusual transactions at this sensitivity.")
    else:
        st.dataframe(
            flagged[["date", "description", "category", "amount", "anomaly_score", "explanation"]],
            hide_index=True, width="stretch",
            column_config={
                "date": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
                "description": "Description", "category": "Category",
                "amount": st.column_config.NumberColumn(f"Amount ({cur})", format="localized"),
                "anomaly_score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.0f"),
                "explanation": st.column_config.TextColumn("Why it stands out", width="large"),
            })

dups = scored[scored["possible_duplicate"]].sort_values("date", ascending=False)
l, r = st.columns(2, gap="medium")
with l:
    with st.container(border=True):
        theme.section("Possible duplicate charges", "Same description and amount within 2 days")
        if dups.empty:
            st.caption("None found.")
        else:
            st.dataframe(dups[["date", "description", "amount"]], hide_index=True, width="stretch",
                         column_config={"date": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
                                        "description": "Description",
                                        "amount": st.column_config.NumberColumn(f"Amount ({cur})", format="localized")})
            st.caption("Recurring same-day purchases (e.g. two rides) can also appear here.")
with r:
    with st.container(border=True):
        theme.section("Unusual spending days", "Isolation Forest on daily total, count and largest item")
        try:
            days = state.memo("unusual_days", (start, end, sens),
                              lambda: anomaly.detect_unusual_days(df, contamination=sens))
            ud = days[days["is_anomaly"]]
            if ud.empty:
                st.caption("No unusual days.")
            else:
                st.dataframe(ud[["date", "total", "transactions", "largest", "vs_median"]], hide_index=True,
                             width="stretch", column_config={
                                 "date": st.column_config.DateColumn("Date", format="ddd DD MMM YYYY"),
                                 "total": st.column_config.NumberColumn(f"Total ({cur})", format="localized"),
                                 "transactions": "Count",
                                 "largest": st.column_config.NumberColumn(f"Largest ({cur})", format="localized"),
                                 "vs_median": st.column_config.NumberColumn("× typical day", format="%.1f×")})
        except ValueError as exc:
            st.caption(str(exc))

with st.container(border=True):
    theme.section("Abnormal category months", "Months where a category was ≥ 2 standard deviations above its "
                  "average of the other months")
    spikes = anomaly.category_spikes(df)
    if spikes.empty:
        st.caption("No abnormal category months (requires at least 4 months of data).")
    else:
        spikes = spikes.assign(month=pd.PeriodIndex(spikes["month"], freq="M").strftime("%b %Y"))
        st.dataframe(spikes.round({"amount": 0, "baseline": 0}), hide_index=True, width="stretch", column_config={
            "category": "Category", "month": "Month",
            "amount": st.column_config.NumberColumn(f"Spent ({cur})", format="localized"),
            "baseline": st.column_config.NumberColumn(f"Usual month ({cur})", format="localized"),
            "z": st.column_config.NumberColumn("Z-score", format="%.1f")})

with st.expander("How detection works"):
    st.markdown(f"""
- **Model:** scikit-learn `IsolationForest` (300 trees) fitted on your expense transactions only.
- **Features:** log amount, amount relative to the category's typical amount (robust z-score using the median
  and MAD), and how rarely the merchant/description appears.
- **Flags:** transactions the forest isolates as outliers *and* that are larger than usual for their category.
  Unusually small purchases are not flagged.
- **Explanations** are derived from the same statistics (e.g. “8.5× the typical Shopping transaction”).
- Requires at least {config.MIN_TX_FOR_ANOMALY} expense transactions.
- Results are statistical, not proof of fraud. A large but legitimate purchase can be flagged.
""")
