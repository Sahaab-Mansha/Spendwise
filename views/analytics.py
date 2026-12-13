import pandas as pd
import streamlit as st

from spendwise import analytics as an
from spendwise.ui import charts, state, theme
from views._common import require_data, show

theme.page_header("Spending Analytics", f"Statistics and patterns for {state.period_label()}", "Intelligence")
df = require_data()
cur = state.currency()
start, end = state.period_bounds()
exp = an.expenses(df)
if exp.empty:
    st.info("There are no expenses in this period.")
    st.stop()

t1, t2, t3, t4, t5, t6 = st.tabs(["Descriptive statistics", "Monthly comparison", "Daily patterns",
                                  "Category analysis", "Distributions", "Money flow & trends"])

with t1:
    s = an.descriptive_stats(df)
    c = st.columns(4)
    c[0].metric("Expense transactions", f"{s['count']:,}")
    c[1].metric("Mean transaction", theme.money(s["mean"], cur))
    c[2].metric("Median transaction", theme.money(s["median"], cur))
    c[3].metric("Std. deviation", theme.money(s["std"], cur))
    c = st.columns(4)
    c[0].metric("Smallest", theme.money(s["min"], cur))
    c[1].metric("Largest", theme.money(s["max"], cur))
    c[2].metric("Interquartile range", theme.money(s["iqr"], cur))
    c[3].metric("90th percentile", theme.money(s["p90"], cur))
    st.caption(f"Skewness {s['skewness']:.2f} · coefficient of variation {s['cv']:.2f}. "
               + ("A strongly right-skewed distribution: most purchases are small, a few large ones dominate "
                  "the total." if s["skewness"] > 1 else "Spending amounts are fairly symmetric."))
    with st.container(border=True):
        theme.section("Daily spending", "Bars = daily total, line = 7-day rolling average")
        show(charts.daily_line(an.daily_spend(df, start, end), cur), key="an_daily")
    with st.container(border=True):
        theme.section("Top merchants by spend")
        tm = an.top_merchants(df, 12)
        show(charts.top_merchant_bars(tm, cur), key="an_tm")
        st.dataframe(tm.round({"total": 0}), hide_index=True, width="stretch",
                     column_config={"description": "Description", "category": "Category",
                                    "total": st.column_config.NumberColumn(f"Total ({cur})", format="localized"),
                                    "transactions": "Count"})

with t2:
    ms = an.monthly_summary(df)
    with st.container(border=True):
        theme.section("Monthly summary")
        tbl = ms.round({"income": 0, "expenses": 0, "net": 0})
        tbl["month"] = tbl["month"].dt.strftime("%b %Y")
        tbl["mom_change"] = ms["expenses"].pct_change().replace([float("inf")], None)
        st.dataframe(tbl, hide_index=True, width="stretch", column_config={
            "month": "Month",
            "income": st.column_config.NumberColumn(f"Income ({cur})", format="localized"),
            "expenses": st.column_config.NumberColumn(f"Expenses ({cur})", format="localized"),
            "net": st.column_config.NumberColumn(f"Net ({cur})", format="localized"),
            "savings_rate": st.column_config.NumberColumn("Savings rate", format="percent"),
            "transactions": "Transactions",
            "mom_change": st.column_config.NumberColumn("Expenses vs prev. month", format="percent")})
    mom = an.month_over_month(df)
    with st.container(border=True):
        if mom.empty:
            st.info("Two or more months are needed for a month-over-month comparison.")
        else:
            theme.section(f"Category change: {pd.Period(mom.attrs['previous_month']).strftime('%b %Y')} → "
                          f"{pd.Period(mom.attrs['current_month']).strftime('%b %Y')}",
                          "Red = spent more, blue = spent less. The latest month may be incomplete.")
            show(charts.mom_change(mom, cur), key="an_mom")
    piv = an.category_by_month(df)
    if piv.shape[1] >= 2:
        with st.container(border=True):
            theme.section("Category × month heatmap", "Darker = higher spend")
            show(charts.category_heatmap(piv, cur), key="an_heat")

with t3:
    ww = an.weekday_weekend(df, start, end)
    c = st.columns(4)
    c[0].metric("Avg weekday spend / day", theme.money(ww["weekday_avg_daily"], cur))
    c[1].metric("Avg weekend spend / day", theme.money(ww["weekend_avg_daily"], cur),
                f"{ww['weekend_vs_weekday_pct']:+.0%} vs weekdays" if ww.get("weekend_vs_weekday_pct") is not None else None,
                delta_color="inverse")
    c[2].metric("Avg weekday transaction", theme.money(ww["weekday_avg_txn"], cur))
    c[3].metric("Avg weekend transaction", theme.money(ww["weekend_avg_txn"], cur))
    l, r = st.columns(2, gap="medium")
    with l:
        with st.container(border=True):
            theme.section("Average spend by weekday", "Per calendar day, zero-spend days included; orange = weekend")
            show(charts.weekday_bars(an.weekday_pattern(df, start, end), cur), key="an_wd")
    with r:
        with st.container(border=True):
            theme.section("Spend by day of month", "Average per month")
            show(charts.day_of_month_bars(an.day_of_month_pattern(df), cur), key="an_dom")
    with st.container(border=True):
        theme.section("Spending calendar", "Each square is a day; darker = more spent. Empty squares are outside the data.")
        show(charts.calendar_heatmap(an.daily_spend(df, start, end), cur), key="an_cal")

with t4:
    cb = an.category_breakdown(df)
    l, r = st.columns([3, 2], gap="medium")
    with l:
        with st.container(border=True):
            theme.section("Total by category")
            show(charts.category_bars(cb, cur), key="an_cat")
    with r:
        with st.container(border=True):
            theme.section("Category table")
            st.dataframe(cb.round({"amount": 0, "avg_transaction": 0}), hide_index=True, width="stretch", column_config={
                "category": "Category",
                "amount": st.column_config.NumberColumn(f"Total ({cur})", format="localized"),
                "share": st.column_config.ProgressColumn("Share", min_value=0.0, max_value=1.0, format="percent"),
                "transactions": "Count",
                "avg_transaction": st.column_config.NumberColumn(f"Average ({cur})", format="localized")})
    sel = st.selectbox("Drill into a category", cb["category"].tolist())
    sub = exp[exp["category"] == sel]
    months = max(df["date"].dt.to_period("M").nunique(), 1)
    c = st.columns(4)
    c[0].metric("Total", theme.money(sub["amount"].sum(), cur))
    c[1].metric("Per month (avg)", theme.money(sub["amount"].sum() / months, cur))
    c[2].metric("Transactions", f"{len(sub):,}")
    c[3].metric("Median", theme.money(sub["amount"].median(), cur))
    st.dataframe(an.top_merchants(sub, 10), hide_index=True, width="stretch",
                 column_config={"description": "Description", "category": None,
                                "total": st.column_config.NumberColumn(f"Total ({cur})", format="localized"),
                                "transactions": "Count"})

with t5:
    l, r = st.columns(2, gap="medium")
    with l:
        with st.container(border=True):
            log = st.toggle("Log scale", value=True, help="Spending amounts are usually right-skewed.")
            theme.section("Distribution of expense amounts")
            show(charts.amount_histogram(exp["amount"], cur, log=log), key="an_hist")
    with r:
        with st.container(border=True):
            theme.section("Amount spread by category", "Box = middle 50%, line = median, dots = outliers")
            show(charts.category_box(exp, cur), key="an_box")

with t6:
    with st.container(border=True):
        theme.section("Where the money went", "Income, minus each spending category, equals what is left over")
        flow = an.money_flow(df)
        if flow.loc[0, "amount"] <= 0:
            st.info("There is no income in this period, so the flow starts at zero.")
        show(charts.money_flow_waterfall(flow, cur), key="an_flow")
    with st.container(border=True):
        theme.section("Categories and their biggest merchants",
                      "Box size = amount spent. Click a category to zoom in, click the top bar to zoom out.")
        show(charts.merchant_treemap(an.merchant_tree(df), cur), key="an_tree")
    ms6 = an.monthly_summary(df)
    l, r = st.columns(2, gap="medium")
    with l:
        with st.container(border=True):
            theme.section("Savings rate by month", "Share of income not spent")
            if (ms6["income"] > 0).sum() >= 2:
                show(charts.savings_rate_line(ms6), key="an_sr")
            else:
                st.info("Two or more months with income are needed.")
    with r:
        with st.container(border=True):
            cms = an.cumulative_month_spend(df)
            theme.section("This month so far vs a typical month", "Running total by day of month")
            show(charts.cumulative_spend(cms, cur), key="an_cum")
    act = an.monthly_activity(df)
    if len(act) >= 2:
        l, r = st.columns(2, gap="medium")
        with l:
            with st.container(border=True):
                theme.section("Number of purchases per month")
                show(charts.activity_bars(act, "transactions"), key="an_cnt")
        with r:
            with st.container(border=True):
                theme.section("Average purchase size per month", cur)
                show(charts.activity_bars(act, "avg_amount", cur), key="an_avg")
    piv6 = an.category_by_month(df)
    if piv6.shape[1] >= 2:
        with st.container(border=True):
            theme.section("Each category over time", "One small chart per category, each on its own scale")
            show(charts.category_small_multiples(piv6, cur), key="an_sm")
