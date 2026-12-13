import pandas as pd
import streamlit as st

from spendwise import analytics as an
from spendwise import config, forecasting
from spendwise.ui import charts, state, theme
from views._common import require_data, show

theme.page_header("Expense Forecasting", "Predict future monthly expenses with three models, evaluated on "
                  "your own history", "Intelligence")
df = require_data(filtered=False)   # forecasting uses the full history
cur = state.currency()

c1, c2, c3 = st.columns([2, 2, 3])
with c1:
    cats = ["All expenses"] + sorted(df.loc[df["type"] == "expense", "category"].unique())
    target = st.selectbox("Forecast", cats)
with c2:
    horizon = st.slider("Months ahead", 1, forecasting.MAX_HORIZON, 3)
with c3:
    show_all = st.toggle("Show all models", value=True)

series = an.monthly_expense_series(df, None if target == "All expenses" else target)
all_months = pd.period_range(df["date"].min().to_period("M"), df["date"].max().to_period("M"), freq="M")
excluded = [p.strftime("%b %Y") for p in all_months if p not in series.index]
st.caption(f"Uses the full history ({len(series)} complete months), independent of the sidebar period."
           + (f" Partial months excluded: {', '.join(excluded)}." if excluded else ""))

try:
    fr = state.memo("forecast", (target, horizon), lambda: forecasting.forecast_expenses(series, horizon))
except forecasting.InsufficientDataError as exc:
    theme.empty_state("Not enough history to forecast", str(exc))
    st.stop()

best = fr.forecasts[fr.forecasts["model"] == fr.best_model]
bm = fr.metrics.iloc[0]
k = st.columns(4)
SHORT = {"Linear Regression": "Linear Reg.", "Moving Average (3 mo)": "Moving Avg.",
         "Exponential Smoothing": "Exp. Smoothing"}
k[0].metric("Best model (lowest RMSE)", SHORT.get(fr.best_model, fr.best_model), help=fr.best_model)
k[1].metric(f"Next month ({best['month'].iloc[0].strftime('%b %Y')})", theme.money(best["forecast"].iloc[0], cur),
            f"{(best['forecast'].iloc[0] - series.iloc[-1]) / series.iloc[-1]:+.1%} vs last month" if series.iloc[-1] else None,
            delta_color="inverse")
k[2].metric(f"Total next {horizon} month{'s' if horizon > 1 else ''}", theme.money(best["forecast"].sum(), cur))
k[3].metric("Typical error (MAE)", theme.money(bm["MAE"], cur), f"MAPE {bm['MAPE']:.1%}", delta_color="off",
            delta_arrow="off")

with st.container(border=True):
    theme.section(f"{target}: history and forecast", "Dashed = forecasts; shaded band = approximate 95% range "
                  "of the best model (from backtest RMSE)")
    show(charts.forecast_chart(fr, cur, show_all), key="fc_chart")

l, r = st.columns(2, gap="medium")
with l:
    with st.container(border=True):
        theme.section("Model evaluation", "Walk-forward backtest: each month predicted only from earlier months")
        st.dataframe(fr.metrics.round({"MAE": 0, "RMSE": 0}), hide_index=True, width="stretch", column_config={
            "model": "Model",
            "MAE": st.column_config.NumberColumn(f"MAE ({cur})", format="localized"),
            "RMSE": st.column_config.NumberColumn(f"RMSE ({cur})", format="localized"),
            "MAPE": st.column_config.NumberColumn("MAPE", format="percent"),
            "tests": st.column_config.NumberColumn("Test months")})
        bt = fr.backtests[fr.best_model].copy()
        bt["month"] = [fr.history.index[i].strftime("%b %Y") for i in bt["step"]]
        bt["error"] = bt["predicted"] - bt["actual"]
        with st.expander(f"Backtest detail – {fr.best_model}"):
            st.dataframe(bt[["month", "actual", "predicted", "error"]].round(0), hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="localized")
                                        for c in ("actual", "predicted", "error")})
with r:
    with st.container(border=True):
        theme.section("Forecast values")
        tbl = fr.forecasts.copy()
        tbl["month"] = tbl["month"].dt.strftime("%b %Y")
        piv = tbl.pivot(index="month", columns="model", values="forecast").reindex(tbl["month"].unique()).round(0)
        piv.index.name = "Month"
        st.dataframe(piv, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="localized") for c in piv.columns})

with st.expander("About the models"):
    st.markdown(f"""
- **Linear Regression** (scikit-learn) fits a straight trend line through the monthly totals.
- **Moving Average** predicts the mean of the last 3 months, so it reacts to recent levels and ignores trend.
- **Exponential Smoothing** (statsmodels): Holt's damped additive trend with 8+ months of history, simple
  exponential smoothing with less.
- **MAE** is the mean absolute error and **RMSE** the root mean squared error. RMSE penalizes large misses more.
  The model with the lowest RMSE is marked best.
- Forecasts need at least {config.MIN_MONTHS_FOR_FORECAST} complete months. Partial first and last months are
  excluded so an incomplete month is not read as a drop in spending.
- Forecasts are estimates from past patterns and cannot anticipate one-off events.
""")
