"""Plotly figure builders with a consistent look.

Colour rules: categorical hues identify series (income = blue, expenses =
orange); magnitude uses one sequential blue ramp; status colours are reserved
for budget state and unusual transactions and are always paired with an icon
or label. Ten spending categories are never colour-coded by hue – they are
shown as labelled bars or a heatmap instead.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from . import theme as t

FONT = "Inter, system-ui, -apple-system, Segoe UI, sans-serif"


def _layout(fig: go.Figure, height: int = 340, legend: bool = True, yprefix: str = "") -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=16, t=36 if legend else 14, b=10),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family=FONT, size=12, color=t.INK),
        hoverlabel=dict(bgcolor="#ffffff", bordercolor="#d5dbe4", font=dict(family=FONT, color=t.INK)),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0,
                    font=dict(color=t.MUTED, size=12), bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(showgrid=False, linecolor=t.AXIS, tickfont=dict(color=t.MUTED), ticks="", automargin=True)
    fig.update_yaxes(gridcolor=t.GRID, zeroline=False, linecolor=t.AXIS, tickfont=dict(color=t.MUTED),
                     tickprefix=yprefix, separatethousands=True, automargin=True)
    return fig


def _compact(v: float) -> str:
    a = abs(v)
    if a >= 1_000_000:
        return f"{v / 1_000_000:.2f}M"
    if a >= 1_000:
        return f"{v / 1_000:.1f}k"
    return f"{v:,.0f}"


def monthly_trend(ms: pd.DataFrame, cur: str) -> go.Figure:
    x = ms["month"].dt.strftime("%b<br>%Y")
    fig = go.Figure()
    for col, name, color in (("income", "Income", t.BLUE), ("expenses", "Expenses", t.ORANGE)):
        fig.add_trace(go.Scatter(x=x, y=ms[col], name=name, mode="lines+markers",
                                 line=dict(color=color, width=2.5), marker=dict(size=8, line=dict(width=2, color="#fff")),
                                 hovertemplate=f"{name}: {cur} %{{y:,.0f}}<extra></extra>"))
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(type="category", tickangle=0)
    return _layout(fig, yprefix="")


def monthly_net(ms: pd.DataFrame, cur: str) -> go.Figure:
    x = ms["month"].dt.strftime("%b<br>%Y")
    colors = [t.BLUE if v >= 0 else "#ec4647" for v in ms["net"]]
    fig = go.Figure(go.Bar(x=x, y=ms["net"], marker=dict(color=colors, cornerradius=4),
                           customdata=ms["savings_rate"],
                           hovertemplate=f"%{{x}}<br>Net: {cur} %{{y:,.0f}}<br>"
                                         "Savings rate: %{customdata:.0%}<extra></extra>"))
    fig.update_xaxes(type="category", tickangle=0)
    fig.add_hline(y=0, line_color=t.AXIS, line_width=1)
    return _layout(fig, height=280, legend=False)


def category_bars(cb: pd.DataFrame, cur: str, height: int | None = None) -> go.Figure:
    d = cb.iloc[::-1]
    fig = go.Figure(go.Bar(
        x=d["amount"], y=d["category"], orientation="h",
        marker=dict(color=t.BLUE, cornerradius=4),
        text=[f"{_compact(v)} · {s:.0%}" for v, s in zip(d["amount"], d["share"])],
        textposition="outside", cliponaxis=False, textfont=dict(color=t.INK, size=11),
        customdata=d[["transactions", "avg_transaction"]].values,
        hovertemplate=(f"<b>%{{y}}</b><br>{cur} %{{x:,.0f}}<br>%{{customdata[0]}} transactions<br>"
                       f"Average {cur} %{{customdata[1]:,.0f}}<extra></extra>")))
    fig.update_xaxes(showticklabels=False, showgrid=False, range=[0, d["amount"].max() * 1.4])
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    return _layout(fig, height=height or max(240, 34 * len(d) + 40), legend=False)


def category_heatmap(piv: pd.DataFrame, cur: str) -> go.Figure:
    cols = [p.strftime("%b %y") for p in piv.columns]
    fig = go.Figure(go.Heatmap(
        z=piv.values, x=cols, y=list(piv.index), colorscale=[[i / 7, c] for i, c in enumerate(t.SEQ_BLUES)],
        xgap=2, ygap=2, colorbar=dict(title=dict(text=cur, font=dict(color=t.MUTED)), thickness=10,
                                      tickfont=dict(color=t.MUTED)),
        hovertemplate=f"<b>%{{y}}</b> · %{{x}}<br>{cur} %{{z:,.0f}}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    return _layout(fig, height=max(300, 30 * len(piv) + 60), legend=False)


def mom_change(mom: pd.DataFrame, cur: str) -> go.Figure:
    d = mom.iloc[::-1]
    colors = ["#ec4647" if v > 0 else t.BLUE for v in d["change"]]
    labels = [f"{'+' if c > 0 else '−'}{cur} {abs(c):,.0f}" + (f" ({p:+.0%})" if pd.notna(p) else " (new)")
              for c, p in zip(d["change"], d["pct_change"])]
    fig = go.Figure(go.Bar(x=d["change"], y=d["category"], orientation="h", marker=dict(color=colors, cornerradius=4),
                           text=labels, textposition="outside", cliponaxis=False, textfont=dict(color=t.INK, size=11),
                           customdata=d[["previous", "current"]].values,
                           hovertemplate=(f"<b>%{{y}}</b><br>Previous: {cur} %{{customdata[0]:,.0f}}<br>"
                                          f"Current: {cur} %{{customdata[1]:,.0f}}<extra></extra>")))
    m = max(d["change"].abs().max(), 1) * 1.6
    fig.update_xaxes(range=[-m, m], showticklabels=False, zeroline=True, zerolinecolor=t.AXIS)
    return _layout(fig, height=max(260, 32 * len(d) + 40), legend=False)


def weekday_bars(wp: pd.DataFrame, cur: str) -> go.Figure:
    colors = [t.ORANGE if w in ("Saturday", "Sunday") else t.BLUE for w in wp["weekday"]]
    fig = go.Figure(go.Bar(x=[w[:3] for w in wp["weekday"]], y=wp["avg_spend"], marker=dict(color=colors, cornerradius=4),
                           customdata=wp["days"],
                           hovertemplate=f"%{{x}}: {cur} %{{y:,.0f}} per day<br>(%{{customdata}} days)<extra></extra>"))
    return _layout(fig, height=300, legend=False)


def day_of_month_bars(dm: pd.DataFrame, cur: str) -> go.Figure:
    fig = go.Figure(go.Bar(x=dm["day"], y=dm["avg_per_month"], marker=dict(color=t.BLUE, cornerradius=3),
                           hovertemplate=f"Day %{{x}}: {cur} %{{y:,.0f}} per month (avg)<extra></extra>"))
    fig.update_xaxes(dtick=2)
    return _layout(fig, height=300, legend=False)


def daily_line(daily: pd.Series, cur: str) -> go.Figure:
    roll = daily.rolling(7, min_periods=1).mean()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=daily.index, y=daily.values, name="Daily spend", marker=dict(color="#cce3fd"),
                         hovertemplate=f"%{{x|%d %b %Y}}: {cur} %{{y:,.0f}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=roll.index, y=roll.values, name="7-day average", mode="lines",
                             line=dict(color=t.BLUE, width=2.5),
                             hovertemplate=f"7-day avg: {cur} %{{y:,.0f}}<extra></extra>"))
    return _layout(fig, height=320)


def amount_histogram(amounts: pd.Series, cur: str, log: bool = True) -> go.Figure:
    import numpy as np

    vals = np.log10(amounts.clip(lower=1)) if log else amounts
    fig = go.Figure(go.Histogram(x=vals, nbinsx=40, marker=dict(color=t.BLUE, line=dict(color="#fff", width=1)),
                                 hovertemplate="%{y} transactions<extra></extra>"))
    if log:
        ticks = [v for v in [10, 100, 1_000, 10_000, 100_000, 1_000_000] if amounts.min() / 10 <= v <= amounts.max() * 10]
        fig.update_xaxes(tickvals=np.log10(ticks), ticktext=[f"{v:,}" for v in ticks], title=f"Amount ({cur}, log scale)")
    else:
        fig.update_xaxes(title=f"Amount ({cur})")
    fig.update_yaxes(title="Transactions")
    return _layout(fig, height=320, legend=False)


def category_box(exp: pd.DataFrame, cur: str) -> go.Figure:
    order = exp.groupby("category")["amount"].median().sort_values(ascending=False).index
    fig = go.Figure()
    for cat in order:
        fig.add_trace(go.Box(y=exp.loc[exp["category"] == cat, "amount"], name=cat, marker_color=t.BLUE,
                             line=dict(width=1.5), boxpoints="outliers", marker=dict(size=4, opacity=.6),
                             hovertemplate=f"{cat}: {cur} %{{y:,.0f}}<extra></extra>"))
    fig.update_yaxes(type="log", title=f"{cur} (log scale)")
    return _layout(fig, height=360, legend=False)


def anomaly_scatter(scored: pd.DataFrame, cur: str) -> go.Figure:
    normal, flagged = scored[~scored["is_anomaly"]], scored[scored["is_anomaly"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=normal["date"], y=normal["amount"], mode="markers", name="Typical",
                             marker=dict(color=t.NEUTRAL, size=7, opacity=.65),
                             customdata=normal[["description", "category", "anomaly_score"]].values,
                             hovertemplate=(f"%{{customdata[0]}}<br>%{{customdata[1]}} · {cur} %{{y:,.0f}}<br>"
                                            "Score %{customdata[2]:.0f}<extra></extra>")))
    fig.add_trace(go.Scatter(x=flagged["date"], y=flagged["amount"], mode="markers", name="Unusual (review)",
                             marker=dict(color=t.CRITICAL, size=12, symbol="diamond", line=dict(color="#fff", width=2)),
                             customdata=flagged[["description", "category", "anomaly_score"]].values,
                             hovertemplate=(f"<b>%{{customdata[0]}}</b><br>%{{customdata[1]}} · {cur} %{{y:,.0f}}<br>"
                                            "Score %{customdata[2]:.0f}<extra></extra>")))
    fig.update_yaxes(type="log", title=f"{cur} (log scale)")
    return _layout(fig, height=380)


def forecast_chart(fr, cur: str, show_all: bool = True) -> go.Figure:
    hist = fr.history
    hx = hist.index.to_timestamp()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hx, y=hist.values, name="Actual", mode="lines+markers",
                             line=dict(color=t.INK, width=2.5), marker=dict(size=7),
                             hovertemplate=f"Actual: {cur} %{{y:,.0f}}<extra></extra>"))
    colors = {"Linear Regression": t.BLUE, "Moving Average (3 mo)": t.ORANGE, "Exponential Smoothing": t.AQUA}
    best = fr.forecasts[fr.forecasts["model"] == fr.best_model]
    bx = best["month"].dt.to_timestamp()
    fig.add_trace(go.Scatter(x=list(bx) + list(bx[::-1]), y=list(best["upper"]) + list(best["lower"][::-1]),
                             fill="toself", fillcolor="rgba(37,125,224,0.12)", line=dict(width=0), mode="lines",
                             name=f"Approx. 95% range ({fr.best_model})", hoverinfo="skip"))
    for name, g in fr.forecasts.groupby("model", sort=False):
        if not show_all and name != fr.best_model:
            continue
        x = [hx[-1]] + list(g["month"].dt.to_timestamp())
        y = [hist.values[-1]] + list(g["forecast"])
        is_best = name == fr.best_model
        fig.add_trace(go.Scatter(x=x, y=y, name=name + (" ★ best" if is_best else ""), mode="lines+markers",
                                 line=dict(color=colors.get(name, t.BLUE), width=3 if is_best else 2, dash="dash"),
                                 marker=dict(size=8 if is_best else 6),
                                 hovertemplate=f"{name}: {cur} %{{y:,.0f}}<extra></extra>"))
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(tickformat="%b %Y")
    return _layout(fig, height=400)


def budget_bars(util: pd.DataFrame, cur: str) -> go.Figure:
    d = util.iloc[::-1]
    colors = [t.STATUS_STYLE[s][1] for s in d["status"]]
    labels = [f"{t.STATUS_STYLE[s][0]} {u:.0%} of {cur} {lim:,.0f}" for s, u, lim in zip(d["status"], d["utilization"], d["limit"])]
    fig = go.Figure(go.Bar(x=d["utilization"].clip(upper=2.0) * 100, y=d["budget"], orientation="h",
                           marker=dict(color=colors, cornerradius=4), text=labels, textposition="outside",
                           cliponaxis=False, textfont=dict(color=t.INK, size=11),
                           customdata=d[["spent", "limit", "status"]].values,
                           hovertemplate=(f"<b>%{{y}}</b><br>Spent {cur} %{{customdata[0]:,.0f}} of "
                                          f"{cur} %{{customdata[1]:,.0f}}<br>%{{customdata[2]}}<extra></extra>")))
    fig.add_vline(x=100, line_dash="dot", line_color=t.MUTED, annotation_text="Limit",
                  annotation_font_color=t.MUTED, annotation_position="top")
    fig.update_xaxes(range=[0, max(130, float(d["utilization"].clip(upper=2.0).max() * 100) + 95)],
                     ticksuffix="%", showgrid=True, gridcolor=t.GRID)
    return _layout(fig, height=max(240, 36 * len(d) + 50), legend=False)


# --------------------------------------------------------------------------- more charts
def cumulative_spend(cms: pd.DataFrame, cur: str) -> go.Figure:
    """This month's running total against a typical month (average of earlier complete months)."""
    fig = go.Figure()
    n = cms.attrs.get("months_compared", 0)
    if n:
        fig.add_trace(go.Scatter(x=cms["day"], y=cms["typical"], name=f"Typical month (avg of {n})", mode="lines",
                                 line=dict(color=t.NEUTRAL, width=2, dash="dash"),
                                 hovertemplate=f"Day %{{x}} · typical: {cur} %{{y:,.0f}}<extra></extra>"))
    month = pd.Period(cms.attrs.get("month")).strftime("%b %Y") if cms.attrs.get("month") else "This month"
    fig.add_trace(go.Scatter(x=cms["day"], y=cms["current"], name=month, mode="lines",
                             line=dict(color=t.BLUE, width=2.5),
                             hovertemplate=f"Day %{{x}} · {month}: {cur} %{{y:,.0f}}<extra></extra>"))
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(title="Day of month", dtick=5, range=[0.5, 31.5])
    return _layout(fig, height=300)


def savings_rate_line(ms: pd.DataFrame) -> go.Figure:
    d = ms[ms["income"] > 0]
    x = d["month"].dt.strftime("%b<br>%Y")
    fig = go.Figure(go.Scatter(x=x, y=d["savings_rate"] * 100, mode="lines+markers", name="Savings rate",
                               line=dict(color=t.BLUE, width=2.5), marker=dict(size=8, line=dict(width=2, color="#fff")),
                               hovertemplate="%{x}: %{y:.0f}% of income saved<extra></extra>"))
    fig.add_hline(y=20, line_dash="dot", line_color=t.MUTED, annotation_text="20% guideline",
                  annotation_font_color=t.MUTED, annotation_position="top left")
    fig.add_hline(y=0, line_color=t.AXIS, line_width=1)
    fig.update_xaxes(type="category", tickangle=0)
    fig.update_yaxes(ticksuffix="%")
    return _layout(fig, height=300, legend=False)


def calendar_heatmap(daily: pd.Series, cur: str) -> go.Figure:
    """GitHub-style calendar: one column per week, one row per weekday, darker = more spent."""
    d = daily.copy()
    d.index = pd.to_datetime(d.index)
    frame = pd.DataFrame({"amount": d.values}, index=d.index)
    frame["week"] = (frame.index - pd.to_timedelta(frame.index.weekday, unit="D")).normalize()
    frame["weekday"] = frame.index.weekday
    z = frame.pivot_table(index="weekday", columns="week", values="amount", aggfunc="sum").reindex(range(7))
    dates = frame.reset_index().pivot_table(index="weekday", columns="week", values="index", aggfunc="first").reindex(range(7))
    text = dates.map(lambda v: pd.Timestamp(v).strftime("%a %d %b %Y") if pd.notna(v) else "")
    fig = go.Figure(go.Heatmap(
        z=z.values, x=list(z.columns), y=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], text=text.values,
        colorscale=[[i / 7, c] for i, c in enumerate(t.SEQ_BLUES)], xgap=3, ygap=3, hoverongaps=False,
        colorbar=dict(title=dict(text=cur, font=dict(color=t.MUTED)), thickness=10, tickfont=dict(color=t.MUTED)),
        hovertemplate=f"%{{text}}<br>{cur} %{{z:,.0f}}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    fig.update_xaxes(tickformat="%b<br>%Y", dtick="M1", ticklabelmode="period")
    return _layout(fig, height=260, legend=False)


def top_merchant_bars(tm: pd.DataFrame, cur: str) -> go.Figure:
    d = tm.iloc[::-1]
    labels = [s[:30] for s in d["description"]]
    fig = go.Figure(go.Bar(x=d["total"], y=labels, orientation="h", marker=dict(color=t.BLUE, cornerradius=4),
                           text=[_compact(v) for v in d["total"]], textposition="outside", cliponaxis=False,
                           textfont=dict(color=t.INK, size=11), customdata=d[["category", "transactions"]].values,
                           hovertemplate=(f"<b>%{{y}}</b><br>%{{customdata[0]}} · {cur} %{{x:,.0f}}<br>"
                                          "%{customdata[1]} transactions<extra></extra>")))
    fig.update_xaxes(range=[0, float(d["total"].max()) * 1.25], showticklabels=False)
    return _layout(fig, height=max(280, 28 * len(d) + 40), legend=False)


def merchant_treemap(tree: pd.DataFrame, cur: str) -> go.Figure:
    """Category boxes split into their biggest merchants; size and shade = amount."""
    cats = tree.groupby("category", as_index=False)["amount"].sum()
    ids = list(cats["category"]) + [f"{c}/{m}" for c, m in zip(tree["category"], tree["merchant"])]
    labels = list(cats["category"]) + list(tree["merchant"])
    parents = [""] * len(cats) + list(tree["category"])
    values = list(cats["amount"]) + list(tree["amount"])
    fig = go.Figure(go.Treemap(
        ids=ids, labels=labels, parents=parents, values=values, branchvalues="total",
        marker=dict(colors=values, colorscale=[[i / 7, c] for i, c in enumerate(t.SEQ_BLUES[1:] + [t.SEQ_BLUES[-1]])],
                    line=dict(color="#fff", width=2)),
        texttemplate="%{label}<br>%{percentRoot:.0%}", textfont=dict(family=FONT),
        hovertemplate=f"<b>%{{label}}</b><br>{cur} %{{value:,.0f}}<br>%{{percentParent:.0%}} of %{{parent}}<extra></extra>",
        root_color="#ffffff", tiling=dict(pad=2)))
    fig.update_layout(margin=dict(l=4, r=4, t=4, b=4), height=460, paper_bgcolor="#ffffff",
                      font=dict(family=FONT, color=t.INK))
    return fig


def money_flow_waterfall(flow: pd.DataFrame, cur: str) -> go.Figure:
    fig = go.Figure(go.Waterfall(
        x=flow["label"], y=flow["amount"], measure=flow["kind"],
        increasing=dict(marker=dict(color=t.BLUE)), decreasing=dict(marker=dict(color=t.ORANGE)),
        totals=dict(marker=dict(color="#1757ac")), connector=dict(line=dict(color=t.AXIS, width=1)),
        text=[_compact(abs(v)) for v in flow["amount"]], textposition="outside", cliponaxis=False,
        textfont=dict(color=t.INK, size=11),
        hovertemplate=f"<b>%{{x}}</b><br>{cur} %{{y:,.0f}}<extra></extra>"))
    fig.update_xaxes(tickangle=-30)
    return _layout(fig, height=380, legend=False)


def category_small_multiples(piv: pd.DataFrame, cur: str, cols: int = 3) -> go.Figure:
    """One small bar chart per category (same time axis, own scale), largest categories first."""
    from plotly.subplots import make_subplots

    piv = piv.loc[piv.sum(axis=1).sort_values(ascending=False).index]
    n = len(piv)
    rows = -(-n // cols)
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=list(piv.index), vertical_spacing=0.09 if rows < 5 else 0.06,
                        horizontal_spacing=0.06)
    x = [p.strftime("%b %y") for p in piv.columns]
    for i, (cat, row) in enumerate(piv.iterrows()):
        fig.add_trace(go.Bar(x=x, y=row.values, marker=dict(color=t.BLUE, cornerradius=2), name=cat,
                             hovertemplate=f"<b>{cat}</b> · %{{x}}<br>{cur} %{{y:,.0f}}<extra></extra>"),
                      row=i // cols + 1, col=i % cols + 1)
    fig.update_annotations(font=dict(size=12, color=t.INK, family=FONT))
    _layout(fig, height=170 * rows + 40, legend=False)
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(tickfont=dict(size=10, color=t.MUTED), nticks=3)
    return fig


def activity_bars(act: pd.DataFrame, col: str, cur: str | None = None) -> go.Figure:
    x = act["month"].dt.strftime("%b<br>%Y")
    hover = (f"%{{x}}: {cur} %{{y:,.0f}} average<extra></extra>" if cur
             else "%{x}: %{y} transactions<extra></extra>")
    fig = go.Figure(go.Bar(x=x, y=act[col], marker=dict(color=t.BLUE, cornerradius=4), hovertemplate=hover))
    fig.update_xaxes(type="category", tickangle=0)
    return _layout(fig, height=260, legend=False)


def goal_chart(p, cur: str) -> go.Figure:
    """Saved so far vs a straight-line plan to the target, with the current-pace projection."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[p.start_date, p.target_date], y=[p.initial, p.target], name="Plan", mode="lines",
                             line=dict(color=t.NEUTRAL, width=2, dash="dash"),
                             hovertemplate=f"Plan: {cur} %{{y:,.0f}} by %{{x|%d %b %Y}}<extra></extra>"))
    if p.projected_date is not None and p.remaining > 0:
        end = min(p.projected_date, p.target_date + (p.target_date - p.start_date))
        frac = (end - p.as_of) / (p.projected_date - p.as_of) if p.projected_date > p.as_of else 1
        fig.add_trace(go.Scatter(x=[p.as_of, end], y=[p.saved, p.saved + p.remaining * frac], name="At current pace",
                                 mode="lines", line=dict(color=t.BLUE, width=2, dash="dot"),
                                 hovertemplate=f"Projected: {cur} %{{y:,.0f}} by %{{x|%b %Y}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=p.history["date"], y=p.history["saved"], name="Saved", mode="lines+markers",
                             line=dict(color=t.BLUE, width=2.5), marker=dict(size=7, line=dict(width=2, color="#fff")),
                             hovertemplate=f"Saved: {cur} %{{y:,.0f}} (%{{x|%d %b %Y}})<extra></extra>"))
    fig.add_hline(y=p.target, line_color=t.INK, line_width=1, annotation_text=f"Target {_compact(p.target)}",
                  annotation_font_color=t.INK, annotation_position="top left")
    fig.update_xaxes(tickformat="%b %Y")
    return _layout(fig, height=280)
