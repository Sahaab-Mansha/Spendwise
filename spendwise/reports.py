"""PDF report generation (ReportLab + matplotlib charts)."""

from __future__ import annotations

import io
from datetime import datetime
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, Paragraph,  # noqa: E402
                                SimpleDocTemplate, Spacer, Table, TableStyle)

from . import analytics as an  # noqa: E402
from . import anomaly, budgets, config, forecasting, insights  # noqa: E402

INK = colors.HexColor("#191919")
MUTED = colors.HexColor("#666666")
ACCENT = colors.HexColor("#1b64be")
GRID = colors.HexColor("#e7e7e7")
SERIES_1, SERIES_2 = "#257de0", "#f47230"


def _styles():
    ss = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=22,
                                textColor=INK, alignment=TA_LEFT, spaceAfter=4),
        "sub": ParagraphStyle("s", parent=ss["Normal"], fontSize=10, textColor=MUTED, spaceAfter=10),
        "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=14,
                             textColor=ACCENT, spaceBefore=12, spaceAfter=6),
        "body": ParagraphStyle("b", parent=ss["Normal"], fontSize=9.5, leading=13, textColor=INK),
        "small": ParagraphStyle("sm", parent=ss["Normal"], fontSize=8, leading=10, textColor=MUTED),
        "banner": ParagraphStyle("bn", parent=ss["Normal"], fontSize=9.5, leading=12,
                                 textColor=colors.HexColor("#7a4a00"), backColor=colors.HexColor("#fff4d6"),
                                 borderPadding=6, spaceAfter=10),
    }


def _money(v: float, cur: str) -> str:
    return f"{cur} {v:,.0f}"


def _fig_to_image(fig, width_cm: float = 17.0) -> Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    img = Image(buf)
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth, img.drawHeight = width_cm * cm, width_cm * cm * ratio
    return img


def _style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#c2c2c2")
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors="#666666", labelsize=8)
    ax.grid(axis="y", color="#e7e7e7", linewidth=0.6)
    ax.set_axisbelow(True)


def _table(data, col_widths=None, align_right_from: int = 1) -> Table:
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f7fb")]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.25, GRID),
        ("ALIGN", (align_right_from, 1), (-1, -1), "RIGHT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def _monthly_chart(ms: pd.DataFrame, cur: str):
    fig, ax = plt.subplots(figsize=(8, 3))
    x = range(len(ms))
    labels = [p.strftime("%b %y") for p in ms["month"]]
    ax.plot(x, ms["income"], color=SERIES_1, linewidth=2, marker="o", markersize=4, label="Income")
    ax.plot(x, ms["expenses"], color=SERIES_2, linewidth=2, marker="o", markersize=4, label="Expenses")
    ax.set_xticks(list(x), labels, rotation=0)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k"))
    ax.set_ylabel(cur, color="#666666", fontsize=8)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style_axes(ax)
    return fig


def _category_chart(cb: pd.DataFrame, cur: str):
    cb = cb.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(cb) + 0.6))
    ax.barh(cb["category"], cb["amount"], color=SERIES_1, height=0.6)
    for y, (v, s) in enumerate(zip(cb["amount"], cb["share"])):
        ax.text(v, y, f"  {v:,.0f} ({s:.0%})", va="center", fontsize=7.5, color="#191919")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k"))
    ax.set_xlim(0, cb["amount"].max() * 1.25)
    _style_axes(ax)
    ax.grid(axis="x", color="#e7e7e7", linewidth=0.6)
    ax.grid(axis="y", visible=False)
    return fig


def _forecast_chart(fr: forecasting.ForecastResult):
    fig, ax = plt.subplots(figsize=(8, 3))
    hist = fr.history
    hx = [p.to_timestamp() for p in hist.index]
    ax.plot(hx, hist.values, color="#191919", linewidth=2, marker="o", markersize=3, label="Actual")
    best = fr.forecasts[fr.forecasts["model"] == fr.best_model]
    fx = [p.to_timestamp() for p in best["month"]]
    ax.plot([hx[-1]] + fx, [hist.values[-1]] + list(best["forecast"]), color=SERIES_1, linewidth=2,
            linestyle="--", marker="o", markersize=4, label=f"Forecast ({fr.best_model})")
    ax.fill_between(fx, best["lower"], best["upper"], color=SERIES_1, alpha=0.15, label="Approx. 95% range")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k"))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %y"))
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style_axes(ax)
    return fig


def build_report(df: pd.DataFrame, *, period_label: str, currency: str = config.DEFAULT_CURRENCY,
                 budget_limits: dict[str, float] | None = None, is_synthetic: bool = False,
                 sections: set[str] | None = None, horizon: int = 3,
                 today: pd.Timestamp | None = None, goals: list | None = None) -> bytes:
    """Create the PDF and return its bytes."""
    if df.empty:
        raise ValueError("There are no transactions in the selected period.")
    sections = sections or {"summary", "charts", "insights", "anomalies", "forecast", "budgets", "goals"}
    st = _styles()
    cur = currency
    story = []
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                            title="SpendWise Financial Report", author="SpendWise")

    story.append(Paragraph("SpendWise Financial Report", st["title"]))
    story.append(Paragraph(f"Period: {escape(period_label)} &nbsp;·&nbsp; Generated "
                           f"{datetime.now():%d %b %Y, %H:%M} &nbsp;·&nbsp; Currency: {cur}", st["sub"]))
    if is_synthetic:
        story.append(Paragraph("<b>Synthetic data:</b> this report contains generated demo transactions, "
                               "not real financial records.", st["banner"]))

    k = an.compute_kpis(df)
    anomalies_df = None
    try:
        anomalies_df = anomaly.detect_transaction_anomalies(df, currency=cur)
    except ValueError:
        pass
    util = None
    if budget_limits:
        last_month = df["date"].max().to_period("M")
        util = budgets.budget_utilization(df, budget_limits, last_month, today=today)

    if "summary" in sections:
        story.append(Paragraph("Financial summary", st["h2"]))
        rows = [["Metric", "Value"],
                ["Total income", _money(k.total_income, cur)],
                ["Total expenses", _money(k.total_expenses, cur)],
                ["Remaining balance", _money(k.balance, cur)],
                ["Savings rate", f"{k.savings_rate:.1%}" if k.savings_rate is not None else "n/a (no income)"],
                ["Average daily spending", _money(k.avg_daily_spend, cur)],
                ["Highest spending category",
                 f"{k.top_category} ({_money(k.top_category_amount, cur)})" if k.top_category else "n/a"],
                ["Transactions", f"{k.n_transactions:,} over {k.days} days"]]
        story.append(_table(rows, col_widths=[7 * cm, 10 * cm]))

    if "charts" in sections:
        ms = an.monthly_summary(df)
        if len(ms) >= 2:
            story.append(KeepTogether([Paragraph("Monthly income and expenses", st["h2"]),
                                       _fig_to_image(_monthly_chart(ms, cur))]))
        cb = an.category_breakdown(df)
        if not cb.empty:
            story.append(KeepTogether([Paragraph(f"Spending by category ({cur})", st["h2"]),
                                       _fig_to_image(_category_chart(cb, cur))]))
            rows = [["Category", "Amount", "Share", "Transactions", "Average"]] + [
                [r.category, _money(r.amount, cur), f"{r.share:.1%}", f"{r.transactions:,}",
                 _money(r.avg_transaction, cur)] for r in cb.itertuples()]
            story.append(Spacer(1, 6))
            story.append(_table(rows, col_widths=[4.5 * cm, 3.6 * cm, 2.4 * cm, 3 * cm, 3.5 * cm]))

    if "insights" in sections:
        items = insights.generate_insights(df, cur, anomalies=anomalies_df, budget_util=util)
        if items:
            story.append(Paragraph("Smart insights", st["h2"]))
            icon = {"alert": "[!]", "warning": "[▲]", "info": "[i]", "positive": "[✓]"}
            for it in items:
                story.append(Paragraph(f"<b>{icon.get(it.severity, '')} {escape(it.title)}</b> – "
                                       f"{escape(it.detail)}", st["body"]))
                story.append(Spacer(1, 3))

    if "anomalies" in sections:
        story.append(Paragraph("Unusual transactions", st["h2"]))
        if anomalies_df is None:
            story.append(Paragraph(f"Not enough data (needs {config.MIN_TX_FOR_ANOMALY}+ expenses).", st["body"]))
        else:
            flagged = anomalies_df[anomalies_df["is_anomaly"]].head(12)
            if flagged.empty:
                story.append(Paragraph("No unusual transactions detected.", st["body"]))
            else:
                rows = [["Date", "Description", "Category", "Amount", "Score"]] + [
                    [f"{r.date:%d %b %Y}", Paragraph(escape(r.description[:60]), st["body"]), r.category,
                     _money(r.amount, cur), f"{r.anomaly_score:.0f}"] for r in flagged.itertuples()]
                story.append(_table(rows, col_widths=[2.4 * cm, 6.6 * cm, 2.8 * cm, 3.2 * cm, 2 * cm],
                                    align_right_from=3))
            story.append(Spacer(1, 4))
            story.append(Paragraph(escape(anomaly.DISCLAIMER), st["small"]))

    if "forecast" in sections:
        story.append(Paragraph("Expense forecast", st["h2"]))
        try:
            fr = forecasting.forecast_expenses(an.monthly_expense_series(df), horizon)
            story.append(_fig_to_image(_forecast_chart(fr)))
            rows = [["Model", "MAE", "RMSE", "MAPE"]] + [
                [r.model + (" (best)" if r.model == fr.best_model else ""), _money(r.MAE, cur),
                 _money(r.RMSE, cur), f"{r.MAPE:.1%}"] for r in fr.metrics.itertuples()]
            story.append(_table(rows, col_widths=[6.5 * cm, 3.5 * cm, 3.5 * cm, 3.5 * cm]))
            best = fr.forecasts[fr.forecasts["model"] == fr.best_model]
            rows = [["Month", "Forecast", "Approx. range"]] + [
                [r.month.strftime("%b %Y"), _money(r.forecast, cur),
                 f"{_money(r.lower, cur)} – {_money(r.upper, cur)}"] for r in best.itertuples()]
            story.append(Spacer(1, 6))
            story.append(_table(rows, col_widths=[4 * cm, 4.5 * cm, 8.5 * cm]))
            story.append(Paragraph("Errors come from a walk-forward backtest (each month predicted only "
                                   "from earlier months). Ranges are approximate.", st["small"]))
        except forecasting.InsufficientDataError as exc:
            story.append(Paragraph(escape(str(exc)), st["body"]))

    if "budgets" in sections:
        story.append(Paragraph("Budgets", st["h2"]))
        if util is None or util.empty:
            story.append(Paragraph("No budgets have been set.", st["body"]))
        else:
            m = df["date"].max().to_period("M")
            story.append(Paragraph(f"Utilization for {m.strftime('%B %Y')}", st["body"]))
            rows = [["Budget", "Limit", "Spent", "Used", "Status"]] + [
                [r.budget, _money(r.limit, cur), _money(r.spent, cur), f"{r.utilization:.0%}", r.status]
                for r in util.itertuples()]
            story.append(_table(rows, col_widths=[5 * cm, 3.4 * cm, 3.4 * cm, 2.2 * cm, 3 * cm]))

    if "goals" in sections:
        story.append(Paragraph("Savings goals", st["h2"]))
        if not goals:
            story.append(Paragraph("No savings goals have been set.", st["body"]))
        else:
            rows = [["Goal", "Target", "Saved", "Done", "Still to save", "Per month", "Status"]] + [
                [g.name[:28], _money(g.target, cur), _money(g.saved, cur), f"{g.pct:.0%}", _money(g.remaining, cur),
                 "—" if g.status == "achieved" else _money(g.required_monthly, cur), g.status_label]
                for g in goals]
            story.append(_table(rows, col_widths=[3.6 * cm, 2.5 * cm, 2.5 * cm, 1.3 * cm, 2.6 * cm, 2.3 * cm, 2.4 * cm]))
            story.append(Paragraph("Goals use all imported transactions, not only the report period. "
                                   "“Per month” is the amount needed each month to finish on time.", st["small"]))

    story.append(Spacer(1, 14))
    story.append(Paragraph("Generated by SpendWise. Figures are computed from imported transactions; "
                           "this report is informational and not financial advice.", st["small"]))
    doc.build(story)
    return buf.getvalue()
