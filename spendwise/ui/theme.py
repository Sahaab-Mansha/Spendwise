"""Visual system: CSS, KPI cards, headers, status badges, formatting."""

from __future__ import annotations

from html import escape

import streamlit as st

# Palette (validated reference palette; status colors reserved for state)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
GOOD, WARNING, SERIOUS, CRITICAL = "#0aac23", "#fbb315", "#f18a59", "#dc3c3d"
NEUTRAL = "#b8c0cc"
SEQ_BLUES = ["#eef5fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

STATUS_STYLE = {
    "On track": ("✓", GOOD, "#e8f7ea", "#106b1e"),
    "Near limit": ("▲", WARNING, "#fff6dd", "#7a5200"),
    "Exceeded": ("✕", CRITICAL, "#fde9e9", "#9b1c1d"),
    # savings goals
    "Achieved": ("✓", GOOD, "#e8f7ea", "#106b1e"),
    "Behind plan": ("▲", WARNING, "#fff6dd", "#7a5200"),
    "No progress yet": ("▲", WARNING, "#fff6dd", "#7a5200"),
    "Past target date": ("✕", CRITICAL, "#fde9e9", "#9b1c1d"),
    "Starts later": ("i", BLUE, "#eaf2fd", "#1b4f91"),
}

SEVERITY_STYLE = {
    "alert": ("✕", "#fde9e9", "#9b1c1d", CRITICAL),
    "warning": ("▲", "#fff6dd", "#7a5200", WARNING),
    "info": ("i", "#eaf2fd", "#1b4f91", BLUE),
    "positive": ("✓", "#e8f7ea", "#106b1e", GOOD),
}

CSS = """
<style>
/* goal progress bar */
.sw-goalbar {position: relative; height: 14px; background: #edf1f6; border-radius: 999px; margin: 10px 0 4px;}
.sw-goalbar .fill {position: absolute; left: 0; top: 0; bottom: 0; background: #257de0; border-radius: 999px;}
.sw-goalbar .plan {position: absolute; top: -4px; bottom: -4px; width: 2px; background: #191919; border-radius: 1px;}
.sw-goalmeta {display: flex; justify-content: space-between; font-size: .8rem; color: #5b6472;}
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1320px;}
h1, h2, h3 {letter-spacing: -0.01em;}
/* page header */
.sw-header {margin-bottom: 1.1rem;}
.sw-header .eyebrow {font-size: .78rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase;
  color: #1b64be; margin-bottom: .15rem;}
.sw-header h1 {font-size: 1.85rem; margin: 0; padding: 0; font-weight: 700; color: #191919;}
.sw-header p {color: #5b6472; margin: .25rem 0 0 0; font-size: .95rem;}
/* KPI cards */
.sw-kpi {background: #ffffff; border: 1px solid #e3e8ef; border-radius: 14px; padding: 16px 18px 14px;
  box-shadow: 0 1px 2px rgba(16,24,40,.04); min-height: 112px; margin-bottom: 14px;}
.sw-kpi .label {font-size: .78rem; color: #5b6472; font-weight: 600; text-transform: uppercase;
  letter-spacing: .05em; margin-bottom: 6px; display: flex; gap: 6px; align-items: center;}
.sw-kpi .value {font-size: 1.55rem; font-weight: 700; color: #191919; line-height: 1.15; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis;}
.sw-kpi .sub {font-size: .8rem; color: #666666; margin-top: 6px;}
.sw-kpi .delta-up-bad, .sw-kpi .delta-down-good, .sw-kpi .delta-up-good, .sw-kpi .delta-down-bad
  {font-weight: 600; font-size: .8rem;}
.sw-kpi .delta-up-good, .sw-kpi .delta-down-good {color: #106b1e;}
.sw-kpi .delta-up-bad, .sw-kpi .delta-down-bad {color: #9b1c1d;}
.sw-kpi .dot {width: 8px; height: 8px; border-radius: 50%; display: inline-block;}
/* insight cards */
.sw-insight {background: #fff; border: 1px solid #e3e8ef; border-left: 4px solid var(--accent);
  border-radius: 12px; padding: 12px 16px; margin-bottom: 10px;}
.sw-insight .title {font-weight: 650; color: #191919; display: flex; align-items: center; gap: 8px;}
.sw-insight .detail {color: #4a5361; font-size: .9rem; margin-top: 3px;}
.sw-insight .action {color: #1b4f91; font-size: .88rem; margin-top: 6px;}
.sw-insight .meta {margin-top: 8px;}
.sw-badge {display: inline-flex; align-items: center; gap: 4px; padding: 2px 9px; border-radius: 999px;
  font-size: .75rem; font-weight: 650; white-space: nowrap;}
.sw-icon {display: inline-flex; width: 20px; height: 20px; border-radius: 50%; align-items: center;
  justify-content: center; font-size: .72rem; font-weight: 700; flex: none;}
/* synthetic banner */
.sw-banner {background: #fff6dd; border: 1px solid #f4d68a; color: #6b4a00; border-radius: 10px;
  padding: 8px 14px; font-size: .88rem; margin-bottom: 1rem;}
/* section card */
.sw-section-title {font-weight: 650; font-size: 1.02rem; color: #191919; margin: .2rem 0 .1rem 0;}
.sw-caption {color: #666; font-size: .82rem; margin-bottom: .4rem;}
/* empty state */
.sw-empty {background: #fff; border: 1px dashed #c9d3e1; border-radius: 14px; padding: 36px; text-align: center;}
.sw-empty h3 {margin: 0 0 6px 0;}
.sw-empty p {color: #5b6472; margin: 0;}
/* sidebar brand */
.sw-brand {display: flex; align-items: center; gap: 10px; padding: 4px 0 10px 0;}
.sw-brand .logo {width: 34px; height: 34px; border-radius: 9px; background: linear-gradient(135deg,#338ced,#00b894);
  display: flex; align-items: center; justify-content: center; font-weight: 800; color: #fff; font-size: 1.05rem;}
.sw-brand .name {font-weight: 750; font-size: 1.1rem; color: #ffffff; line-height: 1.1;}
.sw-brand .tag {font-size: .72rem; color: #9fb3cf;}
[data-testid="stSidebarHeader"] img, [data-testid="stLogo"] {height: 2.6rem !important; max-width: 100%;}
div[data-testid="stMetric"] {background: #fff; border: 1px solid #e3e8ef; border-radius: 12px; padding: 10px 14px;}
[data-testid="stMetricValue"] {font-size: 1.45rem; font-weight: 650;}
[data-testid="stMetricValue"] > div {white-space: normal; overflow: visible; text-overflow: clip; line-height: 1.25;}
@media (max-width: 640px) { .sw-kpi .value {font-size: 1.25rem;} .sw-header h1 {font-size: 1.5rem;} }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def money(v: float | None, cur: str, decimals: int = 0) -> str:
    if v is None:
        return "—"
    sign = "−" if v < 0 else ""
    return f"{sign}{cur} {abs(v):,.{decimals}f}"


def compact_money(v: float, cur: str) -> str:
    a = abs(v)
    sign = "−" if v < 0 else ""
    if a >= 10_000_000:
        return f"{sign}{cur} {a / 10_000_000:.2f} Cr"
    if a >= 100_000:
        return f"{sign}{cur} {a / 100_000:.2f} Lac"
    return f"{sign}{cur} {a:,.0f}"


def pct(v: float | None, decimals: int = 1) -> str:
    return "—" if v is None else f"{v:.{decimals}%}"


def page_header(title: str, subtitle: str = "", eyebrow: str = "") -> None:
    st.markdown(
        f"<div class='sw-header'>{f'<div class=eyebrow>{escape(eyebrow)}</div>' if eyebrow else ''}"
        f"<h1>{escape(title)}</h1>{f'<p>{escape(subtitle)}</p>' if subtitle else ''}</div>",
        unsafe_allow_html=True)


def kpi_card(label: str, value: str, sub: str = "", delta: str = "", delta_class: str = "",
             dot: str | None = None) -> None:
    dot_html = f"<span class='dot' style='background:{dot}'></span>" if dot else ""
    delta_html = f"<span class='{delta_class}'>{escape(delta)}</span> " if delta else ""
    st.markdown(
        f"<div class='sw-kpi'><div class='label'>{dot_html}{escape(label)}</div>"
        f"<div class='value' title='{escape(value)}'>{escape(value)}</div>"
        f"<div class='sub'>{delta_html}{escape(sub)}</div></div>",
        unsafe_allow_html=True)


def status_badge(status: str) -> str:
    icon, _c, bg, fg = STATUS_STYLE.get(status, ("•", NEUTRAL, "#eef1f5", "#3a4250"))
    return f"<span class='sw-badge' style='background:{bg};color:{fg}'>{icon} {escape(status)}</span>"


def insight_card(severity: str, title: str, detail: str, action: str = "", badge_html: str = "") -> None:
    icon, bg, fg, accent = SEVERITY_STYLE.get(severity, SEVERITY_STYLE["info"])
    action_html = (f"<div class='action'><b>Suggestion:</b> {escape(action)}</div>" if action else "")
    st.markdown(
        f"<div class='sw-insight' style='--accent:{accent}'><div class='title'>"
        f"<span class='sw-icon' style='background:{bg};color:{fg}'>{icon}</span>{escape(title)}</div>"
        f"<div class='detail'>{escape(detail)}</div>{action_html}"
        f"{f'<div class=meta>{badge_html}</div>' if badge_html else ''}</div>", unsafe_allow_html=True)


def verify_badge(verified: bool) -> str:
    if verified:
        return ("<span class='sw-badge' style='background:#e8f7ea;color:#106b1e'>✓ Figures match your data</span>")
    return ("<span class='sw-badge' style='background:#fff6dd;color:#7a5200'>▲ Some figures not found in the "
            "data – double-check</span>")


def section(title: str, caption: str = "") -> None:
    st.markdown(f"<div class='sw-section-title'>{escape(title)}</div>"
                + (f"<div class='sw-caption'>{escape(caption)}</div>" if caption else ""),
                unsafe_allow_html=True)


def empty_state(title: str, text: str) -> None:
    st.markdown(f"<div class='sw-empty'><h3>{escape(title)}</h3><p>{escape(text)}</p></div>",
                unsafe_allow_html=True)


def synthetic_banner() -> None:
    st.markdown("<div class='sw-banner'><b>Synthetic demo data.</b> Some or all transactions shown are "
                "generated for demonstration and do not belong to a real person or bank account.</div>",
                unsafe_allow_html=True)


def sidebar_brand() -> None:
    st.sidebar.markdown("<div class='sw-brand'><div class='logo'>S</div><div><div class='name'>SpendWise</div>"
                        "<div class='tag'>Personal Spending Intelligence</div></div></div>",
                        unsafe_allow_html=True)


def goal_bar(pct: float, plan_pct: float | None = None, label_left: str = "", label_right: str = "") -> None:
    """Progress bar; the dark tick marks where a straight-line plan would be today."""
    fill = max(min(pct, 1.0), 0.0) * 100
    plan = "" if plan_pct is None else (f'<div class="plan" style="left:calc({max(min(plan_pct, 1.0), 0.0) * 100:.1f}% - 1px)" '
                                        'title="Where you should be today on a straight-line plan"></div>')
    st.markdown(f'<div class="sw-goalbar"><div class="fill" style="width:{fill:.1f}%"></div>{plan}</div>'
                f'<div class="sw-goalmeta"><span>{escape(label_left)}</span><span>{escape(label_right)}</span></div>',
                unsafe_allow_html=True)
