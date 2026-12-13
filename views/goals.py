import pandas as pd
import streamlit as st

from spendwise import goals as gl
from spendwise.ui import charts, state, theme
from views._common import show

theme.page_header("Savings Goals", "Set a target, see how much you have saved and how much is left", "Planning")
repo = state.get_repo()
df_all = state.all_transactions()
cur = state.currency()
today = pd.Timestamp.today().normalize()


def money(v: float) -> str:
    return theme.money(v, cur)


goals_df = repo.get_goals()
contribs = repo.get_contributions()
progress = gl.all_progress(goals_df, df_all, contribs, today)

# ------------------------------------------------------------------ summary
if progress:
    total_target = sum(p.target for p in progress)
    total_saved = sum(min(p.saved, p.target) for p in progress)
    c = st.columns(4)
    with c[0]:
        theme.kpi_card("Goals", f"{len(progress)}", f"{sum(p.status == 'achieved' for p in progress)} achieved")
    with c[1]:
        theme.kpi_card("Saved towards goals", money(total_saved), f"{total_saved / total_target:.0%} of all targets",
                       dot=theme.BLUE)
    with c[2]:
        theme.kpi_card("Still to save", money(max(total_target - total_saved, 0)), "across all goals")
    with c[3]:
        need = sum(p.required_monthly for p in progress if p.status not in ("achieved", "overdue"))
        theme.kpi_card("Needed per month", money(need), "to finish every goal on time")

# ------------------------------------------------------------------ create
with st.expander("Create a new goal", expanded=not progress, icon=":material/add_circle:"):
    with st.form("new_goal", clear_on_submit=True, border=False):
        a, b = st.columns(2)
        name = a.text_input("Goal name", placeholder="e.g. Emergency fund, New laptop, Umrah")
        target = b.number_input(f"Target amount ({cur})", min_value=0.0, step=10_000.0, format="%.0f")
        a, b, c = st.columns(3)
        start_d = a.date_input("Start date", value=today.replace(day=1).date(),
                               help="Automatic goals count income minus expenses from this date.")
        target_d = b.date_input("Target date", value=(today + pd.DateOffset(months=12)).date())
        initial = c.number_input(f"Already saved ({cur})", min_value=0.0, step=1_000.0, format="%.0f")
        mode = st.radio("How should progress be tracked?", ["auto", "manual"], horizontal=True,
                        format_func={"auto": "Automatically from my transactions (income − expenses since start)",
                                     "manual": "I'll add contributions myself"}.get)
        if st.form_submit_button("Create goal", type="primary", icon=":material/flag:"):
            try:
                repo.add_goal(name, target, target_d, start_d, initial, mode)
                state.bump_version()
                st.toast(f"Goal “{name.strip()}” created.", icon="🎯")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

if not progress:
    theme.empty_state("No goals yet",
                      "Create a savings goal above. SpendWise shows how much you have saved, how much is left, "
                      "how much you need each month and whether your current pace gets you there in time.")
    st.stop()

if df_all.empty and any(p.mode == "auto" for p in progress):
    st.info("Automatic goals use your imported transactions. Import a statement to see their progress.",
            icon=":material/info:")

# ------------------------------------------------------------------ each goal
for p in progress:
    with st.container(border=True):
        head, badge = st.columns([5, 1.4])
        head.markdown(f"#### {p.name}")
        head.caption(("Automatic: income − expenses since " if p.mode == "auto" else "Manual contributions since ")
                     + f"{p.start_date:%d %b %Y} · target {p.target_date:%d %b %Y}"
                     + (f" · data up to {p.as_of:%d %b %Y}" if p.mode == "auto" and p.as_of < today else ""))
        badge.markdown(theme.status_badge(p.status_label), unsafe_allow_html=True)

        plan_pct = p.expected_now / p.target if p.status not in ("achieved", "not_started") else None
        theme.goal_bar(p.pct, plan_pct, f"{money(p.saved)} saved · {p.pct:.0%}",
                       f"Target {money(p.target)}")
        st.write("")
        m = st.columns(4)
        m[0].metric("Saved", money(p.saved))
        m[1].metric("Still to save", money(p.remaining))
        if p.status == "achieved":
            m[2].metric("Needed per month", "—")
        else:
            m[2].metric("Needed per month", money(p.required_monthly),
                        help="Remaining amount divided by the months left until the target date.")
        if p.status in ("achieved", "not_started"):
            m[3].metric("Versus plan", "—")
        else:
            m[3].metric("Versus plan", money(abs(p.vs_plan)), "ahead" if p.vs_plan >= 0 else "behind",
                        delta_color="normal" if p.vs_plan >= 0 else "inverse",
                        delta_arrow="up" if p.vs_plan >= 0 else "down",
                        help="Compared with a straight line from the start amount to the target. "
                             "The dark tick on the bar marks where that plan is today.")
        st.markdown(gl.summary_sentence(p, money))

        left, right = st.columns([3, 2], gap="medium")
        with left:
            show(charts.goal_chart(p, cur), key=f"goal_chart_{p.id}")
        with right:
            if p.mode == "manual":
                with st.form(f"contrib_{p.id}", clear_on_submit=True, border=False):
                    st.markdown("**Add a contribution**")
                    x, y = st.columns(2)
                    amt = x.number_input(f"Amount ({cur})", step=1_000.0, format="%.0f", key=f"amt_{p.id}",
                                         help="Use a negative amount for a withdrawal from the goal.")
                    d = y.date_input("Date", value=today.date(), key=f"date_{p.id}")
                    note = st.text_input("Note (optional)", key=f"note_{p.id}")
                    if st.form_submit_button("Add", icon=":material/add:"):
                        try:
                            repo.add_contribution(p.id, d, amt, note)
                            state.bump_version()
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))
                mine = contribs[contribs["goal_id"] == p.id]
                if not mine.empty:
                    view = mine.sort_values("date", ascending=False)[["id", "date", "amount", "note"]].copy()
                    view["date"] = view["date"].dt.date
                    st.dataframe(view.drop(columns="id"), hide_index=True, width="stretch", height=180,
                                 column_config={"date": "Date", "note": "Note",
                                                "amount": st.column_config.NumberColumn(f"Amount ({cur})",
                                                                                         format="localized")})
                    rm = st.selectbox("Remove a contribution", [None, *view["id"].tolist()], key=f"rm_{p.id}",
                                      format_func=lambda i: "—" if i is None else
                                      f"{view.loc[view['id'] == i, 'date'].iloc[0]} · "
                                      f"{money(view.loc[view['id'] == i, 'amount'].iloc[0])}")
                    if rm is not None and st.button("Remove", key=f"rmb_{p.id}"):
                        repo.delete_contribution(rm)
                        state.bump_version()
                        st.rerun()
            else:
                st.markdown("**How this is calculated**")
                st.caption(f"{money(p.initial)} already saved, plus every income transaction minus every expense "
                           f"from {p.start_date:%d %b %Y} onwards. Average so far: {money(p.avg_monthly)} a month.")
                if p.projected_date is not None and p.remaining > 0:
                    st.caption(f"At that pace the goal is reached around **{p.projected_date:%B %Y}**.")
            with st.popover("Delete goal", icon=":material/delete:"):
                st.write(f"Delete “{p.name}”" + (" and its contributions?" if p.mode == "manual" else "?"))
                if st.button("Yes, delete", key=f"del_{p.id}", type="primary"):
                    repo.delete_goal(p.id)
                    state.bump_version()
                    st.rerun()
