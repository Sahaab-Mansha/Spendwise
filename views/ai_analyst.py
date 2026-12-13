import streamlit as st

from spendwise import ai_agent
from spendwise.ui import state, theme
from views._ai_common import require_ai, require_consent, show_calls, toolbox
from views._common import require_data

theme.page_header("AI Analyst", "An AI model explores your transactions with data tools to find patterns that "
                  "fixed rules can miss.", "Overview")
df = require_data()
require_ai("The AI Analyst")
repo = state.get_repo()
cur = state.currency()
start, end = state.period_bounds()
require_consent(repo, "the AI Analyst")

st.caption(f"Analysing {len(df):,} transactions from {state.period_label()} (change the period in the sidebar).")
st.page_link("views/chat.py", label="Have a question? Ask it in the chat", icon=":material/forum:")

# ------------------------------------------------------------------ discover
st.markdown("The AI investigates your data on its own: recurring charges, price increases, merchant growth, "
            "timing habits, small leaks and anything else it notices. Then it reports what it found.")
key = ("ai_discover", state.data_version(), str(start), str(end))
c1, c2 = st.columns([1, 3])
with c1:
    run = st.button("Run AI analysis" if key not in st.session_state else "Run again", type="primary",
                    icon=":material/auto_awesome:")
if run:
    try:
        with st.spinner("The AI is exploring your data… this can take a few minutes on Groq’s free tier (8,000 tokens per minute)."):
            st.session_state[key] = ai_agent.discover(ai_agent.groq_client(), toolbox(df, repo, cur, (str(start), str(end))))
    except ai_agent.AIError as exc:
        st.error(str(exc))
result = st.session_state.get(key)
if result:
    n_ok = sum(f.verified for f in result.findings)
    st.caption(f"{len(result.findings)} findings · {n_ok} with all figures matched to your data · "
               "AI-generated: check important figures before acting on them.")
    topics = sorted({f.topic for f in result.findings})
    sel = st.pills("Filter", topics, selection_mode="multi", key="ai_topics") if len(topics) > 1 else None
    for f in result.findings:
        if sel and f.topic not in sel:
            continue
        theme.insight_card(f.severity, f.title, f.detail, action=f.action,
                           badge_html=theme.verify_badge(f.verified))
    show_calls(result.calls)
