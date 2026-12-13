import streamlit as st

from spendwise import ai_agent
from spendwise.ui import state, theme
from views._ai_common import require_ai, require_consent, show_calls, toolbox
from views._common import require_data

theme.page_header("Chat with your money", "Ask anything about your transactions, budgets and goals. "
                  "The AI looks up the answer in your own data.", "Overview")
df_period = require_data()
require_ai("The chat")
repo = state.get_repo()
cur = state.currency()
require_consent(repo, "the chat")

df_all = state.all_transactions()
top = st.columns([3, 2])
with top[0]:
    scope = st.segmented_control("Data to use", ["all", "period"], default="all", key="chat_scope",
                                 format_func={"all": f"All transactions ({len(df_all):,})",
                                              "period": f"Selected period ({state.period_label()})"}.get)
scope = scope or "all"
df = df_all if scope == "all" else df_period
start, end = state.period_bounds()
cache_key = ("chat", scope, str(start), str(end)) if scope == "period" else ("chat", "all")

hist_key = ("chat_history", state.data_version(), cache_key)
history: list[dict] = st.session_state.setdefault(hist_key, [])
with top[1]:
    if history and st.button("New conversation", icon=":material/add_comment:"):
        st.session_state[hist_key] = []
        st.rerun()

EXAMPLES = [
    "How much did I spend on food last month?",
    "What are my biggest recurring payments?",
    "How far am I from my savings goals?",
    "Which subscriptions got more expensive?",
    "Where could I realistically save 10,000 a month?",
    "Compare my spending in the last two months",
    "What was my largest purchase and where?",
    "Am I over budget anywhere this month?",
]

if not history:
    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        st.markdown(f"Hi! I can answer questions about your **{len(df):,} transactions**: totals, merchants, "
                    "trends, recurring payments, budgets and savings goals. Pick a question below or type your own.")
picked = st.pills("Try asking", EXAMPLES, key=f"chat_examples_{len(history)}", label_visibility="collapsed")

for h in history:
    with st.chat_message(h["role"], avatar=":material/smart_toy:" if h["role"] == "assistant" else None):
        st.markdown(h["content"])
        if h["role"] == "assistant":
            st.markdown(theme.verify_badge(h["verified"]), unsafe_allow_html=True)
            show_calls(h["calls"], "Data used")

question = st.chat_input("Ask about your spending, budgets or goals…") or picked
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        try:
            with st.spinner("Looking at your data…"):
                ans = ai_agent.ask(ai_agent.groq_client(), toolbox(df, repo, cur, cache_key), question,
                                   history=[{"role": h["role"], "content": h["content"]} for h in history])
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": ans.text, "verified": ans.verified, "calls": ans.calls})
            st.rerun()
        except ai_agent.AIError as exc:
            st.error(str(exc))

st.caption("AI-generated answers. Figures are checked against the data the AI looked up: “figures verified” means "
           "every amount matched; “double-check” means at least one did not.")
