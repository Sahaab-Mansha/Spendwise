"""Shared pieces of the AI pages: setup help, consent, data toolbox, tool-call log."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from spendwise import anomaly, llm
from spendwise import goals as gl
from spendwise.ai_tools import DataToolbox
from spendwise.ui import state, theme


def require_ai(feature: str = "this page") -> None:
    """Stop the page with setup instructions when no Groq key is configured."""
    if llm.is_configured():
        return
    theme.empty_state("Connect an AI model",
                      f"{feature} uses the Groq API. Add your key, restart the app, and it will unlock. "
                      "Everything else in SpendWise works without it.")
    st.markdown("""
**Local:** open the `.env` file in the project folder and paste your key after the `=` sign:

```
GROQ_API_KEY=your-key
```

then restart `streamlit run app.py`. (`.env` is git-ignored; copy `.env.example` if it is missing.)

**Streamlit Community Cloud:** App → Settings → Secrets → `GROQ_API_KEY = "your-key"`.

Get a key at https://console.groq.com/keys.
""")
    st.stop()


def require_consent(repo, label: str = "the AI") -> None:
    """Show what is shared and stop until the user has agreed."""
    consent = repo.get_setting("ai_consent") == "yes"
    with st.expander("What is shared with the AI", expanded=not consent, icon=":material/shield:"):
        st.markdown(f"""
To answer, the AI requests data through tools. Depending on what it asks for, the following is sent to
**Groq** (model `{llm.model_name()}`):

- totals and averages by month, category, weekday and merchant
- **transaction descriptions / merchant names** (which can include names of people you transferred money to)
- **individual transactions** (date, description, amount, category) when it searches for examples
- budget limits, savings goals and the statistically unusual transactions

**Never sent:** bank logins (SpendWise never has them), file names, or anything outside the data you chose.
Every tool call and its result is listed under each answer so you can see exactly what the AI saw.
""")
        agreed = st.checkbox("I agree to send this data to Groq for analysis", value=consent,
                             key=f"ai_consent_box_{consent}")
        if agreed != consent:
            repo.set_setting("ai_consent", "yes" if agreed else "no")
            state.bump_version()
            st.rerun()
    if not consent:
        st.info(f"Tick the consent box above to use {label}.", icon=":material/lock:")
        st.stop()


def goal_progress(repo, df_all: pd.DataFrame) -> list:
    return gl.all_progress(repo.get_goals(), df_all, repo.get_contributions())


def toolbox(df: pd.DataFrame, repo, cur: str, cache_key) -> DataToolbox:
    try:
        anomalies = state.memo("anomalies", (cache_key, 0.02),
                               lambda: anomaly.detect_transaction_anomalies(df, currency=cur))
    except ValueError:
        anomalies = None
    return DataToolbox(df, currency=cur, budgets=repo.get_budgets(), anomalies=anomalies,
                       goals=goal_progress(repo, state.all_transactions()))


def show_calls(calls: list[dict], label: str = "What the AI looked at") -> None:
    with st.expander(f"{label} ({len(calls)} tool call{'s' if len(calls) != 1 else ''})"):
        if not calls:
            st.caption("The AI answered without requesting any data.")
        for i, c in enumerate(calls, 1):
            args = ", ".join(f"{k}={v!r}" for k, v in (c["args"] or {}).items())
            st.markdown(f"**{i}. `{c['tool']}`**({args})")
            try:
                st.json(json.loads(c["result"]), expanded=False)
            except ValueError:
                st.code(c["result"][:2000])
