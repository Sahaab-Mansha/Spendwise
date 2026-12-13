import pandas as pd
import streamlit as st

from spendwise import ai_agent, ai_categorizer, categorizer, config, llm, pipeline
from spendwise.ui import state, theme
from views._common import require_data

theme.page_header("Transactions", "Search, filter and correct categories. Corrections are remembered for "
                  "future imports of the same merchant.", "Data")
df = require_data()
repo = state.get_repo()
cur = state.currency()

f1, f2, f3, f4 = st.columns([3, 3, 2, 2])
with f1:
    q = st.text_input("Search description", placeholder="e.g. foodpanda, careem…")
with f2:
    cats = st.multiselect("Categories", config.ALL_CATEGORIES, placeholder="All categories")
with f3:
    typ = st.selectbox("Type", ["All", "Expenses", "Income"])
with f4:
    src_opts = ["All", "manual", "ai", "keyword", "ml", "user rule", "import", "default", "rule"]
    srcf = st.selectbox("Categorized by", src_opts)

view = df
if q:
    view = view[view["description"].str.contains(q, case=False, regex=False, na=False)]
if cats:
    view = view[view["category"].isin(cats)]
if typ != "All":
    view = view[view["type"] == ("expense" if typ == "Expenses" else "income")]
if srcf != "All":
    view = view[view["category_source"] == srcf]
view = view.sort_values(["date", "id"], ascending=False)

exp_sum = view.loc[view["type"] == "expense", "amount"].sum()
inc_sum = view.loc[view["type"] == "income", "amount"].sum()
st.caption(f"{len(view):,} transactions · expenses {theme.money(exp_sum, cur)} · income {theme.money(inc_sum, cur)}")

MAX_EDIT = 2000
if len(view) > MAX_EDIT:
    st.info(f"Showing the {MAX_EDIT:,} most recent matching rows. Narrow the filters to see others.")
edit_src = view.head(MAX_EDIT)
table = pd.DataFrame({
    "id": edit_src["id"].values,
    "Delete": False,
    "Date": edit_src["date"].dt.date.values,
    "Description": edit_src["description"].values,
    "Amount": edit_src["amount"].where(edit_src["type"] == "income", -edit_src["amount"]).values,
    "Category": edit_src["category"].values,
    "Categorized by": edit_src["category_source"].values,
    "Confidence": edit_src["category_confidence"].values,
})
edited = st.data_editor(
    table, hide_index=True, width="stretch", height=520, key=f"tx_editor_{state.data_version()}",
    disabled=["id", "Date", "Description", "Amount", "Categorized by", "Confidence"],
    column_order=["Delete", "Date", "Description", "Amount", "Category", "Categorized by", "Confidence"],
    column_config={
        "Delete": st.column_config.CheckboxColumn("🗑", width="small", help="Mark for deletion"),
        "Date": st.column_config.DateColumn(format="DD MMM YYYY"),
        "Amount": st.column_config.NumberColumn(f"Amount ({cur})", format="localized"),
        "Category": st.column_config.SelectboxColumn(options=config.ALL_CATEGORIES, required=True),
        "Confidence": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="percent"),
    })

changed = edited[edited["Category"] != table["Category"]]
to_delete = edited.loc[edited["Delete"], "id"].tolist()
b1, b2, b3, b4 = st.columns([3, 2, 2, 3])
with b1:
    remember = st.checkbox("Remember for this merchant", value=True,
                           help="Future transactions with the same (normalized) description get this category.")
with b2:
    if st.button(f"Save {len(changed)} change{'s' if len(changed) != 1 else ''}", type="primary",
                 disabled=changed.empty, width="stretch", icon=":material/save:"):
        updates = dict(zip(changed["id"].astype(int), changed["Category"]))
        n = pipeline.apply_manual_corrections(repo, df, updates, remember=remember)
        state.bump_version()
        st.toast(f"Saved {n} category correction{'s' if n != 1 else ''}.", icon="✅")
        st.rerun()
with b3:
    if st.button(f"Delete {len(to_delete)} selected", disabled=not to_delete, width="stretch",
                 icon=":material/delete:"):
        repo.delete_transactions(to_delete)
        state.bump_version()
        st.toast(f"Deleted {len(to_delete)} transactions.", icon="🗑️")
        st.rerun()
with b4:
    out = view[["date", "description", "amount", "type", "category", "category_source"]].copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    st.download_button("Export filtered rows (CSV)", out.to_csv(index=False).encode("utf-8"),
                       file_name="spendwise_transactions.csv", mime="text/csv", width="stretch",
                       icon=":material/download:")

st.divider()
st.markdown("### Categorization engine")
c1, c2 = st.columns(2, gap="large")
with c1:
    with st.container(border=True):
        theme.section("How transactions are categorized",
                      "Priority: your corrections → keyword rules → ML model (TF-IDF + Logistic Regression)")
        counts = df["category_source"].value_counts()
        st.dataframe(pd.DataFrame({"Method": counts.index, "Transactions": counts.values}),
                     hide_index=True, width="stretch")
        st.caption("The ML model is retrained on your keyword-matched and manually corrected transactions and "
                   f"is used only when its confidence is ≥ {categorizer.ML_CONFIDENCE_THRESHOLD:.0%}; "
                   "otherwise the row stays in “Other”. Manual corrections and AI labels you applied are never overwritten.")
        if st.button("Re-run auto-categorization", icon=":material/autorenew:"):
            with st.spinner("Retraining model and re-categorizing…"):
                n = pipeline.recategorize(repo)
            state.bump_version()
            st.toast(f"Re-categorized {n:,} transactions.", icon="🔁")
            st.rerun()
with c2:
    with st.container(border=True):
        theme.section("ML model evaluation", "Hold-out test on distinct descriptions (no text in both splits)")
        exp_all = state.all_transactions()
        labelled = pipeline.training_data(exp_all)
        if st.button("Evaluate model", icon=":material/science:"):
            try:
                with st.spinner("Training and evaluating…"):
                    st.session_state["ml_eval"] = categorizer.evaluate_ml(labelled["description"], labelled["category"])
            except ValueError as exc:
                st.session_state["ml_eval"] = str(exc)
        res = st.session_state.get("ml_eval")
        if isinstance(res, dict):
            m1, m2 = st.columns(2)
            m1.metric("ML accuracy", f"{res['ml_accuracy']:.1%}", f"{res['ml_accuracy'] - res['keyword_accuracy']:+.1%} vs keywords")
            m2.metric("ML macro-F1", f"{res['ml_macro_f1']:.2f}", f"{res['ml_macro_f1'] - res['keyword_macro_f1']:+.2f} vs keywords")
            st.caption(f"Trained on {res['n_train']} and tested on {res['n_test']} distinct descriptions. Labels come "
                       "from keyword rules and your corrections, so keywords score highly by construction; the "
                       "ML score shows how well the model generalizes to descriptions it has not seen – which is "
                       "what it is used for (misspelled or truncated merchant names).")
        elif isinstance(res, str):
            st.warning(res)

st.markdown("### AI categorization for “Other”")
with st.container(border=True):
    df_all = state.all_transactions()
    scope = st.radio("Which transactions", ["uncategorized", "all_other"], horizontal=True,
                     format_func={"uncategorized": "Uncategorized only (no rule matched)",
                                  "all_other": "Everything in “Other” (incl. categories from your file)"}.get,
                     key="ai_cat_scope")
    groups = ai_categorizer.group_descriptions(ai_categorizer.candidates(df_all, scope))
    n_tx = int(groups["transactions"].sum()) if not groups.empty else 0
    st.caption(f"{n_tx:,} transactions · {len(groups):,} distinct descriptions. Only the description text is "
               "sent to Groq (no amounts or dates). You review every suggestion before it is saved.")
    if groups.empty:
        st.success("Nothing to categorize: no matching transactions are in “Other”.")
    elif not llm.is_configured():
        st.info("Add `GROQ_API_KEY` to your `.env` file (or Streamlit secrets) and restart the app to enable "
                "AI categorization.", icon=":material/key:")
    else:
        consent = repo.get_setting("ai_consent") == "yes"
        if not consent:
            ok = st.checkbox("I agree to send these transaction descriptions to Groq", key="ai_cat_consent")
            if ok:
                repo.set_setting("ai_consent", "yes")
                state.bump_version()
                st.rerun()
        else:
            sugg_key = ("ai_cat_suggestions", state.data_version(), scope)
            if st.button(f"Suggest categories for {len(groups):,} descriptions", type="primary",
                         icon=":material/auto_awesome:"):
                try:
                    with st.spinner("Asking the AI…"):
                        fresh = ai_categorizer.suggest(ai_agent.groq_client(), groups)
                        st.session_state[sugg_key] = ai_categorizer.apply_cached(fresh, repo)
                        st.session_state["ai_cat_rev"] = st.session_state.get("ai_cat_rev", 0) + 1
                except ai_agent.AIError as exc:
                    st.error(str(exc))
            sugg = st.session_state.get(sugg_key)
            if sugg is not None:
                cache = repo.get_lookups(sugg["merchant"].tolist())
                unclear = sugg[ai_categorizer.needs_lookup(sugg) & ~sugg["merchant"].isin(cache.keys())]
                if not unclear.empty:
                    with st.container(border=True):
                        st.markdown(f"**{len(unclear):,} merchants are still unclear.** SpendWise can search the web "
                                    "for them: Groq looks up the merchant name with its built-in web search. "
                                    "Only the description text is used.")
                        limit = ai_categorizer.WEB_LOOKUPS_PER_RUN
                        st.caption(f"Searches up to {limit} merchants per click, one at a time. Web searches use many "
                                   "Groq tokens, so on the free tier you may hit the daily limit after a few dozen "
                                   "merchants. Results are saved, so a merchant is never searched twice.")
                        if st.button(f"Search the web for {min(len(unclear), limit)} unclear merchants",
                                     icon=":material/travel_explore:"):
                            bar = st.progress(0.0, text="Starting web search…")

                            def _progress(n, total, desc):
                                bar.progress(n / max(total, 1), text=f"Searching {n + 1} of {total}: {desc}")

                            try:
                                run = ai_categorizer.web_lookup(ai_agent.groq_client(), sugg, repo, progress=_progress)
                            except ai_agent.AIError as exc:
                                run = None
                                st.error(str(exc))
                            bar.empty()
                            if run is not None:
                                st.session_state[sugg_key] = run.table
                                st.session_state["ai_cat_rev"] = st.session_state.get("ai_cat_rev", 0) + 1
                                st.session_state["ai_web_msg"] = (run.searched, run.found, run.remaining, run.error,
                                                                  run.log)
                                st.rerun()
                msg = st.session_state.pop("ai_web_msg", None)
                if msg:
                    searched, found, remaining, err, log = msg
                    if err:
                        st.warning(f"Web search stopped early: {err}")
                    if searched:
                        st.success(f"Searched {searched} merchants on the web and identified {found}."
                                   + (f" {remaining} still unclear: click again to continue." if remaining else ""))
                    with st.expander("Web search log"):
                        st.write("\n".join(f"- {line}" for line in log) or "No searches ran.")
                sugg = st.session_state[sugg_key]
                st.caption(f"Pre-ticked: suggestions other than “Other” with confidence ≥ "
                           f"{ai_categorizer.DEFAULT_ACCEPT_CONFIDENCE:.0%}. Change any category or tick before applying.")
                reviewed = st.data_editor(
                    sugg[["accept", "description", "transactions", "suggested", "confidence", "reason"]],
                    hide_index=True, width="stretch",
                    key=f"ai_cat_editor_{state.data_version()}_{scope}_{st.session_state.get('ai_cat_rev', 0)}",
                    disabled=["description", "transactions", "confidence", "reason"],
                    column_config={
                        "accept": st.column_config.CheckboxColumn("Apply", width="small"),
                        "description": "Description", "transactions": "Count",
                        "suggested": st.column_config.SelectboxColumn("Category", options=config.EXPENSE_CATEGORIES,
                                                                      required=True),
                        "confidence": st.column_config.ProgressColumn("AI confidence", min_value=0.0,
                                                                      max_value=1.0, format="percent"),
                        "reason": st.column_config.TextColumn("Why", width="large")})
                full = sugg.copy()
                full[["accept", "suggested"]] = reviewed[["accept", "suggested"]].values
                n_sel = int(full.loc[full["accept"], "transactions"].sum())
                a1, a2 = st.columns([2, 3])
                with a1:
                    remember_ai = st.checkbox("Remember for future imports", value=True, key="ai_cat_remember")
                with a2:
                    if st.button(f"Apply to {n_sel:,} transactions", disabled=n_sel == 0, icon=":material/done_all:"):
                        n = ai_categorizer.apply(repo, full, remember=remember_ai)
                        state.bump_version()
                        st.toast(f"Updated {n:,} transactions with AI categories.", icon="✅")
                        st.rerun()

rules = repo.get_rules()
with st.expander(f"Learned merchant rules ({len(rules)})"):
    if not rules:
        st.caption("Rules are created when you correct a category with “Remember for this merchant” ticked.")
    else:
        st.dataframe(pd.DataFrame({"Normalized description": list(rules), "Category": list(rules.values())}),
                     hide_index=True, width="stretch")
        r = st.selectbox("Delete rule", list(rules))
        if st.button("Delete rule"):
            repo.delete_rule(r)
            state.bump_version()
            st.rerun()
