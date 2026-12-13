import hashlib

import pandas as pd
import streamlit as st

from spendwise import config, importer, pipeline, synthetic
from spendwise.ui import state, theme

theme.page_header("Import Transactions",
                  "Upload a CSV or Excel export of your bank statement. Columns are mapped automatically and "
                  "every row is validated before anything is saved.", "Data")

repo = state.get_repo()
cur = state.currency()

st.info("🔒 Only upload exported statement files. SpendWise never asks for bank logins, PINs, OTPs or card "
        "numbers, and you should never enter them here.", icon=":material/shield:")

tab_upload, tab_demo, tab_sources = st.tabs(["Upload statement", "Synthetic demo data", "Imported files"])

# ---------------------------------------------------------------- upload
with tab_upload:
    up = st.file_uploader("Statement file", type=["csv", "xlsx", "xlsm", "txt"],
                          help=f"CSV or Excel (.xlsx), up to {config.MAX_UPLOAD_MB} MB.")
    if up is not None:
        data = up.getvalue()
        file_id = hashlib.sha256(data).hexdigest()[:16]
        try:
            with st.spinner("Reading file…"):
                raw = state.memo("raw_file", (file_id,), lambda: importer.read_file(up.name, data))
        except importer.ImportError_ as exc:
            st.error(str(exc))
            st.stop()

        st.markdown(f"**Raw preview** – {len(raw):,} rows, {raw.shape[1]} columns detected")
        st.dataframe(raw.head(15), width="stretch", hide_index=True)

        suggested = importer.suggest_mapping(raw)
        cols = ["— none —"] + list(raw.columns)

        def pick(label, field, help_=None):
            default = getattr(suggested, field)
            idx = cols.index(default) if default in cols else 0
            v = st.selectbox(label, cols, index=idx, key=f"map_{field}_{file_id}", help=help_)
            return None if v == "— none —" else v

        st.markdown("#### Column mapping")
        st.caption("Detected automatically – adjust if anything looks wrong.")
        mc1, mc2, mc3 = st.columns(3)
        with mc1:
            m_date = pick("Date *", "date")
            m_desc = pick("Description", "description", "Narration / merchant / details")
        with mc2:
            mode_labels = {
                "signed": "One amount column: negative = expense, positive = income",
                "positive_expense": "One amount column: positive = expense, negative = income",
                "debit_credit": "Separate debit and credit columns",
                "type_column": "Amount column + a debit/credit type column",
                "all_expense": "One amount column: every row is an expense",
            }
            default_mode = importer.suggest_amount_mode(suggested)
            mode = st.selectbox("Amount format *", list(mode_labels), format_func=mode_labels.get,
                                index=list(mode_labels).index(default_mode), key=f"mode_{file_id}")
            if mode == "debit_credit":
                m_debit = pick("Debit (money out)", "debit")
                m_credit = pick("Credit (money in)", "credit")
                m_amount, m_type = None, None
            else:
                m_amount = pick("Amount *", "amount")
                m_type = pick("Debit/credit type column *", "type") if mode == "type_column" else None
                m_debit = m_credit = None
        with mc3:
            m_cat = pick("Category (optional)", "category",
                         "Used only when values match SpendWise categories; otherwise auto-categorized.")
            date_order = st.selectbox("Date format", ["auto", "dayfirst", "monthfirst"],
                                      format_func={"auto": "Auto-detect", "dayfirst": "Day first (DD/MM/YYYY)",
                                                   "monthfirst": "Month first (MM/DD/YYYY)"}.get,
                                      key=f"dateorder_{file_id}")
            drop_dups = st.checkbox("Remove duplicate rows", value=True, key=f"dups_{file_id}",
                                    help="Rows with identical date, description, amount and direction are kept once.")
            use_ml = st.checkbox("Use ML for unmatched descriptions", value=True, key=f"ml_{file_id}",
                                 help="TF-IDF + Logistic Regression model classifies rows no keyword rule matches.")

        mapping = importer.ColumnMapping(date=m_date, description=m_desc, amount=m_amount, debit=m_debit,
                                         credit=m_credit, type=m_type, category=m_cat)
        try:
            result = importer.clean_transactions(raw, mapping, mode, date_order, drop_dups)
        except importer.ImportError_ as exc:
            st.warning(str(exc))
            st.stop()

        rep = result.report
        st.markdown("#### Validation")
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("Rows in file", f"{rep['rows_in_file']:,}")
        v2.metric("Valid", f"{rep['rows_valid']:,}")
        v3.metric("Rejected", f"{rep['rows_rejected']:,}")
        v4.metric("Duplicates removed", f"{rep['duplicates_removed']:,}")
        st.caption(f"Dates read as {rep['date_convention']} · {rep['date_min']:%d %b %Y} → {rep['date_max']:%d %b %Y} · "
                   f"{rep['income_rows']:,} income / {rep['expense_rows']:,} expense rows")
        if rep["income_rows"] == 0 and mode != "all_expense":
            st.warning("No income rows were detected. If your file shows expenses as positive numbers, "
                       "change the amount format.")
        if rep["rows_rejected"]:
            with st.expander(f"View {rep['rows_rejected']} rejected rows"):
                st.write({k: v for k, v in rep["rejection_reasons"].items()})
                st.dataframe(result.rejected.head(200), width="stretch", hide_index=True)

        with st.spinner("Categorizing preview…"):
            preview = state.memo("import_preview", (file_id, str(mapping.as_dict()), mode, date_order, drop_dups, use_ml),
                                 lambda: pipeline.categorize_two_pass(repo, result.clean, use_ml=use_ml))
        st.markdown("#### Preview (cleaned & categorized)")
        pv = preview.assign(signed=lambda d: d["amount"].where(d["type"] == "income", -d["amount"]))
        st.dataframe(pv[["date", "description", "signed", "type", "category", "category_source"]].head(300),
                     hide_index=True, width="stretch",
                     column_config={"date": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
                                    "description": "Description",
                                    "signed": st.column_config.NumberColumn(f"Amount ({cur})", format="localized"),
                                    "type": "Type", "category": "Category",
                                    "category_source": st.column_config.TextColumn("Categorized by")})
        src_counts = preview["category_source"].value_counts()
        st.caption("Categorized by: " + ", ".join(f"{k} {v}" for k, v in src_counts.items()))

        if st.button(f"Import {len(result.clean):,} transactions", type="primary", icon=":material/download_done:"):
            try:
                with st.spinner("Saving…"):
                    inserted, skipped = repo.insert_transactions(preview, source=up.name)
                state.bump_version()
                st.success(f"Imported {inserted:,} new transactions."
                           + (f" {skipped:,} were already stored and skipped." if skipped else ""))
                st.page_link("views/dashboard.py", label="Open the dashboard", icon=":material/space_dashboard:")
            except Exception as exc:
                st.error(f"Import failed, nothing was saved: {exc}")

# ---------------------------------------------------------------- demo
with tab_demo:
    st.markdown("Explore SpendWise with a **synthetic** dataset: 12 months of income and expenses for a "
                "fictional salaried professional in Karachi – food delivery, groceries, ride-hailing, fuel, "
                "seasonal electricity and gas bills, Eid shopping, subscriptions and a few deliberately "
                "unusual transactions. Amounts are in PKR. **It is not real data.**")
    df_all = state.all_transactions()
    has_demo = state.has_synthetic(df_all)
    d1, d2, d3 = st.columns(3)
    with d1:
        if st.button("Load synthetic demo data", type="primary", disabled=has_demo, width="stretch",
                     icon=":material/dataset:"):
            with st.spinner("Generating and categorizing 12 months of transactions…"):
                demo = synthetic.generate_synthetic()
                res = pipeline.import_transactions(repo, demo, source=config.SYNTHETIC_SOURCE)
                if repo.get_setting("currency") is None:
                    repo.set_setting("currency", config.DEFAULT_CURRENCY)
            state.bump_version()
            st.success(f"Loaded {res['inserted']:,} synthetic transactions.")
            st.rerun()
    with d2:
        if st.button("Remove demo data", disabled=not has_demo, width="stretch", icon=":material/delete:"):
            n = repo.delete_by_source(config.SYNTHETIC_SOURCE)
            state.bump_version()
            st.success(f"Removed {n:,} synthetic transactions.")
            st.rerun()
    with d3:
        st.download_button("Download sample CSV", data=synthetic.to_csv_bytes(synthetic.generate_synthetic()),
                           file_name="spendwise_SYNTHETIC_sample_statement.csv", mime="text/csv",
                           width="stretch", icon=":material/download:",
                           help="A synthetic bank-statement CSV to try the upload and column mapping flow.")
    if has_demo:
        st.caption("Demo data is loaded – a banner marks it as synthetic on every page.")

# ---------------------------------------------------------------- sources
with tab_sources:
    src = repo.sources()
    if src.empty:
        st.caption("Nothing imported yet.")
    else:
        st.dataframe(src, hide_index=True, width="stretch",
                     column_config={"source": "File", "transactions": "Transactions", "first_date": "From",
                                    "last_date": "To", "imported_at": "Imported (UTC)"})
        s1, s2 = st.columns([3, 1])
        with s1:
            target = st.selectbox("Remove all transactions from", src["source"].tolist(), key="rm_source")
        with s2:
            st.write("")
            st.write("")
            if st.button("Remove", width="stretch", icon=":material/delete:"):
                n = repo.delete_by_source(target)
                state.bump_version()
                st.success(f"Removed {n:,} transactions from {target}.")
                st.rerun()
