# SpendWise – Personal Spending Intelligence

SpendWise is a Streamlit app for analysing your own spending. Upload a bank statement export
(CSV or Excel) and the app categorizes the transactions, analyses them, flags unusual ones,
forecasts upcoming expenses and builds a PDF report. Amounts are in PKR by default.

![Dashboard (synthetic demo data)](docs/screenshot-dashboard.png)

> SpendWise works only on exported statement files. It never asks for bank logins, PINs, OTPs or
> card numbers.

## Features

| Area | What it does |
|---|---|
| **Import** | Reads CSV/XLSX. Finds the header row even with account details above it. Maps columns automatically (you can override the mapping). Handles signed amounts, separate debit/credit columns, or an amount plus a Dr/Cr column. Parses `Rs.`/`PKR`, commas, `(negatives)` and `CR/DR`. Dates can be day-first, month-first, ISO or Excel serial numbers. Rejects invalid or future dates and zero amounts, removes duplicates, and shows a preview with a validation report before anything is saved. |
| **Categorization** | Sorts expenses into 15 categories: Food, Groceries, Transport, Shopping, Entertainment, Utilities, Housing, Healthcare, Education, Subscriptions, Charity, Taxes & Fees, Transfers, Cash and Other. It checks, in order: your manual corrections (remembered per merchant), then keyword rules for Pakistani and global merchants, then a **TF‑IDF (word + character n‑grams) + Logistic Regression** model trained on your labelled data. The model is used only above a confidence threshold. You can correct categories inline and evaluate the model against the keyword baseline on held-out data. Optional **AI categorization** (Groq) suggests categories for whatever is still in *Other*: you review each suggestion before it is saved, and only description text is sent. Merchants the AI cannot place can be **looked up on the web** (Groq's built-in browser search, up to 5 per click, results cached so a merchant is never searched twice). |
| **Dashboard** | KPI cards for income, expenses, balance, savings rate, average daily spend and top category, each with a change versus the previous period. Charts for the monthly trend, categories and monthly net savings, plus top insights and recent transactions. |
| **Analytics** | Descriptive statistics (mean, median, standard deviation, IQR, percentiles, skewness), month-over-month comparison, a category × month heatmap, weekday and day-of-month patterns, weekday vs weekend comparison, spending distributions and box plots. |
| **Anomaly detection** | scikit-learn **Isolation Forest** on log amount, a category-relative robust z-score and merchant rarity. Each flagged transaction gets a 0–100 score and a plain-language explanation. The page also shows possible duplicate charges, unusual spending days and abnormal category months. Flags are presented as items to review, never as confirmed fraud. |
| **Forecasting** | **Linear Regression**, **3-month Moving Average** and **Exponential Smoothing** (Holt's damped trend). Each model is scored with a walk-forward backtest (**MAE, RMSE, MAPE**) and the one with the lowest RMSE is marked best. Forecasts show an approximate 95% range and can cover all expenses or a single category. Partial months are excluded, and no forecast is made with fewer than 6 complete months. |
| **Smart insights** | Rule-based observations computed from your data, for example "Food spending increased by 35%", "Shopping is your highest expense", "Your monthly expenditure is increasing" (OLS trend test), unusual transactions, savings rate, weekend habits, subscription cost and budget overruns. An optional AI summary uses the **Groq** API. |
| **AI Analyst** (Groq) | An LLM explores your data through 8 data tools (overview, breakdowns, transaction search, recurring payments, merchant history, month comparison, unusual transactions, budgets) and decides for itself what to look at. **Discover** mode reports patterns the fixed rules can miss, such as price increases, growing merchants, timing habits and small leaks. **Ask** mode answers questions in plain language. Every amount the AI cites is checked against the numbers the tools returned and labelled *figures verified* or *double-check*, and every tool call is shown. Requires a key and explicit consent. |
| **Chat** (Groq) | A chat page to ask questions about your transactions, budgets and goals, over all data or the selected period, with figure verification and the tool calls shown. |
| **Goals** | Savings goals tracked automatically (income − expenses since a start date) or by logged contributions. Shows saved vs target, amount left, amount needed per month, ahead/behind a straight-line plan, and the projected completion date at your current pace. Goals also appear on the dashboard, in insights and in the chat. |
| **Budgets** | An overall monthly budget plus per-category budgets. Shows utilization with status (on track / near limit / exceeded), a month-end projection for the current month, a 6-month history, and suggested limits based on your history. |
| **Reports** | A downloadable PDF with a financial summary, charts, category table, insights, unusual transactions, forecast with model metrics, and budgets. CSV exports are also available. |
| **Demo data** | A clearly labelled **synthetic** 12-month Pakistani dataset with salary, freelance income, food delivery, ride-hailing, seasonal electricity and gas bills, Eid shopping, subscriptions and injected unusual transactions. A banner marks it as synthetic on every page. |

## Quick start

```bash
git clone <your-repo-url> spendwise && cd spendwise
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501, go to **Import Transactions**, and either upload a statement or click
**Load synthetic demo data**. A sample statement for testing the upload flow is in
[`sample_data/SYNTHETIC_pk_bank_statement_12_months.csv`](sample_data/SYNTHETIC_pk_bank_statement_12_months.csv)
(also downloadable from inside the app).

### Keeping data between restarts (local, single user)

By default each browser session gets its own temporary database (see [Privacy](#privacy--security)).
To keep your data locally across restarts:

```bash
SPENDWISE_STORAGE=persistent streamlit run app.py          # stores data/spendwise.db
SPENDWISE_DB_PATH=/path/to/my.db SPENDWISE_STORAGE=persistent streamlit run app.py
```

### AI features with Groq

1. Create an API key at https://console.groq.com/keys.
2. Open the `.env` file in the project root and paste the key after `GROQ_API_KEY=`, then restart
   the app. `.env` is git-ignored. If it is missing, copy `.env.example` to `.env`. You can instead
   export an environment variable (`export GROQ_API_KEY=...`), which takes priority over `.env`, or
   use `.streamlit/secrets.toml` (the Streamlit Cloud route, see Deployment).
3. Optionally set `GROQ_SEARCH_MODEL` (default `openai/gpt-oss-20b`, used for web lookups) and `GROQ_MODEL`. The default is `openai/gpt-oss-120b`. The AI Analyst needs a
   Groq model that supports **tool calling**. If Groq retires the default, set this to a current one.

Three AI features use the key:

- **AI summary** (Smart Insights page) sends only aggregated figures and the computed insight sentences.
- **AI Analyst** sends whatever its tools return for the selected period. That can include merchant
  names, transaction descriptions and individual transactions. It stays locked until the user ticks
  a consent box, and the consent can be withdrawn at any time.
- **AI categorization** (Transactions page → *AI categorization for “Other”*) sends only the distinct
  description text of expenses still in *Other*, grouped by merchant, with no amounts or dates. You choose
  the scope: unmatched rows only, or everything in Other, such as ATM withdrawals and transfers. Then
  you review the suggestions and apply the ones you accept. Applied labels are stored with source `ai`.
  Re-running auto-categorization never overwrites them, and neither AI nor rules ever overwrite your
  manual corrections. Optionally the merchants are remembered as rules for future imports.

All other features work without a key.

## Supported statement formats

Any CSV/XLSX with one row per transaction and at least a **date** and an **amount** column works.
Column names are matched automatically, for example *Date / Txn Date / Value Date*,
*Description / Narration / Particulars*, *Amount*, *Debit / Withdrawal*, *Credit / Deposit*, *Dr/Cr*.
Supported layouts:

| Layout | Example |
|---|---|
| Signed amount | `-1,250` = expense, `200,000` = income |
| Debit & credit columns | `Withdrawal: 1,250` / `Deposit: 200,000` |
| Amount + type column | `1,250` + `DR` |
| Expenses only | every row is a purchase (e.g. credit-card export) |

Legacy `.xls` files must be re-saved as `.xlsx` or `.csv`. The upload limit is 15 MB.

## Project structure

```
app.py                       Streamlit entry point: navigation, sidebar, settings
views/                       One script per page (UI only)
  dashboard.py  insights.py  ai_analyst.py  import_transactions.py  transactions.py  analytics.py
  anomalies.py  forecasting.py  budgets.py  reports.py  _common.py
spendwise/                   Core logic, independent of Streamlit
  config.py                  Categories, currency, limits
  importer.py                File reading, column mapping, cleaning, validation
  categorizer.py             Keyword rules + TF-IDF/Logistic Regression model + evaluation
  pipeline.py                Categorize → store workflows, manual corrections, re-categorization
  db.py                      SQLite repository (parameterized SQL)
  analytics.py               KPIs and descriptive statistics
  anomaly.py                 Isolation Forest, explanations, unusual days, category spikes
  forecasting.py             Linear Regression, Moving Average, Exponential Smoothing, backtests
  insights.py                Rule-based insight generation
  budgets.py                 Budget utilization, projections, suggestions
  reports.py                 PDF generation (ReportLab + matplotlib)
  synthetic.py               Synthetic Pakistani dataset generator
  llm.py                     Groq configuration + AI summary (aggregates only)
  ai_tools.py                Data tools the AI analyst can call (pandas, size-capped JSON)
  ai_agent.py                Tool-calling agent loop, findings, figure verification
  ai_categorizer.py          AI category suggestions for "Other" transactions (review, then apply)
  ui/                        Theme/CSS, Plotly chart builders, session state
tests/                       pytest suite (156 tests)
sample_data/                 Synthetic sample statement (CSV)
.streamlit/config.toml       Theme and server settings
```

## Testing

```bash
pip install -r requirements-dev.txt
pytest
```

The suite covers amount and date parsing, column mapping, validation and duplicate removal,
keyword and ML categorization (including generalization to misspelled merchants), KPI and
statistics calculations against hand-computed values, anomaly detection (the injected outliers
must be found and explanations never claim fraud), forecasting (exact recovery of linear trends,
out-of-sample backtests, minimum-history guard), budgets, insights, the SQLite layer (idempotent
re-import, manual corrections that survive re-categorization, SQL-injection safety), PDF
generation, the AI analyst (tool dispatch and error handling, bounded agent loop, detection of
invented figures, consent gating, AI categorization that sends descriptions only and never overwrites manual labels, `.env` loading) using a scripted fake client so no API key is needed, and a
headless smoke test of every page using Streamlit's `AppTest`.

## Deployment

### 1. Push to GitHub

```bash
git init
git add .
git commit -m "SpendWise – Personal Spending Intelligence"
git branch -M main
git remote add origin https://github.com/<you>/spendwise.git
git push -u origin main
```

`.gitignore` already excludes the virtual environment, local databases (`data/`, `*.db`) and
`.streamlit/secrets.toml` and `.env`. Never commit real statements or API keys.

### 2. Deploy on Streamlit Community Cloud

1. Sign in at https://share.streamlit.io with GitHub and click **Create app**.
2. Select your repository, branch `main`, and main file path **`app.py`**.
3. Under **Advanced settings**, choose Python **3.12** (or newer).
4. Optional: under **Secrets**, add `GROQ_API_KEY = "..."` to enable the AI Analyst and AI summaries.
5. Click **Deploy**. Dependencies install from `requirements.txt`.

Keep the default `session` storage on Community Cloud. Every visitor then gets an isolated,
temporary database. Cloud containers are ephemeral, so data does not survive app restarts.
Visitors can export their transactions as CSV from the Transactions page and re-import them later.

## Privacy & security

- **No banking credentials, ever.** The app only accepts exported files.
- **Per-session isolation by default.** Each browser session writes to its own temporary SQLite
  file, and cached results are stored per session, not shared between users.
- **Delete everything** at any time under *Settings & privacy → Delete all my data*.
- **Parameterized SQL** throughout. Upload size and row limits guard against oversized files.
- **AI is opt-in.** Nothing is sent to Groq without a key. The AI summary sends aggregates only. The
  AI Analyst additionally needs explicit consent, lists exactly what may be shared, and shows every
  tool call and its result. Tool output is size-capped and the agent loop is bounded (8 steps,
  24 tool calls).
- Anomaly flags are statistical outliers for review, **not fraud determinations**.

## Methodology notes and limitations

- Categorization labels come from keyword rules and your corrections, so the ML model learns
  your vocabulary. Its main value is classifying merchant names the rules miss (truncated,
  misspelled or new branches). Accuracy on held-out descriptions appears in the app.
- Isolation Forest is unsupervised. A large but legitimate purchase can be flagged, and the
  sensitivity slider controls how many items are flagged.
- Forecasts extrapolate past patterns and cannot anticipate one-off events. The 95% range is an
  approximation derived from backtest RMSE.
- Display currency is a label only. No currency conversion is performed.
- The synthetic dataset is generated and does not represent any real person, account or bank.
