"""Application-wide constants."""

from __future__ import annotations

APP_NAME = "SpendWise"
APP_TAGLINE = "Personal Spending Intelligence"

DEFAULT_CURRENCY = "PKR"
SUPPORTED_CURRENCIES = ["PKR", "USD", "EUR", "GBP", "AED", "SAR"]

INCOME_CATEGORY = "Income"
EXPENSE_CATEGORIES = [
    "Food",
    "Groceries",
    "Transport",
    "Shopping",
    "Entertainment",
    "Utilities",
    "Housing",
    "Healthcare",
    "Education",
    "Subscriptions",
    "Charity",
    "Taxes & Fees",
    "Transfers",
    "Cash",
    "Other",
]
ALL_CATEGORIES = EXPENSE_CATEGORIES + [INCOME_CATEGORY]

# Label written to `source` for generated demo rows. The UI shows a banner
# whenever such rows are present so synthetic data is never mistaken for real.
SYNTHETIC_SOURCE = "SYNTHETIC DEMO DATA"

# Import limits (protects the app from pathological uploads)
MAX_UPLOAD_MB = 15
MAX_ROWS = 200_000

# Minimum data requirements for the ML/statistics modules
MIN_TX_FOR_ANOMALY = 30
MIN_MONTHS_FOR_FORECAST = 6
MIN_SAMPLES_FOR_ML_CATEGORIZER = 30
