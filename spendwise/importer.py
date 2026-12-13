"""Transaction import: reading CSV/Excel, column mapping, cleaning, validation.

Output schema of :func:`clean_transactions` (one row per transaction):

=============  =================================================
date           ``datetime64[ns]`` (normalized to midnight)
description    ``str`` (never empty)
amount         ``float`` > 0 (magnitude, in account currency)
type           ``"income"`` | ``"expense"``
category       ``str`` | ``None`` (only if the file had a usable column)
=============  =================================================
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from . import config

AmountMode = Literal["signed", "debit_credit", "type_column", "all_expense", "positive_expense"]
DateOrder = Literal["auto", "dayfirst", "monthfirst"]


class ImportError_(ValueError):
    """Raised when a file cannot be read or mapped (message is user-facing)."""


# --------------------------------------------------------------------------
# Column name synonyms used for automatic mapping (lower-case, normalized)
# --------------------------------------------------------------------------
SYNONYMS: dict[str, list[str]] = {
    "date": [
        "date", "transaction date", "txn date", "trans date", "posting date", "post date",
        "value date", "booking date", "tran date", "transaction_date", "datetime", "time",
    ],
    "description": [
        "description", "narration", "details", "transaction details", "particulars",
        "merchant", "payee", "remarks", "memo", "transaction description", "name",
        "beneficiary", "narrative", "reference", "transaction",
    ],
    "amount": ["amount", "transaction amount", "amount (pkr)", "amt", "value", "net amount", "amount pkr"],
    "debit": ["debit", "withdrawal", "withdrawals", "dr", "debit amount", "paid out", "money out", "outflow", "spent"],
    "credit": ["credit", "deposit", "deposits", "cr", "credit amount", "paid in", "money in", "inflow", "received"],
    "type": ["type", "transaction type", "dr/cr", "cr/dr", "debit/credit", "txn type", "direction", "nature"],
    "category": ["category", "categories", "expense category", "tag", "label"],
}

INCOME_TYPE_WORDS = {"credit", "cr", "c", "deposit", "income", "in", "inflow", "received", "+"}
EXPENSE_TYPE_WORDS = {"debit", "dr", "d", "withdrawal", "expense", "out", "outflow", "payment", "paid", "-"}


def _norm(name: object) -> str:
    s = str(name).strip().lower()
    s = re.sub(r"[_\-\.]+", " ", s)
    return re.sub(r"\s+", " ", s)


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------
def _detect_header_row(frame: pd.DataFrame, max_scan: int = 30) -> int:
    """Return the index of the row that looks most like a header.

    Bank statements often have a few lines of account info above the table.
    """
    all_syn = {s for v in SYNONYMS.values() for s in v}
    best_idx, best_score = 0, 0
    for i in range(min(max_scan, len(frame))):
        cells = [_norm(c) for c in frame.iloc[i].tolist() if pd.notna(c) and str(c).strip()]
        score = sum(1 for c in cells if c in all_syn)
        if score > best_score:
            best_idx, best_score = i, score
    return best_idx if best_score >= 2 else 0


def _finalize_frame(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.dropna(how="all").dropna(axis=1, how="all")
    if raw.empty:
        raise ImportError_("The file does not contain any data rows.")
    header_idx = _detect_header_row(raw)
    header = [str(c).strip() if pd.notna(c) and str(c).strip() else f"Column {j + 1}"
              for j, c in enumerate(raw.iloc[header_idx].tolist())]
    # make header names unique
    seen: dict[str, int] = {}
    unique = []
    for h in header:
        if h in seen:
            seen[h] += 1
            unique.append(f"{h}_{seen[h]}")
        else:
            seen[h] = 0
            unique.append(h)
    body = raw.iloc[header_idx + 1:].copy()
    body.columns = unique
    body = body.dropna(how="all").reset_index(drop=True)
    if body.empty:
        raise ImportError_("A header row was found but no transaction rows follow it.")
    if len(body) > config.MAX_ROWS:
        raise ImportError_(f"File has {len(body):,} rows; the limit is {config.MAX_ROWS:,}.")
    return body


def read_file(filename: str, data: bytes) -> pd.DataFrame:
    """Read an uploaded CSV/XLSX file into a raw DataFrame (header detected)."""
    if not data:
        raise ImportError_("The uploaded file is empty.")
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise ImportError_(f"File is larger than {config.MAX_UPLOAD_MB} MB.")
    name = filename.lower()
    if name.endswith((".xlsx", ".xlsm")):
        try:
            raw = pd.read_excel(io.BytesIO(data), header=None, dtype=object, engine="openpyxl")
        except Exception as exc:  # corrupted / password-protected workbook
            raise ImportError_(f"Could not read the Excel file: {exc}") from exc
        return _finalize_frame(raw)
    if name.endswith(".xls"):
        raise ImportError_("Legacy .xls files are not supported. Save the file as .xlsx or .csv and retry.")
    if name.endswith((".csv", ".txt")):
        last_exc: Exception | None = None
        for enc in ("utf-8-sig", "cp1252", "latin-1"):
            try:
                text = data.decode(enc)
            except UnicodeDecodeError as exc:
                last_exc = exc
                continue
            try:
                raw = pd.read_csv(io.StringIO(text), header=None, dtype=str, sep=None,
                                  engine="python", skip_blank_lines=True, on_bad_lines="skip")
            except Exception as exc:
                last_exc = exc
                continue
            return _finalize_frame(raw)
        raise ImportError_(f"Could not parse the CSV file: {last_exc}")
    raise ImportError_("Unsupported file type. Upload a .csv or .xlsx file.")


# --------------------------------------------------------------------------
# Mapping
# --------------------------------------------------------------------------
@dataclass
class ColumnMapping:
    date: str | None = None
    description: str | None = None
    amount: str | None = None
    debit: str | None = None
    credit: str | None = None
    type: str | None = None
    category: str | None = None

    def as_dict(self) -> dict[str, str | None]:
        return dict(self.__dict__)


def _looks_like_dates(s: pd.Series) -> float:
    sample = s.dropna().astype(str).head(50)
    if sample.empty:
        return 0.0
    parsed = pd.to_datetime(sample, errors="coerce", dayfirst=True, format="mixed")
    return float(parsed.notna().mean())


def _looks_numeric(s: pd.Series) -> float:
    sample = s.dropna().head(50)
    if sample.empty:
        return 0.0
    return float(parse_amount(sample).notna().mean())


def suggest_mapping(df: pd.DataFrame) -> ColumnMapping:
    """Guess which source column feeds each field, by name then by content."""
    m = ColumnMapping()
    normalized = {c: _norm(c) for c in df.columns}
    used: set[str] = set()
    # exact synonym matches first, then substring matches
    for exact in (True, False):
        for fld, syns in SYNONYMS.items():
            if getattr(m, fld) is not None:
                continue
            for col, n in normalized.items():
                if col in used:
                    continue
                hit = n in syns if exact else any(s in n for s in syns if len(s) > 3)
                if hit:
                    setattr(m, fld, col)
                    used.add(col)
                    break
    # content-based fallbacks
    if m.date is None:
        for col in df.columns:
            if col not in used and _looks_like_dates(df[col]) > 0.8:
                m.date = col
                used.add(col)
                break
    if m.amount is None and not (m.debit or m.credit):
        for col in df.columns:
            if col not in used and _looks_numeric(df[col]) > 0.8:
                m.amount = col
                used.add(col)
                break
    if m.description is None:
        text_cols = [c for c in df.columns if c not in used and _looks_numeric(df[c]) < 0.5]
        if text_cols:
            m.description = max(text_cols, key=lambda c: df[c].astype(str).str.len().mean())
    return m


def suggest_amount_mode(mapping: ColumnMapping) -> AmountMode:
    if mapping.debit or mapping.credit:
        return "debit_credit"
    if mapping.type:
        return "type_column"
    return "signed"


# --------------------------------------------------------------------------
# Value parsing
# --------------------------------------------------------------------------
_CURRENCY_RE = re.compile(r"(pkr|rs\.?|rupees|usd|eur|gbp|aed|sar|[$€£₨])", re.IGNORECASE)


def parse_amount(values: pd.Series) -> pd.Series:
    """Parse messy amount strings to signed floats (NaN when invalid).

    Handles thousands separators, currency labels (PKR, Rs.), parentheses for
    negatives, trailing minus, and CR/DR suffixes (DR → negative).
    """
    def one(v: object) -> float:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return np.nan
        if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            return float(v)
        s = str(v).strip()
        if not s or s.lower() in {"nan", "none", "-", "--", "n/a", "null"}:
            return np.nan
        sign = 1.0
        low = s.lower()
        if re.search(r"\bdr\.?$", low):
            sign, s = -1.0, re.sub(r"(?i)\bdr\.?$", "", s)
        elif re.search(r"\bcr\.?$", low):
            s = re.sub(r"(?i)\bcr\.?$", "", s)
        s = _CURRENCY_RE.sub("", s).strip()
        if s.startswith("(") and s.endswith(")"):
            sign, s = -sign, s[1:-1]
        if s.endswith("-"):
            sign, s = -sign, s[:-1]
        s = s.replace(",", "").replace(" ", "")
        if not re.fullmatch(r"[+-]?\d+(\.\d+)?", s):
            return np.nan
        return sign * float(s)

    return pd.Series([one(v) for v in values], index=values.index, dtype="float64")


_ISO_RE = re.compile(r"^\d{4}-\d{1,2}-\d{1,2}([ T].*)?$")
_DAYFIRST_FORMATS = ["%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%y", "%d-%m-%y", "%d-%b-%Y", "%d %b %Y",
                     "%d-%b-%y", "%d %B %Y", "%d/%m/%Y %H:%M", "%d/%m/%Y %H:%M:%S"]
_MONTHFIRST_FORMATS = ["%m/%d/%Y", "%m-%d-%Y", "%m/%d/%y", "%b %d %Y", "%b %d, %Y", "%B %d, %Y",
                       "%m/%d/%Y %H:%M", "%m/%d/%Y %I:%M %p"]


def _parse_text_dates(text: pd.Series, dayfirst: bool) -> pd.Series:
    """Strictly parse date strings with one consistent format.

    ISO dates (YYYY-MM-DD) are always read as ISO. Other strings are tried
    against candidate formats for the chosen convention, and the format that
    parses the most rows is used for the whole column, so the parse is never a
    per-row mix of conventions.
    """
    out = pd.Series(pd.NaT, index=text.index, dtype="datetime64[ns]")
    iso = text.str.match(_ISO_RE)
    if iso.any():
        out[iso] = pd.to_datetime(text[iso], errors="coerce", format="ISO8601").astype("datetime64[ns]")
    rest = text[~iso]
    if rest.empty:
        return out
    best, best_n = None, -1
    for fmt in (_DAYFIRST_FORMATS if dayfirst else _MONTHFIRST_FORMATS):
        parsed = pd.to_datetime(rest, errors="coerce", format=fmt)
        n = int(parsed.notna().sum())
        if n > best_n:
            best, best_n = parsed, n
        if n == len(rest):
            break
    out[rest.index] = best.astype("datetime64[ns]")
    # leftovers written with month *names* (e.g. "5th March 2026") are unambiguous:
    # parse them flexibly. Purely numeric leftovers stay invalid (no mixing).
    left = out.index[out.isna()].intersection(rest.index)
    left = left[rest[left].str.contains(r"[A-Za-z]{3}", regex=True)]
    if len(left):
        flex = pd.to_datetime(rest[left], errors="coerce", dayfirst=dayfirst, format="mixed")
        out[left] = flex.astype("datetime64[ns]")
    return out


def parse_dates(values: pd.Series, order: DateOrder = "auto") -> tuple[pd.Series, str]:
    """Parse dates; returns (parsed series, the convention that was used).

    In ``auto`` mode both day-first and month-first are tried and the one that
    parses more values wins (ties go to day-first, the convention in Pakistan).
    ISO dates and Excel serial numbers are supported.
    """
    def attempt(dayfirst: bool) -> pd.Series:
        out = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
        is_dt = values.map(lambda v: isinstance(v, (pd.Timestamp, np.datetime64)) or hasattr(v, "year"))
        if is_dt.any():
            out[is_dt] = pd.to_datetime(values[is_dt], errors="coerce").astype("datetime64[ns]")
        rest = values[~is_dt]
        if not rest.empty:
            num = pd.to_numeric(rest, errors="coerce")
            serial = num.between(20000, 80000)
            if serial.any():
                out[serial[serial].index] = (pd.Timestamp("1899-12-30")
                                             + pd.to_timedelta(num[serial], unit="D")).astype("datetime64[ns]")
            text = rest[~serial].astype(str).str.strip()
            if not text.empty:
                out[text.index] = _parse_text_dates(text, dayfirst)
        return out.dt.normalize()

    if order == "dayfirst":
        return attempt(True), "day-first (DD/MM/YYYY)"
    if order == "monthfirst":
        return attempt(False), "month-first (MM/DD/YYYY)"
    d1, d2 = attempt(True), attempt(False)
    if d2.notna().sum() > d1.notna().sum():
        return d2, "month-first (MM/DD/YYYY)"
    return d1, "day-first (DD/MM/YYYY)"


def _clean_description(s: pd.Series) -> pd.Series:
    out = s.fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    return out.mask(out.isin(["", "nan", "None"]), "Unknown transaction")


def _map_type(v: object) -> str | None:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).strip().lower().rstrip(".")
    if s in INCOME_TYPE_WORDS:
        return "income"
    if s in EXPENSE_TYPE_WORDS:
        return "expense"
    return None


def _map_category(v: object) -> str | None:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).strip().lower()
    for cat in config.ALL_CATEGORIES:
        if s == cat.lower():
            return cat
    return None


# --------------------------------------------------------------------------
# Cleaning + validation
# --------------------------------------------------------------------------
@dataclass
class ImportResult:
    clean: pd.DataFrame
    rejected: pd.DataFrame
    report: dict = field(default_factory=dict)


def clean_transactions(
    raw: pd.DataFrame,
    mapping: ColumnMapping,
    amount_mode: AmountMode = "signed",
    date_order: DateOrder = "auto",
    drop_duplicates: bool = True,
    today: pd.Timestamp | None = None,
) -> ImportResult:
    """Validate and normalize raw rows using the column mapping."""
    if raw is None or raw.empty:
        raise ImportError_("No rows to import.")
    if not mapping.date:
        raise ImportError_("Select the column that contains the transaction date.")
    if amount_mode == "debit_credit":
        if not (mapping.debit or mapping.credit):
            raise ImportError_("Select a debit and/or credit column.")
    else:
        if not mapping.amount:
            raise ImportError_("Select the column that contains the amount.")
        if amount_mode == "type_column" and not mapping.type:
            raise ImportError_("Select the column that says whether a row is a debit or a credit.")
    for col in mapping.as_dict().values():
        if col is not None and col not in raw.columns:
            raise ImportError_(f"Mapped column '{col}' is not in the file.")

    today = (today or pd.Timestamp.today()).normalize()
    n_in = len(raw)
    out = pd.DataFrame(index=raw.index)
    out["date"], date_conv = parse_dates(raw[mapping.date], date_order)
    out["description"] = _clean_description(raw[mapping.description]) if mapping.description \
        else "Unknown transaction"
    reasons = pd.Series("", index=raw.index, dtype=object)

    if amount_mode == "debit_credit":
        debit = parse_amount(raw[mapping.debit]).abs() if mapping.debit else pd.Series(np.nan, index=raw.index)
        credit = parse_amount(raw[mapping.credit]).abs() if mapping.credit else pd.Series(np.nan, index=raw.index)
        debit, credit = debit.fillna(0.0), credit.fillna(0.0)
        both = (debit > 0) & (credit > 0)
        out["amount"] = np.where(debit > 0, debit, credit)
        out["type"] = np.where(debit > 0, "expense", "income")
        reasons[both] = "both debit and credit filled"
        out.loc[(debit == 0) & (credit == 0), "amount"] = np.nan
    else:
        signed = parse_amount(raw[mapping.amount])
        out["amount"] = signed.abs()
        if amount_mode == "signed":
            out["type"] = np.where(signed < 0, "expense", "income")
        elif amount_mode == "positive_expense":
            out["type"] = np.where(signed > 0, "expense", "income")
        elif amount_mode == "all_expense":
            out["type"] = "expense"
        else:  # type_column
            mapped = raw[mapping.type].map(_map_type)
            out["type"] = mapped
            reasons[mapped.isna() & (reasons == "")] = "unrecognized debit/credit type"

    out["category"] = raw[mapping.category].map(_map_category) if mapping.category else None

    reasons[out["date"].isna() & (reasons == "")] = "invalid or missing date"
    reasons[(out["date"] > today + pd.Timedelta(days=1)) & (reasons == "")] = "date is in the future"
    reasons[(out["date"] < pd.Timestamp("1990-01-01")) & (reasons == "")] = "date before 1990"
    reasons[out["amount"].isna() & (reasons == "")] = "invalid or missing amount"
    reasons[(out["amount"] == 0) & (reasons == "")] = "zero amount"

    bad = reasons != ""
    rejected = raw.loc[bad].copy()
    rejected.insert(0, "rejection_reason", reasons[bad])
    clean = out.loc[~bad].copy()
    clean["amount"] = clean["amount"].astype(float).round(2)

    dup_count = 0
    if drop_duplicates and not clean.empty:
        key = ["date", "description", "amount", "type"]
        dups = clean.duplicated(subset=key, keep="first")
        dup_count = int(dups.sum())
        clean = clean.loc[~dups]

    clean = clean.sort_values("date").reset_index(drop=True)
    report = {
        "rows_in_file": n_in,
        "rows_valid": len(clean),
        "rows_rejected": int(bad.sum()),
        "duplicates_removed": dup_count,
        "rejection_reasons": reasons[bad].value_counts().to_dict(),
        "date_convention": date_conv,
        "date_min": clean["date"].min() if not clean.empty else None,
        "date_max": clean["date"].max() if not clean.empty else None,
        "income_rows": int((clean["type"] == "income").sum()) if not clean.empty else 0,
        "expense_rows": int((clean["type"] == "expense").sum()) if not clean.empty else 0,
    }
    if clean.empty:
        raise ImportError_("No valid transactions remain after validation. "
                           "Check the column mapping and amount convention.")
    return ImportResult(clean=clean, rejected=rejected, report=report)
