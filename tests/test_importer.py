import io

import numpy as np
import pandas as pd
import pytest

from spendwise import importer
from spendwise.importer import ColumnMapping, ImportError_


class TestParseAmount:
    @pytest.mark.parametrize("raw, expected", [
        ("1,234.50", 1234.50),
        ("Rs. 2,500", 2500.0),
        ("PKR 999", 999.0),
        ("-1,000", -1000.0),
        ("(750.25)", -750.25),
        ("500-", -500.0),
        ("1,200 DR", -1200.0),
        ("1,200 CR", 1200.0),
        (42, 42.0),
        (3.5, 3.5),
    ])
    def test_valid(self, raw, expected):
        assert importer.parse_amount(pd.Series([raw])).iloc[0] == pytest.approx(expected)

    @pytest.mark.parametrize("raw", ["", "abc", "-", None, np.nan, "12abc", "1.2.3"])
    def test_invalid_is_nan(self, raw):
        assert np.isnan(importer.parse_amount(pd.Series([raw], dtype=object)).iloc[0])


class TestParseDates:
    def test_dayfirst_auto(self):
        s = pd.Series(["13/01/2026", "02/03/2026"])
        parsed, conv = importer.parse_dates(s, "auto")
        assert parsed.iloc[0] == pd.Timestamp("2026-01-13")
        assert parsed.iloc[1] == pd.Timestamp("2026-03-02")   # ambiguous → day-first
        assert conv.startswith("day-first")

    def test_monthfirst_auto_detected(self):
        s = pd.Series(["01/13/2026", "12/25/2025"])
        parsed, conv = importer.parse_dates(s, "auto")
        assert parsed.iloc[0] == pd.Timestamp("2026-01-13")
        assert conv.startswith("month-first")

    def test_iso_and_excel_serial(self):
        s = pd.Series(["2026-05-04", 46000], dtype=object)
        parsed, _ = importer.parse_dates(s)
        assert parsed.iloc[0] == pd.Timestamp("2026-05-04")
        assert parsed.iloc[1] == pd.Timestamp("1899-12-30") + pd.Timedelta(days=46000)

    def test_invalid_is_nat(self):
        parsed, _ = importer.parse_dates(pd.Series(["not a date"]))
        assert parsed.isna().all()


class TestReadAndMap:
    def test_csv_with_preamble_and_debit_credit(self):
        csv = ("Account statement,,,\nAccount: ****1234,,,\n,,,\n"
               "Txn Date,Narration,Withdrawal,Deposit\n"
               "01/02/2026,FOODPANDA ORDER,\"1,250\",\n"
               "03/02/2026,SALARY,,\"200,000\"\n")
        raw = importer.read_file("stmt.csv", csv.encode())
        assert list(raw.columns) == ["Txn Date", "Narration", "Withdrawal", "Deposit"]
        m = importer.suggest_mapping(raw)
        assert (m.date, m.description, m.debit, m.credit) == ("Txn Date", "Narration", "Withdrawal", "Deposit")
        assert importer.suggest_amount_mode(m) == "debit_credit"
        res = importer.clean_transactions(raw, m, "debit_credit", today=pd.Timestamp("2026-12-01"))
        assert res.clean["type"].tolist() == ["expense", "income"]
        assert res.clean["amount"].tolist() == [1250.0, 200000.0]

    def test_xlsx_roundtrip(self):
        df = pd.DataFrame({"Date": ["2026-01-05", "2026-01-06"], "Description": ["Careem", "Salary"],
                           "Amount": [-500, 100000]})
        buf = io.BytesIO()
        df.to_excel(buf, index=False)
        raw = importer.read_file("s.xlsx", buf.getvalue())
        m = importer.suggest_mapping(raw)
        res = importer.clean_transactions(raw, m, "signed", today=pd.Timestamp("2026-12-01"))
        assert len(res.clean) == 2
        assert res.clean.loc[0, "type"] == "expense"

    def test_unsupported_and_empty(self):
        with pytest.raises(ImportError_):
            importer.read_file("x.pdf", b"%PDF")
        with pytest.raises(ImportError_):
            importer.read_file("x.csv", b"")
        with pytest.raises(ImportError_):
            importer.read_file("x.xls", b"abc")


class TestClean:
    def raw(self):
        return pd.DataFrame({
            "Date": ["01/01/2026", "02/01/2026", "bad", "03/01/2026", "05/01/2099", "04/01/2026", "04/01/2026"],
            "Desc": ["KFC", None, "X", "Shell", "Future", "Daraz", "Daraz"],
            "Amount": ["-1,000", "-200", "-5", "0", "-10", "-3000", "-3000"],
        })

    def test_validation_and_duplicates(self):
        m = ColumnMapping(date="Date", description="Desc", amount="Amount")
        res = importer.clean_transactions(self.raw(), m, "signed", today=pd.Timestamp("2026-06-01"))
        r = res.report
        assert r["rows_in_file"] == 7
        assert r["rows_rejected"] == 3      # bad date, zero amount, future date
        assert r["duplicates_removed"] == 1
        assert r["rows_valid"] == 3
        assert set(r["rejection_reasons"]) == {"invalid or missing date", "zero amount", "date is in the future"}
        assert "Unknown transaction" in res.clean["description"].tolist()
        assert (res.clean["amount"] > 0).all()

    def test_keep_duplicates_option(self):
        m = ColumnMapping(date="Date", description="Desc", amount="Amount")
        res = importer.clean_transactions(self.raw(), m, "signed", drop_duplicates=False,
                                          today=pd.Timestamp("2026-06-01"))
        assert res.report["duplicates_removed"] == 0 and res.report["rows_valid"] == 4

    def test_type_column_mode(self):
        raw = pd.DataFrame({"Date": ["2026-01-01", "2026-01-02", "2026-01-03"], "Details": ["a", "b", "c"],
                            "Amt": ["100", "200", "300"], "Dr/Cr": ["DR", "CR", "??"]})
        m = ColumnMapping(date="Date", description="Details", amount="Amt", type="Dr/Cr")
        res = importer.clean_transactions(raw, m, "type_column", today=pd.Timestamp("2026-06-01"))
        assert res.clean["type"].tolist() == ["expense", "income"]
        assert res.report["rejection_reasons"] == {"unrecognized debit/credit type": 1}

    def test_missing_mapping_raises(self):
        with pytest.raises(ImportError_):
            importer.clean_transactions(self.raw(), ColumnMapping(description="Desc", amount="Amount"))
        with pytest.raises(ImportError_):
            importer.clean_transactions(self.raw(), ColumnMapping(date="Date"), "signed")

    def test_all_invalid_raises(self):
        raw = pd.DataFrame({"Date": ["x", "y"], "Amount": ["1", "2"]})
        with pytest.raises(ImportError_):
            importer.clean_transactions(raw, ColumnMapping(date="Date", amount="Amount"))


class TestDateRegressions:
    def test_iso_never_swapped_under_dayfirst(self):
        parsed, _ = importer.parse_dates(pd.Series(["2026-05-04", "2026-12-01"]), "dayfirst")
        assert parsed.tolist() == [pd.Timestamp("2026-05-04"), pd.Timestamp("2026-12-01")]

    def test_consistent_convention_per_column(self):
        # forcing day-first must not silently read "01/13/2026" as 13 Jan (no per-row fallback)
        parsed, _ = importer.parse_dates(pd.Series(["01/13/2026", "05/02/2026"]), "dayfirst")
        assert pd.isna(parsed.iloc[0])
        assert parsed.iloc[1] == pd.Timestamp("2026-02-05")

    def test_textual_month(self):
        parsed, _ = importer.parse_dates(pd.Series(["13-Jan-2026", "02-Mar-2026"]))
        assert parsed.tolist() == [pd.Timestamp("2026-01-13"), pd.Timestamp("2026-03-02")]
