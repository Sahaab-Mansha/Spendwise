"""Synthetic Pakistani transaction dataset (clearly labelled as synthetic).

Generates 12 months of realistic-looking income and expenses for a salaried
professional in Karachi: food delivery, groceries, ride-hailing, fuel,
seasonal electricity/gas bills, Eid shopping, subscriptions, family support,
plus a handful of deliberately injected unusual transactions.

No real person, account or bank is represented.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

# (description template, low, high) – "{ref}" is replaced by a random reference
FOOD = [("POS {ref} FOODPANDA KARACHI", 850, 3400), ("KFC DHA PHASE 6 {ref}", 1400, 3300),
        ("CHEEZIOUS NORTH NAZIMABAD", 1800, 3600), ("SAVOUR FOODS BLUE AREA", 650, 1500),
        ("GLORIA JEANS COFFEE {ref}", 700, 1600), ("STUDENT BIRYANI SADDAR", 450, 1200),
        ("KABABJEES BAHADURABAD", 2200, 5200), ("MCDONALDS TARIQ RD {ref}", 1100, 2800),
        ("CHAAYE KHANA CAFE", 900, 2400), ("BUNDU KHAN BBQ", 2500, 5500)]
GROCERY = [("IMTIAZ SUPER MARKET {ref}", 5500, 14500), ("CARREFOUR OCEAN MALL", 6000, 16000),
           ("AL-FATAH STORES", 3500, 9000), ("NAHEED SUPERMARKET", 4000, 11000),
           ("CHASE UP CLIFTON", 3000, 8500), ("PANDAMART ORDER {ref}", 1200, 4200),
           ("MILK SHOP GULSHAN", 900, 1800)]
TRANSPORT = [("CAREEM RIDE {ref}", 320, 1500), ("INDRIVE TRIP {ref}", 280, 1100),
             ("BYKEA {ref}", 150, 450), ("YANGO RIDE {ref}", 300, 1200)]
FUEL = [("PSO FUEL STATION {ref}", 4000, 8500), ("SHELL SELECT KHAYABAN", 3500, 8000),
        ("TOTAL PARCO SHAHRAH E FAISAL", 3800, 7800)]
SHOPPING = [("DARAZ.PK ORDER {ref}", 1500, 9000), ("KHAADI DOLMEN MALL", 3500, 12000),
            ("OUTFITTERS LUCKY ONE", 2800, 9500), ("SAPPHIRE ONLINE {ref}", 4000, 13000),
            ("BATA SHOES TARIQ ROAD", 2500, 7000), ("J. JUNAID JAMSHED", 3000, 11000)]
ENTERTAINMENT = [("CINEPAX OCEAN MALL", 1800, 3800), ("NUEPLEX CINEMAS DHA", 1600, 3400),
                 ("STEAM GAMES {ref}", 1500, 5500), ("BOWLING ARENA DOLMEN", 1500, 4000)]
HEALTH = [("D. WATSON PHARMACY", 800, 4500), ("CHUGHTAI LAB {ref}", 2500, 6500),
          ("SERVAID PHARMACY", 600, 3200), ("DR. SAMEER CLINIC", 2000, 4000)]
EDU_OCCASIONAL = [("UDEMY ONLINE COURSE", 2300, 4200), ("LIBERTY BOOKS", 1500, 5500),
                  ("COURSERA PLUS", 9000, 9000)]

NOISY = [("FOODPNDA PK {ref}", 900, 3000), ("IMTZ SUPERMKT {ref}", 5000, 12000),
         ("CRM RIDE HAILING {ref}", 350, 1200), ("K ELEC BILL PMT", 1500, 3000),
         ("CHEEZIOS PIZZA", 1800, 3400), ("DARAZ PK MARKETPLACE", 1500, 6000),
         ("NUPLEX CINEMA", 1600, 3000), ("WATSON PHARMACY", 700, 2500)]

SUBSCRIPTIONS = [("NETFLIX.COM", 1100, 1), ("SPOTIFY PK", 349, 3), ("YOUTUBE PREMIUM GOOGLE", 479, 5),
                 ("ICLOUD STORAGE APPLE.COM", 250, 9), ("CHATGPT PLUS OPENAI", 5600, 12),
                 ("GOOGLE ONE STORAGE", 400, 16)]

# Month numbers (1-12) for seasonality
SUMMER = {5, 6, 7, 8, 9}
WINTER = {12, 1, 2}
EID_MONTHS = {3, 5}   # Eid ul-Fitr ~ March 2026, Eid ul-Adha ~ May 2026


def default_end_date(today: pd.Timestamp | None = None) -> pd.Timestamp:
    """Last day of the previous complete month."""
    today = (today or pd.Timestamp.today()).normalize()
    return today.replace(day=1) - pd.Timedelta(days=1)


def generate_synthetic(months: int = 12, seed: int = 7, end_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Return a DataFrame with columns date, description, amount, type.

    ``df.attrs['injected_anomalies']`` lists the descriptions of injected
    unusual transactions (used by tests to verify the anomaly detector).
    """
    rng = np.random.default_rng(seed)
    end = pd.Timestamp(end_date) if end_date is not None else default_end_date()
    start = (end.to_period("M") - (months - 1)).to_timestamp()
    rows: list[tuple] = []

    def ref() -> str:
        return str(rng.integers(1000, 9999))

    def add(date, desc, amount, typ="expense"):
        rows.append((pd.Timestamp(date).normalize(), desc.replace("{ref}", ref()), round(float(amount), 0), typ))

    def rand_day(month_start, lo=1, hi=None):
        dim = month_start.days_in_month
        hi = min(hi or dim, dim)
        return month_start + pd.Timedelta(days=int(rng.integers(lo, hi + 1)) - 1)

    def pick(options, scale=1.0):
        desc, lo, hi = options[rng.integers(len(options))]
        return desc, rng.uniform(lo, hi) * scale

    period_months = pd.period_range(start, end, freq="M")
    for i, p in enumerate(period_months):
        ms = p.to_timestamp()
        mo = p.month
        infl = 1 + 0.013 * i  # gradual price inflation / lifestyle creep

        # ---------------- income
        salary = 285_000 if i < 7 else 312_000
        add(ms + pd.Timedelta(days=int(rng.integers(0, 2))), "SALARY CREDIT TECHVISTA SOLUTIONS PVT LTD",
            salary, "income")
        if rng.random() < 0.55:
            add(rand_day(ms, 8, 25), "PAYONEER TRANSFER UPWORK FREELANCE", rng.uniform(28_000, 85_000), "income")
        add(ms + pd.Timedelta(days=p.days_in_month - 1), "PROFIT ON SAVINGS ACCOUNT", rng.uniform(1100, 2300),
            "income")

        # ---------------- fixed monthly expenses
        add(ms + pd.Timedelta(days=2), "IBFT TO AMMI FAMILY SUPPORT", 15_000)
        add(rand_day(ms, 5, 10), "BEACONHOUSE SCHOOL FEE - SIBLING", 12_500 if i < 8 else 13_800)
        add(rand_day(ms, 3, 8), "STORMFIBER INTERNET BILL", 4_999)
        add(rand_day(ms, 10, 14), "JAZZ POSTPAID BILL", rng.uniform(1500, 2300))
        ke = rng.uniform(15_000, 28_000) if mo in SUMMER else rng.uniform(6_000, 9_500)
        add(rand_day(ms, 12, 18), "K-ELECTRIC BILL PAYMENT", ke)
        gas = rng.uniform(4_500, 9_000) if mo in WINTER else rng.uniform(900, 1_800)
        add(rand_day(ms, 14, 20), "SSGC SUI GAS BILL", gas)
        for desc, price, day in SUBSCRIPTIONS:
            if desc == "NETFLIX.COM" and i >= 6:
                price = 1_450  # price increase mid-year
            add(ms + pd.Timedelta(days=day - 1), desc, price)

        # ---------------- variable spending
        for _ in range(rng.integers(16, 26)):
            d, a = pick(FOOD, infl)
            add(rand_day(ms), d, a)
        for _ in range(rng.integers(5, 8)):
            d, a = pick(GROCERY, infl)
            add(rand_day(ms), d, a)
        for _ in range(rng.integers(10, 18)):
            d, a = pick(TRANSPORT, infl)
            add(rand_day(ms), d, a)
        for _ in range(rng.integers(2, 4)):
            d, a = pick(FUEL, infl)
            add(rand_day(ms), d, a)
        for _ in range(rng.integers(1, 4)):
            d, a = pick(SHOPPING, infl)
            add(rand_day(ms), d, a)
        if mo in EID_MONTHS:  # Eid shopping
            for _ in range(rng.integers(3, 6)):
                d, a = pick(SHOPPING, 1.6)
                add(rand_day(ms, 1, 20), d, a)
        for _ in range(rng.integers(1, 4)):
            d, a = pick(ENTERTAINMENT, infl)
            add(rand_day(ms), d, a)
        for _ in range(rng.integers(0, 3)):
            d, a = pick(HEALTH)
            add(rand_day(ms), d, a)
        if rng.random() < 0.4:
            d, a = pick(EDU_OCCASIONAL)
            add(rand_day(ms), d, a)
        if rng.random() < 0.7:
            add(rand_day(ms), "ATM CASH WITHDRAWAL {ref}", rng.choice([5_000, 10_000]))
        # Truncated / misspelled merchant names as they appear on real statements:
        # no keyword rule matches these, so the ML model has to classify them.
        for _ in range(rng.integers(2, 5)):
            d, a = pick(NOISY, infl)
            add(rand_day(ms), d, a)
        if rng.random() < 0.3:
            add(rand_day(ms), "EDHI FOUNDATION DONATION", rng.choice([2_000, 5_000]))

    # ---------------- injected unusual transactions
    def month(k):  # k-th month from the start, clipped to the range
        return period_months[min(k, len(period_months) - 1)].to_timestamp()

    injected = [
        (month(4) + pd.Timedelta(days=17), "SHAUKAT KHANUM HOSPITAL INPATIENT", 48_000),
        (month(6) + pd.Timedelta(days=13), "CAREEM RIDE INTERCITY {ref}", 14_800),
        (month(7) + pd.Timedelta(days=21), "UNRECOGNIZED MERCHANT XJ-PAY 8812", 37_250),
        (month(8) + pd.Timedelta(days=8), "INTL POS AMAZON MKTPLACE US", 68_500),
        (month(9), "NETFLIX.COM", 1_450),                              # duplicate charge
        (month(10) + pd.Timedelta(days=25), "FOODPANDA ORDER {ref} CORPORATE", 21_400),
        (month(11) + pd.Timedelta(days=11), "ATM CASH WITHDRAWAL UNKNOWN BRANCH", 95_000),
    ]
    for d, desc, amt in injected:
        add(d, desc, amt)

    df = pd.DataFrame(rows, columns=["date", "description", "amount", "type"])
    df = df[df["date"] <= end].sort_values("date", kind="stable").reset_index(drop=True)
    df.attrs["injected_anomalies"] = [d.replace(" {ref}", "") for _, d, _ in injected]
    df.attrs["source"] = config.SYNTHETIC_SOURCE
    return df


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Bank-statement-style CSV (signed amounts, DD/MM/YYYY dates)."""
    out = pd.DataFrame({
        "Transaction Date": df["date"].dt.strftime("%d/%m/%Y"),
        "Description": df["description"],
        "Amount (PKR)": np.where(df["type"] == "expense", -df["amount"], df["amount"]),
    })
    return out.to_csv(index=False).encode("utf-8")
