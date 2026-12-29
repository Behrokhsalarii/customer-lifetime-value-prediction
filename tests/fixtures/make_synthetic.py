"""Generate a SYNTHETIC online-retail-like dataset for unit tests / CI.

This module is SYNTHETIC ONLY. It produces a small, deterministic (seeded)
transactional dataset with the same schema as the UCI Online Retail II
dataset so the data-cleaning, feature, summary, model and CLV modules can be
tested end-to-end without downloading the 45 MB real file.

The synthetic data is labelled SYNTHETIC everywhere it is used (tests print a
banner and the CI workflow logs it). It is NEVER used to produce project
results or to claim real-data performance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# SYNTHETIC DATA — deterministic, seeded. NOT real transactions.
SEED = 42
N_CUSTOMERS = 400
N_DAYS = 540


def make_synthetic_invoices(seed: int = SEED) -> pd.DataFrame:
    """Return a synthetic invoice-level DataFrame with the UCI schema.

    Columns: InvoiceDate, Invoice, StockCode, Description, Quantity, Price,
    Customer ID, Country.
    A fraction of lines are anonymous (Customer ID = NaN) and a few
    cancellation ('C') invoices exist, so the cleaning rules are exercised.
    """
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2009-12-01")
    customers = [f"C{int(c):05d}" for c in rng.integers(1, 99999, N_CUSTOMERS)]
    countries = ["United Kingdom", "France", "Germany", "Netherlands"]
    stock_codes = [f"SKU{int(i):03d}" for i in range(1, 25)]

    rows = []
    inv_counter = 500000
    for cust in customers:
        # each customer has a latent purchase rate (Poisson)
        rate = rng.uniform(0.2, 4.0)
        n_invoices = rng.poisson(rate * N_DAYS / 365.0)
        for _ in range(n_invoices):
            day = int(rng.integers(0, N_DAYS))
            n_lines = int(rng.integers(1, 5))
            for _ in range(n_lines):
                inv_counter += 1
                qty = int(rng.integers(1, 10))
                price = float(rng.uniform(1.0, 50.0))
                rows.append({
                    "InvoiceDate": start + pd.Timedelta(days=day),
                    "Invoice": f"{inv_counter}",
                    "StockCode": stock_codes[int(rng.integers(0, len(stock_codes)))],
                    "Description": "synthetic product",
                    "Quantity": qty,
                    "Price": round(price, 2),
                    "Customer ID": float(int(cust[1:])),
                    "Country": countries[int(rng.integers(0, len(countries)))],
                })
    df = pd.DataFrame(rows)

    # Add a couple of cancellation invoices to exercise netting (R3).
    cancel_src = df.sample(20, random_state=seed).copy()
    cancel_src["Invoice"] = ("C" + cancel_src["Invoice"].astype(str))
    cancel_src["Quantity"] = -cancel_src["Quantity"]
    cancel_src["Price"] = -cancel_src["Price"]

    # Add some anonymous (guest) lines to exercise R4 reporting.
    anon = df.sample(30, random_state=seed).copy()
    anon["Customer ID"] = np.nan

    out = pd.concat([df, cancel_src, anon], ignore_index=True)
    out = out.sort_values("InvoiceDate").reset_index(drop=True)
    return out


def save_synthetic(path: str, seed: int = SEED) -> str:
    """Write the synthetic dataset to an .xlsx (2 sheets) and return path."""
    df = make_synthetic_invoices(seed)
    # mimic the real file: two sheets
    half = len(df) // 2
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        df.iloc[:half].to_excel(w, sheet_name="Year 2009-2010", index=False)
        df.iloc[half:].to_excel(w, sheet_name="Year 2010-2011", index=False)
    return path


if __name__ == "__main__":
    p = save_synthetic("tests/fixtures/synthetic_online_retail.xlsx")
    print(f"SYNTHETIC dataset written to {p}")
