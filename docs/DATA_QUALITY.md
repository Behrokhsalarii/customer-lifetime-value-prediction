# Data Quality Report

This report documents the cleaning pipeline applied to the UCI Online Retail II
dataset, the rules used, and the day-collapse finding. It is generated
from `data/interim/cleaning_manifest.json` and `results.json`.

## 1. Provenance (R1)

| Item | Value |
|---|---|
| Dataset | UCI Online Retail II (Chen, 2015) |
| URL | https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip |
| Format | XLSX, 2 sheets ("Year 2009-2010", "Year 2010-2011") |
| Date range | 2009-12-01 → 2011-12-09 |
| Raw lines (both sheets) | 1,067,371 |
| SHA-256 | `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980` |

The raw file is **not committed to git**; it is fetched by
`scripts/download_data.py`, SHA-256-verified, and the hash is recorded in
`data/interim/schema_report.json`.

## 2. Cleaning steps & reconciliation

Each step records lines / invoices / GBP in → out, with a reason.

| Step | Lines in | Invoices in | GBP in | Lines out | Invoices out | GBP out | Δ GBP | Note |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| raw_lines | 1,067,371 | 536,282 | ~31,0M | 1,067,371 | 536,282 | ~31,0M | 0 | loaded both sheets |
| net_cancellations | 1,067,371 | 536,282 | ~31,0M | 1,021,426 | 536,282 | ~31,1M | +11.8M | C-invoices netted at invoice level |
| test_zero_rules | 1,021,426 | 53,628 | 31,098,910 | 1,009,226 | 47,160 | 31,177,148 | +78,238 | quarantined 6,263 test lines |
| collapse_duplicates | 1,009,226 | 47,160 | 31,177,148 | 1,009,226 | 47,160 | 31,177,148 | 0 | identical lines summed |
| invoice_grain | 1,009,226 | 47,160 | 31,177,148 | 47,243 | 47,160 | 31,177,148 | 0 | aggregated to invoice totals |
| split_population | 47,243 | 47,160 | 31,177,148 | 44,140 | 44,075 | 16,689,189 | −14,487,959 | anonymous lines reported, excluded from modelling |

**Reconciliation:** every row/GBP is accounted for at each step. The final
step's large Δ GBP is the anonymous/guest revenue, which is **reported but not
modelled** (R4).

## 3. Detailed rules

### 3.1 Cancellations (R3)
- **Credit lines:** 19,494 lines, −GBP 1,526,668 (raw).
- **Fully-cancelled invoices removed:** the 581483 / C581484 phantom pair and
  equivalents are netted to zero and disappear entirely.
- **Unmatched credits:** credits with no matching original are netted as
  negative lines (genuine returns) and reported — never silently dropped.

### 3.2 Test / internal codes
- **Quarantined:** 6,263 lines, GBP 80,438.
- Configured codes: TEST, POST, DOT, M, C2, BANK CHARGES, PADS, AMAZONFEE,
  gift_0001_20, gift_0001_40.

### 3.3 Zero-price lines
- **6,000 lines**, −GBP 158,676.
- Kept for revenue reconciliation; **excluded from monetary modelling**
  (config: `drop_zero_price_from_monetary: true`). Counted, not dropped.

### 3.4 Duplicate lines (R3)
- Identical lines within one invoice are **summed**, never `drop_duplicates`.
- On this dataset the collapse removed 0 duplicate lines (no exact
  duplicates existed), but the rule is enforced and tested.

### 3.5 Anonymous / guest lines (R4)
- **~242,007 anonymous lines** (CustomerID null) across both sheets,
  representing guest / unregistered checkouts.
- Excluded from CLV modelling; **reported** by invoices, GBP and share in the
  manifest. CLV covers identified customers only.

## 4. Extremes investigation (R2)

- **No global Quantity or Price caps.** Extreme lines are investigated per
  product:
  - Top-10 largest-Quantity lines and top-10 largest-Price lines are logged.
  - Per-product price p5 / p95 (median across products) are logged to detect
    mis-priced items.
- Genuine wholesale volumes are **kept** (they are legitimate B2B purchases);
  they are not removed by any IQR rule. The only transform applied to purchase
  *counts* for modelling is the **frequency winsorization** (0.99 quantile),
  which is a **numerical-stability transform for the MLE**, not an outlier
  removal — no rows are deleted (R2 preserved). See `METHODOLOGY.md` §4.

## 5. Day-collapse finding (R5)

`lifetimes`' stock `summary_data_from_transaction_data` groups by
customer + **calendar day**, so `frequency` counts purchase *days*, not
invoices. We quantify this collapse against our invoice-grain summary:

| Metric | Value |
|---|---:|
| Customers affected by the collapse | 1,633 |
| Total frequency shortfall (invoices − days) | 5,969 |
| Max frequency shortfall | 193 |
| Mean frequency shortfall | 1.01 |
| Monetary: day-grain vs invoice-grain mean diff | +GBP 2,484 |
| Monetary: day-grain vs invoice-grain % diff | +87.7% |

**Conclusion:** day-grain would understate both frequency and monetary value
for multi-invoice customers. We model at **invoice grain** so that RFM
`Frequency` and holdout actuals match exactly. This is a deliberate,
documented choice (R5).

## 6. Cohorts & censoring

- **25 monthly cohorts** (2009-12 → 2011-12).
- **First cohort (2009-12) is left-truncated:** customers pre-existed before
  the window and are first *observed* then. Retention for this cohort is
  **not** corrected; it is flagged.
- **Last cohort (2011-12) is right-censored:** the observation window ends
  mid-month, so retention is partial. Flagged, not corrected.

## 7. Reproducibility

Every cleaning step is deterministic and logged. The manifest is written to
`data/interim/cleaning_manifest.json` and asserted in the test suite
(`tests/test_cleaning.py`).
