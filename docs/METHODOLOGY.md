# Methodology

This document states every modelling decision, the unit conventions, and the
justification for each, so the results are auditable and reproducible.

## 1. Problem framing

**Goal:** estimate each identified customer's expected future economic value
(revenue and profit) over a 180-day and 365-day horizon, and rank customers
for retention / CRM decisions.

**Why probabilistic CLV (BG/NBD + Gamma-Gamma):** the classic probabilistic
segmentation model (Schmittlein, Morrison & Colombo 1987; Fader, Hardie &
Lee 2005) jointly models (a) the timing/frequency of future purchases and
(b) the spend per purchase, and yields a per-customer expected value with
natural uncertainty quantification. It is the standard, well-cited method for
transactional CLV and is appropriate for sparse, irregular purchase data like
retail transactions.

## 2. Data & units

- **Source:** UCI Online Retail II (Chen, 2015). Two Excel sheets
  ("Year 2009-2010", "Year 2010-2011"), concatenated into one line-level
  frame. One row = one StockCode on one Invoice (a **transaction line**).
- **Grain choices (stated explicitly):**
  - A **transaction** = an **invoice** (R5), not a calendar day. `Frequency`
    (RFM and BG/NBD) = number of distinct invoices. This matches holdout
    actuals exactly. `lifetimes`' stock `summary_data_from_transaction_data`
    groups by customer+day, which counts purchase *days*; that collapse is
    quantified in `DATA_QUALITY.md` and not used for modelling.
  - **Recency** = whole days since the last invoice to the **snapshot**
    (snapshot = `max(InvoiceDate) + 1 day`).
  - **Monetary** = sum of invoice totals (GBP) over the observation window.
  - **T** (BG/NBD observation window) = whole days since the first invoice
    to the snapshot.
- **Currency:** GBP (the dataset's native currency). The method is
  currency-agnostic; for US / Arabic deployments the same code applies with the
  local currency and the local discount/margin assumptions.

## 3. Cleaning policy (R2–R5)

- **No global Quantity/Price caps (R2).** Extreme lines are investigated per
  product (top-quantity, top-price, per-product price spread) and kept unless
  a specific, logged rule applies. Genuine wholesale volumes are legitimate.
- **Cancellations netted at invoice level (R3).** "C"-prefixed credit invoices
  are matched to their original invoice number (`C581484 → 581483`) and netted
  per (invoice, stockcode, description). Fully-cancelled invoices vanish
  entirely. Unmatched credits are kept as negative net lines (genuine returns)
  and reported.
- **Test/internal codes quarantined (counted).** A configured list of
  test/internal StockCodes (TEST, POST, DOT, M, C2, BANK CHARGES, PADS,
  AMAZONFEE, gift_*) is removed from modelling and counted in the manifest.
- **Zero-price lines** are kept for revenue reconciliation but excluded from
  monetary modelling (counted).
- **Identical lines within an invoice are summed, never drop_duplicates (R3).**
- **Anonymous (no CustomerID) lines** are excluded from modelling but reported
  by lines, invoices, GBP and share (R4).

## 4. BG/NBD fit

- **Population:** all identified customers, **including one-timers**
  (`frequency = 0`). For `frequency = 0` customers `recency` is forced to 0
  per the BG/NBD data requirement (no purchase → no recency anchor).
- **Frequency winsorization (numerical stability):** the MLE has no closed
  form and scipy's optimizer diverges on very heavy purchase counts (B2B/
  wholesale customers with 100+ invoices in 2 years). Frequency is capped at
  the 0.99 quantile before fitting. **This is a numerical-stability
  transform, not an outlier-removal rule** — no rows are deleted and no IQR
  caps are applied (R2 is preserved). The cap value and the number of
  affected customers are logged in the fit result. For temporal-validation
  origins (smaller windows), the cap quantile is swept (0.99 → 0.80) and the
  first converged configuration is used; the chosen cap is reused for
  prediction so the fitted likelihood and predictions are consistent.
- **Penalizer sweep (R9):** penalizers `{0, 0.001, 0.01, 0.1}` are tried;
  every fit logs convergence status, parameters and log-likelihood. The chosen
  value is the **max log-likelihood among converged fits, tie-broken to the
  lower penalizer**. A `ConvergenceError` is caught, retried under the sweep,
  and reported — never silently shipped.

## 5. Gamma-Gamma fit

- **Population:** **repeaters only** (`frequency > 0` **and**
  `monetary_value > 0`). GG requires strictly-positive spend; repeaters with
  net-negative or zero spend are excluded from the fit and counted.
- **Spend shrinkage for one-timers / non-positive repeaters (R6):** their GG
  posterior is undefined, so expected spend is **shrunk to the repeater
  population prior mean**. This is deliberately conservative.

## 6. Validation design (R7, R8)

- **Rolling origins, not a random split.** Origins: holdout ending at the
  snapshot (day 0), and 180d and 360d back. Each origin defines a
  **calibration window** (≥ 365 days) and a **holdout window** forward to the
  snapshot.
- **Timing correctness:** at each origin, the calibration summary is measured
  **as of the origin** (not the global snapshot), and each holdout customer's
  stats come from their **calibration history** as of the origin. The actual
  is the count of invoices placed **during** the holdout. (Measuring T to the
  global snapshot would let the holdout leak into T and inflate predictions.)
- **Metrics:** aggregate predicted-vs-actual ratio, per-customer MAE / RMSE /
  bias / correlation, calibration table by calibration-frequency band, and a
  global-mean baseline. New customers appearing only in the holdout are
  counted (new-customer share), not silently dropped.
- **GG spend validation (R8):** GG is fit on calibration repeaters; holdout
  invoice-level average spend is predicted and compared to a per-customer
  historical-average baseline and a global-mean baseline.
- **Dependence diagnostic:** frequency–spend Pearson and Spearman
  correlations are computed to check GG's independence assumption.

## 7. CLV computation (R10)

For horizon `H` (180 or 365 **real days**) and monthly chunk `t`:

```
CLV = Σ_t  E[purchases in chunk t] · E[spend per transaction] · margin
       / (1 + r_monthly)^t
```

- `E[purchases]` = BG/NBD conditional expected-purchases curve (30-day chunks).
- `E[spend]` = GG conditional expectation (with the one-timer shrinkage).
- **revenue-CLV** = margin 1.0; **profit-CLV** = margins 0% / 20% / 40%.
- **Discounting** = monthly-compounded. `r_monthly = (1 + r_annual)^(1/12) − 1`.
  Base case 6% annual; sensitivity over 0%, 3%, 6%, 12%.
- Horizons are labelled in **real days** (365 ≠ 360-days-as-12-months).

## 8. Segmentation (R11)

- **RFM:** Frequency (distinct invoices), Recency (days to snapshot),
  Monetary (sum of invoice totals). Scores are **tie-safe**: bins are computed
  on *unique* quantile thresholds so customers with identical behaviour share
  a score (no `rank(method='first')` tie-splitting).
- **CLV tiers:** by **value thresholds** (editable in config: 0 / 100 / 500 /
  2000 GBP revenue-CLV 365d), **not forced quartiles**.
- **RFM × CLV cross-tab** maps behaviour segments to value tiers.
- Each tier gets a prescribed action and a max-CAC guardrail (% of
  profit-CLV).

## 9. Reproducibility & uncertainty

- **Deterministic:** `random_state: 42`; the pipeline is fully reproducible.
- **Provenance:** raw-file SHA-256 recorded in `schema_report.json` and
  `results.json`.
- **Uncertainty:** BG/NBD and GG provide a probabilistic model; the
  per-customer `prob_alive` is derived from the BG/NBD posterior. Validation
  metrics (aggregate ratio, MAE, bias, correlation) quantify out-of-sample
  accuracy. Limitations are stated in `MODEL_CARD.md`.
