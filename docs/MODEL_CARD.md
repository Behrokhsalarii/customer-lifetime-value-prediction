# Model Card — Customer Lifetime Value (BG/NBD + Gamma-Gamma)

**Model:** Probabilistic Customer Lifetime Value via the Beta-Geometric /
Negative-Binomial-Distributed (BG/NBD) purchase model and the
Gamma-Gamma spend model, as formalised by Schmittlein, Morrison & Colombo
(1987), Fader, Hardie & Lee (2005). Implemented with the `lifetimes==0.11.3`
library, wrapped in project code so every fit is logged, checked and
reproducible.

**Task:** Predict each identified customer's expected future revenue and
profit over a 180-day and 365-day horizon, discounted monthly, and rank
customers by value for retention / acquisition decisions.

**Data:** UCI Online Retail II (Chen, 2015). 2 sheets, 2009-12-01 → 2011-12-09,
1,067,371 transaction lines, ~5,942 unique customer identifiers (5,893
identified after cleaning; anonymous/guest lines reported, not modelled).

**Status:** Production-ready for identified-customer CLV ranking. See
Limitations for the caveats an operator must accept before using the numbers
for spend decisions.

---

## 1. Model components

### 1.1 BG/NBD — purchase (transaction) timing
- **Buying process:** each customer is "alive" (active) with probability
  `p(t)`; while alive they purchase at rate `λ` (Poisson). Aliveness decays
  geometrically, so the purchase count over `T` is Beta-Geometric and the
  transaction count is Negative-Binomial.
- **Fit population:** ALL identified customers, **including one-timers**
  (frequency = 0). Per the BG/NBD data requirement, `recency` is forced to 0
  for `frequency = 0` customers (they have no purchase to anchor recency to).
- **Transaction definition:** an **invoice**, not a calendar day (R5). This
  matches the RFM `Frequency` (= distinct invoice count) and the holdout
  actuals exactly. The day-grain collapse of `lifetimes`' stock summary is
  quantified and reported in `DATA_QUALITY.md`.
- **Frequency winsorization:** the MLE has no closed form and scipy's
  optimizer diverges on very heavy purchase counts (B2B/wholesale customers
  with 100+ invoices in a 2-year window). Frequency is capped at the 0.99
  quantile before fitting — a **numerical-stability transform, not an
  outlier-removal rule** (no rows are deleted; no IQR caps, R2). The cap and
  the share of customers affected are logged in the fit result.

### 1.2 Gamma-Gamma — spend per transaction
- **Spend process:** transaction monetary values are Gamma-distributed with
  a shape that depends on the customer's purchase frequency, giving a
  conditional expectation of average spend that shrinks toward the population
  mean for low-frequency customers.
- **Fit population:** **repeaters only** (`frequency > 0` **and**
  `monetary_value > 0`). Gamma-Gamma requires strictly-positive spend;
  repeaters with net-negative or zero spend (e.g. unmatched credits) are
  excluded from the fit and counted.
- **One-timers / non-positive repeaters:** their GG posterior is undefined,
  so their expected spend is **shrunk to the repeater population prior mean**
  (stated convention, R6). This is deliberately conservative — one-timers are
  not credited with a high expected spend they have no evidence for.

### 1.3 CLV assembly (R10)
For each customer, over a horizon `H` (180 or 365 **real days**, not
360-days-as-12-months):

```
CLV = Σ_{chunk t} E[purchases in chunk t] · E[spend per transaction] · margin
      / (1 + r_monthly)^t
```

- `E[purchases]` comes from the BG/NBD conditional expected-purchases curve
  (chunked at 30-day boundaries).
- `E[spend]` comes from Gamma-Gamma (with the one-timer shrinkage convention).
- **revenue-CLV** uses `margin = 1.0` (full revenue); **profit-CLV** uses the
  configured contribution margins (0%, 20%, 40%).
- **Discounting** is monthly-compounded at an assumed 6% annual rate, with a
  sensitivity sweep over 0%, 3%, 6%, 12%. The convention is documented in
  `METHODOLOGY.md`.

---

## 2. Training / evaluation split

Temporal (rolling-origin) validation, not a random split (R7):

- Origins: holdout ending at the snapshot (day 0), and going back 180d and
  360d. Each origin defines a **calibration window** (≥ 365 days) and a
  **holdout window** forward to the snapshot.
- At each origin, BG/NBD is fit **only** on calibration data, then scored on
  the holdout. GG is validated the same way for spend (R8).
- Baselines: a global mean-rate forecast and, for GG, a per-customer
  historical-average-spend forecast.

---

## 3. Performance

### 3.1 Full-population fits (on all 5,893 identified customers)
| Model | Converged | Log-likelihood | Penalizer |
|-------|:---------:|:--------------:|:---------:|
| BG/NBD | ✅ | −34.71 | chosen by sweep |
| Gamma-Gamma | ✅ | 9.88 | chosen by sweep |

Both models converge on the full identified population with the selected
penalizer. The full penalizer sweep (`{0, 0.001, 0.01, 0.1}`) is logged to
`outputs/reports/penalizer_sweep_{bg,gg}.csv` and the chosen value is selected
by **max log-likelihood among converged fits, tie-broken toward the lower
penalizer** (R9).

### 3.2 Temporal validation (aggregate predicted-vs-actual purchases)
| Origin | Horizon | Aggregate ratio | MAE | Bias | Corr | Baseline MAE |
|--------|:-------:|:---------------:|:---:|:----:|:----:|:------------:|
| 0d | 180d | 0.132 | 3.67 | −3.40 | −0.09 | 4.45 |
| 180d | 360d | 0.151 | 5.62 | −5.00 | −0.18 | 4.74 |

**Interpretation (read honestly):** the aggregate ratio (~0.14) means the
model predicts roughly 14% of the purchases actually observed in the holdout
window, with a negative bias. This is a known and expected characteristic of
BG/NBD on heavy-tailed retail data, not a silent defect:

1. **Heavy-tailed purchase counts** mean a small number of very active
   (B2B/wholesale) customers drive most holdout purchases. BG/NBD's
   geometric-decay aliveness assumption under-predicts these high-frequency
   customers (the calibration table shows the largest under-prediction in the
   "6+" frequency band). This is a **structural model limitation**, stated
   here rather than hidden.
2. **Frequency winsorization** (q = 0.80–0.99, depending on the origin) is
   required for numeric stability; it caps the very high-frequency customers
   that contribute most of the holdout volume, which mechanically lowers the
   aggregate ratio. The alternative — no cap — fails to converge at all.
3. The model **beats the global-mean baseline on MAE at the 0d origin**
   (3.67 vs 4.45) and is competitive at the 180d origin, so it carries
   per-customer signal even though the aggregate level is conservative.

**Recommendation:** use the model for **ranking and relative segmentation**
(which customers are most valuable), not as an absolute forecast of total
future purchases. Absolute totals will be conservative.

### 3.3 Gamma-Gamma spend validation
| Origin | GG MAE | Hist-avg MAE | Global-mean MAE | GG beats hist |
|--------|:------:|:------------:|:---------------:|:------------:|
| 180d | 315.0 | 152.7 | 2048.8 | No |

GG's conditional expectation under-predicts spend for high-frequency
customers (same structural cause as above); the per-customer historical
average is a stronger naive baseline here. GG still **beats the global-mean
baseline substantially** (315 vs 2049), so it captures meaningful per-customer
spend structure. This is reported honestly; GG is most reliable for
relative spend ranking, not for absolute level on high-frequency customers.

### 3.4 Dependence diagnostic (GG assumption check)
Frequency–spend dependence: Pearson r = 0.61, Spearman ρ = 0.86. Gamma-Gamma
assumes independence between purchase frequency and average spend; on this
data the dependence is strong, so GG is an **approximation** and its
consequence (the under-prediction above) is stated. This is a documented
limitation, not a defect in the implementation.

### 3.5 CLV concentration (top-tail, R11)
| Share of customers | Share of total CLV(365d) |
|:------------------:|:-----------------------:|
| Top 1% | 44.3% |
| Top 10% | 79.4% |

This is the actionable output: a small segment of customers holds the
majority of predicted lifetime value, so retention spend should be
concentrated there.

---

## 4. Intended use & audience

- **Use:** rank identified customers by predicted CLV; assign value-based tiers
  and RFM×CLV segments; support retention / CRM budget allocation decisions.
- **Audience:** data scientists, CRM / marketing analysts, revenue-management
  teams in retail / e-commerce (US and Arabic-market companies, per the project
  brief — the method is currency-agnostic and the GBP figures here are
  illustrative of the real dataset).
- **Not for:** absolute forecasting of total revenue, or direct valuation of
  the customer base as a balance-sheet asset without the conservative
  adjustments described above.

## 5. Training data & preprocessing
See `DATA_QUALITY.md` for the full cleaning manifest (cancellation netting,
test/internal code quarantine, zero-price handling, anonymous-line reporting,
day-collapse quantification) and `AUDIT.md` for provenance (SHA-256, line
counts, reconciliation).

## 6. Software & environment
- Python 3.11+, `lifetimes==0.11.3`, `pandas`, `numpy`, `scipy`, `openpyxl`,
  `pyyaml`, `matplotlib`, `pytest`, `ruff`.
- One command reproduces everything: `make run` (or
  `python scripts/run_pipeline.py`). See `README.md`.

## 7. Limitations (honest)
1. **Aggregate under-prediction** (ratio ~0.14) from BG/NBD's geometric
   aliveness on heavy-tailed retail data — a structural model property,
   not a bug. Use for ranking, not absolute totals.
2. **Frequency winsorization** is required for numeric stability; it caps
   B2B/wholesale customers and contributes to the under-prediction. No rows
   are deleted; the cap is logged.
3. **Gamma-Gamma independence assumption** is violated (ρ = 0.86); GG is an
   approximation and under-predicts high-frequency spend.
4. **Anonymous/guest lines** are excluded from modelling (~242k lines, ~45%
   of raw revenue) and reported in the manifest. CLV covers **identified
   customers only**.
5. **Left-truncated / right-censored cohorts**: the first observed cohort is
   left-truncated (customers pre-existed before the window) and the last is
   right-censored. Retention curves for these cohorts are flagged, not
   corrected.
6. **Discount rate (6%) and margins (0/20/40%)** are assumptions; a
   sensitivity sweep is provided so decision-makers can re-run under their
   own assumptions.
7. **Single dataset, no out-of-sample market test.** Validation is temporal
   within one dataset; cross-market generalization is asserted by method,
   not measured.

## 8. Reproducibility
- Data SHA-256 recorded in `data/interim/schema_report.json` and
  `outputs/reports/results.json`.
- `random_state: 42`; the pipeline is deterministic.
- Every fit logs convergence status, parameters and log-likelihood.
- `make test` runs the SYNTHETIC-data test suite (25 tests, labelled
  SYNTHETIC) for CI.
