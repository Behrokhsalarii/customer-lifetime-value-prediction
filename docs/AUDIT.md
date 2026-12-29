# Audit Trail

This document records the provenance, integrity, and decision log for the
Customer Lifetime Value project, so a reviewer can verify that every result
is traceable to the real dataset and to a stated, reproducible decision.

## 1. Data provenance

| Item | Value |
|---|---|
| Dataset | UCI Online Retail II (Chen, 2015) |
| Publisher | UCI Machine Learning Repository |
| Licence / terms | UCI dataset; used as-is for research/analysis |
| Raw file | `data/raw/online_retail_II.xlsx` (not committed to git) |
| SHA-256 | `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980` |
| Fetcher | `scripts/download_data.py` |
| Verifier | `clv.data.sha256_file` + `load_and_validate` |

The raw file is downloaded once and its SHA-256 is recorded in
`data/interim/schema_report.json`. Any change to the file changes the hash,
which would fail the integrity check. The raw file is intentionally **not**
committed (45 MB, and the dataset is freely re-downloadable).

## 2. Integrity checks

| Check | Where | Result |
|---|---|---|
| SHA-256 of raw file | `clv.data.fingerprint` → `schema_report.json` | matches recorded hash |
| Line count (1,067,371) | `clv.data.validate_schema` | ✅ |
| Required columns present | `clv.data.validate_schema` | ✅ |
| No null InvoiceDate / Quantity / Price | `clv.data.validate_schema` | ✅ |
| Reconciliation at every cleaning step | `clv.cleaning.clean_pipeline` manifest | ✅ every GBP accounted for |
| BG/NBD convergence logged | `clv.models` fit results | ✅ converged, loglik −34.71 |
| GG convergence logged | `clv.models` fit results | ✅ converged, loglik 9.88 |
| Penalizer sweep logged | `outputs/reports/penalizer_sweep_*.csv` | ✅ all fits recorded |

## 3. Decision log (key choices & rationale)

| # | Decision | Rationale | Where |
|---|---|---|---|
| 1 | Transaction = **invoice**, not day | R5; matches RFM Frequency & holdout actuals | `summary.py`, `METHODOLOGY.md` |
| 2 | BG/NBD on **full population incl. one-timers** | R6; BG/NBD data requirement | `models.py` |
| 3 | `recency = 0` for `frequency = 0` | BG/NBD data requirement (no purchase → no recency) | `summary.py` |
| 4 | GG on **repeaters only**, positive spend | GG requires strictly-positive spend | `models.py` |
| 5 | One-timer spend **shrunk to prior** | GG posterior undefined; conservative convention | `clv.py` |
| 6 | **No global IQR caps** (R2) | Extreme lines are genuine wholesale; investigate per product | `cleaning.py` |
| 7 | Cancellations **netted per invoice**, no `drop_duplicates` | R3; phantom pairs vanish | `cleaning.py` |
| 8 | Anonymous lines **reported, not modelled** | R4 | `cleaning.py` |
| 9 | **Frequency winsorization** (0.99) | MLE numeric stability; not outlier removal | `models.py` |
| 10 | **Rolling-origin validation**, calibration measured at origin | R7; prevents holdout leakage into T | `validation.py` |
| 11 | Penalizer chosen by **max log-lik among converged** | R9 | `models.py` |
| 12 | CLV horizons in **real days** (180/365) | R10; not 360d-as-months | `clv.py` |
| 13 | **Monthly-compounded** discounting, 6% base | Documented assumption + sensitivity | `clv.py`, `METHODOLOGY.md` |
| 14 | CLV tiers by **value thresholds**, not quartiles | R11 | `segment.py` |
| 15 | **Tie-safe** RFM bins | R11; no rank(method='first') | `features.py` |

## 4. Reproducibility

- **One command:** `make run` (or `python scripts/run_pipeline.py`).
- **Deterministic:** `random_state: 42`; the pipeline is fully reproducible.
- **Idempotent:** re-running overwrites `outputs/` with identical results.
- **Tests:** `make test` runs 25 SYNTHETIC-data tests (labelled SYNTHETIC,
  seeded) for CI; they exercise cleaning, features, summary, models,
  validation, CLV, segmentation and export without the 45 MB real file.
- **CI:** `.github/workflows/ci.yml` runs lint + tests on every push/PR.

## 5. Honest limitations (cross-reference)

See `MODEL_CARD.md` §7 and `RESULTS.md` §3 for the honest statement of the
BG/NBD aggregate under-prediction (ratio ~0.14), the frequency-winsorization
contribution, and the GG independence-assumption violation. These are
structural model properties on heavy-tailed retail data, stated openly rather
than hidden, and the model is recommended for ranking/segmentation rather
than absolute total forecasting.

## 6. Environment

- Python 3.11+, `lifetimes==0.11.3`, `pandas`, `numpy`, `scipy`, `openpyxl`,
  `pyyaml`, `matplotlib`, `pytest`, `ruff`.
- Pinned in `requirements.txt` / `pyproject.toml`.
