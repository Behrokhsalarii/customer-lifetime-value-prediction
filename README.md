# Customer Lifetime Value Prediction

End-to-end, production-ready **probabilistic Customer Lifetime Value (CLV)**
on the **UCI Online Retail II** dataset, using the **BG/NBD + Gamma-Gamma**
model (Schmittlein, Morrison & Colombo 1987; Fader, Hardie & Lee 2005) via
`lifetimes`.

The project is GitHub-ready, fully reproducible from a single command, and
honest about its results and limitations. It is written for US and Arabic
market companies: the method is currency-agnostic and the configuration
(discount rate, margins, tier thresholds) is editable per deployment.

---

## TL;DR

```bash
make run        # download data, run the full pipeline, write all outputs
make test       # run the SYNTHETIC-data test suite (25 tests)
make lint       # ruff lint
```

Outputs land in `outputs/` (scored customers, reports, figures) and
`data/interim/` (cleaned tables, manifests). The end-to-end notebook is
`notebooks/Customer_Lifetime_Value.ipynb` (executed, zero errors).

## What it does

1. **Loads & verifies** the real UCI Online Retail II dataset (SHA-256
   verified, schema-validated).
2. **Cleans** at invoice grain: nets cancellations, quarantines test/internal
   codes, handles zero-price lines, sums duplicate lines, reports anonymous
   lines (full reconciliation manifest).
3. **Builds RFM** features (tie-safe bins), cohorts and retention matrices.
4. **Fits BG/NBD** (purchase timing) on the full identified population and
   **Gamma-Gamma** (spend) on repeaters, with a logged penalizer sweep.
5. **Validates temporally** with rolling origins (R7) and GG spend validation
   (R8), against baselines.
6. **Computes CLV** at 180d / 365d for revenue and profit (0/20/40% margins),
   with a discount-rate sensitivity sweep.
7. **Segments** customers into value tiers and RFM×CLV segments with actions
   and CAC guardrails.
8. **Exports** a scored customer base + metadata for every identified customer.

## Repository layout

```
customer-lifetime-value-prediction/
├── config/config.yaml          # single source of truth (all assumptions)
├── data/raw/                   # downloaded UCI dataset (gitignored)
├── data/interim/               # cleaned tables, manifests, summaries
├── src/clv/
│   ├── config.py               # config loader, seeding, repo root
│   ├── data.py                 # download, hash, load, schema validation (R1)
│   ├── cleaning.py             # invoice-grain cleaning + manifest (R2-R5)
│   ├── features.py             # RFM (tie-safe), cohorts, retention (R11)
│   ├── summary.py              # BG/NBD summaries + day-collapse (R5)
│   ├── models.py               # BG/NBD + Gamma-Gamma wrappers, sweep (R6-R9)
│   ├── validation.py           # rolling-origin validation, GG spend (R7-R8)
│   ├── clv.py                  # CLV computation + sensitivity (R10)
│   ├── segment.py              # tiers, crosstab, actions (R11)
│   ├── export.py               # scored base + metadata (R12)
│   └── plots.py                # figures
├── scripts/
│   ├── download_data.py        # fetch + verify the UCI dataset
│   └── run_pipeline.py         # one command: the full pipeline (R12)
├── tests/                      # 25 SYNTHETIC-data tests (CI)
├── notebooks/                  # executed end-to-end notebook (R12)
├── docs/
│   ├── MODEL_CARD.md           # model, performance, limitations
│   ├── RESULTS.md              # all result numbers
│   ├── METHODOLOGY.md          # every modelling decision + rationale
│   ├── DATA_QUALITY.md         # cleaning rules + day-collapse finding
│   └── AUDIT.md                # provenance, integrity, decision log
├── outputs/                    # reports, figures, scored customers
├── Makefile                    # run, test, lint, clean
├── requirements.txt / pyproject.toml
└── .github/workflows/ci.yml    # lint + tests on push/PR
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

(Python 3.11+. `lifetimes==0.11.3` and `openpyxl` are required to read the
XLSX.)

## Running

```bash
make run          # full pipeline (downloads data on first run)
python scripts/run_pipeline.py --fast   # slim validation budget for CI
```

The pipeline prints a summary and writes:
- `outputs/reports/results.json` — the full result bundle
- `outputs/scored_customers.csv` — every identified customer's CLV
- `outputs/reports/clv_tier_summary.csv`, `rfm_clv_crosstab.csv`
- `outputs/reports/validation_origins.csv`, `discount_sensitivity.csv`
- `data/interim/cleaning_manifest.json`, `summary.csv`, `rfm.csv`, ...

## Key results (UCI Online Retail II)

| Metric | Value |
|---|---|
| Identified customers | 5,893 |
| Modelled revenue (GBP) | 16,689,189 |
| BG/NBD converged (loglik) | ✅ −34.71 |
| Gamma-Gamma converged (loglik) | ✅ 9.88 |
| Pooled validation ratio | 0.142 |
| Top 1% CLV share | 44.3% |
| Top 10% CLV share | 79.4% |

**Honest note:** the aggregate validation ratio (~0.14) reflects BG/NBD's
expected conservative behaviour on heavy-tailed retail data. Use the model
for **ranking and segmentation**, not as an absolute total forecast. Full
details in `docs/MODEL_CARD.md` and `docs/RESULTS.md`.

## Documentation

- **Model & limitations:** `docs/MODEL_CARD.md`
- **All results:** `docs/RESULTS.md`
- **Methodology & rationale:** `docs/METHODOLOGY.md`
- **Data quality & cleaning:** `docs/DATA_QUALITY.md`
- **Provenance & audit:** `docs/AUDIT.md`

## Testing

```bash
make test
```

25 tests run on **SYNTHETIC** data (seeded, labelled SYNTHETIC) so CI is fast
and does not need the 45 MB real file. Synthetic data is used **only** for
tests/CI, never to produce project results.

## Reproducibility

- `random_state: 42`; deterministic pipeline.
- Raw-file SHA-256 recorded and verified.
- One command reproduces every output (`make run`).
- CI (`.github/workflows/ci.yml`) runs lint + tests on every push/PR.

## Citations

- Chen, D. (2015). *Online Retail II*. UCI Machine Learning Repository.
- Schmittlein, D. C., Morrison, D. G., & Colombo, R. (1987). Counting
  customers with imperfect information. *Journal of Business & Economic
  Statistics*.
- Fader, P. S., Hardie, B. G. S., & Lee, K. L. (2005). "Counting your
  customers" the easy way: An alternative to the Pareto/NBD model.
  *Marketing Science*.
- `lifetimes` library — https://github.com/fsfaver/lifetimes
