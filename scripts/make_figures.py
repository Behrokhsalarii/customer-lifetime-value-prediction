"""Generate figures from the artifacts written by run_pipeline.py (P2/P7).

Reads the cleaned tables and results from data/interim/ and outputs/reports/
and renders the project figures into outputs/figures/. Every truncated axis
is annotated ON the figure (no silent tail-clipping).

Run: python scripts/make_figures.py   (after `make run`)
"""
from __future__ import annotations

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from clv.config import REPO_ROOT, load_config  # noqa: E402
from clv.plots import (  # noqa: E402
    plot_clv_distribution,
    plot_cohort_retention,
    plot_monthly_revenue,
    plot_validation_calibration,
)


def main():
    cfg = load_config()
    fig_dir = os.path.join(REPO_ROOT, cfg["paths"]["figures_dir"])
    os.makedirs(fig_dir, exist_ok=True)

    invoices = pd.read_csv(os.path.join(REPO_ROOT, "data/interim/identified_invoices.csv"),
                           parse_dates=["InvoiceDate"])
    clv = pd.read_csv(os.path.join(REPO_ROOT, "data/interim/clv_table.csv"),
                      usecols=["clv_revenue_365d"])["clv_revenue_365d"]
    retention = pd.read_csv(os.path.join(REPO_ROOT, "data/interim/retention.csv"))
    val = pd.read_csv(os.path.join(REPO_ROOT, "outputs/reports/validation_origins.csv"))

    p1 = plot_monthly_revenue(invoices, fig_dir)
    p2 = plot_clv_distribution(clv, fig_dir)
    p3 = plot_cohort_retention(retention, fig_dir)
    p4 = plot_validation_calibration(val, fig_dir)
    for p in [p1, p2, p3, p4]:
        print("figure:", p)


if __name__ == "__main__":
    main()
