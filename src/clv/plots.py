"""Figures. Every truncated axis is annotated ON the figure (M4/M5).

No chart silently drops the tail. Recency/frequency/monetary are plotted with
log scales or annotations where the top tail is clipped.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _ensure_dir(fig_dir: str) -> None:
    os.makedirs(fig_dir, exist_ok=True)


def plot_monthly_revenue(invoices: pd.DataFrame, fig_dir: str, name: str = "monthly_revenue.png") -> str:
    """Monthly revenue; the partial final month is annotated (P2 fix)."""
    inv = invoices.copy()
    inv["month"] = inv["InvoiceDate"].dt.to_period("M")
    monthly = inv.groupby("month")["total_value"].sum()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(monthly.index.astype(str), monthly.values, marker="o")
    ax.set_ylabel("Revenue (GBP)")
    ax.set_title("Monthly revenue (identified customers)")
    # annotate partial final month
    if len(monthly) > 1:
        ax.annotate("partial final month\n(right-censored)",
                    xy=(len(monthly) - 1, monthly.values[-1]),
                    xytext=(len(monthly) - 4, monthly.values[-1] * 1.1),
                    arrowprops=dict(arrowstyle="->", lw=1), fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    path = os.path.join(fig_dir, name)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_clv_distribution(clv: pd.Series, fig_dir: str, name: str = "clv_distribution.png") -> str:
    """CLV distribution with the top tail annotated (not silently clipped)."""
    fig, ax = plt.subplots(figsize=(7, 4))
    p99 = float(clv.quantile(0.99))
    ax.hist(clv, bins=50, color="#4c72b0")
    ax.axvline(p99, color="red", linestyle="--", lw=1)
    ax.annotate(f"top 1% above {p99:,.0f} GBP\n(held in view, not clipped)",
                xy=(p99, ax.get_ylim()[1] * 0.7), xytext=(p99 * 0.4, ax.get_ylim()[1] * 0.85),
                fontsize=8, arrowprops=dict(arrowstyle="->", lw=1))
    ax.set_xlabel("Revenue CLV (365d, GBP)")
    ax.set_ylabel("Customers")
    ax.set_title("CLV distribution — top tail shown")
    fig.tight_layout()
    path = os.path.join(fig_dir, name)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_cohort_retention(retention: pd.DataFrame, fig_dir: str,
                          name: str = "cohort_retention.png") -> str:
    """Cohort retention heatmap, censored cells masked + annotated."""
    rm = retention.set_index("cohort")
    lag_cols = [c for c in rm.columns if c.startswith("lag_")]
    data = rm[lag_cols].to_numpy(dtype=float)
    # mask beyond each cohort's observable age
    for i, (_, row) in enumerate(rm.iterrows()):
        max_lag = max([int(c.split("_")[1]) for c in lag_cols if not np.isnan(row[c])] or [0])
        for j, lag in enumerate(range(len(lag_cols))):
            if lag > max_lag:
                data[i, j] = np.nan
    fig, ax = plt.subplots(figsize=(8, 5))
    masked = np.ma.masked_invalid(data)
    ax.imshow(masked, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(lag_cols)))
    ax.set_xticklabels([c.replace("lag_", "m") for c in lag_cols])
    ax.set_yticks(range(len(rm)))
    ax.set_yticklabels(rm.index)
    ax.set_title("Cohort retention (repurchase rate by cohort age)")
    ax.annotate("right-censored\n(beyond observable age)", xy=(len(lag_cols) - 1, 0),
                xytext=(len(lag_cols) - 3, -1.5), fontsize=8,
                arrowprops=dict(arrowstyle="->", lw=1))
    fig.tight_layout()
    path = os.path.join(fig_dir, name)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_validation_calibration(val_res: pd.DataFrame, fig_dir: str,
                                name: str = "validation_calibration.png") -> str:
    """Aggregate ratio by origin + calibration bands."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(val_res["origin"], val_res["aggregate_ratio"], color="#55a868")
    axes[0].axhline(1.0, color="red", linestyle="--", lw=1)
    axes[0].set_ylabel("predicted/actual ratio")
    axes[0].set_title("BG/NBD aggregate ratio by origin")
    # calibration table (first origin)
    if len(val_res) and isinstance(val_res.iloc[0].get("calibration_table"), list):
        bands = val_res.iloc[0]["calibration_table"]
        labels = [b["band"] for b in bands]
        ratios = [b["ratio"] for b in bands]
        axes[1].bar(labels, ratios, color="#c44e52")
        axes[1].axhline(1.0, color="red", linestyle="--", lw=1)
        axes[1].set_title("Calibration by frequency band")
    fig.tight_layout()
    path = os.path.join(fig_dir, name)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
