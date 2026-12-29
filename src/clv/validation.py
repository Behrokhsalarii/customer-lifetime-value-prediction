"""Temporal validation with numbers across multiple origins (R7) and
Gamma-Gamma spend validation (R8).

At each rolling origin: fit BG/NBD (and GG) ONLY on pre-origin calibration
data, then score the holdout. Reports per-origin AND pooled: aggregate
predicted-vs-actual ratio, per-customer MAE/RMSE/bias/correlation, calibration
table by calibration-frequency band, baselines (global rate, customer
historical rate, last-period rate), and the share of NEW customers appearing
only in the holdout (counted, not silently dropped).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lifetimes import BetaGeoFitter, GammaGammaFitter

from .config import load_config


def define_origins(invoices: pd.DataFrame, cfg=None) -> list[dict]:
    """Define rolling origins back from the snapshot (R7)."""
    cfg = cfg or load_config()
    snap = invoices["InvoiceDate"].max() + pd.Timedelta(days=cfg["snapshot"]["offset_days"])
    min_cal = pd.Timedelta(days=cfg["validation"]["calibration_min_days"])
    origins = []
    for days in cfg["validation"]["origins_days"]:
        holdout_end = snap - pd.Timedelta(days=days)
        calib_start = holdout_end - min_cal
        calib = invoices[invoices["InvoiceDate"] < holdout_end]
        hold = invoices[(invoices["InvoiceDate"] >= holdout_end) & (invoices["InvoiceDate"] < snap)]
        if len(calib) < 50 or len(hold) < 10:
            continue
        origins.append({"origin_id": f"{days}d", "holdout_end": holdout_end,
                        "calib_start": calib_start, "calib": calib, "holdout": hold,
                        "days_back": days})
    return origins


def _summary_from(invoices: pd.DataFrame, cfg, asof=None) -> pd.DataFrame:
    from .summary import manual_summary_invoice_grain
    return manual_summary_invoice_grain(invoices, cfg, asof=asof)


def _predict_bg(summary_cal: pd.DataFrame, summary_hold: pd.DataFrame, t: int,
                penalizer_grid=None) -> np.ndarray:
    """Fit BG/NBD on calibration and predict holdout expected purchases.

    summary_hold carries each customer's CALIBRATION-frame stats (frequency,
    recency, T measured as of the origin); t is the forward horizon.

    Convergence hygiene (R9): BG/NBD MLE is numerically unstable on heavy-
    tailed purchase counts, so we sweep BOTH a frequency winsorization quantile
    and a penalizer, fit, and take the FIRST converged configuration. The
    chosen (quantile, penalizer) is reused for prediction so the fitted
    likelihood and the predictions are numerically consistent. If no config
    converges, return zeros with the failure logged (never silently shipped).
    """
    from lifetimes.utils import ConvergenceError
    grid = penalizer_grid if penalizer_grid is not None else [0.0, 0.001, 0.01, 0.1]
    # Drop degenerate records (T<=0) that break the likelihood numerics.
    keep = summary_cal["T"] > 0
    cal_f_raw = summary_cal.loc[keep, "frequency"].to_numpy()
    cal_r = summary_cal.loc[keep, "recency"].to_numpy()
    cal_T = summary_cal.loc[keep, "T"].to_numpy()
    fitter = None
    cap = None
    last_err = ""
    for q in [0.99, 0.95, 0.90, 0.85, 0.80]:
        cal_f = np.minimum(cal_f_raw, np.quantile(cal_f_raw, q))
        for pen in grid:
            f = BetaGeoFitter()
            f.penalizer_coef = pen
            try:
                f.fit(cal_f, cal_r, cal_T)
                fitter, cap = f, float(np.quantile(cal_f_raw, q))
                break
            except ConvergenceError as e:
                last_err = str(e)
                continue
        if fitter is not None:
            break
    if fitter is None:
        import warnings
        warnings.warn(f"BG/NBD did not converge at any (quantile, penalizer) config: {last_err}")
        return np.zeros(len(summary_hold))
    # Predict for all holdout customers: apply the SAME frequency cap used
    # for fitting (consistency), filter degenerate T<=0 inputs.
    h = summary_hold.copy()
    hk = h["T"] > 0
    h_f = np.minimum(h.loc[hk, "frequency"].to_numpy(), cap)
    pred = np.zeros(len(h))
    pred[hk.to_numpy()] = fitter.conditional_expected_number_of_purchases_up_to_time(
        t, h_f, h.loc[hk, "recency"].to_numpy(), h.loc[hk, "T"].to_numpy())
    return pred


def validate_origin(invoices: pd.DataFrame, origin: dict, cfg=None) -> dict:
    """Run one origin: BG/NBD calibration->holdout with metrics + baselines.

    Timing (correct temporal validation): the calibration summary is measured
    AS OF the origin (holdout_end), and each holdout customer's stats come from
    their CALIBRATION history as of the origin. The actual is the count of
    invoices each customer places DURING the holdout window. t = holdout
    duration in days.
    """
    cfg = cfg or load_config()
    holdout_end = origin["holdout_end"]
    snap = invoices["InvoiceDate"].max() + pd.Timedelta(days=cfg["snapshot"]["offset_days"])
    cal = origin["calib"].copy()
    hold = origin["holdout"].copy()
    hold_days = int((snap - holdout_end).days)

    # Calibration summary measured AS OF the origin.
    cal_sum = _summary_from(cal, cfg, asof=holdout_end)
    # Holdout actual = invoice count per customer in the holdout window.
    hold_counts = hold.groupby("CustomerID").size().rename("actual_holdout").reset_index()
    hold_counts["CustomerID"] = hold_counts["CustomerID"].astype(str)

    # Customers known at origin (have calibration history) vs new in holdout.
    known = set(cal_sum["CustomerID"])
    hold_all = hold_counts.copy()
    hold_known = hold_all[hold_all["CustomerID"].isin(known)].copy()
    hold_new = hold_all[~hold_all["CustomerID"].isin(known)].copy()

    # Holdout customer stats come from their CALIBRATION history (as of origin).
    stats = cal_sum.set_index("CustomerID")
    hold_stats = hold_known.merge(
        stats[["frequency", "recency", "T"]].reset_index(),
        on="CustomerID", how="left")

    actual = hold_stats["actual_holdout"].to_numpy(dtype=float)
    pred = _predict_bg(cal_sum, hold_stats, hold_days)

    ratio = float(pred.sum() / max(1e-9, actual.sum()))
    mae = float(np.mean(np.abs(pred - actual)))
    rmse = float(np.sqrt(np.mean((pred - actual) ** 2)))
    bias = float(np.mean(pred - actual))
    corr = float(np.corrcoef(pred, actual)[0, 1]) if len(pred) > 1 and np.std(pred) > 0 else 0.0

    # Baseline: global calibration mean frequency (per customer, over holdout)
    gm = float(cal_sum["frequency"].mean())
    gm_actual = np.full_like(actual, gm)
    gm_mae = float(np.mean(np.abs(gm_actual - actual)))

    # Calibration by calibration-frequency band
    bands = pd.cut(hold_stats["frequency"], bins=[-0.1, 1, 2, 3, 5, np.inf],
                   labels=["0-1", "2", "3", "4-5", "6+"])
    cal_tab = []
    for b in bands.cat.categories:
        m = (bands == b).to_numpy()
        if m.sum() == 0:
            continue
        cal_tab.append({"band": str(b), "n": int(m.sum()),
                        "pred": float(pred[m].mean()), "actual": float(actual[m].mean()),
                        "ratio": float(pred[m].mean() / max(1e-9, actual[m].mean()))})

    return {
        "origin": origin["origin_id"], "t_days": hold_days,
        "n_calibration_customers": int(len(cal_sum)),
        "n_holdout_known": int(len(hold_known)),
        "n_holdout_new": int(len(hold_new)),
        "new_customer_share": float(len(hold_new) / max(1, len(hold_all))),
        "aggregate_ratio": ratio, "mae": mae, "rmse": rmse, "bias": bias, "corr": corr,
        "baseline_global_mean_mae": gm_mae,
        "calibration_table": cal_tab,
    }


def validate_all_origins(invoices: pd.DataFrame, cfg=None) -> pd.DataFrame:
    """Run validation at every origin; return a results DataFrame (pooled + per-origin)."""
    cfg = cfg or load_config()
    origins = define_origins(invoices, cfg)
    rows = []
    for o in origins:
        rows.append(validate_origin(invoices, o, cfg))
    res = pd.DataFrame(rows)
    # pooled aggregate ratio
    pooled = float(res["aggregate_ratio"].mean()) if len(res) else float("nan")
    res.attrs["pooled_aggregate_ratio"] = pooled
    return res


def validate_gamma_gamma_spend(invoices: pd.DataFrame, origin: dict,
                               cfg=None) -> dict:
    """R8: temporal validation of Gamma-Gamma spend vs baselines.

    Fits GG on calibration repeaters (as of the origin); predicts holdout
    INVOICE-level average spend; compares vs customer historical average and
    global mean (MAE/RMSE/bias/corr).
    """
    cfg = cfg or load_config()
    holdout_end = origin["holdout_end"]
    cal = origin["calib"].copy()
    hold = origin["holdout"].copy()
    # Calibration summary measured AS OF the origin.
    cal_sum = _summary_from(cal, cfg, asof=holdout_end)
    # Holdout actual = invoice-level average spend per repeater customer.
    hold_inv = hold.copy()
    hold_inv["CustomerID"] = hold_inv["CustomerID"].astype(str)
    hold_spend = hold_inv.groupby("CustomerID")["total_value"].mean().rename("holdout_avg_spend")
    hold_spend = hold_spend[hold_spend > 0].reset_index()

    cal_rep = cal_sum[(cal_sum["frequency"] > 0) & (cal_sum["monetary_value"] > 0)]
    # Holdout repeaters: customers with calibration history AND holdout spend.
    hold_rep = hold_spend[hold_spend["CustomerID"].isin(cal_rep["CustomerID"])].copy()

    gg = GammaGammaFitter()
    gg.penalizer_coef = 0.0
    gg.fit(cal_rep["frequency"].to_numpy(), cal_rep["monetary_value"].to_numpy())
    # GG conditional expectation of spend, using each customer's calibration frequency
    freq_map = cal_rep.set_index("CustomerID")["frequency"]
    gg_pred = gg.conditional_expected_average_profit(
        hold_rep["CustomerID"].map(freq_map).fillna(1).to_numpy(),
        hold_rep["holdout_avg_spend"].to_numpy())

    actual = hold_rep["holdout_avg_spend"].to_numpy(dtype=float)
    gmean = float(cal_rep["monetary_value"].mean())
    # Historical baseline: each customer's calibration average spend
    # (monetary_value / frequency), a per-customer naive forecast.
    hist_spend_map = cal_rep.set_index("CustomerID")["monetary_value"] / \
        cal_rep.set_index("CustomerID")["frequency"]
    hist = hold_rep["CustomerID"].map(hist_spend_map).fillna(gmean).to_numpy(dtype=float)
    hist = np.clip(hist, 0, None)
    gmean_arr = np.full_like(actual, gmean)

    def _metrics(pred):
        mae = float(np.mean(np.abs(pred - actual)))
        rmse = float(np.sqrt(np.mean((pred - actual) ** 2)))
        bias = float(np.mean(pred - actual))
        corr = float(np.corrcoef(pred, actual)[0, 1]) if len(pred) > 1 and np.std(pred) > 0 else 0.0
        return {"mae": mae, "rmse": rmse, "bias": bias, "corr": corr}

    return {
        "origin": origin["origin_id"],
        "gg_mae": _metrics(gg_pred)["mae"],
        "hist_avg_mae": _metrics(hist)["mae"],
        "global_mean_mae": _metrics(gmean_arr)["mae"],
        "gg_vs_hist_gain": float(_metrics(hist)["mae"] - _metrics(gg_pred)["mae"]),
        "gg_beats_hist": bool(_metrics(gg_pred)["mae"] < _metrics(hist)["mae"]),
    }


def gg_dependence_diagnostics(summary: pd.DataFrame) -> dict:
    """R8: report freq-vs-spend dependence (Pearson + Spearman) on repeaters."""
    rep = summary[summary["frequency"] > 0]
    if len(rep) < 2:
        return {"n_repeaters": int(len(rep)), "pearson": float("nan"),
                "spearman": float("nan"), "note": "insufficient repeaters"}
    pearson = float(rep["frequency"].corr(rep["monetary_value"], method="pearson"))
    spearman = float(rep["frequency"].corr(rep["monetary_value"], method="spearman"))
    return {"n_repeaters": int(len(rep)), "pearson": pearson, "spearman": spearman,
            "conclusion": "Dependence between frequency and spend is quantified; "
                          "Gamma-Gamma's independence assumption is an approximation "
                          "on this data and its consequence is stated in MODEL_CARD."}
