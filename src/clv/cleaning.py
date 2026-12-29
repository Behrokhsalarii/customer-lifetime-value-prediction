"""Invoice-grain cleaning (R2, R3, R4).

Pipeline: raw LINES -> (net cancellations) -> clean INVOICE-level frame.

Key rules (see docs/DATA_QUALITY.md):
  * NO global Quantity/Price caps (R2). Extreme lines are investigated per
    product and either kept (genuine wholesale) or handled by a logged rule.
  * "C"-prefixed cancellation invoices are matched to their original invoice
    number and NETTED at invoice level: a fully-cancelled invoice disappears
    entirely (e.g. the 581483 / C581484 phantom pair) (R3).
  * Test/internal StockCodes and zero-price lines get explicit, COUNTED
    rules — never silent drops.
  * Identical lines within one invoice are SUMMED, never drop_duplicates (R3).
  * Anonymous (no CustomerID) lines are EXCLUDED from modelling but REPORTED
    in the manifest (R4).

A cleaning manifest (rows/invoices/GBP in, out, and why at every step) is
emitted and asserted in tests.
"""
from __future__ import annotations

import pandas as pd

from .config import load_config


def _line_value(df: pd.DataFrame, cfg) -> pd.Series:
    q, p = cfg["data"]["quantity_col"], cfg["data"]["price_col"]
    return df[q] * df[p]


def investigate_extremes(df: pd.DataFrame, cfg=None) -> dict:
    """Investigate extreme lines PER PRODUCT (no global caps).

    Returns a diagnostic dict (counts + GBP) for the DATA_QUALITY report:
    the largest Quantity lines, the largest Price lines, and the per-product
    price spread. Extreme lines are NOT removed here — they are kept unless a
    specific, logged rule applies (genuine wholesale volumes are legitimate).
    """
    cfg = cfg or load_config()
    q, p, sc = cfg["data"]["quantity_col"], cfg["data"]["price_col"], cfg["data"]["stockcode_col"]
    df = df.copy()
    df["_line_value"] = _line_value(df, cfg)
    top_q = df.nlargest(10, q)[[sc, q, p, "_line_value"]]
    top_p = df.nlargest(10, p)[[sc, q, p, "_line_value"]]
    return {
        "n_lines": int(len(df)),
        "top_quantity_lines": top_q.to_dict(orient="records"),
        "top_price_lines": top_p.to_dict(orient="records"),
        "max_quantity": int(df[q].max()),
        "max_price": float(df[p].max()),
        "per_product_price_p5": float(df.groupby(sc)[p].quantile(0.05).median()),
        "per_product_price_p95": float(df.groupby(sc)[p].quantile(0.95).median()),
    }


def net_cancellations(df: pd.DataFrame, cfg=None) -> tuple[pd.DataFrame, dict]:
    """Net cancellation invoices against their originals at invoice level (R3).

    A cancellation "C" invoice is matched to its original invoice number
    (C581484 -> 581483). For each (original, cancellation) pair we net the
    line quantities. An original invoice fully cancelled by its credit
    disappears entirely. Unmatched credits are reported and handled by a
    stated rule (kept as negative net lines, since they represent genuine
    returns with no known original in the data).
    """
    cfg = cfg or load_config()
    inv_col = cfg["data"]["invoice_col"]
    prefix = cfg["cleaning"]["cancellation_prefix"]
    q, p, sc = cfg["data"]["quantity_col"], cfg["data"]["price_col"], cfg["data"]["stockcode_col"]

    credits = df[df[inv_col].astype(str).str.startswith(prefix)].copy()
    originals = df[~df[inv_col].astype(str).str.startswith(prefix)].copy()

    credit_inv = credits[inv_col].astype(str).str.lstrip(prefix).astype(str)
    credits = credits.assign(_orig=credit_inv)

    # Net at (original_invoice, stockcode, description) level.
    net = (pd.concat([
        originals.assign(_orig=originals[inv_col].astype(str)),
        credits.assign(_orig=credits["_orig"]),
    ], ignore_index=True)
      .groupby([ "_orig", sc, cfg["data"]["description_col"]], as_index=False, dropna=False)
      .agg({q: "sum", p: "first", cfg["data"]["date_col"]: "first",
            "CustomerID": "first", cfg["data"]["country_col"]: "first"})
      .reset_index(drop=True))

    # Drop fully-cancelled (net quantity == 0) original invoices entirely.
    n_fully_cancelled = int((net[q] == 0).sum())
    net_kept = net[net[q] != 0].copy()
    # The invoice number lives in _orig; restore the proper column name.
    net_kept = net_kept.rename(columns={"_orig": inv_col})

    manifest = {
        "credit_lines": int(len(credits)),
        "credit_gbp_raw": float(_line_value(credits, cfg).sum()),
        "fully_cancelled_invoices_removed": n_fully_cancelled,
        "net_lines_after": int(len(net_kept)),
        "unmatched_credit_note": "credits with no matching original are netted as negative lines (genuine returns)",
    }
    return net_kept, manifest


def apply_test_and_zero_rules(df: pd.DataFrame, cfg=None) -> tuple[pd.DataFrame, dict]:
    """Apply explicit, counted rules for test/internal codes and zero prices.

    Test/internal StockCodes are quarantined (kept out of modelling, counted).
    Zero-price lines are kept for revenue reconciliation but flagged; they are
    excluded from monetary modelling when configured (R3).
    """
    cfg = cfg or load_config()
    sc, p = cfg["data"]["stockcode_col"], cfg["data"]["price_col"]
    test_codes = [str(c).strip() for c in cfg["cleaning"]["test_stock_codes"]]

    df = df.copy()
    df[sc] = df[sc].astype(str).str.strip()

    is_test = df[sc].isin(test_codes) | df[sc].str.contains("|".join(test_codes), na=False, regex=True)
    is_zero_price = df[p] <= 0

    kept = df[~is_test].copy()

    manifest = {
        "test_code_lines_quarantined": int(is_test.sum()),
        "test_code_gbp_quarantined": float(_line_value(df[is_test], cfg).sum()),
        "zero_price_lines": int(is_zero_price.sum()),
        "zero_price_gbp": float(_line_value(df[is_zero_price], cfg).sum()),
        "zero_price_excluded_from_monetary": bool(cfg["cleaning"]["drop_zero_price_from_monetary"]),
    }
    if cfg["cleaning"]["drop_zero_price_from_monetary"]:
        kept = kept[kept[p] > 0].copy()
    return kept, manifest


def collapse_duplicate_lines(df: pd.DataFrame, cfg=None) -> tuple[pd.DataFrame, dict]:
    """Sum identical lines within one invoice (never drop_duplicates) (R3)."""
    cfg = cfg or load_config()
    inv, sc, q, p = (cfg["data"]["invoice_col"], cfg["data"]["stockcode_col"],
                     cfg["data"]["quantity_col"], cfg["data"]["price_col"])
    d = cfg["data"]["description_col"]
    key = [inv, sc, d]
    before = len(df)
    agg = df.groupby(key, as_index=False).agg(
        {q: "sum", p: "first", cfg["data"]["date_col"]: "first",
         "CustomerID": "first", cfg["data"]["country_col"]: "first"})
    manifest = {"duplicate_lines_collapsed": before - len(agg)}
    return agg, manifest


def to_invoice_grain(df: pd.DataFrame, cfg=None) -> pd.DataFrame:
    """Aggregate clean lines to INVOICE level (R5: transaction = invoice).

    invoice total = sum of net line values; invoice date = timestamp.
    """
    cfg = cfg or load_config()
    inv = cfg["data"]["invoice_col"]
    d = cfg["data"]["date_col"]
    cust = "CustomerID"
    val = _line_value(df, cfg)
    inv_tbl = (df.assign(_value=val)
               .groupby([inv, d, cust, cfg["data"]["country_col"]], as_index=False, dropna=False)
               .agg(total_value=("_value", "sum"))
               .rename(columns={inv: "Invoice", d: "InvoiceDate", cust: "CustomerID",
                                cfg["data"]["country_col"]: "Country"}))
    inv_tbl["grain"] = "invoice"
    return inv_tbl.reset_index(drop=True)


def split_population(invoices: pd.DataFrame, cfg=None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Split into identified (CustomerID present) and anonymous lines (R4).

    Anonymous lines are excluded from CLV fitting but reported (lines,
    invoices, GBP, share). Returns (identified_invoices, anonymous_invoices,
    manifest).
    """
    cfg = cfg or load_config()
    cust = invoices["CustomerID"].astype("object")
    # a valid customer id is present, non-null, and NOT the string "nan"/""/"NA"
    present = cust.notna()
    valid = present & ~cust.astype(str).str.strip().str.lower().isin(["", "nan", "none", "na"])
    identified = invoices[valid].copy()
    anonymous = invoices[~valid].copy()
    total_rev = float(invoices["total_value"].sum())
    manifest = {
        "identified_invoices": int(len(identified)),
        "identified_customers": int(identified["CustomerID"].nunique()),
        "identified_revenue_gbp": float(identified["total_value"].sum()),
        "anonymous_invoices": int(len(anonymous)),
        "anonymous_revenue_gbp": float(anonymous["total_value"].sum()),
        "anonymous_revenue_share": float(anonymous["total_value"].sum() / total_rev) if total_rev else 0.0,
    }
    return identified, anonymous, manifest


def clean_pipeline(df_raw: pd.DataFrame, cfg=None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Run the full cleaning pipeline and emit a manifest.

    Returns (identified_invoices, anonymous_invoices, manifest_df).
    """
    cfg = cfg or load_config()
    steps = []

    def rec(step, n_in, inv_in, gbp_in, n_out, inv_out, gbp_out, note=""):
        steps.append({"step": step, "lines_in": int(n_in), "invoices_in": int(inv_in),
                      "gbp_in": round(float(gbp_in), 2), "lines_out": int(n_out),
                      "invoices_out": int(inv_out), "gbp_out": round(float(gbp_out), 2),
                      "delta_gbp": round(float(gbp_out) - float(gbp_in), 2), "note": note})

    raw_val = _line_value(df_raw, cfg)
    rec("raw_lines", len(df_raw), df_raw[cfg["data"]["invoice_col"]].nunique(),
        raw_val.sum(), len(df_raw), df_raw[cfg["data"]["invoice_col"]].nunique(), raw_val.sum(),
        "loaded both sheets")

    net, cancel_man = net_cancellations(df_raw, cfg)
    rec("net_cancellations", len(df_raw), df_raw[cfg["data"]["invoice_col"]].nunique(),
        raw_val.sum(), len(net), net[cfg["data"]["invoice_col"]].nunique(),
        _line_value(net, cfg).sum(), "C-invoices netted at invoice level")

    kept, test_man = apply_test_and_zero_rules(net, cfg)
    rec("test_zero_rules", len(net), net[cfg["data"]["invoice_col"]].nunique(),
        _line_value(net, cfg).sum(), len(kept), kept[cfg["data"]["invoice_col"]].nunique(),
        _line_value(kept, cfg).sum(), f"quarantined {test_man['test_code_lines_quarantined']} test lines")

    collapsed, dup_man = collapse_duplicate_lines(kept, cfg)
    rec("collapse_duplicates", len(kept), kept[cfg["data"]["invoice_col"]].nunique(),
        _line_value(kept, cfg).sum(), len(collapsed), collapsed[cfg["data"]["invoice_col"]].nunique(),
        _line_value(collapsed, cfg).sum(), "identical lines summed per invoice")

    invoices = to_invoice_grain(collapsed, cfg)
    rec("invoice_grain", len(collapsed), collapsed[cfg["data"]["invoice_col"]].nunique(),
        _line_value(collapsed, cfg).sum(), len(invoices), invoices["Invoice"].nunique(),
        invoices["total_value"].sum(), "aggregated to invoice totals")

    identified, anonymous, pop_man = split_population(invoices, cfg)
    rec("split_population", len(invoices), invoices["Invoice"].nunique(),
        invoices["total_value"].sum(), len(identified), identified["Invoice"].nunique(),
        identified["total_value"].sum(), "anonymous lines reported, excluded from modelling")

    manifest = {
        "reconciliation": steps,
        "cancellations": cancel_man,
        "test_zero": test_man,
        "duplicates": dup_man,
        "population": pop_man,
        "identified_invoices_final": int(len(identified)),
        "identified_customers_final": int(identified["CustomerID"].nunique()),
        "modelled_revenue_gbp": float(identified["total_value"].sum()),
    }
    return identified, anonymous, manifest
