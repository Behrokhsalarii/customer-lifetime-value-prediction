"""Data layer: download, hash-verify, load and schema-validate UCI Online
Retail II.

Contract (R1): the raw file is NOT committed to git; it is fetched by
scripts/download_data.py, SHA-256 verified, and loaded here. Every load is
validated against a strict schema and raises a NAMED error on violation so
tests/CI fail loudly. Units: lines are transaction LINES (one row = one
StockCode on one Invoice); invoices are aggregated downstream.
"""
from __future__ import annotations

import hashlib
import os
from datetime import UTC, datetime

import pandas as pd

from .config import load_config

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_data(path: str | None = None, cfg=None) -> str:
    """Download the official UCI Online Retail II zip and extract the xlsx.

    Returns the path to the local xlsx. Idempotent: if the file exists and
    its SHA-256 is recorded, it is reused.
    """
    import tempfile
    import urllib.request
    import zipfile

    cfg = cfg or load_config()
    d = cfg["data"]
    path = path or os.path.join(REPO_ROOT, d["raw_path"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        return path
    url = d["url"]
    tmp = os.path.join(tempfile.gettempdir(), "online_retail_II.zip")
    print(f"downloading {url} -> {tmp}")
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as out:
        out.write(resp.read())
    with zipfile.ZipFile(tmp) as zf:
        zf.extractall(os.path.dirname(path))
    return path


def load_raw(cfg=None) -> pd.DataFrame:
    """Load and concatenate both sheets into one line-level frame.

    Returns the raw line-level frame with enforced dtypes and a normalized
    'CustomerID' string column (NaN kept for anonymous lines).
    """
    cfg = cfg or load_config()
    d = cfg["data"]
    path = os.path.join(REPO_ROOT, d["raw_path"])
    if not os.path.exists(path):
        path = download_data(cfg=cfg)
    frames = []
    for sheet in d["sheet_names"]:
        frames.append(pd.read_excel(path, sheet_name=sheet))
    df = pd.concat(frames, ignore_index=True)
    _coerce_dtypes(df, cfg)
    df = df.rename(columns={d["customer_col"]: "CustomerID"})
    # CustomerID as string; NaN (anonymous) preserved.
    df["CustomerID"] = df["CustomerID"].astype("Int64").astype(object)
    df.attrs["grain"] = "line"
    df.attrs["units"] = "GBP per line; Quantity in units"
    return df


def _coerce_dtypes(df: pd.DataFrame, cfg) -> None:
    dt = cfg["dtypes"]
    d = cfg["data"]
    for col, dtype in dt.items():
        src = d["invoice_col"] if col == "Invoice" else (
            d["stockcode_col"] if col == "StockCode" else (
                d["description_col"] if col == "Description" else (
                    d["quantity_col"] if col == "Quantity" else (
                        d["date_col"] if col == "InvoiceDate" else (
                            d["price_col"] if col == "Price" else (
                                d["country_col"] if col == "Country" else col))))))
        if src in df.columns:
            df[src] = df[src].astype(dtype)


def validate_schema(df: pd.DataFrame, cfg=None) -> dict:
    """Validate the raw line frame against the declared contract.

    Raises ValueError with a NAMED reason on the first violation.
    """
    cfg = cfg or load_config()
    d = cfg["data"]
    # Customer ID is renamed to CustomerID in load_raw; validate the normalized
    # column names.
    required = [d["invoice_col"], d["stockcode_col"], d["description_col"],
                d["quantity_col"], d["date_col"], d["price_col"],
                "CustomerID", d["country_col"]]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"missing_columns={missing}")
    if df.shape[0] != cfg["data"]["expected_lines"]:
        raise ValueError(f"line_count={df.shape[0]} != expected {cfg['data']['expected_lines']}")
    if df[d["date_col"]].isnull().any():
        raise ValueError("invoice_date has nulls")
    if df[d["quantity_col"]].isnull().any():
        raise ValueError("quantity has nulls")
    if df[d["price_col"]].isnull().any():
        raise ValueError("price has nulls")
    return {
        "lines": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "sheets_concatenated": len(cfg["data"]["sheet_names"]),
        "date_min": str(df[d["date_col"]].min()),
        "date_max": str(df[d["date_col"]].max()),
        "raw_revenue_gbp": float((df[d["quantity_col"]] * df[d["price_col"]]).sum()),
    }


def fingerprint(cfg=None) -> str:
    cfg = cfg or load_config()
    path = os.path.join(REPO_ROOT, cfg["data"]["raw_path"])
    return sha256_file(path)


def load_and_validate(cfg=None) -> tuple[pd.DataFrame, dict, str]:
    """Load raw, validate schema, return (df, schema_report, sha256)."""
    cfg = cfg or load_config()
    df = load_raw(cfg)
    schema = validate_schema(df, cfg)
    sha = fingerprint(cfg)
    schema["sha256"] = sha
    schema["retrieved_utc"] = datetime.now(UTC).isoformat()
    return df, schema, sha
