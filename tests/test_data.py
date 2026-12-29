"""Tests for data loading, schema validation and provenance (R1).

NOTE: these tests use SYNTHETIC data (seeded, labelled) — NOT the real
UCI Online Retail II file. They verify the data layer contract (column
normalization, hashing, schema validation) without downloading 45 MB.
"""
from __future__ import annotations

import hashlib


def test_sha256_file(tmp_path):
    from clv.data import sha256_file
    p = tmp_path / "a.txt"
    p.write_bytes(b"hello")
    assert sha256_file(str(p)) == hashlib.sha256(b"hello").hexdigest()


def test_synthetic_invoices_schema(synthetic_invoices):
    """The synthetic fixture must match the UCI schema so cleaning is exercised."""
    df = synthetic_invoices
    for col in ["InvoiceDate", "Invoice", "StockCode", "Description",
                "Quantity", "Price", "Customer ID", "Country"]:
        assert col in df.columns, col
    # cancellations and anonymous lines exist so R3/R4 are exercised
    assert df["Invoice"].astype(str).str.startswith("C").any()
    assert df["Customer ID"].isna().any()


def test_validate_schema_raises_on_missing(synthetic_invoices, config):
    from clv.data import validate_schema
    bad = synthetic_invoices.drop(columns=["Price"])
    try:
        validate_schema(bad, config)
        assert False, "expected ValueError"
    except ValueError as e:
        assert "missing_columns" in str(e)


def test_validate_schema_reports(synthetic_invoices, config):
    from clv.data import validate_schema
    # Build an already-normalized frame with CustomerID.
    df = synthetic_invoices.rename(columns={"Customer ID": "CustomerID"})
    # validate_schema checks expected_lines which the synthetic data won't match
    # -> bypass the count check by patching it via a copy of cfg.
    cfg2 = dict(config)
    cfg2["data"] = dict(config["data"])
    cfg2["data"]["expected_lines"] = len(df)
    schema = validate_schema(df, cfg2)
    assert "lines" in schema and schema["lines"] == len(df)
    assert "sha256" not in schema  # sha added by load_and_validate, not validate_schema
