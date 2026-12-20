"""T9: idempotent load into PostgreSQL."""
from __future__ import annotations

import pandas as pd
import psycopg

DDL = """
CREATE SCHEMA IF NOT EXISTS shipfast;
CREATE TABLE IF NOT EXISTS shipfast.shipments (
    shipment_id    text PRIMARY KEY,
    customer_phone text,
    carrier_code   text NOT NULL,
    origin_city    text NOT NULL,
    dest_city      text NOT NULL,
    created_at     timestamp NOT NULL,
    promised_date  date,
    weight_kg      numeric(10,3) NOT NULL,
    cost           numeric(14,2) NOT NULL,
    currency       char(3) NOT NULL,
    status         text NOT NULL,
    updated_at     timestamp NOT NULL
);
"""


COLUMNS = ["shipment_id", "customer_phone", "carrier_code", "origin_city", "dest_city", "created_at",
           "promised_date", "weight_kg", "cost", "currency", "status", "updated_at"]

# Insert new ids; for an existing id, update only when the incoming row is newer than the stored one.
UPSERT = f"""
INSERT INTO shipfast.shipments ({", ".join(COLUMNS)})
VALUES ({", ".join(["%s"] * len(COLUMNS))})
ON CONFLICT (shipment_id) DO UPDATE SET
    {", ".join(f"{c} = EXCLUDED.{c}" for c in COLUMNS if c != "shipment_id")}
WHERE shipfast.shipments.updated_at < EXCLUDED.updated_at
"""


def _db_value(value):
    """pandas/numpy values -> plain Python values psycopg understands (NaN/NaT -> None)."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    if hasattr(value, "item"):  # numpy scalar (e.g. numpy.float64) -> Python scalar
        return value.item()
    return value


def load_shipments(clean, dsn: str) -> None:
    """T9. Create the table if needed and upsert `clean` (re-running must not duplicate; older data never wins)."""
    rows = [tuple(_db_value(rec[c]) for c in COLUMNS) for rec in clean[COLUMNS].to_dict("records")]
    with psycopg.connect(dsn) as conn:  # commits at the end of the block, rolls back on error
        conn.execute(DDL)
        with conn.cursor() as cur:
            cur.executemany(UPSERT, rows)
