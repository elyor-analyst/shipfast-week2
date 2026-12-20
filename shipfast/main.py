"""T10: the pipeline.

    python -m shipfast.main --data data --out out --api-url http://localhost:8000 --api-key dev-key [--dsn ...]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys

import pandas as pd

from .api import ApiClient
from .cleaning import clean_shipments, load_reference, read_shipments
from .events import delivery_metrics, read_events
from .load import load_shipments
from .report import carrier_report


# ---------------------------------------------------------------- CSV formatting helpers

def _missing(value) -> bool:
    return value is None or (not isinstance(value, str) and pd.isna(value))


def fmt_datetime(value) -> str:
    return "" if _missing(value) else pd.Timestamp(value).strftime("%Y-%m-%d %H:%M:%S")


def fmt_date(value) -> str:
    if _missing(value):
        return ""
    if isinstance(value, dt.datetime):
        value = value.date()
    return value.strftime("%Y-%m-%d")


def fmt_number(decimals: int):
    def fmt(value) -> str:
        return "" if _missing(value) else f"{float(value):.{decimals}f}"
    return fmt


def fmt_bool(value) -> str:
    return "" if _missing(value) else ("true" if value else "false")


def fmt_text(value) -> str:
    return "" if _missing(value) else str(value)


def write_csv(df: pd.DataFrame, path: pathlib.Path, formats: dict) -> None:
    """Write df with every column turned into text by its formatter (fmt_text if not given)."""
    out = pd.DataFrame({col: [formats.get(col, fmt_text)(v) for v in df[col]] for col in df.columns},
                       columns=list(df.columns))
    out.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


# ---------------------------------------------------------------- the pipeline

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--api-url", required=True)
    ap.add_argument("--api-key", required=True)
    ap.add_argument("--dsn", help="optional: also load the clean shipments into PostgreSQL")
    a = ap.parse_args(argv)

    data = pathlib.Path(a.data)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Reference data and shipments -> clean + rejects (T4).
    carriers, cities = load_reference(data)
    raw = read_shipments(data / "shipments.csv")
    clean, rejects = clean_shipments(raw, carriers, cities)

    # 2. Events (T5) -> delivery metrics (T6).
    events, event_stats = read_events(data / "events")
    metrics = delivery_metrics(clean, events)

    # 3. Carrier report with rates from the API (T7, T8).
    client = ApiClient(a.api_url, a.api_key)
    report = carrier_report(clean, metrics, carriers, client.get_rate)

    # 4. All customers (T7).
    customers = client.get_all_customers()

    # 5. Optional load into PostgreSQL (T9).
    if a.dsn:
        load_shipments(clean, a.dsn)

    # Output files.
    write_csv(clean, out / "clean_shipments.csv", {
        "created_at": fmt_datetime, "updated_at": fmt_datetime, "promised_date": fmt_date,
        "weight_kg": fmt_number(3), "cost": fmt_number(2),
    })
    write_csv(rejects, out / "rejects.csv", {})
    write_csv(metrics, out / "delivery_metrics.csv", {
        "delivered_at": fmt_datetime, "transit_hours": fmt_number(2), "on_time": fmt_bool,
    })
    write_csv(report, out / "carrier_report.csv", {
        "on_time_rate": fmt_number(4), "avg_transit_hours": fmt_number(2), "revenue_usd": fmt_number(2),
    })

    counts = rejects["reason"].value_counts()
    summary = {
        "rows_read": len(raw),
        "clean": len(clean),
        "rejected": len(rejects),
        "rejects_by_reason": {reason: int(counts[reason]) for reason in sorted(counts.index)},
        "events": event_stats,
        "customers": len(customers),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
