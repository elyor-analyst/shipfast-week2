"""T8: carrier report."""
from __future__ import annotations

import pandas as pd

REPORT_COLUMNS = ["carrier_code", "carrier_name", "shipments", "delivered", "on_time_rate",
                  "avg_transit_hours", "revenue_usd"]


def _present(value) -> bool:
    """True unless the value is None / NaN / NaT."""
    return value is not None and not pd.isna(value)


def carrier_report(clean: pd.DataFrame, metrics: pd.DataFrame, carriers: list[dict], get_rate) -> pd.DataFrame:
    """T8. One row per carrier in carriers.json, sorted by carrier_code. get_rate(date, currency) -> float."""
    # Cancelled shipments are excluded from every column.
    active = clean[clean["status"] != "cancelled"]
    joined = active.merge(metrics[["shipment_id", "delivered_at", "transit_hours", "on_time"]],
                          on="shipment_id", how="left")
    by_carrier: dict[str, list[dict]] = {}
    for rec in joined.to_dict("records"):
        by_carrier.setdefault(str(rec["carrier_code"]).strip().upper(), []).append(rec)

    rate_cache: dict = {}

    def rate(day, currency):
        key = (day, currency)
        if key not in rate_cache:
            rate_cache[key] = get_rate(day, currency)
        return rate_cache[key]

    rows = []
    for carrier in sorted(carriers, key=lambda c: str(c["code"]).strip().upper()):
        code = str(carrier["code"]).strip().upper()
        recs = by_carrier.get(code, [])

        delivered = [r for r in recs if _present(r["delivered_at"])]
        known_on_time = [r["on_time"] for r in recs if _present(r["on_time"])]
        transit = [float(r["transit_hours"]) for r in delivered if _present(r["transit_hours"])]

        revenue = sum(float(r["cost"]) / rate(pd.Timestamp(r["created_at"]).date(), str(r["currency"]).strip().upper())
                      for r in recs)

        rows.append({
            "carrier_code": code,
            "carrier_name": carrier["name"],
            "shipments": len(recs),
            "delivered": len(delivered),
            "on_time_rate": (round(sum(bool(v) for v in known_on_time) / len(known_on_time), 4)
                             if known_on_time else None),
            "avg_transit_hours": round(sum(transit) / len(transit), 2) if transit else None,
            "revenue_usd": round(revenue, 2) if recs else 0.0,
        })

    report = pd.DataFrame({col: pd.Series([r[col] for r in rows], dtype=object) for col in REPORT_COLUMNS})
    for col in ("shipments", "delivered"):
        report[col] = report[col].astype(int)
    report["revenue_usd"] = report["revenue_usd"].astype(float)
    return report.reset_index(drop=True)
