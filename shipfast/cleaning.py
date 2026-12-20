"""T4: shipment cleaning."""
from __future__ import annotations

import json
import pathlib

import pandas as pd

from .parsing import normalize_phone, parse_amount, parse_date, parse_datetime, parse_weight  # noqa: F401

CLEAN_COLUMNS = ["shipment_id", "customer_phone", "carrier_code", "origin_city", "dest_city", "created_at",
                 "promised_date", "weight_kg", "cost", "currency", "status", "updated_at"]


def load_reference(data_dir) -> tuple[list[dict], dict]:
    """Given: returns (carriers, cities) from carriers.json and cities.json."""
    d = pathlib.Path(data_dir)
    carriers = json.loads((d / "carriers.json").read_text(encoding="utf-8"))["carriers"]
    cities = json.loads((d / "cities.json").read_text(encoding="utf-8"))
    return carriers, cities


def read_shipments(path) -> pd.DataFrame:
    """Given: every column as a string, empty cells as "" (not NaN)."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


REJECT_COLUMNS = ["row", "shipment_id", "reason"]
VALID_STATUSES = {"created", "in_transit", "delivered", "cancelled", "lost"}


def _text(value) -> str:
    """A cell as a string ("" for a missing cell), so .strip() never fails."""
    if value is None or (isinstance(value, float) and value != value):  # None or NaN
        return ""
    return str(value)


def normalize_status(value) -> str:
    """Trim, lower-case, '-' and spaces -> '_', and 'canceled' -> 'cancelled'."""
    s = _text(value).strip().lower().replace("-", "_").replace(" ", "_")
    return "cancelled" if s == "canceled" else s


def city_lookup(cities: dict) -> dict:
    """{casefolded canonical name or alias: canonical name}."""
    lookup = {}
    for canonical, aliases in cities.items():
        lookup[canonical.strip().casefold()] = canonical
        for alias in aliases:
            lookup[alias.strip().casefold()] = canonical
    return lookup


def _parses(fn, value) -> tuple[bool, object]:
    """(True, result) if fn(value) works, (False, None) if it raises ValueError."""
    try:
        return True, fn(value)
    except ValueError:
        return False, None


def _validate(rec: dict, carrier_codes: set, cities: dict) -> tuple[str | None, dict | None]:
    """Check one kept row in the order of TASKS.md. Returns (reason, None) or (None, clean_row)."""
    ok_created, created_at = _parses(parse_datetime, rec["created_at"])
    ok_promised, promised_date = _parses(parse_date, rec["promised_date"])
    if not ok_created or created_at is None or not ok_promised:
        return "BAD_DATE", None

    ok, weight = _parses(parse_weight, rec["weight_kg"])
    if not ok or weight is None or weight <= 0:
        return "BAD_WEIGHT", None

    ok, cost = _parses(parse_amount, rec["cost"])
    if not ok or cost is None or cost <= 0:
        return "BAD_COST", None

    carrier = _text(rec["carrier_code"]).strip().upper()
    if carrier not in carrier_codes:
        return "UNKNOWN_CARRIER", None

    origin = cities.get(_text(rec["origin_city"]).strip().casefold())
    dest = cities.get(_text(rec["dest_city"]).strip().casefold())
    if origin is None or dest is None:
        return "UNKNOWN_CITY", None

    status = normalize_status(rec["status"])
    if status not in VALID_STATUSES:
        return "BAD_STATUS", None

    return None, {
        "shipment_id": rec["shipment_id"],
        "customer_phone": normalize_phone(rec["customer_phone"]),
        "carrier_code": carrier,
        "origin_city": origin,
        "dest_city": dest,
        "created_at": created_at,
        "promised_date": promised_date,
        "weight_kg": weight,
        "cost": cost,
        "currency": _text(rec["currency"]).strip().upper(),
        "status": status,
        "updated_at": rec["updated_at"],
    }


def clean_shipments(raw: pd.DataFrame, carriers: list[dict], cities: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """T4. Returns (clean, rejects). See TASKS.md for the exact rules, columns and order."""
    carrier_codes = {_text(c["code"]).strip().upper() for c in carriers}
    city_names = city_lookup(cities)
    rejects = []

    # Steps 1 and 2: reject rows without an id, keep only the latest version of every shipment.
    latest: dict[str, dict] = {}
    for row_number, rec in enumerate(raw.to_dict("records"), start=1):  # row n = n-th data row
        shipment_id = _text(rec["shipment_id"]).strip()
        if not shipment_id:
            rejects.append({"row": row_number, "shipment_id": "", "reason": "MISSING_ID"})
            continue
        rec = {**rec, "shipment_id": shipment_id, "row": row_number,
               "updated_at": parse_datetime(_text(rec["updated_at"]))}
        best = latest.get(shipment_id)
        # ">=": on equal updated_at the later row in the file wins (we read top to bottom).
        if best is None or rec["updated_at"] >= best["updated_at"]:
            latest[shipment_id] = rec

    # Step 3: validate the kept version only. Older versions are dropped silently.
    clean_rows = []
    for rec in latest.values():
        reason, clean_row = _validate(rec, carrier_codes, city_names)
        if reason:
            rejects.append({"row": rec["row"], "shipment_id": rec["shipment_id"], "reason": reason})
        else:
            clean_rows.append(clean_row)

    clean = pd.DataFrame(clean_rows, columns=CLEAN_COLUMNS)
    # Keep real None (not NaN) in the columns that may be empty: object dtype stores None as it is.
    for col in ("customer_phone", "promised_date", "cost"):
        clean[col] = pd.Series([r[col] for r in clean_rows], index=clean.index, dtype=object)
    clean = clean.sort_values("shipment_id", kind="stable").reset_index(drop=True)
    rejects_df = (pd.DataFrame(rejects, columns=REJECT_COLUMNS)
                  .sort_values("row", kind="stable").reset_index(drop=True))
    rejects_df["row"] = rejects_df["row"].astype(int)
    return clean, rejects_df
