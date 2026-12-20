"""T5–T6: tracking events and delivery metrics."""
from __future__ import annotations

import datetime as dt
import json
import pathlib

import pandas as pd

from .parsing import parse_datetime

EVENT_FIELDS = ["event_id", "shipment_id", "type", "ts"]
METRIC_COLUMNS = ["shipment_id", "delivered_at", "transit_hours", "on_time"]


def _is_empty(value) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _parse_line(line: str) -> dict | None:
    """One JSON line -> event dict with a naive Tashkent ts, or None if it is a bad line (DATASET.md §3)."""
    try:
        obj = json.loads(line)
    except ValueError:  # not valid JSON, e.g. a truncated line
        return None
    if not isinstance(obj, dict):
        return None
    if any(_is_empty(obj.get(field)) for field in EVENT_FIELDS):
        return None
    try:
        ts = parse_datetime(obj["ts"])
    except ValueError:
        return None
    return {"event_id": obj["event_id"], "shipment_id": obj["shipment_id"], "type": obj["type"], "ts": ts}


def read_events(folder) -> tuple[pd.DataFrame, dict]:
    """T5. Read every *.jsonl file in folder -> (events DataFrame, stats dict)."""
    files = sorted((p for p in pathlib.Path(folder).glob("*.jsonl") if p.is_file()), key=lambda p: p.name)
    stats = {"files": len(files), "lines": 0, "bad_lines": 0, "duplicates": 0, "events": 0}
    seen: set = set()
    rows = []

    for path in files:  # file-name order, lines top to bottom: the first occurrence wins
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue  # blank lines are skipped and not counted
            stats["lines"] += 1
            event = _parse_line(line)
            if event is None:
                stats["bad_lines"] += 1
            elif event["event_id"] in seen:
                stats["duplicates"] += 1
            else:
                seen.add(event["event_id"])
                rows.append(event)

    events = pd.DataFrame(rows, columns=EVENT_FIELDS)
    events["ts"] = pd.to_datetime(events["ts"])
    events = events.sort_values(["ts", "event_id"], kind="stable").reset_index(drop=True)
    stats["events"] = len(events)
    return events, stats


def _as_datetime(value) -> dt.datetime | None:
    """A datetime/Timestamp (or NaT/None) -> plain naive datetime or None."""
    if value is None or pd.isna(value):
        return None
    return pd.Timestamp(value).to_pydatetime()


def _as_date(value) -> dt.date | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, dt.datetime):  # also covers pandas Timestamp
        return value.date()
    return value


def delivery_metrics(clean: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """T6. One row per clean shipment: shipment_id, delivered_at, transit_hours, on_time."""
    # Earliest 'delivered' event per shipment whose ts is not before the shipment's created_at.
    delivered = events.loc[events["type"] == "delivered", ["shipment_id", "ts"]].copy()
    delivered["ts"] = pd.to_datetime(delivered["ts"])
    created = clean[["shipment_id", "created_at"]].copy()
    created["created_at"] = pd.to_datetime(created["created_at"])
    joined = created.merge(delivered, on="shipment_id", how="inner")
    joined = joined[joined["ts"] >= joined["created_at"]]  # earlier events: broken device clocks
    first_delivery = joined.groupby("shipment_id")["ts"].min().to_dict()

    rows = []
    for rec in clean.to_dict("records"):
        created_at = _as_datetime(rec["created_at"])
        promised = _as_date(rec.get("promised_date"))
        delivered_at = _as_datetime(first_delivery.get(rec["shipment_id"]))
        if rec["status"] == "cancelled":
            delivered_at = None  # cancelled is never delivered, whatever the events say

        transit_hours = on_time = None
        if delivered_at is not None:
            transit_hours = round((delivered_at - created_at).total_seconds() / 3600, 2)
            if promised is not None:
                on_time = delivered_at.date() <= promised
        rows.append({"shipment_id": rec["shipment_id"], "delivered_at": delivered_at,
                     "transit_hours": transit_hours, "on_time": on_time})

    # object dtype keeps None as None (not NaN/NaT) in the columns that may be empty.
    metrics = pd.DataFrame({col: pd.Series([r[col] for r in rows], dtype=object) for col in METRIC_COLUMNS})
    return metrics.sort_values("shipment_id", kind="stable").reset_index(drop=True)
