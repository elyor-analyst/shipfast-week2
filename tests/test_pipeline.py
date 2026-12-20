"""T4, T5, T6, T8, T9 on tiny hand-made inputs, so every rule is checked on its own."""
import datetime as dt
import json
import os
from decimal import Decimal

import pandas as pd
import pytest

from shipfast.cleaning import clean_shipments
from shipfast.events import delivery_metrics, read_events
from shipfast.report import carrier_report

CARRIERS = [{"code": "SWF", "name": "Swift Cargo"}, {"code": "ORZ", "name": "Orzu Express"},
            {"code": "YLD", "name": "Yo'ldosh Freight"}]
CITIES = {"Tashkent": ["toshkent", "ташкент"], "Bukhara": ["buxoro"]}

GOOD = {"shipment_id": "SF-1", "customer_phone": "90-123-45-67", "carrier_code": " swf ",
        "origin_city": "  Toshkent ", "dest_city": "BUKHARA", "created_at": "2026-11-03 10:00",
        "promised_date": "05.11.2026", "weight_kg": "1500g", "cost": "125 000", "currency": " uzs ",
        "status": " In Transit ", "updated_at": "2026-11-03 10:00:00"}


def frame(*rows):
    return pd.DataFrame([{**GOOD, **r} for r in rows], dtype=str)


# ---------------------------------------------------------------- T4

def test_clean_row_is_normalised():
    clean, rejects = clean_shipments(frame({}), CARRIERS, CITIES)
    assert rejects.empty
    r = clean.iloc[0]
    assert r["customer_phone"] == "+998901234567"
    assert (r["carrier_code"], r["origin_city"], r["dest_city"]) == ("SWF", "Tashkent", "Bukhara")
    assert r["created_at"] == dt.datetime(2026, 11, 3, 10, 0)
    assert r["promised_date"] == dt.date(2026, 11, 5)
    assert r["weight_kg"] == 1.5 and r["cost"] == Decimal("125000.00")
    assert (r["currency"], r["status"]) == ("UZS", "in_transit")
    assert list(clean.columns) == ["shipment_id", "customer_phone", "carrier_code", "origin_city", "dest_city",
                                   "created_at", "promised_date", "weight_kg", "cost", "currency", "status",
                                   "updated_at"]


def test_missing_id_and_latest_version():
    raw = frame(
        {"shipment_id": "  "},                                                   # row 1: MISSING_ID
        {"shipment_id": "SF-2", "updated_at": "2026-11-04 10:00:00", "cost": "1"},
        {"shipment_id": " SF-2 ", "updated_at": "2026-11-03 10:00:00", "cost": "2"},  # older: dropped silently
        {"shipment_id": "SF-3", "updated_at": "2026-11-04 10:00:00", "cost": "3"},
        {"shipment_id": "SF-3", "updated_at": "2026-11-04 10:00:00", "cost": "4"},    # same time: later row wins
    )
    clean, rejects = clean_shipments(raw, CARRIERS, CITIES)
    assert rejects.to_dict("records") == [{"row": 1, "shipment_id": "", "reason": "MISSING_ID"}]
    assert clean["shipment_id"].tolist() == ["SF-2", "SF-3"]
    assert clean["cost"].tolist() == [Decimal("1.00"), Decimal("4.00")]


def test_invalid_latest_version_rejects_the_shipment():
    raw = frame({"updated_at": "2026-11-03 10:00:00"},
                {"updated_at": "2026-11-05 10:00:00", "cost": "free"})
    clean, rejects = clean_shipments(raw, CARRIERS, CITIES)
    assert clean.empty
    assert rejects.to_dict("records") == [{"row": 2, "shipment_id": "SF-1", "reason": "BAD_COST"}]


@pytest.mark.parametrize("change, reason", [
    ({"created_at": ""}, "BAD_DATE"),
    ({"promised_date": "31.11.2026"}, "BAD_DATE"),
    ({"weight_kg": "0"}, "BAD_WEIGHT"),
    ({"weight_kg": "-2"}, "BAD_WEIGHT"),
    ({"cost": "-5"}, "BAD_COST"),
    ({"carrier_code": "DHL"}, "UNKNOWN_CARRIER"),
    ({"dest_city": "Moscow"}, "UNKNOWN_CITY"),
    ({"status": "deliverd"}, "BAD_STATUS"),
    ({"created_at": "x", "weight_kg": "x", "status": "x"}, "BAD_DATE"),   # the first reason wins
])
def test_reject_reasons(change, reason):
    clean, rejects = clean_shipments(frame(change), CARRIERS, CITIES)
    assert clean.empty and rejects["reason"].tolist() == [reason]


def test_empty_promised_date_is_fine_and_canceled_spelling():
    clean, _ = clean_shipments(frame({"promised_date": "", "status": "Canceled", "customer_phone": "n/a"}),
                               CARRIERS, CITIES)
    r = clean.iloc[0]
    assert r["promised_date"] is None and r["customer_phone"] is None and r["status"] == "cancelled"


# ---------------------------------------------------------------- T5

def test_read_events(tmp_path):
    ok = {"event_id": "E1", "shipment_id": "SF-1", "type": "delivered", "ts": "2026-11-03T07:00:00Z"}
    (tmp_path / "2026-11-02.jsonl").write_text("\n".join([
        json.dumps(ok),
        "",                                              # blank: not counted
        '{"event_id": "E2", "shipment_id"',              # truncated: bad
        "[1, 2]",                                        # not an object: bad
        json.dumps({**ok, "event_id": "E3", "type": ""}),          # empty field: bad
        json.dumps({**ok, "event_id": "E4", "ts": "yesterday"}),   # bad ts
        json.dumps({**ok, "event_id": "E5", "ts": "2026-11-03T09:00:00+03:00"}),
    ]), encoding="utf-8")
    (tmp_path / "2026-11-03.jsonl").write_text(json.dumps({**ok, "ts": "2026-11-04T00:00:00Z"}),  # duplicate E1
                                               encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")

    events, stats = read_events(tmp_path)
    assert stats == {"files": 2, "lines": 7, "bad_lines": 4, "duplicates": 1, "events": 2}
    assert events["event_id"].tolist() == ["E5", "E1"]          # sorted by ts: 11:00 before 12:00
    assert events["ts"].tolist() == [dt.datetime(2026, 11, 3, 11), dt.datetime(2026, 11, 3, 12)]


# ---------------------------------------------------------------- T6

def _clean(*rows):
    base = {"created_at": dt.datetime(2026, 11, 3, 10), "promised_date": dt.date(2026, 11, 4),
            "status": "in_transit"}
    return pd.DataFrame([{**base, **r} for r in rows])


def _events(*rows):
    return pd.DataFrame([{"event_id": f"E{i}", "type": "delivered", **r} for i, r in enumerate(rows)])


def test_delivery_metrics():
    clean = _clean({"shipment_id": "A"}, {"shipment_id": "B", "status": "cancelled"},
                   {"shipment_id": "C"}, {"shipment_id": "D", "promised_date": None})
    events = _events(
        {"shipment_id": "A", "ts": dt.datetime(2026, 11, 3, 9)},        # before created_at: ignored
        {"shipment_id": "A", "ts": dt.datetime(2026, 11, 5, 12)},
        {"shipment_id": "A", "ts": dt.datetime(2026, 11, 4, 22, 30)},   # earliest valid
        {"shipment_id": "B", "ts": dt.datetime(2026, 11, 4)},           # cancelled: ignored
        {"shipment_id": "C", "ts": dt.datetime(2026, 11, 4), "type": "in_transit"},
        {"shipment_id": "D", "ts": dt.datetime(2026, 11, 3, 10)},       # same moment as created_at: counts
    )
    m = delivery_metrics(clean, events).set_index("shipment_id")
    assert m.loc["A", "delivered_at"] == dt.datetime(2026, 11, 4, 22, 30)
    assert m.loc["A", "transit_hours"] == 36.5 and m.loc["A", "on_time"] is True
    assert m.loc["B", "delivered_at"] is None and m.loc["B", "on_time"] is None
    assert m.loc["C", "delivered_at"] is None and m.loc["C", "transit_hours"] is None
    assert m.loc["D", "transit_hours"] == 0.0 and m.loc["D", "on_time"] is None


# ---------------------------------------------------------------- T8

def test_carrier_report():
    clean = pd.DataFrame([
        {"shipment_id": "A", "carrier_code": "SWF", "status": "delivered", "cost": Decimal("12800.00"),
         "currency": "UZS", "created_at": dt.datetime(2026, 11, 3, 10)},
        {"shipment_id": "B", "carrier_code": "SWF", "status": "in_transit", "cost": Decimal("10.00"),
         "currency": "USD", "created_at": dt.datetime(2026, 11, 3, 10)},
        {"shipment_id": "C", "carrier_code": "SWF", "status": "cancelled", "cost": Decimal("99.00"),
         "currency": "USD", "created_at": dt.datetime(2026, 11, 3, 10)},
        {"shipment_id": "D", "carrier_code": "ORZ", "status": "created", "cost": Decimal("5.00"),
         "currency": "USD", "created_at": dt.datetime(2026, 11, 3, 10)},
    ])
    metrics = pd.DataFrame([
        {"shipment_id": "A", "delivered_at": dt.datetime(2026, 11, 4), "transit_hours": 14.0, "on_time": True},
        {"shipment_id": "B", "delivered_at": None, "transit_hours": None, "on_time": None},
        {"shipment_id": "C", "delivered_at": dt.datetime(2026, 11, 4), "transit_hours": 1.0, "on_time": False},
        {"shipment_id": "D", "delivered_at": None, "transit_hours": None, "on_time": None},
    ])
    calls = []

    def get_rate(day, currency):
        calls.append((day, currency))
        return {"UZS": 12800.0, "USD": 1.0}[currency]

    rep = carrier_report(clean, metrics, CARRIERS, get_rate).set_index("carrier_code")
    assert list(rep.index) == ["ORZ", "SWF", "YLD"]
    swf = rep.loc["SWF"]
    assert (swf["shipments"], swf["delivered"]) == (2, 1)              # cancelled C excluded
    assert swf["on_time_rate"] == 1.0 and swf["avg_transit_hours"] == 14.0
    assert swf["revenue_usd"] == 11.0                                  # 12800/12800 + 10/1
    assert rep.loc["ORZ", "on_time_rate"] is None and rep.loc["ORZ", "revenue_usd"] == 5.0
    yld = rep.loc["YLD"]
    assert (yld["shipments"], yld["delivered"], yld["revenue_usd"]) == (0, 0, 0.0)
    assert yld["on_time_rate"] is None and yld["avg_transit_hours"] is None
    assert (dt.date(2026, 11, 3), "UZS") in calls


# ---------------------------------------------------------------- T9 (needs PostgreSQL: set SHIPFAST_DSN)

DSN = os.environ.get("SHIPFAST_DSN")


@pytest.mark.skipif(not DSN, reason="set SHIPFAST_DSN to run the PostgreSQL test")
def test_load_is_idempotent_and_older_never_wins():
    import psycopg

    from shipfast.load import load_shipments

    clean, _ = clean_shipments(frame({"shipment_id": "TEST-1", "updated_at": "2026-11-05 10:00:00"}),
                               CARRIERS, CITIES)
    with psycopg.connect(DSN) as conn:
        conn.execute("CREATE SCHEMA IF NOT EXISTS shipfast")
        conn.execute("DROP TABLE IF EXISTS shipfast.shipments")

    load_shipments(clean, DSN)
    load_shipments(clean, DSN)                                         # re-run: nothing changes
    older = clean.assign(updated_at=pd.Timestamp("2026-11-04 10:00:00"), status="lost")
    load_shipments(older, DSN)                                         # older version: ignored
    newer = clean.assign(updated_at=pd.Timestamp("2026-11-06 10:00:00"), status="delivered")
    load_shipments(newer, DSN)                                         # newer version: wins

    with psycopg.connect(DSN) as conn:
        rows = conn.execute("SELECT shipment_id, status, cost FROM shipfast.shipments").fetchall()
    assert rows == [("TEST-1", "delivered", Decimal("125000.00"))]
