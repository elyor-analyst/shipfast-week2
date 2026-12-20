"""T1–T3: one test for every example and rule in DATASET.md §5."""
import datetime as dt
from decimal import Decimal

import pytest

from shipfast.parsing import normalize_phone, parse_amount, parse_date, parse_datetime, parse_weight

D = Decimal


# ---------------------------------------------------------------- parse_amount

@pytest.mark.parametrize("raw, expected", [
    ("125 000", D("125000.00")),
    ("1,250.50", D("1250.50")),
    ("1.250,50", D("1250.50")),
    ("$12.50", D("12.50")),
    ("98 000 so'm", D("98000.00")),
    ("98000 som", D("98000.00")),
    ("12,50", D("12.50")),
    ("12,5", D("12.50")),
    ("125,000", D("125000.00")),
    ("1.250.000", D("1250000.00")),
    ("1\u00a0250\u202f000\u2009UZS", D("1250000.00")),
    ("-12.50", D("-12.50")),
    ("150 KZT", D("150.00")),
    ("7 usd", D("7.00")),
    (1250, D("1250.00")),
    (D("12.5"), D("12.50")),
])
def test_amount_valid(raw, expected):
    result = parse_amount(raw)
    assert result == expected
    assert result.as_tuple().exponent == -2  # exactly 2 decimal places


@pytest.mark.parametrize("raw", [None, "", "   ", "-", "n/a", "N/A", "na", "NULL", "None"])
def test_amount_empty(raw):
    assert parse_amount(raw) is None


@pytest.mark.parametrize("raw", [
    "12.345",      # one separator followed by 3 digits is a thousands separator -> 12345.00, so check 4
    "12.3456",     # more than 2 decimals
    "1.25.000",    # bad grouping
    "1234,567",    # first group has more than 3 digits
    "99.999.99",   # last group is not 3 digits
    "12.",         # separator with nothing after it
    "abc",
    "12a",
    "--5",
    D("1.234"),
    1.5,           # float is not accepted
])
def test_amount_invalid(raw):
    if raw == "12.345":
        assert parse_amount(raw) == D("12345.00")
        return
    with pytest.raises(ValueError):
        parse_amount(raw)


# ---------------------------------------------------------------- parse_datetime / parse_date

@pytest.mark.parametrize("raw, expected", [
    ("2026-11-03 14:22:05", dt.datetime(2026, 11, 3, 14, 22, 5)),
    ("2026-11-03 14:22", dt.datetime(2026, 11, 3, 14, 22)),
    ("2026-11-03T14:22:05", dt.datetime(2026, 11, 3, 14, 22, 5)),
    ("03.11.2026 14:22", dt.datetime(2026, 11, 3, 14, 22)),
    ("03.11.2026 14:22:05", dt.datetime(2026, 11, 3, 14, 22, 5)),
    ("11/03/2026 14:22", dt.datetime(2026, 11, 3, 14, 22)),
    ("2026-11-03T09:22:05Z", dt.datetime(2026, 11, 3, 14, 22, 5)),
    ("2026-11-03T12:22:05+03:00", dt.datetime(2026, 11, 3, 14, 22, 5)),
    ("2026-11-03T14:22:05+05:00", dt.datetime(2026, 11, 3, 14, 22, 5)),
    ("  2026-11-03 14:22  ", dt.datetime(2026, 11, 3, 14, 22)),
    ("1795879181", dt.datetime(2026, 11, 28, 20, 19, 41)),   # epoch seconds: 15:19:41 UTC
    ("999999999", dt.datetime(2001, 9, 9, 6, 46, 39)),       # 9 digits
])
def test_datetime_valid(raw, expected):
    result = parse_datetime(raw)
    assert result == expected
    assert result.tzinfo is None


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_datetime_empty(raw):
    assert parse_datetime(raw) is None


@pytest.mark.parametrize("raw", [
    "31.11.2026 10:00",   # impossible date
    "2026-02-30 10:00",
    "2026-11-03",         # a date without a time
    "03.11.2026",
    "13/01/2026 10:00",   # month 13 in the US format
    "2026-11-03 25:00",
    "12345678",           # 8 digits is not an epoch
    "123456789012",       # 12 digits
    "yesterday",
])
def test_datetime_invalid(raw):
    with pytest.raises(ValueError):
        parse_datetime(raw)


@pytest.mark.parametrize("raw, expected", [
    ("2026-11-05", dt.date(2026, 11, 5)),
    ("05.11.2026", dt.date(2026, 11, 5)),
    ("11/05/2026", dt.date(2026, 11, 5)),
    (" 2026-11-05 ", dt.date(2026, 11, 5)),
])
def test_date_valid(raw, expected):
    assert parse_date(raw) == expected


@pytest.mark.parametrize("raw", [None, "", "  "])
def test_date_empty(raw):
    assert parse_date(raw) is None


@pytest.mark.parametrize("raw", ["31.11.2026", "2026-11-05 10:00", "soon", "2026/11/05"])
def test_date_invalid(raw):
    with pytest.raises(ValueError):
        parse_date(raw)


# ---------------------------------------------------------------- parse_weight

@pytest.mark.parametrize("raw, expected", [
    ("1.5", 1.5), ("1,5", 1.5), ("2.25 kg", 2.25), ("2.25kg", 2.25), ("0.7KG", 0.7),
    ("1500g", 1.5), ("1500 G", 1.5), ("3", 3.0), ("1234g", 1.234), ("5 Kg", 5.0),
    ("-2", -2.0), ("-1.5", -1.5),   # parsed; T4 then rejects them as BAD_WEIGHT
])
def test_weight_valid(raw, expected):
    assert parse_weight(raw) == expected


@pytest.mark.parametrize("raw", [None, "", "  "])
def test_weight_empty(raw):
    assert parse_weight(raw) is None


@pytest.mark.parametrize("raw", ["heavy", "1.5 lb", "1.5  kg", "--2", "1.2.3", "kg"])
def test_weight_invalid(raw):
    with pytest.raises(ValueError):
        parse_weight(raw)


# ---------------------------------------------------------------- normalize_phone

@pytest.mark.parametrize("raw, expected", [
    ("+998 90 123 45 67", "+998901234567"),
    ("998901234567", "+998901234567"),
    ("90-123-45-67", "+998901234567"),
    ("(90) 123 4567", "+998901234567"),
    ("8 90 123-45-67", "+998901234567"),
    ("n/a", None),
    ("", None),
    (None, None),
    ("12345", None),
    ("+7 701 123 4567", None),   # 11 digits: not Uzbek
])
def test_phone(raw, expected):
    assert normalize_phone(raw) == expected
