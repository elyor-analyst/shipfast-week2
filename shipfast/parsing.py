"""T1–T3: parsing helpers. Rules: TASKS.md and DATASET.md."""
from __future__ import annotations

import datetime as dt
import re
from decimal import Decimal, InvalidOperation

# Tashkent is UTC+5 all year (no daylight saving).
TASHKENT = dt.timezone(dt.timedelta(hours=5))

# ---------------------------------------------------------------- T1: money

EMPTY_TOKENS = {"", "-", "n/a", "na", "null", "none"}

# Whitespace (Python's \s already covers U+00A0, U+202F and U+2009, listed explicitly for clarity),
# the dollar sign and the currency words that are removed before parsing.
_MONEY_JUNK = re.compile(r"[\s\u00a0\u202f\u2009]+|\$|so'm|som|uzs|usd|kzt", re.IGNORECASE)
_DIGITS = re.compile(r"[0-9]+")
_GROUPED = re.compile(r"[0-9]{1,3}(?:X[0-9]{3})+")  # "X" is replaced by the real separator below


def _check_grouping(int_part: str, sep: str) -> str:
    """'1.250.000' with sep '.' -> '1250000'. First group 1-3 digits, every later group exactly 3."""
    pattern = _GROUPED.pattern.replace("X", re.escape(sep))
    if not re.fullmatch(pattern, int_part):
        raise ValueError(f"bad thousands grouping: {int_part!r}")
    return int_part.replace(sep, "")


def _to_two_decimals(d: Decimal) -> Decimal:
    if not d.is_finite():
        raise ValueError(f"not a finite amount: {d!r}")
    if d.as_tuple().exponent < -2:
        raise ValueError(f"more than 2 decimals: {d!r}")
    return d.quantize(Decimal("0.01"))


def parse_amount(value) -> Decimal | None:
    """T1. A money string (or int/Decimal) -> Decimal with exactly 2 decimals, None if empty, ValueError if invalid."""
    if value is None:
        return None
    if isinstance(value, bool):  # bool is a subclass of int, but True is not an amount
        raise ValueError("a bool is not an amount")
    if isinstance(value, int):
        return Decimal(value).quantize(Decimal("0.01"))
    if isinstance(value, Decimal):
        return _to_two_decimals(value)
    if not isinstance(value, str):
        raise ValueError(f"unsupported type: {type(value).__name__}")

    if value.strip().lower() in EMPTY_TOKENS:
        return None

    s = _MONEY_JUNK.sub("", value)

    sign = ""
    if s.startswith("-"):
        sign, s = "-", s[1:]

    if not s or not re.fullmatch(r"[0-9.,]+", s):
        raise ValueError(f"not an amount: {value!r}")

    if "." in s and "," in s:
        # Both present: the one that comes last is the decimal separator.
        dec = "." if s.rfind(".") > s.rfind(",") else ","
        thou = "," if dec == "." else "."
        int_part, _, frac = s.rpartition(dec)
        if dec in int_part or not frac:  # the decimal separator: once, with digits after it
            raise ValueError(f"not an amount: {value!r}")
        int_part = _check_grouping(int_part, thou)
    elif "." in s or "," in s:
        sep = "." if "." in s else ","
        parts = s.split(sep)
        if len(parts) == 2 and 1 <= len(parts[1]) <= 2:
            int_part, frac = parts  # once, followed by 1-2 digits: decimal separator
        elif len(parts) > 2 or len(parts[1]) == 3:
            int_part, frac = _check_grouping(s, sep), ""  # thousands separator
        else:
            raise ValueError(f"not an amount: {value!r}")  # e.g. '12.5000' or '12.'
    else:
        int_part, frac = s, ""

    if not _DIGITS.fullmatch(int_part) or (frac and not _DIGITS.fullmatch(frac)):
        raise ValueError(f"not an amount: {value!r}")
    if len(frac) > 2:
        raise ValueError(f"more than 2 decimals: {value!r}")

    try:
        result = Decimal(f"{sign}{int_part}.{frac or '0'}")
    except InvalidOperation as e:  # pragma: no cover - the regexes above already guarantee digits
        raise ValueError(f"not an amount: {value!r}") from e
    return result.quantize(Decimal("0.01"))


# ---------------------------------------------------------------- T2: dates and datetimes

_TIME = r"(?P<H>\d{2}):(?P<M>\d{2})(?::(?P<S>\d{2}))?"
_ISO_DT = re.compile(r"(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})[ T]" + _TIME + r"(?P<tz>Z|[+-]\d{2}:\d{2})?")
_DOT_DT = re.compile(r"(?P<d>\d{2})\.(?P<m>\d{2})\.(?P<y>\d{4}) " + _TIME)
_US_DT = re.compile(r"(?P<m>\d{2})/(?P<d>\d{2})/(?P<y>\d{4}) " + _TIME)
_EPOCH = re.compile(r"\d{9,11}")

_ISO_D = re.compile(r"(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})")
_DOT_D = re.compile(r"(?P<d>\d{2})\.(?P<m>\d{2})\.(?P<y>\d{4})")
_US_D = re.compile(r"(?P<m>\d{2})/(?P<d>\d{2})/(?P<y>\d{4})")


def _to_tashkent_naive(aware: dt.datetime) -> dt.datetime:
    return aware.astimezone(TASHKENT).replace(tzinfo=None)


def _parse_offset(tz: str) -> dt.timezone:
    if tz == "Z":
        return dt.timezone.utc
    sign = 1 if tz[0] == "+" else -1
    hours, minutes = int(tz[1:3]), int(tz[4:6])
    if hours > 23 or minutes > 59:
        raise ValueError(f"bad offset: {tz!r}")
    return dt.timezone(sign * dt.timedelta(hours=hours, minutes=minutes))


def parse_datetime(value) -> dt.datetime | None:
    """T2. Any supported timestamp -> NAIVE datetime in Tashkent local time (UTC+5). None if empty."""
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        return _to_tashkent_naive(value) if value.tzinfo else value
    if not isinstance(value, str):
        raise ValueError(f"unsupported type: {type(value).__name__}")

    s = value.strip()
    if not s:
        return None

    if _EPOCH.fullmatch(s):  # Unix epoch seconds, UTC
        return _to_tashkent_naive(dt.datetime.fromtimestamp(int(s), tz=dt.timezone.utc))

    for pattern in (_ISO_DT, _DOT_DT, _US_DT):
        m = pattern.fullmatch(s)
        if not m:
            continue
        g = m.groupdict()
        # dt.datetime() itself raises ValueError for impossible dates like 31.11.2026 or 25:00.
        naive = dt.datetime(int(g["y"]), int(g["m"]), int(g["d"]),
                            int(g["H"]), int(g["M"]), int(g["S"] or 0))
        tz = g.get("tz")
        if tz:
            return _to_tashkent_naive(naive.replace(tzinfo=_parse_offset(tz)))
        return naive  # no offset: already Tashkent local time

    raise ValueError(f"not a datetime: {value!r}")


def parse_date(value) -> dt.date | None:
    """T2. YYYY-MM-DD, DD.MM.YYYY or MM/DD/YYYY -> date. None if empty."""
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        raise ValueError("a datetime is not a date")
    if isinstance(value, dt.date):
        return value
    if not isinstance(value, str):
        raise ValueError(f"unsupported type: {type(value).__name__}")

    s = value.strip()
    if not s:
        return None
    for pattern in (_ISO_D, _DOT_D, _US_D):
        m = pattern.fullmatch(s)
        if m:
            return dt.date(int(m["y"]), int(m["m"]), int(m["d"]))
    raise ValueError(f"not a date: {value!r}")


# ---------------------------------------------------------------- T3: weight and phone

# A leading minus is parsed (T4 rejects weights <= 0, so it must be able to see them).
_WEIGHT = re.compile(r"(?P<num>-?\d+(?:[.,]\d+)?) ?(?P<unit>kg|g)?", re.IGNORECASE)


def parse_weight(value) -> float | None:
    """T3. '1.5', '1,5', '2.25 kg', '1500g' -> kilograms rounded to 3 decimals. None if empty."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"unsupported type: {type(value).__name__}")
    s = value.strip()
    if not s:
        return None
    m = _WEIGHT.fullmatch(s)
    if not m:
        raise ValueError(f"not a weight: {value!r}")
    number = Decimal(m["num"].replace(",", "."))  # Decimal avoids float surprises before rounding
    if (m["unit"] or "kg").lower() == "g":
        number = number / 1000
    return round(float(number), 3)


def normalize_phone(value) -> str | None:
    """T3. Any Uzbek phone spelling -> '+998XXXXXXXXX', or None if it isn't a valid Uzbek number."""
    if value is None:
        return None
    digits = re.sub(r"[^0-9]", "", str(value))
    if len(digits) == 12 and digits.startswith("998"):
        return "+" + digits
    if len(digits) == 9:
        return "+998" + digits
    if len(digits) == 10 and digits.startswith("8"):
        return "+998" + digits[-9:]
    return None
