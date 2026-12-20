"""T7: client for the ShipFast partner API (mock_api/server.py)."""
from __future__ import annotations

import datetime as dt
import time

import requests

RETRY_STATUSES = {429, 500, 502, 503, 504}


class ApiError(Exception):
    """Raised for API failures. `status` is the HTTP status code, or None for a timeout/connection error."""

    def __init__(self, status, message=""):
        super().__init__(f"API error {status}: {message}")
        self.status = status


def _retry_after_seconds(response) -> float | None:
    """The Retry-After header in seconds, or None if it is missing or not a number."""
    value = response.headers.get("Retry-After")
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


class ApiClient:
    def __init__(self, base_url, api_key, timeout=2.0, max_retries=4, backoff=0.5, sleep=time.sleep):
        """Keep every argument. Always wait with self.sleep (never time.sleep directly): tests replace it."""
        self.base_url = base_url
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff = backoff
        self.sleep = sleep
        self._rates_cache: dict[dt.date, dict] = {}
        self._no_rates: set[dt.date] = set()  # days the API answered 404 for

    def get_json(self, path, params=None):
        """GET base_url + path with retries. Returns the parsed JSON body."""
        url = self.base_url + path
        headers = {"X-API-Key": self.api_key}
        last_status = None

        for attempt in range(self.max_retries + 1):  # 1 request + max_retries retries
            wait = None
            try:
                response = requests.get(url, params=params, headers=headers, timeout=self.timeout)
            except (requests.Timeout, requests.ConnectionError):
                last_status = None  # retryable, and there is no HTTP status
            else:
                last_status = response.status_code
                if last_status == 200:
                    return response.json()
                if last_status not in RETRY_STATUSES:
                    raise ApiError(last_status, f"GET {path} failed")  # 401, 404, ...: no retry
                wait = _retry_after_seconds(response)

            if attempt == self.max_retries:
                break
            # Before retry number k (k = attempt = 0, 1, 2, ...): Retry-After if given, else backoff * 2**k.
            self.sleep(wait if wait is not None else self.backoff * 2 ** attempt)

        raise ApiError(last_status, f"GET {path} failed after {self.max_retries} retries")

    def get_rates(self, day: dt.date) -> dict:
        """Rates for `day` (or the closest earlier day that has rates, at most 7 days back). Cached."""
        if isinstance(day, dt.datetime):
            day = day.date()
        if day in self._rates_cache:
            return self._rates_cache[day]

        for back in range(8):  # the day itself, then up to 7 days back
            candidate = day - dt.timedelta(days=back)
            if candidate in self._no_rates:
                continue
            if candidate in self._rates_cache:
                rates = self._rates_cache[candidate]
                break
            try:
                rates = self.get_json("/rates", params={"date": candidate.isoformat()})["rates"]
            except ApiError as e:
                if e.status == 404:  # no rates that day (Sunday, holiday): try the day before
                    self._no_rates.add(candidate)
                    continue
                raise
            self._rates_cache[candidate] = rates
            break
        else:
            raise ApiError(404, f"no rates for {day} or the 7 days before")

        self._rates_cache[day] = rates
        return rates

    def get_rate(self, day: dt.date, currency: str) -> float:
        """Units of `currency` per 1 USD on `day`. USD is always 1.0 (no request)."""
        currency = currency.strip().upper()
        if currency == "USD":
            return 1.0
        rates = self.get_rates(day)
        if currency not in rates:
            raise ApiError(None, f"no {currency} rate for {day}")
        return float(rates[currency])

    def get_all_customers(self) -> list:
        """Every customer, following next_page until it is null."""
        customers = []
        page = 1
        while page is not None:
            data = self.get_json("/customers", params={"page": page})
            customers.extend(data["items"])
            page = data.get("next_page")
        return customers
