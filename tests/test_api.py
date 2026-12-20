"""T7: ApiClient against the real mock server (in a thread) and against fake responses."""
import datetime as dt
import pathlib
import sys
import threading
import time

import pytest
import requests

from shipfast.api import ApiClient, ApiError

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "mock_api"))
from server import make_server  # noqa: E402


@pytest.fixture()
def server():
    srv = make_server(port=0, slow_seconds=1.0)  # port 0: the OS picks a free port
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv, f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def make_client(url, **kw):
    waits = []
    return ApiClient(url, "dev-key", timeout=0.5, sleep=waits.append, **kw), waits


def test_rates_retry_and_cache(server):
    srv, url = server
    client, waits = make_client(url)
    day = dt.date(2026, 11, 3)
    rates = client.get_rates(day)
    assert rates["USD"] == 1.0 and "UZS" in rates
    time.sleep(0.2)                          # the server writes its log just after it answers
    n = len(srv.state.log)
    client.get_rates(day)                    # cached: no new request
    time.sleep(0.2)
    assert len(srv.state.log) == n


def test_rates_404_fallback(server):
    srv, url = server
    client, _ = make_client(url)
    sunday = dt.date(2026, 11, 1)
    assert client.get_rates(sunday) == client.get_rates(dt.date(2026, 10, 31))


def test_rate_usd_no_request(server):
    srv, url = server
    client, _ = make_client(url)
    assert client.get_rate(dt.date(2026, 11, 1), "USD") == 1.0
    assert srv.state.log == []


def test_all_customers_with_500_and_timeout(server):
    srv, url = server
    client, waits = make_client(url)
    customers = client.get_all_customers()
    assert len(customers) == 2500
    assert waits == [0.5, 0.5]               # page 2: 500, page 3: timeout -> one retry each


def test_wrong_key_raises_at_once(server):
    srv, url = server
    client = ApiClient(url, "wrong", sleep=lambda s: None)
    with pytest.raises(ApiError) as e:
        client.get_json("/customers", params={"page": 1})
    assert e.value.status == 401
    time.sleep(0.2)                          # the server writes its log just after it answers
    assert len(srv.state.log) == 1           # no retry


class FakeResponse:
    def __init__(self, status, body=None, headers=None):
        self.status_code, self._body, self.headers = status, body, headers or {}

    def json(self):
        return self._body


def test_backoff_retry_after_and_give_up(monkeypatch):
    answers = [FakeResponse(503), FakeResponse(429, headers={"Retry-After": "7"}),
               requests.Timeout(), FakeResponse(502), FakeResponse(500)]
    calls = []

    def fake_get(url, **kw):
        calls.append((url, kw))
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a

    monkeypatch.setattr(requests, "get", fake_get)
    waits = []
    client = ApiClient("http://x", "k", max_retries=4, backoff=0.5, sleep=waits.append)
    with pytest.raises(ApiError) as e:
        client.get_json("/rates", params={"date": "2026-11-03"})
    assert e.value.status == 500
    assert len(calls) == 5                   # max_retries + 1 requests
    assert waits == [0.5, 7.0, 2.0, 4.0]     # backoff * 2**k, Retry-After wins for k=1
    assert calls[0][0] == "http://x/rates"
    assert calls[0][1]["headers"] == {"X-API-Key": "k"} and calls[0][1]["timeout"] == 2.0


def test_timeout_status_is_none(monkeypatch):
    def fake_get(url, **kw):
        raise requests.ConnectionError()

    monkeypatch.setattr(requests, "get", fake_get)
    client = ApiClient("http://x", "k", max_retries=2, sleep=lambda s: None)
    with pytest.raises(ApiError) as e:
        client.get_json("/rates")
    assert e.value.status is None
