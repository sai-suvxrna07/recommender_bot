"""HTTP retry without a network."""

import aiohttp
import pytest
import requests

from external_calls import aiohttp_get, requests_get


def test_connection_errors_retry_then_raise(monkeypatch):
    def fail(_url, params=None, timeout=None):
        raise requests.ConnectionError("down")

    monkeypatch.setattr("external_calls.requests.get", fail)
    with pytest.raises(requests.ConnectionError):
        requests_get(
            "https://example.test/trailer",
            {"q": "x"},
            attempts=3,
            sleep=lambda _s: None,
        )


def test_a_final_429_is_returned(monkeypatch):
    class Response:
        status_code = 429

    monkeypatch.setattr("external_calls.requests.get", lambda *_a, **_k: Response())
    response = requests_get(
        "https://example.test/trailer", {"q": "x"}, attempts=2, sleep=lambda _s: None
    )
    assert response.status_code == 429


async def test_aiohttp_retries_a_429_and_a_dropped_connection(monkeypatch):
    sleeps = {"n": 0}

    async def quick(_seconds):
        sleeps["n"] += 1

    class Response:
        def __init__(self, status):
            self.status = status
            self.headers = {"Content-Type": "application/json"}

        async def read(self):
            return b'{"ok": true}'

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

    class Session:
        def __init__(self, *_args, **_kwargs):
            self.calls = 0

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        def get(self, _url):
            self.calls += 1
            if self.calls == 1:
                raise aiohttp.ClientConnectionError("reset")
            if self.calls == 2:
                return Response(429)
            return Response(200)

    holder = {}

    def build(*args, **kwargs):
        session = Session(*args, **kwargs)
        holder["session"] = session
        return session

    monkeypatch.setattr("external_calls.aiohttp.ClientSession", build)
    monkeypatch.setattr("external_calls.asyncio.sleep", quick)
    status, content_type, body = await aiohttp_get(
        "https://example.test/fact", attempts=3
    )
    assert status == 200
    assert content_type == "application/json"
    assert body == b'{"ok": true}'
    assert sleeps["n"] == 2
    assert holder["session"].calls == 3
