"""Timeouts and 429 backoff for HTTP calls this bot makes itself.

discord.py retries Discord 429s on its own. OpenAI's client retries a 429
when ``max_retries`` is set. This module covers YouTube, the random-fact
API, and the Bitcoin price API.
"""

from __future__ import annotations

import asyncio
import time

import aiohttp
import requests

EXTERNAL_TIMEOUT_SECONDS = 30
EXTERNAL_ATTEMPTS = 3
OPENAI_SDK_RETRIES = 2


def backoff_seconds(attempt: int, jitter: float = 0) -> float:
    """0.5s, then 1s, then 2s, plus an optional jitter term."""
    return 0.5 * (2**attempt) + jitter


def requests_get(
    url: str,
    params,
    timeout: float = EXTERNAL_TIMEOUT_SECONDS,
    attempts: int = EXTERNAL_ATTEMPTS,
    sleep=time.sleep,
):
    """GET with a timeout. A 429 or a dropped connection is tried again."""
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            response = requests.get(url, params=params, timeout=timeout)
        except (requests.Timeout, requests.ConnectionError) as exc:
            last_error = exc
            if attempt + 1 == attempts:
                raise
            sleep(backoff_seconds(attempt))
            continue
        if response.status_code == 429 and attempt + 1 < attempts:
            sleep(backoff_seconds(attempt))
            continue
        return response
    if last_error is not None:
        raise last_error
    raise RuntimeError("request ended without a response")


async def aiohttp_get(
    url: str,
    timeout: float = EXTERNAL_TIMEOUT_SECONDS,
    attempts: int = EXTERNAL_ATTEMPTS,
):
    """Return status, content type, and body. Retry 429 and connection failures."""
    client_timeout = aiohttp.ClientTimeout(total=timeout)
    last_error: Exception | None = None
    async with aiohttp.ClientSession(timeout=client_timeout) as session:
        for attempt in range(attempts):
            try:
                async with session.get(url) as response:
                    body = await response.read()
                    status = response.status
                    content_type = response.headers.get("Content-Type", "")
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                last_error = exc
                if attempt + 1 == attempts:
                    raise
                await asyncio.sleep(backoff_seconds(attempt))
                continue
            if status == 429 and attempt + 1 < attempts:
                await asyncio.sleep(backoff_seconds(attempt))
                continue
            return status, content_type, body
    if last_error is not None:
        raise last_error
    raise RuntimeError("request ended without a response")
