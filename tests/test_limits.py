"""Rate limits, cooldown text, and HTTP retry. No database and no network."""

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from command_log import status_for, token_count
from external_calls import EXTERNAL_TIMEOUT_SECONDS, backoff_seconds, requests_get
from limits import (
    USER_CAPACITY,
    USER_WINDOW_SECONDS,
    LlmLimiter,
    LlmRateLimit,
    cooldown_phrase,
    parse_daily_budget,
    seconds_until_utc_midnight,
)


def test_a_person_gets_five_calls_per_minute_and_a_denial_does_not_consume():
    now = {"t": 0.0}
    limiter = LlmLimiter(
        user_capacity=USER_CAPACITY,
        user_window_seconds=USER_WINDOW_SECONDS,
        guild_capacity=20,
        guild_window_seconds=60,
        clock=lambda: now["t"],
    )
    for _ in range(USER_CAPACITY):
        assert limiter.allow("ada", "guild").allowed
    denied = limiter.allow("ada", "guild")
    assert not denied.allowed
    assert denied.scope == "user"
    assert denied.retry_after == pytest.approx(USER_WINDOW_SECONDS / USER_CAPACITY)
    now["t"] = denied.retry_after
    assert limiter.allow("ada", "guild").allowed


def test_a_server_limit_is_separate_and_dms_have_no_server_bucket():
    now = {"t": 0.0}
    limiter = LlmLimiter(
        user_capacity=5,
        user_window_seconds=60,
        guild_capacity=1,
        guild_window_seconds=60,
        clock=lambda: now["t"],
    )
    assert limiter.allow("ada", "guild").allowed
    denied = limiter.allow("bao", "guild")
    assert not denied.allowed and denied.scope == "guild"
    assert limiter.allow("bao", None).allowed


def test_cooldown_phrase_and_daily_budget_parser():
    assert cooldown_phrase(0.2) == "1 second"
    assert cooldown_phrase(90) == "1 minute 30 seconds"
    assert parse_daily_budget(None) is None
    assert parse_daily_budget("  ") is None
    assert parse_daily_budget("25") == 25
    with pytest.raises(ValueError):
        parse_daily_budget("0")
    with pytest.raises(ValueError):
        parse_daily_budget("4.5")
    noon = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    assert seconds_until_utc_midnight(noon) == 12 * 60 * 60


def test_rate_limit_status_and_token_counts_ignore_text():
    error = LlmRateLimit(12, "user")
    assert status_for(error) == "rate_limited"
    assert token_count(18) == 18
    assert token_count(True) is None
    assert token_count("18") is None
    assert token_count(-1) is None


def test_a_429_is_retried_until_a_later_response(monkeypatch):
    calls = {"n": 0, "timeout": None}

    class Response:
        def __init__(self, status):
            self.status_code = status

    def fake_get(url, params=None, timeout=None):
        calls["n"] += 1
        calls["timeout"] = timeout
        if calls["n"] < 3:
            return Response(429)
        return Response(200)

    monkeypatch.setattr("external_calls.requests.get", fake_get)
    response = requests_get(
        "https://example.test", {"q": "trailer"}, sleep=lambda _seconds: None
    )
    assert response.status_code == 200
    assert calls["n"] == 3
    assert calls["timeout"] == EXTERNAL_TIMEOUT_SECONDS
    assert backoff_seconds(0) == 0.5
    assert backoff_seconds(1) == 1


def test_guard_checks_the_daily_cap_before_it_takes_a_token(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "placeholder")
    monkeypatch.setenv("OPENAI_ASSISTANT_ID", "asst_placeholder")
    monkeypatch.setenv("GEMINI_API_KEY", "placeholder")
    monkeypatch.setenv("LLM_DAILY_TOKEN_BUDGET", "4")

    import cogs.recommend as recommend_module

    limiter = LlmLimiter(user_capacity=1, user_window_seconds=60, clock=lambda: 0)
    monkeypatch.setattr(recommend_module, "llm_limiter", limiter)

    async def used(_discord_user_id, _since):
        return 4

    monkeypatch.setattr(recommend_module, "llm_tokens_since", used)
    cog = recommend_module.Recommend(SimpleNamespace())
    ctx = SimpleNamespace(author=SimpleNamespace(id=7), guild=None)

    async def run():
        with pytest.raises(LlmRateLimit) as caught:
            await cog.guard_llm(ctx)
        assert caught.value.scope == "daily"
        assert limiter.allow("7", None).allowed

    asyncio.run(run())
