"""In-memory limits for the OpenAI and Gemini commands.

One process serves every Discord server, so the buckets live in this
process. A second process would not see them. Discord's own 429s are
retried inside discord.py and are not counted here.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from discord.ext import commands

# Five calls per minute for one person, twenty per minute for one server.
USER_CAPACITY = 5
USER_WINDOW_SECONDS = 60
GUILD_CAPACITY = 20
GUILD_WINDOW_SECONDS = 60


def cooldown_phrase(seconds: float) -> str:
    """A whole-second wait, rounded up so the reply never says 0 seconds."""
    whole = max(1, math.ceil(seconds))
    hours, remainder = divmod(whole, 3600)
    minutes, secs = divmod(remainder, 60)
    parts: list[str] = []
    if hours:
        parts.append("1 hour" if hours == 1 else f"{hours} hours")
    if minutes:
        parts.append("1 minute" if minutes == 1 else f"{minutes} minutes")
    if secs or not parts:
        parts.append("1 second" if secs == 1 else f"{secs} seconds")
    return " ".join(parts)


def parse_daily_budget(value: str | None) -> int | None:
    """Unset means no daily cap. Any other value must be a positive integer."""
    if value is None or not value.strip():
        return None
    text = value.strip()
    if not text.isdigit() or int(text) < 1:
        raise ValueError("LLM_DAILY_TOKEN_BUDGET must be a positive integer")
    return int(text)


def seconds_until_utc_midnight(now: datetime) -> float:
    current = now.astimezone(timezone.utc)
    midnight = current.replace(hour=0, minute=0, second=0, microsecond=0)
    nxt = midnight + timedelta(days=1)
    return (nxt - current).total_seconds()


class TokenBucket:
    def __init__(self, capacity: int, window_seconds: float, clock) -> None:
        if capacity < 1 or window_seconds <= 0:
            raise ValueError("capacity and window must be positive")
        self.capacity = capacity
        self.refill_per_second = capacity / window_seconds
        self.clock = clock
        self._tokens = float(capacity)
        self._updated = clock()

    def _refill(self, now: float) -> None:
        elapsed = max(0.0, now - self._updated)
        self._tokens = min(
            self.capacity, self._tokens + elapsed * self.refill_per_second
        )
        self._updated = now

    def retry_after(self, now: float | None = None) -> float:
        """Seconds until a token is available. Zero means one can be taken."""
        self._refill(self.clock() if now is None else now)
        if self._tokens >= 1:
            return 0.0
        return (1 - self._tokens) / self.refill_per_second

    def try_take(self, now: float | None = None) -> float | None:
        """Take one token. Return None on success, or the wait when it is empty."""
        wait = self.retry_after(now)
        if wait > 0:
            return wait
        self._tokens -= 1
        return None


@dataclass(frozen=True)
class LimitDecision:
    allowed: bool
    retry_after: float
    scope: str


class LlmLimiter:
    def __init__(
        self,
        user_capacity: int = USER_CAPACITY,
        user_window_seconds: float = USER_WINDOW_SECONDS,
        guild_capacity: int = GUILD_CAPACITY,
        guild_window_seconds: float = GUILD_WINDOW_SECONDS,
        clock=time.monotonic,
    ) -> None:
        self.user_capacity = user_capacity
        self.user_window_seconds = user_window_seconds
        self.guild_capacity = guild_capacity
        self.guild_window_seconds = guild_window_seconds
        self.clock = clock
        self._users: dict[str, TokenBucket] = {}
        self._guilds: dict[str, TokenBucket] = {}

    def _user_bucket(self, user_id: str) -> TokenBucket:
        bucket = self._users.get(user_id)
        if bucket is None:
            bucket = TokenBucket(
                self.user_capacity, self.user_window_seconds, self.clock
            )
            self._users[user_id] = bucket
        return bucket

    def _guild_bucket(self, guild_id: str) -> TokenBucket:
        bucket = self._guilds.get(guild_id)
        if bucket is None:
            bucket = TokenBucket(
                self.guild_capacity, self.guild_window_seconds, self.clock
            )
            self._guilds[guild_id] = bucket
        return bucket

    def allow(self, user_id: str, guild_id: str | None) -> LimitDecision:
        """Take a user token and, in a server, a guild token. A denial takes neither."""
        user_wait = self._user_bucket(user_id).retry_after()
        guild_wait = (
            0.0 if guild_id is None else self._guild_bucket(guild_id).retry_after()
        )
        if user_wait > 0 or guild_wait > 0:
            if guild_id is not None and guild_wait >= user_wait and guild_wait > 0:
                return LimitDecision(False, guild_wait, "guild")
            return LimitDecision(False, user_wait, "user")
        self._user_bucket(user_id).try_take()
        if guild_id is not None:
            self._guild_bucket(guild_id).try_take()
        return LimitDecision(True, 0.0, "")


llm_limiter = LlmLimiter()


class BudgetConfigError(commands.CommandError):
    """LLM_DAILY_TOKEN_BUDGET is set to something other than a positive integer."""

    def __init__(self) -> None:
        super().__init__("LLM_DAILY_TOKEN_BUDGET must be a positive integer.")


class LlmRateLimit(commands.CommandError):
    """Raised before an OpenAI or Gemini call when a bucket or the daily cap is empty."""

    rate_limited = True

    def __init__(self, retry_after: float, scope: str) -> None:
        self.retry_after = retry_after
        self.scope = scope
        super().__init__("rate limited")
