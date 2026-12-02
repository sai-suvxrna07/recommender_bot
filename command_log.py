"""Interaction-log fields. Importing this module does not open a connection."""

from __future__ import annotations

import time

from discord.ext import commands

ALLOWED_PROVIDERS = frozenset({"openai", "gemini"})
ALLOWED_STATUSES = frozenset({"ok", "error", "rate_limited"})


def status_for(error: BaseException | None) -> str:
    """Map a command outcome to the interaction_logs status check."""
    if error is None:
        return "ok"
    if isinstance(error, commands.CommandOnCooldown) or getattr(
        error, "rate_limited", False
    ):
        return "rate_limited"
    return "error"


def token_count(value: object) -> int | None:
    """Keep a provider's token count. Drop bools, text, and negatives."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value < 0:
        return None
    return value


def elapsed_ms(started: float, finished: float | None = None) -> int:
    """Milliseconds between two perf_counter readings."""
    end = time.perf_counter() if finished is None else finished
    return max(0, int((end - started) * 1000))


def provider_for_log(value: object) -> str | None:
    """Keep openai and gemini. Drop anything else, including message text."""
    if isinstance(value, str) and value in ALLOWED_PROVIDERS:
        return value
    return None


def command_name(qualified_name: str) -> str:
    """Command name only. Reject a newline so a message cannot ride along."""
    name = qualified_name.strip()
    if not name or "\n" in name or "\r" in name:
        raise ValueError("command name is empty or has a newline")
    return name


async def write_command_log(
    discord_user_id: str,
    command: str,
    status: str,
    guild_id: str | None = None,
    channel_id: str | None = None,
    latency_ms: int | None = None,
    error_code: str | None = None,
    llm_provider: str | None = None,
    tokens_in: int | None = None,
    tokens_out: int | None = None,
    llm_latency_ms: int | None = None,
) -> None:
    """Ensure the Discord account exists, then insert one interaction log."""
    from db import ensure_discord_user, insert_interaction_log

    if status not in ALLOWED_STATUSES:
        raise ValueError("status must be ok, error, or rate_limited")
    user_id = await ensure_discord_user(discord_user_id)
    await insert_interaction_log(
        user_id=user_id,
        command=command_name(command),
        status=status,
        guild_id=guild_id,
        channel_id=channel_id,
        latency_ms=latency_ms,
        error_code=error_code,
        llm_provider=provider_for_log(llm_provider),
        tokens_in=token_count(tokens_in),
        tokens_out=token_count(tokens_out),
        llm_latency_ms=token_count(llm_latency_ms),
    )
