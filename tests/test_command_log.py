"""Command-log fields and Discord rating bounds. No database."""

from decimal import Decimal
from pathlib import Path

import pytest
from discord.ext import commands

from command_log import command_name, elapsed_ms, provider_for_log, status_for
from db import discord_model_user, normalize_discord_rating

ROOT = Path(__file__).resolve().parents[1]


def test_cooldown_is_rate_limited_and_other_errors_are_errors():
    cooldown = commands.Cooldown(1, 10.0)
    waiting = commands.CommandOnCooldown(cooldown, 3.0, commands.BucketType.user)
    assert status_for(None) == "ok"
    assert status_for(waiting) == "rate_limited"
    assert status_for(commands.MissingPermissions(["manage_messages"])) == "error"


def test_latency_uses_perf_counter_seconds():
    assert elapsed_ms(10.0, 10.25) == 250
    assert elapsed_ms(10.2, 10.0) == 0


def test_provider_and_command_name_drop_message_text():
    assert provider_for_log("openai") == "openai"
    assert provider_for_log("gemini") == "gemini"
    assert provider_for_log("youtube") is None
    assert provider_for_log("please recommend Toy Story") is None
    assert command_name(" warning add ") == "warning add"
    with pytest.raises(ValueError):
        command_name("recommend\nToy Story")


def test_discord_ratings_are_one_decimal_inside_the_table_check():
    assert normalize_discord_rating(4) == Decimal("4.0")
    assert normalize_discord_rating(4.25) == Decimal("4.3")
    assert normalize_discord_rating("0.5") == Decimal("0.5")
    assert normalize_discord_rating(5) == Decimal("5.0")
    with pytest.raises(ValueError):
        normalize_discord_rating(0.4)
    with pytest.raises(ValueError):
        normalize_discord_rating(9)
    with pytest.raises(ValueError):
        normalize_discord_rating(float("nan"))


def test_discord_model_ids_do_not_reuse_movielens_ids():
    assert discord_model_user("42") == "discord:42"
    assert discord_model_user("42") != "42"


def test_bot_times_the_handler_and_writes_a_log():
    text = (ROOT / "bot.py").read_text(encoding="utf-8")
    assert "time.perf_counter()" in text
    assert "write_command_log(" in text
    assert "status_for(error)" in text


def test_recommend_cog_no_longer_appends_the_movielens_files():
    text = (ROOT / "cogs" / "recommend.py").read_text(encoding="utf-8")
    assert "u.data" not in text
    assert "u.user" not in text
    assert "u.item" not in text
    assert "open(" not in text
