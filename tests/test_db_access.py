"""Checks for the Postgres access module that do not need a database."""

import asyncio
import re
from pathlib import Path

import pytest
from sqlalchemy.exc import IntegrityError, OperationalError

from db import (
    POOL_SIZE,
    assert_direct_database_url,
    engine_settings,
    friendly_db_message,
    is_transient_db_error,
    run_with_retry,
)

ROOT = Path(__file__).resolve().parents[1]
SQL_KEYWORD = re.compile(r"\b(select|insert|update|delete|drop|alter)\b", re.IGNORECASE)
FSTRING = re.compile(r"(?<![A-Za-z0-9_])f(['\"])")
CONCAT = re.compile(
    r"""(?i)(['\"])[^'\"]*\b(select|insert|update|delete|drop|alter)\b[^'\"]*\1\s*\+"""
)


def _python_files():
    for path in ROOT.rglob("*.py"):
        if "tests" in path.parts or "__pycache__" in path.parts:
            continue
        if ".venv" in path.parts or ".micromamba" in path.parts:
            continue
        yield path


def test_ci_admin_url_keeps_the_login_and_changes_the_database():
    from tests.conftest import database_url_for

    assert (
        database_url_for(
            "postgresql://postgres:postgres@127.0.0.1:5432/postgres",
            "recommender_ci",
        )
        == "postgresql://postgres:postgres@127.0.0.1:5432/recommender_ci"
    )
    with pytest.raises(RuntimeError, match="postgresql"):
        database_url_for(
            "mysql://postgres:postgres@127.0.0.1:5432/postgres", "recommender_ci"
        )


def test_python_sources_do_not_build_sql_strings():
    failures = []
    for path in _python_files():
        lines = path.read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(lines, start=1):
            code = line.split("#", 1)[0]
            if FSTRING.search(code) and SQL_KEYWORD.search(code):
                failures.append(f"{path.relative_to(ROOT)}:{number}: f-string SQL")
            if CONCAT.search(code):
                failures.append(f"{path.relative_to(ROOT)}:{number}: concatenated SQL")
    assert failures == []


def test_pool_is_small_and_pooler_disables_statement_cache():
    direct = engine_settings("postgresql://bot:placeholder@db.example:5432/postgres")
    pooled = engine_settings("postgresql://bot:placeholder@db.example:6543/postgres")
    assert direct["pool_size"] == POOL_SIZE == 5
    assert direct["max_overflow"] == 5
    assert direct["connect_args"] == {}
    assert pooled["connect_args"] == {"statement_cache_size": 0}
    assert pooled["url"].startswith("postgresql+asyncpg://")


def test_migrations_reject_the_transaction_pooler():
    assert_direct_database_url("postgresql://bot:placeholder@db.example:5432/postgres")
    with pytest.raises(RuntimeError, match="5432"):
        assert_direct_database_url(
            "postgresql://bot:placeholder@db.example:6543/postgres"
        )


def test_constraint_violations_are_not_retried():
    calls = {"count": 0}

    async def fail():
        calls["count"] += 1
        raise IntegrityError("INSERT INTO ratings", {}, Exception("duplicate key"))

    with pytest.raises(IntegrityError):
        asyncio.run(run_with_retry(fail))
    assert calls["count"] == 1
    assert (
        is_transient_db_error(IntegrityError("statement", {}, Exception("duplicate")))
        is False
    )


def test_transient_errors_retry_then_succeed():
    calls = {"count": 0}

    async def flaky():
        calls["count"] += 1
        if calls["count"] < 3:
            raise OperationalError("connection", {}, TimeoutError("timed out"))
        return "ok"

    assert asyncio.run(run_with_retry(flaky)) == "ok"
    assert calls["count"] == 3


def test_friendly_message_hides_the_exception_text(caplog):
    exc = OperationalError(
        "postgresql://bot:placeholder@db.example/postgres",
        {},
        ConnectionError("hidden-host refused"),
    )
    with caplog.at_level("ERROR"):
        message = friendly_db_message(exc)
    assert "placeholder" not in message
    assert "hidden-host" not in message
    assert "unavailable" in message
    assert "hidden-host" in caplog.text
