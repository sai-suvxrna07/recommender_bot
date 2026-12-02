"""Disposable Postgres for the data-layer tests. No hosted database is used."""

from __future__ import annotations

import os
import subprocess
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Placeholders so importing the recommend cog does not require a real .env.
os.environ.setdefault("OPENAI_API_KEY", "test-placeholder")
os.environ.setdefault("OPENAI_ASSISTANT_ID", "asst_test")
os.environ.setdefault("GEMINI_API_KEY", "test-placeholder")
os.environ.setdefault("DISCORD_TOKEN", "test-placeholder")


def _psql(sql: str, database: str = "postgres") -> None:
    subprocess.run(
        [
            "sudo",
            "-u",
            "postgres",
            "psql",
            "-v",
            "ON_ERROR_STOP=1",
            "-d",
            database,
            "-c",
            sql,
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def create_disposable() -> dict[str, str]:
    """Create a database, apply the migration, and grant a login role."""
    name = "recommender_test_" + uuid.uuid4().hex[:12]
    role = "t" + uuid.uuid4().hex[:12]
    password = uuid.uuid4().hex
    _psql(f"create role {role} login password '{password}' inherit;")
    try:
        subprocess.run(
            ["sudo", "-u", "postgres", "createdb", "-O", "postgres", name],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [
                "sudo",
                "-u",
                "postgres",
                "psql",
                "-v",
                "ON_ERROR_STOP=1",
                "-d",
                name,
                "-f",
                str(ROOT / "supabase" / "migrations" / "0001_init.sql"),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        _psql(f"grant recommender_bot to {role};", database=name)
    except Exception:
        destroy_disposable({"name": name, "role": role})
        raise
    return {
        "name": name,
        "role": role,
        "password": password,
        "url": f"postgresql://{role}:{password}@127.0.0.1:5432/{name}",
    }


def destroy_disposable(info: dict[str, str]) -> None:
    subprocess.run(
        ["sudo", "-u", "postgres", "dropdb", "--if-exists", "--force", info["name"]],
        check=False,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            "sudo",
            "-u",
            "postgres",
            "psql",
            "-d",
            "postgres",
            "-c",
            f"drop role if exists {info['role']};",
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def admin_sql(database: str, sql: str) -> str:
    result = subprocess.run(
        [
            "sudo",
            "-u",
            "postgres",
            "psql",
            "-v",
            "ON_ERROR_STOP=1",
            "-d",
            database,
            "-At",
            "-c",
            sql,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


@pytest.fixture(scope="session")
def disposable_postgres():
    info = create_disposable()
    previous = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = info["url"]
    try:
        yield info
    finally:
        if previous is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = previous
        destroy_disposable(info)


@pytest.fixture
async def db_ready(disposable_postgres):
    """Give the test a database, then close the pool before the next loop."""
    yield disposable_postgres
    from db import shutdown

    await shutdown()


@pytest.fixture
def script_database():
    info = create_disposable()
    try:
        yield info
    finally:
        destroy_disposable(info)


@pytest.fixture(autouse=True)
def block_outbound_http(monkeypatch):
    """Fail the test if it reaches the network. Postgres uses its own socket."""

    def blocked(*_args, **_kwargs):
        raise AssertionError("tests must not make real HTTP calls")

    monkeypatch.setattr("urllib.request.urlopen", blocked)
    monkeypatch.setattr("requests.get", blocked)
    monkeypatch.setattr("requests.sessions.Session.request", blocked)
    import httpx

    def blocked_send(self, request, *_args, **_kwargs):
        raise AssertionError(f"tests must not call HTTP {getattr(request, 'url', '')}")

    monkeypatch.setattr(httpx.Client, "send", blocked_send)
