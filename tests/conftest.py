"""Disposable Postgres for the data-layer tests. No hosted database is used."""

from __future__ import annotations

import os
import subprocess
import uuid
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Placeholders so importing the recommend cog does not require a real .env.
os.environ.setdefault("OPENAI_API_KEY", "test-placeholder")
os.environ.setdefault("OPENAI_ASSISTANT_ID", "asst_test")
os.environ.setdefault("GEMINI_API_KEY", "test-placeholder")
os.environ.setdefault("DISCORD_TOKEN", "test-placeholder")


def admin_base_url() -> str | None:
    """Superuser URL for CI. Unset means the local ``sudo -u postgres`` peer login."""
    url = (os.getenv("RECOMMENDER_TEST_ADMIN_URL") or "").strip()
    return url or None


def database_url_for(admin_url: str, database: str) -> str:
    """Same login as ``admin_url``, with the database name replaced."""
    parts = urlsplit(admin_url)
    if parts.scheme not in {"postgresql", "postgres"} or not parts.netloc:
        raise RuntimeError("RECOMMENDER_TEST_ADMIN_URL must be a postgresql URL.")
    return urlunsplit((parts.scheme, parts.netloc, "/" + database, "", ""))


def _psql_command(database: str) -> list[str]:
    admin = admin_base_url()
    if admin is None:
        return ["sudo", "-u", "postgres", "psql", "-d", database]
    return ["psql", database_url_for(admin, database)]


def _psql(
    sql: str, database: str = "postgres", *, check: bool = True
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [*_psql_command(database), "-v", "ON_ERROR_STOP=1", "-c", sql],
        check=check,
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
        admin = admin_base_url()
        if admin is None:
            create_command = [
                "sudo",
                "-u",
                "postgres",
                "createdb",
                "-O",
                "postgres",
                name,
            ]
        else:
            create_command = [
                "createdb",
                "--maintenance-db",
                database_url_for(admin, "postgres"),
                name,
            ]
        subprocess.run(create_command, check=True, capture_output=True, text=True)
        for migration in sorted((ROOT / "supabase" / "migrations").glob("*.sql")):
            subprocess.run(
                [
                    *_psql_command(name),
                    "-v",
                    "ON_ERROR_STOP=1",
                    "-f",
                    str(migration),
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
    admin = admin_base_url()
    if admin is None:
        drop_command = [
            "sudo",
            "-u",
            "postgres",
            "dropdb",
            "--if-exists",
            "--force",
            info["name"],
        ]
    else:
        drop_command = [
            "dropdb",
            "--maintenance-db",
            database_url_for(admin, "postgres"),
            "--if-exists",
            "--force",
            info["name"],
        ]
    subprocess.run(drop_command, check=False, capture_output=True, text=True)
    _psql(f"drop role if exists {info['role']};", check=False)


def admin_sql(database: str, sql: str) -> str:
    result = subprocess.run(
        [*_psql_command(database), "-v", "ON_ERROR_STOP=1", "-At", "-c", sql],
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
