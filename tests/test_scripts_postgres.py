"""Load scripts against a disposable database. The GroupLens zip is not downloaded."""

import hashlib
import io
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# Recorded in docs/current_state.md from the fresh GroupLens copy. Line 100000
# of the committed u.data is the malformed line this row replaces.
GROUPLENS_LINE_100000 = "12\t203\t3\t879959583"
WATCHED = [
    ROOT / "ml-100k" / "u.data",
    ROOT / "ml-100k" / "u.user",
    ROOT / "ml-100k" / "u.item",
    ROOT / "database" / "database.db",
    ROOT / "discord.log",
]


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _clean_file(destination: Path, *, duplicate_last: bool = False) -> None:
    lines = (ROOT / "ml-100k" / "u.data").read_text(encoding="ascii").splitlines()
    repaired = lines[:99999]
    repaired.append(GROUPLENS_LINE_100000)
    if duplicate_last:
        repaired[-1] = repaired[0]
    assert len(repaired) == 100000
    destination.write_text("\n".join(repaired) + "\n", encoding="ascii")


def _run(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def _show(result: subprocess.CompletedProcess[str], password: str) -> str:
    text = result.stdout + "\n" + result.stderr
    return text.replace(password, "***")[-4000:]


def _counts(database: str) -> dict[str, int]:
    from tests.conftest import admin_sql

    sql = """
        select 'movies', count(*) from movies
        union all select 'movielens_ratings', count(*) from movielens_ratings
        union all select 'users', count(*) from users
        union all select 'ratings', count(*) from ratings
        union all select 'legacy_discord_ratings', count(*) from legacy_discord_ratings
    """
    rows = {}
    for line in admin_sql(database, sql).splitlines():
        name, count = line.split("|")
        rows[name] = int(count)
    return rows


def test_clean_file_helpers_do_not_touch_the_network(tmp_path, monkeypatch):
    import scripts.load_movielens as load_mod

    with pytest.raises(SystemExit, match="fresh GroupLens"):
        load_mod._clean_ratings(ROOT / "ml-100k" / "u.data", 100000)

    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        archive.writestr("nested/u.data", "1\t2\t3\t4\n")
    body = payload.getvalue()

    class Response:
        def read(self):
            return body

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(
        load_mod.urllib.request, "urlopen", lambda *_a, **_k: Response()
    )
    destination = tmp_path / "u.data"
    load_mod._fetch_grouplens_u_data(destination)
    assert destination.read_text(encoding="ascii") == "1\t2\t3\t4\n"

    empty = io.BytesIO()
    with zipfile.ZipFile(empty, "w") as archive:
        archive.writestr("readme.txt", "no ratings")

    class EmptyResponse:
        def read(self):
            return empty.getvalue()

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(
        load_mod.urllib.request, "urlopen", lambda *_a, **_k: EmptyResponse()
    )
    with pytest.raises(RuntimeError, match="u.data"):
        load_mod._fetch_grouplens_u_data(tmp_path / "missing.data")

    two = io.BytesIO()
    with zipfile.ZipFile(two, "w") as archive:
        archive.writestr("a/u.data", "1\t2\t3\t4\n")
        archive.writestr("b/u.data", "1\t2\t3\t4\n")

    class TwoResponse:
        def read(self):
            return two.getvalue()

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(
        load_mod.urllib.request, "urlopen", lambda *_a, **_k: TwoResponse()
    )
    with pytest.raises(RuntimeError, match="one u.data"):
        load_mod._fetch_grouplens_u_data(tmp_path / "two.data")

    from decimal import Decimal

    from scripts.movielens_files import RatingRow

    short = [
        RatingRow(1, 1, 1, Decimal("5"), 1),
        RatingRow(2, 2, 2, Decimal("4"), 1),
        RatingRow(3, 3, 3, Decimal("3"), 1),
        RatingRow(4, 4, 4, Decimal("2"), 1),
    ]
    with pytest.raises(SystemExit, match="5 MovieLens users"):
        load_mod._sample_users(short, 0)


def test_pooler_port_and_a_duplicate_file_write_nothing(tmp_path):
    clean = tmp_path / "u.data"
    _clean_file(clean)
    env = os_env("postgresql://bot:placeholder@127.0.0.1:6543/postgres")
    result = _run(
        ["scripts/load_movielens.py", "--dry-run", "--clean-u-data", str(clean)],
        env,
    )
    combined = _show(result, "placeholder")
    assert result.returncode != 0
    assert "5432" in combined
    assert "downloading" not in combined

    duplicate = tmp_path / "duplicate.data"
    _clean_file(duplicate, duplicate_last=True)
    result = _run(
        ["scripts/load_movielens.py", "--dry-run", "--clean-u-data", str(duplicate)],
        env,
    )
    assert result.returncode != 0
    assert "repeated user/movie" in _show(result, "placeholder")


def os_env(url: str) -> dict[str, str]:
    import os

    env = os.environ.copy()
    env["DATABASE_URL"] = url
    env["PYTHONPATH"] = str(ROOT)
    return env


def test_load_and_legacy_are_idempotent(script_database, tmp_path):
    before = {path: _digest(path) for path in WATCHED}
    clean = tmp_path / "u.data"
    _clean_file(clean)
    env = os_env(script_database["url"])
    password = script_database["password"]
    database = script_database["name"]

    dry = _run(
        [
            "scripts/load_movielens.py",
            "--dry-run",
            "--seed",
            "0",
            "--clean-u-data",
            str(clean),
        ],
        env,
    )
    assert dry.returncode == 0, _show(dry, password)
    assert "dry run: no rows written" in dry.stdout
    assert "downloading" not in dry.stdout
    assert _counts(database) == {
        "movies": 0,
        "movielens_ratings": 0,
        "users": 0,
        "ratings": 0,
        "legacy_discord_ratings": 0,
    }

    early = _run(["scripts/migrate_legacy.py"], env)
    assert early.returncode != 0
    assert "not loaded" in _show(early, password)

    loaded = _run(
        ["scripts/load_movielens.py", "--seed", "0", "--clean-u-data", str(clean)],
        env,
    )
    assert loaded.returncode == 0, _show(loaded, password)
    assert "spot check MovieLens user" in loaded.stdout
    assert _counts(database)["movies"] == 1682
    assert _counts(database)["movielens_ratings"] == 100000
    assert _counts(database)["users"] == 0
    assert _counts(database)["legacy_discord_ratings"] == 0

    again = _run(
        ["scripts/load_movielens.py", "--seed", "0", "--clean-u-data", str(clean)],
        env,
    )
    assert again.returncode == 0, _show(again, password)
    assert _counts(database)["movies"] == 1682
    assert _counts(database)["movielens_ratings"] == 100000

    legacy_dry = _run(["scripts/migrate_legacy.py", "--dry-run"], env)
    assert legacy_dry.returncode == 0, _show(legacy_dry, password)
    assert "dry run: no rows written" in legacy_dry.stdout
    assert "legacy ratings still to add: 4" in legacy_dry.stdout
    assert _counts(database)["legacy_discord_ratings"] == 0
    assert _counts(database)["users"] == 0

    legacy = _run(["scripts/migrate_legacy.py"], env)
    assert legacy.returncode == 0, _show(legacy, password)
    assert "legacy ratings added this run: 4" in legacy.stdout
    assert _counts(database)["users"] == 1
    assert _counts(database)["legacy_discord_ratings"] == 4
    assert _counts(database)["ratings"] == 0
    assert _counts(database)["movielens_ratings"] == 100000

    legacy_again = _run(["scripts/migrate_legacy.py"], env)
    assert legacy_again.returncode == 0, _show(legacy_again, password)
    assert "legacy ratings added this run: 0" in legacy_again.stdout
    assert _counts(database)["users"] == 1
    assert _counts(database)["legacy_discord_ratings"] == 4
    assert {path: _digest(path) for path in WATCHED} == before
