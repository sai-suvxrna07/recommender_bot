"""CRUD, constraints, and cascades against a disposable Postgres."""

import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest
from sqlalchemy import text
from sqlalchemy.exc import (
    DataError,
    DBAPIError,
    IntegrityError,
    InterfaceError,
    InvalidRequestError,
    OperationalError,
    ProgrammingError,
)

from command_log import write_command_log
from db import (
    MOVIE_BATCH_LIMIT,
    RATING_BATCH_LIMIT,
    InteractionLog,
    LegacyDiscordRating,
    Movie,
    Notification,
    Rating,
    Recommendation,
    User,
    _write,
    count_table,
    discord_user_is_registered,
    ensure_discord_user,
    get_discord_user,
    init_engine,
    insert_interaction_log,
    insert_legacy_discord_rating,
    insert_legacy_discord_ratings,
    insert_recommendation,
    llm_tokens_since,
    missing_movie_ids,
    movie_catalog,
    normalize_database_url,
    plan_legacy_discord_ratings,
    training_ratings,
    upsert_discord_rating,
    upsert_discord_user,
    upsert_movie,
    upsert_movielens_rating,
    upsert_movielens_ratings,
    upsert_movies,
)
from tests.conftest import admin_sql

_movie_ids = iter(range(100_000, 200_000))


def next_movie() -> int:
    return next(_movie_ids)


def test_database_url_shapes():
    assert normalize_database_url("postgres://bot:placeholder@localhost/db").startswith(
        "postgresql+asyncpg://"
    )
    assert normalize_database_url(
        "postgresql+asyncpg://bot:placeholder@localhost/db"
    ).startswith("postgresql+asyncpg://")
    with pytest.raises(RuntimeError, match="postgresql"):
        normalize_database_url("mysql://bot:placeholder@localhost/db")


async def test_user_registration_does_not_clear_a_display_name(db_ready):
    discord_id = uuid.uuid4().hex
    first = await ensure_discord_user(discord_id)
    assert await discord_user_is_registered(discord_id) is False
    second = await upsert_discord_user(discord_id, "Ada")
    assert first == second
    assert await discord_user_is_registered(discord_id) is True
    await ensure_discord_user(discord_id)
    user = await get_discord_user(discord_id)
    assert user is not None
    assert user.display_name == "Ada"
    renamed = await upsert_discord_user(discord_id, "Ada Lovelace")
    assert renamed == first
    user = await get_discord_user(discord_id)
    assert user is not None and user.display_name == "Ada Lovelace"
    assert await get_discord_user("missing-" + discord_id) is None


async def test_movies_and_baseline_ratings_replace_on_conflict(db_ready):
    movie_id = next_movie()
    assert await upsert_movies([]) == 0
    assert await upsert_movielens_ratings([]) == 0
    await upsert_movie(
        movie_id, "First Title", 1999, ["Drama"], "http://example.test/1"
    )
    await upsert_movies(
        [
            {
                "movie_id": movie_id,
                "title": "Second Title",
                "year": 2001,
                "genres": ["Comedy"],
                "imdb_url": None,
            }
        ]
    )
    catalog = await movie_catalog()
    assert (movie_id, "Second Title") in catalog
    rated_at = datetime(1998, 1, 2, tzinfo=timezone.utc)
    await upsert_movielens_rating(4242, movie_id, "4.0", rated_at)
    later = rated_at + timedelta(days=1)
    await upsert_movielens_ratings(
        [
            {
                "movielens_user_id": 4242,
                "movie_id": movie_id,
                "rating": Decimal("5.0"),
                "rated_at": later,
            }
        ]
    )
    rows = await training_ratings()
    assert ("4242", str(movie_id), 5.0) in rows
    with pytest.raises(ValueError, match="at most"):
        await upsert_movies([{}] * (MOVIE_BATCH_LIMIT + 1))
    with pytest.raises(ValueError, match="at most"):
        await upsert_movielens_ratings([{}] * (RATING_BATCH_LIMIT + 1))


async def test_checks_reject_ratings_outside_each_table(db_ready):
    movie_id = next_movie()
    await upsert_movie(movie_id, "Checked", 1995, ["Comedy"], None)
    with pytest.raises(IntegrityError):
        await upsert_movielens_rating(
            7, movie_id, "0.5", datetime(1998, 1, 1, tzinfo=timezone.utc)
        )
    user_id = await upsert_discord_user(uuid.uuid4().hex, "Ada")
    with pytest.raises(IntegrityError):
        await upsert_discord_rating(user_id, movie_id, "9.0")
    with pytest.raises(IntegrityError):
        await insert_legacy_discord_rating(uuid.uuid4().hex, 1, movie_id, "4.0", 0)
    with pytest.raises(IntegrityError):
        await insert_recommendation(user_id, movie_id, "youtube")


async def test_discord_rating_replaces_and_a_missing_movie_does_not(db_ready):
    movie_id = next_movie()
    await upsert_movie(movie_id, "Toy Story (1995)", 1995, ["Comedy"], None)
    discord_id = uuid.uuid4().hex
    user_id = await upsert_discord_user(discord_id, "Ada")
    await upsert_discord_rating(user_id, movie_id, "4.0")
    await upsert_discord_rating(user_id, movie_id, "4.5")

    async def ratings(session):
        result = await session.execute(
            text(
                "select rating::text from ratings "
                "where user_id = :user_id and movie_id = :movie_id"
            ),
            {"user_id": user_id, "movie_id": movie_id},
        )
        return [row[0] for row in result.all()]

    stored = await _write(ratings)
    assert stored == ["4.5"]
    with pytest.raises(IntegrityError):
        await upsert_discord_rating(user_id, movie_id + 1, "3.0")
    assert await missing_movie_ids([]) == []
    assert await missing_movie_ids([movie_id, movie_id + 1]) == [movie_id + 1]


async def test_legacy_duplicates_are_kept_and_a_rerun_inserts_the_shortfall(db_ready):
    movie_id = next_movie()
    await upsert_movie(movie_id, "Shawshank", 1994, ["Drama"], None)
    discord_id = uuid.uuid4().hex
    row = {
        "discord_user_id": discord_id,
        "movielens_user_id": 1,
        "movie_id": movie_id,
        "rating": Decimal("8.0"),
        "source_timestamp": 0,
    }
    pending, extras = await plan_legacy_discord_ratings([row, dict(row)])
    assert len(pending) == 2 and extras == 0
    assert await insert_legacy_discord_ratings([]) == 0
    added = await insert_legacy_discord_ratings(pending[:1])
    assert added == 1
    again, extras = await plan_legacy_discord_ratings([row, dict(row)])
    assert len(again) == 1 and extras == 0
    assert await insert_legacy_discord_ratings(again) == 1
    none_left, extras = await plan_legacy_discord_ratings([row, dict(row)])
    assert none_left == [] and extras == 0
    with pytest.raises(TypeError):
        await plan_legacy_discord_ratings(
            [
                {
                    "discord_user_id": discord_id,
                    "movielens_user_id": 1,
                    "movie_id": movie_id,
                    "rating": object(),
                    "source_timestamp": 0,
                }
            ]
        )


async def test_training_rows_skip_legacy_scores(db_ready):
    movie_id = next_movie()
    await upsert_movie(movie_id, "Training", 1997, ["Drama"], None)
    discord_id = uuid.uuid4().hex
    user_id = await upsert_discord_user(discord_id, "Ada")
    await upsert_movielens_rating(
        50, movie_id, 3, datetime(1998, 3, 1, tzinfo=timezone.utc)
    )
    await upsert_discord_rating(user_id, movie_id, "4.5")
    await insert_legacy_discord_rating(discord_id, 1, movie_id, "8.0", 0)
    rows = await training_ratings()
    assert ("50", str(movie_id), 3.0) in rows
    assert (f"discord:{discord_id}", str(movie_id), 4.5) in rows
    assert all(row[2] <= 5.0 for row in rows if row[1] == str(movie_id))


async def test_command_log_and_daily_token_sum(db_ready):
    discord_id = uuid.uuid4().hex
    with pytest.raises(ValueError, match="status"):
        await write_command_log(discord_id, "ping", "nope")
    await write_command_log(
        discord_id,
        "recommend",
        "ok",
        guild_id="guild-1",
        channel_id="channel-1",
        latency_ms=12,
        llm_provider="openai",
        tokens_in=5,
        tokens_out=7,
    )
    await write_command_log(
        discord_id,
        "ping",
        "ok",
        llm_provider="youtube",
        tokens_in=True,
        tokens_out="4",
    )
    user = await get_discord_user(discord_id)
    assert user is not None
    assert user.display_name is None

    async def stored(session):
        result = await session.execute(
            text(
                "select command, llm_provider, tokens_in, tokens_out "
                "from interaction_logs where user_id = :user_id order by command"
            ),
            {"user_id": user.id},
        )
        return result.all()

    rows = await _write(stored)
    by_command = {row[0]: row for row in rows}
    assert by_command["recommend"][1] == "openai"
    assert by_command["recommend"][2] == 5
    assert by_command["recommend"][3] == 7
    assert by_command["ping"][1] is None
    assert by_command["ping"][2] is None
    start = datetime.now(timezone.utc) - timedelta(minutes=5)
    assert await llm_tokens_since(discord_id, start) == 12
    assert (
        await llm_tokens_since(
            discord_id, datetime.now(timezone.utc) + timedelta(days=1)
        )
        == 0
    )
    assert await llm_tokens_since("someone-else-" + discord_id, start) == 0


async def test_deleting_a_user_cascades_and_the_bot_role_cannot_delete(db_ready):
    movie_id = next_movie()
    await upsert_movie(movie_id, "Cascade", 1995, ["Drama"], None)
    discord_id = uuid.uuid4().hex
    user_id = await upsert_discord_user(discord_id, "Ada")
    await upsert_discord_rating(user_id, movie_id, "4.0")
    await insert_recommendation(
        user_id, movie_id, "svd", score="3.5", prompt_version=None
    )
    await insert_interaction_log(user_id, "recommend", "ok")
    await insert_legacy_discord_rating(discord_id, 1, movie_id, "9.0", 0)

    async def add_notification(session):
        session.add(Notification(user_id=user_id, type="digest", status="pending"))
        await session.flush()

    await _write(add_notification)

    async def delete_user(session):
        await session.execute(
            text("delete from users where discord_user_id = :discord_id"),
            {"discord_id": discord_id},
        )

    with pytest.raises((ProgrammingError, DBAPIError)):
        await _write(delete_user)
    assert await get_discord_user(discord_id) is not None

    admin_sql(
        db_ready["name"], f"delete from users where discord_user_id = '{discord_id}'"
    )
    assert await get_discord_user(discord_id) is None

    async def child_counts(session):
        ratings = await session.execute(
            text("select count(*) from ratings where user_id = :user_id"),
            {"user_id": user_id},
        )
        recommendations = await session.execute(
            text("select count(*) from recommendations where user_id = :user_id"),
            {"user_id": user_id},
        )
        logs = await session.execute(
            text("select count(*) from interaction_logs where user_id = :user_id"),
            {"user_id": user_id},
        )
        notes = await session.execute(
            text("select count(*) from notifications where user_id = :user_id"),
            {"user_id": user_id},
        )
        legacy = await session.execute(
            text(
                "select count(*) from legacy_discord_ratings "
                "where discord_user_id = :discord_id"
            ),
            {"discord_id": discord_id},
        )
        return (
            int(ratings.scalar_one()),
            int(recommendations.scalar_one()),
            int(logs.scalar_one()),
            int(notes.scalar_one()),
            int(legacy.scalar_one()),
        )

    assert await _write(child_counts) == (0, 0, 0, 0, 1)
    assert await count_table(Movie) >= 1
    assert await count_table(User) >= 0
    assert await count_table(Rating) >= 0
    assert await count_table(Recommendation) >= 0
    assert await count_table(InteractionLog) >= 0
    assert await count_table(LegacyDiscordRating) >= 1
    await init_engine()


def test_constraint_errors_are_not_transient():
    from db import is_transient_db_error

    assert is_transient_db_error(DataError("stmt", {}, Exception("bad"))) is False
    assert (
        is_transient_db_error(ProgrammingError("stmt", {}, Exception("bad"))) is False
    )
    assert is_transient_db_error(InvalidRequestError("bad")) is False
    assert (
        is_transient_db_error(InterfaceError("stmt", {}, Exception("closed"))) is True
    )
    assert (
        is_transient_db_error(OperationalError("stmt", {}, TimeoutError("timed out")))
        is True
    )


async def test_retries_stop_after_three_transient_failures():
    from db import is_transient_db_error, run_with_retry

    invalidated = DBAPIError(
        "stmt", {}, Exception("dropped"), connection_invalidated=True
    )
    assert is_transient_db_error(invalidated) is True
    assert is_transient_db_error(TimeoutError("timed out")) is True
    assert is_transient_db_error(ConnectionError("reset")) is True
    calls = {"n": 0}

    async def always():
        calls["n"] += 1
        raise OperationalError("connection", {}, TimeoutError("timed out"))

    with pytest.raises(OperationalError):
        await run_with_retry(always)
    assert calls["n"] == 3


async def test_a_duplicate_discord_id_conflicts(db_ready):
    discord_id = uuid.uuid4().hex
    await upsert_discord_user(discord_id, "Ada")

    async def insert_again(session):
        session.add(User(discord_user_id=discord_id, display_name="Other"))
        await session.flush()

    with pytest.raises(IntegrityError):
        await _write(insert_again)
