"""Postgres access for the recommender bot.

One process serves every Discord server, so the pool stays small: 5
connections, with 5 more allowed during a burst. Importing this module
does not open a connection. Call ``init_engine`` before the helpers, and
``shutdown`` when the process exits.

Supavisor in transaction mode (port 6543) gives each transaction a
different backend session. asyncpg's prepared-statement cache then looks
up a statement that the next session does not have, which raises
"prepared statement does not exist". Connections to port 6543 set
``statement_cache_size`` to 0. Apply ``supabase/migrations`` with the
direct database host on port 5432. This module does not rewrite a pooler
URL into a direct one, because the hostnames differ.
"""

from __future__ import annotations

import logging
import os
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import TypeVar

from dotenv import load_dotenv
from sqlalchemy import (
    DateTime,
    ForeignKey,
    Integer,
    Numeric,
    Text,
    func,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import make_url
from sqlalchemy.exc import (
    DataError,
    DBAPIError,
    IntegrityError,
    InterfaceError,
    InvalidRequestError,
    OperationalError,
    ProgrammingError,
)
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

logger = logging.getLogger("discord_bot.db")

POOL_SIZE = 5
MAX_OVERFLOW = 5
POOL_TIMEOUT_SECONDS = 30
DB_ATTEMPTS = 3
TRANSACTION_POOLER_PORT = 6543
HEARTBEAT_INTERVAL_SECONDS = 300

_engine: AsyncEngine | None = None
_sessionmaker: async_sessionmaker[AsyncSession] | None = None

T = TypeVar("T")


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    discord_user_id: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    display_name: Mapped[str | None] = mapped_column(Text)
    auth_user_id: Mapped[uuid.UUID | None] = mapped_column(unique=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    last_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Movie(Base):
    __tablename__ = "movies"

    movie_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    year: Mapped[int | None] = mapped_column(Integer)
    genres: Mapped[list[str]] = mapped_column(ARRAY(Text), nullable=False, default=list)
    imdb_url: Mapped[str | None] = mapped_column(Text)


class MovielensRating(Base):
    __tablename__ = "movielens_ratings"

    movielens_user_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    movie_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("movies.movie_id"), primary_key=True
    )
    rating: Mapped[Decimal] = mapped_column(Numeric(2, 1), nullable=False)
    rated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class Rating(Base):
    __tablename__ = "ratings"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    movie_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("movies.movie_id"), nullable=False
    )
    rating: Mapped[Decimal] = mapped_column(Numeric(2, 1), nullable=False)
    source: Mapped[str] = mapped_column(Text, nullable=False, default="discord")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class LegacyDiscordRating(Base):
    __tablename__ = "legacy_discord_ratings"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    discord_user_id: Mapped[str] = mapped_column(Text, nullable=False)
    movielens_user_id: Mapped[int] = mapped_column(Integer, nullable=False)
    movie_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("movies.movie_id"), nullable=False
    )
    rating: Mapped[Decimal] = mapped_column(Numeric(2, 1), nullable=False)
    source_timestamp: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class Recommendation(Base):
    __tablename__ = "recommendations"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    movie_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("movies.movie_id"), nullable=False
    )
    score: Mapped[Decimal | None] = mapped_column(Numeric)
    model: Mapped[str] = mapped_column(Text, nullable=False)
    prompt_version: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class InteractionLog(Base):
    __tablename__ = "interaction_logs"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    command: Mapped[str] = mapped_column(Text, nullable=False)
    guild_id: Mapped[str | None] = mapped_column(Text)
    channel_id: Mapped[str | None] = mapped_column(Text)
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    error_code: Mapped[str | None] = mapped_column(Text)
    llm_provider: Mapped[str | None] = mapped_column(Text)
    tokens_in: Mapped[int | None] = mapped_column(Integer)
    tokens_out: Mapped[int | None] = mapped_column(Integer)
    llm_latency_ms: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class Heartbeat(Base):
    __tablename__ = "heartbeats"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class Notification(Base):
    __tablename__ = "notifications"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    type: Mapped[str] = mapped_column(Text, nullable=False)
    payload: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    scheduled_for: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


def normalize_database_url(url: str) -> str:
    """Return a SQLAlchemy asyncpg URL."""
    stripped = url.strip()
    if stripped.startswith("postgres://"):
        stripped = "postgresql://" + stripped[len("postgres://") :]
    if stripped.startswith("postgresql+asyncpg://"):
        return stripped
    if stripped.startswith("postgresql://"):
        return "postgresql+asyncpg://" + stripped[len("postgresql://") :]
    raise RuntimeError("DATABASE_URL must be a postgresql URL.")


def engine_settings(url: str) -> dict[str, object]:
    """Pool settings for ``url``. Port 6543 disables asyncpg's statement cache."""
    normalized = normalize_database_url(url)
    parsed = make_url(normalized)
    connect_args: dict[str, int] = {}
    if parsed.port == TRANSACTION_POOLER_PORT:
        connect_args["statement_cache_size"] = 0
    return {
        "url": normalized,
        "pool_size": POOL_SIZE,
        "max_overflow": MAX_OVERFLOW,
        "pool_timeout": POOL_TIMEOUT_SECONDS,
        "pool_pre_ping": True,
        "connect_args": connect_args,
    }


def assert_direct_database_url(url: str) -> str:
    """Reject the transaction pooler. Migrations need port 5432."""
    parsed = make_url(normalize_database_url(url))
    if parsed.port == TRANSACTION_POOLER_PORT:
        raise RuntimeError(
            "Migrations need the direct Postgres connection on port 5432. "
            "Port 6543 is the Supavisor transaction pooler, which cannot run "
            "supabase/migrations/0001_init.sql."
        )
    return url.strip()


def database_url() -> str:
    load_dotenv()
    url = (os.getenv("DATABASE_URL") or "").strip()
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not set. Copy .env.example to .env and set it."
        )
    return url


def is_transient_db_error(exc: BaseException) -> bool:
    """True for dropped connections and timeouts. False for constraint failures."""
    if isinstance(
        exc, (IntegrityError, DataError, ProgrammingError, InvalidRequestError)
    ):
        return False
    if isinstance(exc, DBAPIError) and bool(
        getattr(exc, "connection_invalidated", False)
    ):
        return True
    return isinstance(
        exc, (OperationalError, InterfaceError, TimeoutError, ConnectionError)
    )


def friendly_db_message(exc: BaseException) -> str:
    """User-facing text. The exception itself is written to the log, not the reply."""
    logger.error("database operation failed", exc_info=exc)
    if isinstance(exc, IntegrityError):
        return "That conflicts with data already saved. Nothing was changed."
    return "The database is unavailable right now. Please try again in a moment."


async def run_with_retry(operation: Callable[[], Awaitable[T]]) -> T:
    async for attempt in AsyncRetrying(
        retry=retry_if_exception(is_transient_db_error),
        wait=wait_exponential_jitter(initial=0.01, max=0.05, jitter=0.01),
        stop=stop_after_attempt(DB_ATTEMPTS),
        reraise=True,
    ):
        with attempt:
            return await operation()
    raise RuntimeError("database retry ended without a result")


async def init_engine() -> None:
    global _engine, _sessionmaker
    if _engine is not None:
        return
    settings = engine_settings(database_url())
    _engine = create_async_engine(
        str(settings["url"]),
        pool_size=int(settings["pool_size"]),
        max_overflow=int(settings["max_overflow"]),
        pool_timeout=int(settings["pool_timeout"]),
        pool_pre_ping=bool(settings["pool_pre_ping"]),
        connect_args=dict(settings["connect_args"]),
    )
    _sessionmaker = async_sessionmaker(_engine, expire_on_commit=False)


async def shutdown() -> None:
    """Close the pool. Safe to call when the pool was never opened."""
    global _engine, _sessionmaker
    engine = _engine
    _engine = None
    _sessionmaker = None
    if engine is not None:
        await engine.dispose()


async def _write(operation: Callable[[AsyncSession], Awaitable[T]]) -> T:
    async def attempt() -> T:
        await init_engine()
        if _sessionmaker is None:
            raise RuntimeError("database session factory is not initialized")
        async with _sessionmaker() as session:
            try:
                result = await operation(session)
                await session.commit()
                return result
            except Exception:
                await session.rollback()
                raise

    return await run_with_retry(attempt)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _decimal(value: Decimal | int | float | str) -> Decimal:
    return Decimal(str(value))


def discord_model_user(discord_user_id: str) -> str:
    """Surprise user id for a Discord account.

    MovieLens ids are the plain numbers 1 through 943. A Discord snowflake
    is kept in its own namespace so it cannot collide with those ids.
    """
    return f"discord:{discord_user_id}"


def normalize_discord_rating(value: Decimal | int | float | str) -> Decimal:
    """One decimal place in the 0.5–5.0 range stored by ``ratings``."""
    try:
        number = Decimal(str(value))
    except Exception as exc:
        raise ValueError("rating is not a number") from exc
    if not number.is_finite():
        raise ValueError("rating is not a number")
    quantized = number.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    if quantized < Decimal("0.5") or quantized > Decimal("5.0"):
        raise ValueError("rating must be from 0.5 to 5.0")
    return quantized


async def upsert_discord_user(
    discord_user_id: str, display_name: str | None = None
) -> uuid.UUID:
    seen_at = _now()

    async def operation(session: AsyncSession) -> uuid.UUID:
        values: dict[str, object] = {
            "discord_user_id": discord_user_id,
            "display_name": display_name,
            "last_seen_at": seen_at,
        }
        update: dict[str, object] = {"last_seen_at": seen_at}
        if display_name:
            update["display_name"] = display_name
        stmt = (
            pg_insert(User)
            .values(**values)
            .on_conflict_do_update(index_elements=[User.discord_user_id], set_=update)
            .returning(User.id)
        )
        result = await session.execute(stmt)
        return result.scalar_one()

    return await _write(operation)


async def ensure_discord_user(discord_user_id: str) -> uuid.UUID:
    """Insert the account if it is missing. Does not set or clear display_name.

    ``!!add_user`` is what fills display_name. Command logging calls this so
    a ``ping`` can be stored without counting as registration.
    """
    seen_at = _now()

    async def operation(session: AsyncSession) -> uuid.UUID:
        stmt = (
            pg_insert(User)
            .values(
                discord_user_id=discord_user_id,
                display_name=None,
                last_seen_at=seen_at,
            )
            .on_conflict_do_update(
                index_elements=[User.discord_user_id],
                set_={"last_seen_at": seen_at},
            )
            .returning(User.id)
        )
        result = await session.execute(stmt)
        return result.scalar_one()

    return await _write(operation)


async def discord_user_is_registered(discord_user_id: str) -> bool:
    """True when ``!!add_user`` or the legacy load has stored a display name."""

    async def operation(session: AsyncSession) -> bool:
        result = await session.execute(
            select(User.display_name).where(User.discord_user_id == discord_user_id)
        )
        name = result.scalar_one_or_none()
        return isinstance(name, str) and bool(name.strip())

    return await _write(operation)


async def get_discord_user(discord_user_id: str) -> User | None:
    async def operation(session: AsyncSession) -> User | None:
        result = await session.execute(
            select(User).where(User.discord_user_id == discord_user_id)
        )
        return result.scalar_one_or_none()

    return await _write(operation)


async def upsert_movie(
    movie_id: int,
    title: str,
    year: int | None = None,
    genres: list[str] | None = None,
    imdb_url: str | None = None,
) -> int:
    genre_values = list(genres or [])

    async def operation(session: AsyncSession) -> int:
        stmt = (
            pg_insert(Movie)
            .values(
                movie_id=movie_id,
                title=title,
                year=year,
                genres=genre_values,
                imdb_url=imdb_url,
            )
            .on_conflict_do_update(
                index_elements=[Movie.movie_id],
                set_={
                    "title": title,
                    "year": year,
                    "genres": genre_values,
                    "imdb_url": imdb_url,
                },
            )
            .returning(Movie.movie_id)
        )
        result = await session.execute(stmt)
        return int(result.scalar_one())

    return await _write(operation)


async def upsert_movielens_rating(
    movielens_user_id: int,
    movie_id: int,
    rating: Decimal | int | float | str,
    rated_at: datetime,
) -> None:
    stored = _decimal(rating)

    async def operation(session: AsyncSession) -> None:
        stmt = (
            pg_insert(MovielensRating)
            .values(
                movielens_user_id=movielens_user_id,
                movie_id=movie_id,
                rating=stored,
                rated_at=rated_at,
            )
            .on_conflict_do_update(
                index_elements=[
                    MovielensRating.movielens_user_id,
                    MovielensRating.movie_id,
                ],
                set_={"rating": stored, "rated_at": rated_at},
            )
        )
        await session.execute(stmt)

    await _write(operation)


async def upsert_discord_rating(
    user_id: uuid.UUID,
    movie_id: int,
    rating: Decimal | int | float | str,
) -> uuid.UUID:
    """Insert a Discord rating. A second score for the same user and movie replaces it."""
    stored = _decimal(rating)

    async def operation(session: AsyncSession) -> uuid.UUID:
        stmt = (
            pg_insert(Rating)
            .values(user_id=user_id, movie_id=movie_id, rating=stored, source="discord")
            .on_conflict_do_update(
                index_elements=[Rating.user_id, Rating.movie_id],
                set_={"rating": stored},
            )
            .returning(Rating.id)
        )
        result = await session.execute(stmt)
        return result.scalar_one()

    return await _write(operation)


async def insert_legacy_discord_rating(
    discord_user_id: str,
    movielens_user_id: int,
    movie_id: int,
    rating: Decimal | int | float | str,
    source_timestamp: int,
) -> uuid.UUID:
    stored = _decimal(rating)

    async def operation(session: AsyncSession) -> uuid.UUID:
        row = LegacyDiscordRating(
            discord_user_id=discord_user_id,
            movielens_user_id=movielens_user_id,
            movie_id=movie_id,
            rating=stored,
            source_timestamp=source_timestamp,
        )
        session.add(row)
        await session.flush()
        return row.id

    return await _write(operation)


async def insert_recommendation(
    user_id: uuid.UUID,
    movie_id: int,
    model: str,
    score: Decimal | int | float | str | None = None,
    prompt_version: str | None = None,
) -> uuid.UUID:
    stored = None if score is None else _decimal(score)

    async def operation(session: AsyncSession) -> uuid.UUID:
        row = Recommendation(
            user_id=user_id,
            movie_id=movie_id,
            model=model,
            score=stored,
            prompt_version=prompt_version,
        )
        session.add(row)
        await session.flush()
        return row.id

    return await _write(operation)


async def insert_interaction_log(
    user_id: uuid.UUID,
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
    created_at: datetime | None = None,
) -> uuid.UUID:
    async def operation(session: AsyncSession) -> uuid.UUID:
        row = InteractionLog(
            user_id=user_id,
            command=command,
            status=status,
            guild_id=guild_id,
            channel_id=channel_id,
            latency_ms=latency_ms,
            error_code=error_code,
            llm_provider=llm_provider,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            llm_latency_ms=llm_latency_ms,
        )
        if created_at is not None:
            row.created_at = created_at
        session.add(row)
        await session.flush()
        return row.id

    return await _write(operation)


async def insert_heartbeat(created_at: datetime | None = None) -> uuid.UUID:
    """One row meaning the process was alive. The row has no user or command."""

    async def operation(session: AsyncSession) -> uuid.UUID:
        row = Heartbeat()
        if created_at is not None:
            row.created_at = created_at
        session.add(row)
        await session.flush()
        return row.id

    return await _write(operation)


def _float_or_none(value: object) -> float | None:
    if value is None:
        return None
    return float(value)


async def fetch_activity(start: datetime, end: datetime) -> dict[str, object]:
    """Counts and percentiles for [start, end). MovieLens users are a separate query."""

    async def operation(session: AsyncSession) -> dict[str, object]:
        bounds = {"start": start, "end": end}
        overall = (
            await session.execute(
                text(
                    """
                    select
                      count(*)::int as commands,
                      count(distinct user_id)::int as discord_users,
                      count(*) filter (where status = 'error')::int as errors,
                      count(*) filter (where status = 'rate_limited')::int as rate_limited,
                      count(latency_ms)::int as latency_rows,
                      percentile_cont(0.5) within group (order by latency_ms) as p50,
                      percentile_cont(0.95) within group (order by latency_ms) as p95,
                      percentile_cont(0.99) within group (order by latency_ms) as p99
                    from interaction_logs
                    where created_at >= :start and created_at < :end
                    """
                ),
                bounds,
            )
        ).one()
        by_command = (
            await session.execute(
                text(
                    """
                    select
                      command,
                      count(*)::int as commands,
                      count(latency_ms)::int as latency_rows,
                      percentile_cont(0.5) within group (order by latency_ms) as p50,
                      percentile_cont(0.95) within group (order by latency_ms) as p95,
                      percentile_cont(0.99) within group (order by latency_ms) as p99
                    from interaction_logs
                    where created_at >= :start and created_at < :end
                    group by command
                    order by command
                    """
                ),
                bounds,
            )
        ).all()
        llm = (
            await session.execute(
                text(
                    """
                    select
                      count(*)::int as calls,
                      count(llm_latency_ms)::int as latency_rows,
                      percentile_cont(0.5) within group (order by llm_latency_ms) as p50,
                      percentile_cont(0.95) within group (order by llm_latency_ms) as p95,
                      percentile_cont(0.99) within group (order by llm_latency_ms) as p99
                    from interaction_logs
                    where created_at >= :start and created_at < :end
                      and llm_provider is not null
                    """
                ),
                bounds,
            )
        ).one()
        baseline = (
            await session.execute(
                text(
                    """
                    select
                      count(distinct movielens_user_id)::int as users,
                      count(*)::int as ratings
                    from movielens_ratings
                    """
                )
            )
        ).one()
        registered = (
            await session.execute(
                text(
                    """
                    select count(*)::int as users
                    from users
                    where display_name is not null
                    """
                )
            )
        ).one()
        beats = (
            await session.execute(
                text(
                    """
                    select count(*)::int as beats, min(created_at) as first_at, max(created_at) as last_at
                    from heartbeats
                    where created_at >= :start and created_at < :end
                    """
                ),
                bounds,
            )
        ).one()
        return {
            "commands": int(overall.commands),
            "discord_users": int(overall.discord_users),
            "errors": int(overall.errors),
            "rate_limited": int(overall.rate_limited),
            "latency_rows": int(overall.latency_rows),
            "p50": _float_or_none(overall.p50),
            "p95": _float_or_none(overall.p95),
            "p99": _float_or_none(overall.p99),
            "by_command": [
                {
                    "command": row.command,
                    "commands": int(row.commands),
                    "latency_rows": int(row.latency_rows),
                    "p50": _float_or_none(row.p50),
                    "p95": _float_or_none(row.p95),
                    "p99": _float_or_none(row.p99),
                }
                for row in by_command
            ],
            "llm_calls": int(llm.calls),
            "llm_latency_rows": int(llm.latency_rows),
            "llm_p50": _float_or_none(llm.p50),
            "llm_p95": _float_or_none(llm.p95),
            "llm_p99": _float_or_none(llm.p99),
            "movielens_users": int(baseline.users),
            "movielens_ratings": int(baseline.ratings),
            "registered_discord_users": int(registered.users),
            "heartbeats": int(beats.beats),
            "heartbeat_first": beats.first_at,
            "heartbeat_last": beats.last_at,
        }

    return await _write(operation)


async def count_table(model: type[Base]) -> int:
    async def operation(session: AsyncSession) -> int:
        result = await session.execute(select(func.count()).select_from(model))
        return int(result.scalar_one())

    return await _write(operation)


# asyncpg sends one bound parameter per column value. Postgres accepts
# 65535 parameters in a statement. These caps stay under that limit.
MOVIE_BATCH_LIMIT = 2000
RATING_BATCH_LIMIT = 5000


def _require_batch(rows: list[dict[str, object]], limit: int, label: str) -> None:
    if len(rows) > limit:
        raise ValueError(f"{label} accepts at most {limit} rows per call")


async def upsert_movies(rows: list[dict[str, object]]) -> int:
    """Insert or replace movies in one statement."""
    if not rows:
        return 0
    _require_batch(rows, MOVIE_BATCH_LIMIT, "upsert_movies")

    async def operation(session: AsyncSession) -> int:
        stmt = pg_insert(Movie).values(rows)
        stmt = stmt.on_conflict_do_update(
            index_elements=[Movie.movie_id],
            set_={
                "title": stmt.excluded.title,
                "year": stmt.excluded.year,
                "genres": stmt.excluded.genres,
                "imdb_url": stmt.excluded.imdb_url,
            },
        )
        await session.execute(stmt)
        return len(rows)

    return await _write(operation)


async def upsert_movielens_ratings(rows: list[dict[str, object]]) -> int:
    """Insert or replace baseline ratings in one statement."""
    if not rows:
        return 0
    _require_batch(rows, RATING_BATCH_LIMIT, "upsert_movielens_ratings")

    async def operation(session: AsyncSession) -> int:
        stmt = pg_insert(MovielensRating).values(rows)
        stmt = stmt.on_conflict_do_update(
            index_elements=[
                MovielensRating.movielens_user_id,
                MovielensRating.movie_id,
            ],
            set_={
                "rating": stmt.excluded.rating,
                "rated_at": stmt.excluded.rated_at,
            },
        )
        await session.execute(stmt)
        return len(rows)

    return await _write(operation)


async def count_movielens_users() -> int:
    async def operation(session: AsyncSession) -> int:
        result = await session.execute(
            select(func.count(func.distinct(MovielensRating.movielens_user_id)))
        )
        return int(result.scalar_one())

    return await _write(operation)


async def list_movielens_ratings(movielens_user_id: int) -> list[tuple[int, Decimal]]:
    async def operation(session: AsyncSession) -> list[tuple[int, Decimal]]:
        result = await session.execute(
            select(MovielensRating.movie_id, MovielensRating.rating)
            .where(MovielensRating.movielens_user_id == movielens_user_id)
            .order_by(MovielensRating.movie_id)
        )
        return [(int(movie_id), Decimal(rating)) for movie_id, rating in result.all()]

    return await _write(operation)


async def missing_movie_ids(movie_ids: list[int]) -> list[int]:
    if not movie_ids:
        return []

    async def operation(session: AsyncSession) -> list[int]:
        result = await session.execute(
            select(Movie.movie_id).where(Movie.movie_id.in_(set(movie_ids)))
        )
        found = set(result.scalars().all())
        return sorted(set(movie_ids) - found)

    return await _write(operation)


def _legacy_key(row: dict[str, object]) -> tuple[str, int, int, Decimal, int]:
    rating = row["rating"]
    if not isinstance(rating, (Decimal, int, float, str)):
        raise TypeError("legacy rating must be a number")
    return (
        str(row["discord_user_id"]),
        int(row["movielens_user_id"]),  # type: ignore[arg-type]
        int(row["movie_id"]),  # type: ignore[arg-type]
        _decimal(rating),
        int(row["source_timestamp"]),  # type: ignore[arg-type]
    )


async def _count_legacy(
    session: AsyncSession, key: tuple[str, int, int, Decimal, int]
) -> int:
    discord_user_id, movielens_user_id, movie_id, rating, source_timestamp = key
    result = await session.execute(
        select(func.count())
        .select_from(LegacyDiscordRating)
        .where(
            LegacyDiscordRating.discord_user_id == discord_user_id,
            LegacyDiscordRating.movielens_user_id == movielens_user_id,
            LegacyDiscordRating.movie_id == movie_id,
            LegacyDiscordRating.rating == rating,
            LegacyDiscordRating.source_timestamp == source_timestamp,
        )
    )
    return int(result.scalar_one())


async def plan_legacy_discord_ratings(
    rows: list[dict[str, object]],
) -> tuple[list[dict[str, object]], int]:
    """Return copies still missing, and how many stored copies exceed the file.

    The table has no unique key, because the old file stores the same movie
    twice. Re-running inserts only the shortfall, and does not delete extras.
    """

    async def operation(
        session: AsyncSession,
    ) -> tuple[list[dict[str, object]], int]:
        needed: dict[tuple[str, int, int, Decimal, int], int] = {}
        for row in rows:
            key = _legacy_key(row)
            needed[key] = needed.get(key, 0) + 1
        stored = {key: await _count_legacy(session, key) for key in needed}
        pending: list[dict[str, object]] = []
        seen: dict[tuple[str, int, int, Decimal, int], int] = {}
        for row in rows:
            key = _legacy_key(row)
            seen[key] = seen.get(key, 0) + 1
            if seen[key] > stored[key]:
                pending.append(row)
        extras = sum(max(0, stored[key] - count) for key, count in needed.items())
        return pending, extras

    return await _write(operation)


async def insert_legacy_discord_ratings(rows: list[dict[str, object]]) -> int:
    if not rows:
        return 0

    async def operation(session: AsyncSession) -> int:
        for row in rows:
            rating = row["rating"]
            if not isinstance(rating, (Decimal, int, float, str)):
                raise TypeError("legacy rating must be a number")
            session.add(
                LegacyDiscordRating(
                    discord_user_id=str(row["discord_user_id"]),
                    movielens_user_id=int(row["movielens_user_id"]),  # type: ignore[arg-type]
                    movie_id=int(row["movie_id"]),  # type: ignore[arg-type]
                    rating=_decimal(rating),
                    source_timestamp=int(row["source_timestamp"]),  # type: ignore[arg-type]
                )
            )
        await session.flush()
        return len(rows)

    return await _write(operation)


async def movie_catalog() -> list[tuple[int, str]]:
    async def operation(session: AsyncSession) -> list[tuple[int, str]]:
        result = await session.execute(
            select(Movie.movie_id, Movie.title).order_by(Movie.movie_id)
        )
        return [(int(movie_id), title) for movie_id, title in result.all()]

    return await _write(operation)


async def training_ratings() -> list[tuple[str, str, float]]:
    """Baseline MovieLens rows plus in-range Discord ratings.

    Legacy 8.0 and 9.0 rows are not included. Discord user ids are prefixed
    so they are not trained as MovieLens user ids.
    """

    async def operation(session: AsyncSession) -> list[tuple[str, str, float]]:
        baseline = await session.execute(
            select(
                MovielensRating.movielens_user_id,
                MovielensRating.movie_id,
                MovielensRating.rating,
            )
        )
        rows = [
            (str(user_id), str(movie_id), float(rating))
            for user_id, movie_id, rating in baseline.all()
        ]
        discord_rows = await session.execute(
            select(User.discord_user_id, Rating.movie_id, Rating.rating).join(
                User, User.id == Rating.user_id
            )
        )
        rows.extend(
            (discord_model_user(str(discord_user_id)), str(movie_id), float(rating))
            for discord_user_id, movie_id, rating in discord_rows.all()
        )
        return rows

    return await _write(operation)


async def llm_tokens_since(discord_user_id: str, since: datetime) -> int:
    """Sum stored prompt and completion tokens since ``since``. Missing counts are zero."""

    async def operation(session: AsyncSession) -> int:
        per_row = func.coalesce(InteractionLog.tokens_in, 0) + func.coalesce(
            InteractionLog.tokens_out, 0
        )
        result = await session.execute(
            select(func.coalesce(func.sum(per_row), 0))
            .select_from(InteractionLog)
            .join(User, User.id == InteractionLog.user_id)
            .where(
                User.discord_user_id == discord_user_id,
                InteractionLog.created_at >= since,
                InteractionLog.llm_provider.is_not(None),
            )
        )
        return int(result.scalar_one())

    return await _write(operation)
