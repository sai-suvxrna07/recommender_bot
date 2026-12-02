"""Load MovieLens movies and baseline ratings.

Reads movies from ml-100k/u.item. Reads the 100000 baseline ratings from a
fresh GroupLens u.data, not from the committed file. The committed u.data
stays where it is. Timestamp-0 rows stay there too; scripts/migrate_legacy.py
loads those.

Run this before migrate_legacy.py. Pass --dry-run to print counts and write
nothing. DATABASE_URL must be the direct Postgres port 5432.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import random
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.movielens_files import (
    RatingRow,
    baseline_disagreements,
    clean_lines_missing_locally,
    duplicate_pairs,
    file_fingerprints,
    read_clean_ratings,
    read_movies,
    read_u_info,
    split_local_ratings,
)

GROUPLENS_ZIP = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
CACHE = Path.home() / ".cache" / "recommender_bot" / "ml-100k" / "u.data"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print counts and the repaired lines, then write nothing",
    )
    parser.add_argument(
        "--clean-u-data",
        type=Path,
        help="fresh GroupLens u.data. The default downloads ml-100k.zip into the user cache",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="sample seed for the five-user spot check",
    )
    return parser.parse_args()


def _fetch_grouplens_u_data(destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        GROUPLENS_ZIP,
        headers={"User-Agent": "recommender-bot-load/1"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        member = "ml-100k/u.data"
        if member not in archive.namelist():
            candidates = [
                name for name in archive.namelist() if name.endswith("u.data")
            ]
            if len(candidates) != 1:
                raise RuntimeError("the GroupLens zip does not contain one u.data file")
            member = candidates[0]
        destination.write_bytes(archive.read(member))


def _clean_ratings(path: Path | None, expected: int) -> tuple[list[RatingRow], Path]:
    local = (ROOT / "ml-100k" / "u.data").resolve()
    if path is not None:
        chosen = path.expanduser().resolve()
        if chosen == local:
            raise SystemExit(
                "Refusing to use ml-100k/u.data as the clean file. "
                "Pass a fresh GroupLens copy, or omit --clean-u-data to download one."
            )
        text = chosen.read_text(encoding="ascii")
        return read_clean_ratings(text, expected), chosen

    if CACHE.is_file():
        try:
            cached = read_clean_ratings(CACHE.read_text(encoding="ascii"), expected)
        except ValueError:
            CACHE.unlink()
        else:
            print(f"using cached GroupLens u.data at {CACHE}")
            return cached, CACHE

    print(f"downloading {GROUPLENS_ZIP}")
    _fetch_grouplens_u_data(CACHE)
    return read_clean_ratings(CACHE.read_text(encoding="ascii"), expected), CACHE


def _rating_records(rows: list[RatingRow]) -> list[dict[str, object]]:
    records = []
    for row in rows:
        records.append(
            {
                "movielens_user_id": row.user_id,
                "movie_id": row.movie_id,
                "rating": row.rating,
                "rated_at": datetime.fromtimestamp(row.timestamp, timezone.utc),
            }
        )
    return records


def _sample_users(rows: list[RatingRow], seed: int) -> list[int]:
    user_ids = sorted({row.user_id for row in rows})
    if len(user_ids) < 5:
        raise SystemExit(f"need 5 MovieLens users to spot check, found {len(user_ids)}")
    return random.Random(seed).sample(user_ids, 5)


def _file_pairs(rows: list[RatingRow], user_id: int) -> list[tuple[int, Decimal]]:
    pairs = [
        (row.movie_id, row.rating.quantize(Decimal("0.1")))
        for row in rows
        if row.user_id == user_id
    ]
    return sorted(pairs)


async def _run(args: argparse.Namespace) -> None:
    from db import (
        MOVIE_BATCH_LIMIT,
        RATING_BATCH_LIMIT,
        LegacyDiscordRating,
        Movie,
        MovielensRating,
        Rating,
        User,
        assert_direct_database_url,
        count_movielens_users,
        count_table,
        database_url,
        friendly_db_message,
        list_movielens_ratings,
        shutdown,
        upsert_movielens_ratings,
        upsert_movies,
    )

    info = read_u_info((ROOT / "ml-100k" / "u.info").read_text(encoding="ascii"))
    movies = read_movies(
        (ROOT / "ml-100k" / "u.item").read_text(encoding="latin-1"),
        (ROOT / "ml-100k" / "u.genre").read_text(encoding="ascii"),
    )
    if len(movies) != info["items"]:
        raise SystemExit(
            f"u.item has {len(movies)} movies; u.info says {info['items']}"
        )
    missing_year = [movie for movie in movies if movie["year"] is None]
    clean, clean_path = _clean_ratings(args.clean_u_data, info["ratings"])
    duplicates = duplicate_pairs(clean)
    if duplicates:
        raise SystemExit(
            f"the GroupLens file has {duplicates} repeated user/movie pairs"
        )
    distinct_users = len({row.user_id for row in clean})
    if distinct_users != info["users"]:
        raise SystemExit(
            f"the GroupLens file has {distinct_users} users; u.info says {info['users']}"
        )

    local_text = (ROOT / "ml-100k" / "u.data").read_text(encoding="ascii")
    local_baseline, legacy, bad_lines = split_local_ratings(local_text)
    mismatched = baseline_disagreements(local_baseline, clean)
    if mismatched:
        raise SystemExit(
            "local u.data disagrees with the GroupLens copy at line "
            f"{mismatched[0]} ({len(mismatched)} lines). Nothing was written."
        )
    missing = clean_lines_missing_locally(local_baseline, clean)
    if missing != bad_lines:
        raise SystemExit(
            f"local bad lines {bad_lines} are not the GroupLens lines missing "
            f"from the local baseline {missing}. Nothing was written."
        )

    print(f"clean file: {clean_path}")
    print(f"movies in u.item: {len(movies)}")
    print(f"movies with no year: {len(missing_year)}")
    for movie in missing_year:
        print(f"movie {movie['movie_id']} title {movie['title']} has no year")
    print(f"GroupLens ratings: {len(clean)}")
    print(f"distinct MovieLens users in the GroupLens file: {distinct_users}")
    print(f"local baseline rows that match the GroupLens file: {len(local_baseline)}")
    print(f"timestamp-0 rows left for migrate_legacy.py: {len(legacy)}")
    for line_number in bad_lines:
        replacement = clean[line_number - 1]
        print(
            f"local line {line_number} is not a rating. "
            f"The GroupLens copy supplies user {replacement.user_id}, "
            f"movie {replacement.movie_id}, rating {replacement.rating}, "
            f"timestamp {replacement.timestamp}."
        )

    sample = _sample_users(clean, args.seed)
    print(f"spot check seed {args.seed}: MovieLens users {sample}")

    try:
        assert_direct_database_url(database_url())
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    try:
        before = {
            "movies": await count_table(Movie),
            "movielens_ratings": await count_table(MovielensRating),
            "users": await count_table(User),
            "ratings": await count_table(Rating),
            "legacy_discord_ratings": await count_table(LegacyDiscordRating),
        }
        print("before:", " ".join(f"{name}={count}" for name, count in before.items()))
        if args.dry_run:
            print("dry run: no rows written")
            return

        for start in range(0, len(movies), MOVIE_BATCH_LIMIT):
            await upsert_movies(movies[start : start + MOVIE_BATCH_LIMIT])
        rating_records = _rating_records(clean)
        stored = 0
        for start in range(0, len(rating_records), RATING_BATCH_LIMIT):
            batch = rating_records[start : start + RATING_BATCH_LIMIT]
            stored += await upsert_movielens_ratings(batch)
            print(f"movielens_ratings stored {stored} of {len(rating_records)}")

        after = {
            "movies": await count_table(Movie),
            "movielens_ratings": await count_table(MovielensRating),
            "users": await count_table(User),
            "ratings": await count_table(Rating),
            "legacy_discord_ratings": await count_table(LegacyDiscordRating),
        }
        print("after:", " ".join(f"{name}={count}" for name, count in after.items()))
        for name in ("users", "ratings", "legacy_discord_ratings"):
            if after[name] != before[name]:
                raise SystemExit(f"{name} changed from {before[name]} to {after[name]}")
        if (
            after["movies"] != info["items"]
            or after["movielens_ratings"] != info["ratings"]
        ):
            raise SystemExit(
                f"counts are movies={after['movies']} ratings={after['movielens_ratings']}; "
                f"u.info says {info['items']} movies and {info['ratings']} ratings"
            )
        stored_users = await count_movielens_users()
        if stored_users != distinct_users:
            raise SystemExit(
                f"database has {stored_users} MovieLens users; the file has {distinct_users}"
            )
        for user_id in sample:
            expected = _file_pairs(clean, user_id)
            stored_pairs = [
                (movie_id, rating.quantize(Decimal("0.1")))
                for movie_id, rating in await list_movielens_ratings(user_id)
            ]
            if stored_pairs != expected:
                raise SystemExit(f"spot check failed for MovieLens user {user_id}")
            print(f"spot check MovieLens user {user_id}: {len(expected)} ratings match")
    except SystemExit:
        raise
    except Exception as exc:
        print(friendly_db_message(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    finally:
        await shutdown()


def main() -> None:
    args = _parse_args()
    before = file_fingerprints(ROOT)
    try:
        asyncio.run(_run(args))
    finally:
        after = file_fingerprints(ROOT)
        changed = [name for name, digest in before.items() if after[name] != digest]
        if changed:
            raise SystemExit(
                f"stopped because these files changed: {', '.join(changed)}"
            )
    print("left the MovieLens files, SQLite database, and discord.log unchanged")


if __name__ == "__main__":
    main()
