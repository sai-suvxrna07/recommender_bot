"""Load the old Discord user and the timestamp-0 ratings.

Reads ml-100k/u.user and ml-100k/u.data. Does not rewrite them. Does not
load SQLite warns or discord.log. Run scripts/load_movielens.py first so the
movie rows exist. Pass --dry-run to print counts and write nothing.
DATABASE_URL must be the direct Postgres port 5432.

Re-running inserts a Discord user once and only the timestamp-0 copies that
are not already stored. The two identical Shawshank rows both stay. Extra
copies already in the table are left there, because this role cannot delete.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.movielens_files import (
    command_log_counts,
    file_fingerprints,
    legacy_rating_records,
    read_u_info,
    read_user_rows,
    split_local_ratings,
    warn_row_count,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print counts and the rows that would be added, then write nothing",
    )
    return parser.parse_args()


async def _run(dry_run: bool) -> None:
    from db import (
        LegacyDiscordRating,
        Movie,
        MovielensRating,
        Rating,
        User,
        assert_direct_database_url,
        count_table,
        database_url,
        friendly_db_message,
        insert_legacy_discord_ratings,
        missing_movie_ids,
        plan_legacy_discord_ratings,
        shutdown,
        upsert_discord_user,
    )

    info = read_u_info((ROOT / "ml-100k" / "u.info").read_text(encoding="ascii"))
    grouplens_rows, discord_rows = read_user_rows(
        (ROOT / "ml-100k" / "u.user").read_text(encoding="ascii")
    )
    if grouplens_rows != info["users"]:
        raise SystemExit(
            f"u.user has {grouplens_rows} GroupLens rows; u.info says {info['users']}"
        )
    _baseline, legacy, bad_lines = split_local_ratings(
        (ROOT / "ml-100k" / "u.data").read_text(encoding="ascii")
    )
    records = legacy_rating_records(legacy, discord_rows)
    warns = warn_row_count(ROOT / "database" / "database.db")
    command_lines, other_log_lines = command_log_counts(
        (ROOT / "discord.log").read_text(encoding="utf-8")
    )

    print(f"GroupLens rows in u.user, not loaded as Discord users: {grouplens_rows}")
    print(f"Discord rows in u.user: {len(discord_rows)}")
    for row in discord_rows:
        print(
            f"Discord user {row['discord_user_id']} "
            f"display name {row['display_name']} "
            f"old MovieLens id {row['movielens_user_id']}"
        )
    print(f"timestamp-0 ratings: {len(records)}")
    print(
        f"u.data lines that are not ratings, left for the GroupLens copy: {bad_lines}"
    )
    print(f"sqlite warns: {warns} (not loaded; the new schema has no warns table)")
    print(
        f"discord.log command lines: {command_lines}; other non-empty lines: {other_log_lines}. "
        "Not loaded. The timestamps have no timezone and the lines have no latency."
    )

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
        movie_ids = [int(row["movie_id"]) for row in records]
        missing = await missing_movie_ids(movie_ids)
        if missing:
            raise SystemExit(
                "movies "
                + ", ".join(str(movie_id) for movie_id in missing)
                + " are not loaded. Run scripts/load_movielens.py first."
            )
        pending, extras = await plan_legacy_discord_ratings(records)
        print(f"legacy ratings still to add: {len(pending)}")
        if extras:
            print(
                f"legacy copies already stored beyond the file, left in place: {extras}"
            )
        if dry_run:
            print("dry run: no rows written")
            return

        for row in discord_rows:
            await upsert_discord_user(
                str(row["discord_user_id"]),
                str(row["display_name"]),
            )
        added = await insert_legacy_discord_ratings(pending)
        print(f"legacy ratings added this run: {added}")

        after = {
            "movies": await count_table(Movie),
            "movielens_ratings": await count_table(MovielensRating),
            "users": await count_table(User),
            "ratings": await count_table(Rating),
            "legacy_discord_ratings": await count_table(LegacyDiscordRating),
        }
        print("after:", " ".join(f"{name}={count}" for name, count in after.items()))
        if (
            after["movies"] != before["movies"]
            or after["movielens_ratings"] != before["movielens_ratings"]
        ):
            raise SystemExit("MovieLens tables changed during the legacy load")
        if after["ratings"] != before["ratings"]:
            raise SystemExit("Discord ratings changed during the legacy load")
        grown = after["users"] - before["users"]
        if grown < 0 or grown > len(discord_rows) or after["users"] < len(discord_rows):
            raise SystemExit(
                f"users count went from {before['users']} to {after['users']}"
            )
        if after["legacy_discord_ratings"] != before["legacy_discord_ratings"] + added:
            raise SystemExit(
                "legacy_discord_ratings is "
                f"{after['legacy_discord_ratings']}, expected "
                f"{before['legacy_discord_ratings'] + added}"
            )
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
        asyncio.run(_run(args.dry_run))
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
