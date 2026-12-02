"""Read the MovieLens files and the old Discord rows without writing them."""

from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

UNTOUCHED = (
    "ml-100k/u.data",
    "ml-100k/u.user",
    "ml-100k/u.item",
    "ml-100k/u.genre",
    "ml-100k/u.info",
    "database/database.db",
    "discord.log",
)

TITLE_YEAR_MARK = "("


@dataclass(frozen=True)
class RatingRow:
    line_number: int
    user_id: int
    movie_id: int
    rating: Decimal
    timestamp: int

    def same_values(self, other: RatingRow) -> bool:
        return (
            self.user_id == other.user_id
            and self.movie_id == other.movie_id
            and self.rating == other.rating
            and self.timestamp == other.timestamp
        )


def file_fingerprints(root: Path) -> dict[str, str]:
    """SHA-256 of the files a load must not rewrite."""
    fingerprints: dict[str, str] = {}
    for relative in UNTOUCHED:
        path = root / relative
        fingerprints[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return fingerprints


def read_u_info(text: str) -> dict[str, int]:
    """Parse the three counts in ml-100k/u.info."""
    found: dict[str, int] = {}
    for line in text.splitlines():
        pieces = line.split()
        if len(pieces) != 2:
            continue
        count, label = pieces
        if label in {"users", "items", "ratings"}:
            found[label] = int(count)
    missing = {"users", "items", "ratings"} - found.keys()
    if missing:
        raise ValueError(f"u.info is missing {sorted(missing)}")
    return found


def parse_rating_fields(line: str, line_number: int) -> RatingRow | None:
    """Return one rating, or None when the line does not have four fields."""
    parts = line.split("\t")
    if len(parts) != 4:
        return None
    return RatingRow(
        line_number=line_number,
        user_id=int(parts[0]),
        movie_id=int(parts[1]),
        rating=Decimal(parts[2]),
        timestamp=int(parts[3]),
    )


def split_local_ratings(
    text: str,
) -> tuple[list[RatingRow], list[RatingRow], list[int]]:
    """Split the committed u.data into baseline rows, timestamp-0 rows, and bad lines.

    A timestamp of 0 is the older script's marker. Those rows are not baseline
    ratings. A line that does not have four fields is reported by line number
    and is not parsed into a rating.
    """
    baseline: list[RatingRow] = []
    legacy: list[RatingRow] = []
    bad_lines: list[int] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        row = parse_rating_fields(line, line_number)
        if row is None:
            bad_lines.append(line_number)
            continue
        if row.timestamp == 0:
            legacy.append(row)
            continue
        baseline.append(row)
    return baseline, legacy, bad_lines


def read_clean_ratings(text: str, expected: int) -> list[RatingRow]:
    """Read a GroupLens u.data. Every line must be one baseline rating."""
    rows: list[RatingRow] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        row = parse_rating_fields(line, line_number)
        if row is None or row.timestamp == 0:
            raise ValueError(
                f"clean u.data line {line_number} is not a baseline rating"
            )
        if row.rating < Decimal("1.0") or row.rating > Decimal("5.0"):
            raise ValueError(f"clean u.data line {line_number} rating is {row.rating}")
        rows.append(row)
    if len(rows) != expected:
        raise ValueError(
            f"clean u.data has {len(rows)} ratings; u.info says {expected}"
        )
    return rows


def baseline_disagreements(local: list[RatingRow], clean: list[RatingRow]) -> list[int]:
    """Line numbers where a local baseline row is not the GroupLens row."""
    clean_by_line = {row.line_number: row for row in clean}
    mismatched: list[int] = []
    for row in local:
        other = clean_by_line.get(row.line_number)
        if other is None or not row.same_values(other):
            mismatched.append(row.line_number)
    return mismatched


def clean_lines_missing_locally(
    local: list[RatingRow], clean: list[RatingRow]
) -> list[int]:
    present = {row.line_number for row in local}
    return [row.line_number for row in clean if row.line_number not in present]


def duplicate_pairs(rows: list[RatingRow]) -> int:
    seen: set[tuple[int, int]] = set()
    duplicates = 0
    for row in rows:
        key = (row.user_id, row.movie_id)
        if key in seen:
            duplicates += 1
        seen.add(key)
    return duplicates


def read_genre_names(text: str) -> list[str]:
    names = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        name, index = line.split("|")
        names[int(index)] = name
    expected = list(range(len(names)))
    if sorted(names) != expected:
        raise ValueError("u.genre indexes are not 0..n-1")
    return [names[index] for index in expected]


def _year_from_title(title: str) -> int | None:
    if len(title) < 6 or not title.endswith(")"):
        return None
    opened = title.rfind(TITLE_YEAR_MARK)
    if opened < 0:
        return None
    year_text = title[opened + 1 : -1]
    if len(year_text) != 4 or not year_text.isdigit():
        return None
    return int(year_text)


def _year_from_release_date(release_date: str) -> int | None:
    # GroupLens writes dates as 01-Jan-1995.
    pieces = release_date.split("-")
    if len(pieces) != 3 or len(pieces[2]) != 4 or not pieces[2].isdigit():
        return None
    return int(pieces[2])


def read_movies(item_text: str, genre_text: str) -> list[dict[str, object]]:
    names = read_genre_names(genre_text)
    movies: list[dict[str, object]] = []
    seen: set[int] = set()
    for line_number, line in enumerate(item_text.splitlines(), start=1):
        parts = line.split("|")
        flags = parts[5 : 5 + len(names)]
        if len(flags) != len(names):
            raise ValueError(f"u.item line {line_number} has {len(flags)} genre flags")
        movie_id = int(parts[0])
        if movie_id in seen:
            raise ValueError(f"u.item repeats movie id {movie_id}")
        seen.add(movie_id)
        title = parts[1]
        year = _year_from_title(title)
        if year is None:
            year = _year_from_release_date(parts[2])
        imdb_url = parts[4] or None
        genres = [names[index] for index, flag in enumerate(flags) if flag == "1"]
        movies.append(
            {
                "movie_id": movie_id,
                "title": title,
                "year": year,
                "genres": genres,
                "imdb_url": imdb_url,
            }
        )
    return movies


def read_user_rows(text: str) -> tuple[int, list[dict[str, object]]]:
    """Return the GroupLens row count and the extra 6-field Discord rows.

    A GroupLens row is id|age|gender|occupation|zip. The older script appended
    id|gender|occupation|zip|discord username|discord user id. Only the id,
    username, and Discord id are kept. The users table has no room for the
    other fields, and this row is not MovieLens user 1.
    """
    grouplens_rows = 0
    discord_rows: list[dict[str, object]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        parts = line.split("|")
        if len(parts) == 5:
            grouplens_rows += 1
            continue
        if len(parts) != 6 or not parts[4] or not parts[5]:
            raise ValueError(f"u.user line {line_number} has {len(parts)} fields")
        discord_rows.append(
            {
                "movielens_user_id": int(parts[0]),
                "display_name": parts[4],
                "discord_user_id": parts[5],
            }
        )
    return grouplens_rows, discord_rows


def legacy_rating_records(
    legacy: list[RatingRow], discord_rows: list[dict[str, object]]
) -> list[dict[str, object]]:
    """Attach each timestamp-0 rating to the Discord account that shares its old id."""
    by_movielens_id: dict[int, list[dict[str, object]]] = {}
    for row in discord_rows:
        movielens_user_id = int(row["movielens_user_id"])  # type: ignore[arg-type]
        by_movielens_id.setdefault(movielens_user_id, []).append(row)
    records: list[dict[str, object]] = []
    for row in legacy:
        matches = by_movielens_id.get(row.user_id, [])
        if len(matches) != 1:
            raise ValueError(
                f"line {row.line_number} user {row.user_id} matches "
                f"{len(matches)} Discord rows"
            )
        if row.rating <= Decimal("5.0") or row.rating > Decimal("9.9"):
            raise ValueError(
                f"line {row.line_number} rating {row.rating} does not fit "
                "legacy_discord_ratings"
            )
        records.append(
            {
                "discord_user_id": matches[0]["discord_user_id"],
                "movielens_user_id": row.user_id,
                "movie_id": row.movie_id,
                "rating": row.rating,
                "source_timestamp": row.timestamp,
            }
        )
    return records


def warn_row_count(path: Path) -> int:
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        row = connection.execute("select count(*) from warns").fetchone()
    finally:
        connection.close()
    if row is None:
        raise RuntimeError("warns query returned no row")
    return int(row[0])


def command_log_counts(text: str) -> tuple[int, int]:
    """Return command lines and other non-empty log lines. Neither is loaded."""
    commands = 0
    other = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        if "Executed " in line and " command " in line:
            commands += 1
        else:
            other += 1
    return commands, other
