"""File parsing for the MovieLens load. No database and no download."""

from decimal import Decimal
from pathlib import Path

import pytest

from scripts.movielens_files import (
    baseline_disagreements,
    clean_lines_missing_locally,
    command_log_counts,
    duplicate_pairs,
    legacy_rating_records,
    read_clean_ratings,
    read_movies,
    read_u_info,
    read_user_rows,
    split_local_ratings,
    warn_row_count,
)

ROOT = Path(__file__).resolve().parents[1]


def test_u_info_counts():
    info = read_u_info((ROOT / "ml-100k" / "u.info").read_text(encoding="ascii"))
    assert info == {"users": 943, "items": 1682, "ratings": 100000}


def test_local_u_data_is_baseline_plus_four_legacy_rows_and_one_bad_line():
    baseline, legacy, bad_lines = split_local_ratings(
        (ROOT / "ml-100k" / "u.data").read_text(encoding="ascii")
    )
    assert len(baseline) == 99999
    assert bad_lines == [100000]
    assert [
        (row.user_id, row.movie_id, row.rating, row.timestamp) for row in legacy
    ] == [
        (1, 184, Decimal("9.0"), 0),
        (1, 520, Decimal("9.0"), 0),
        (1, 64, Decimal("8.0"), 0),
        (1, 64, Decimal("8.0"), 0),
    ]


def test_toy_story_genres_and_year():
    movies = read_movies(
        (ROOT / "ml-100k" / "u.item").read_text(encoding="latin-1"),
        (ROOT / "ml-100k" / "u.genre").read_text(encoding="ascii"),
    )
    info = read_u_info((ROOT / "ml-100k" / "u.info").read_text(encoding="ascii"))
    assert len(movies) == info["items"]
    toy_story = movies[0]
    assert toy_story["movie_id"] == 1
    assert toy_story["title"] == "Toy Story (1995)"
    assert toy_story["year"] == 1995
    assert toy_story["genres"] == ["Animation", "Children's", "Comedy"]
    assert (
        toy_story["imdb_url"] == "http://us.imdb.com/M/title-exact?Toy%20Story%20(1995)"
    )


def test_discord_row_is_separate_from_the_943_grouplens_users():
    info = read_u_info((ROOT / "ml-100k" / "u.info").read_text(encoding="ascii"))
    grouplens_rows, discord_rows = read_user_rows(
        (ROOT / "ml-100k" / "u.user").read_text(encoding="ascii")
    )
    assert grouplens_rows == info["users"]
    assert discord_rows == [
        {
            "movielens_user_id": 1,
            "display_name": "xotic0666",
            "discord_user_id": "766710156926386178",
        }
    ]


def test_legacy_rows_attach_to_the_discord_account_and_keep_the_duplicate():
    _baseline, legacy, _bad = split_local_ratings(
        (ROOT / "ml-100k" / "u.data").read_text(encoding="ascii")
    )
    _grouplens, discord_rows = read_user_rows(
        (ROOT / "ml-100k" / "u.user").read_text(encoding="ascii")
    )
    records = legacy_rating_records(legacy, discord_rows)
    assert len(records) == 4
    assert records[2]["movie_id"] == records[3]["movie_id"] == 64
    assert records[2]["rating"] == records[3]["rating"] == Decimal("8.0")
    assert {row["discord_user_id"] for row in records} == {"766710156926386178"}


def test_a_rating_inside_the_normal_scale_is_not_a_legacy_row():
    with pytest.raises(ValueError, match="legacy_discord_ratings"):
        legacy_rating_records(
            split_local_ratings("1\t10\t5\t0\n")[1],
            [{"movielens_user_id": 1, "display_name": "ada", "discord_user_id": "9"}],
        )


def test_disagreement_uses_the_line_number():
    clean = read_clean_ratings("1\t10\t5\t100\n2\t11\t4\t101\n", 2)
    local, _legacy, bad_lines = split_local_ratings("1\t10\t4\t100\n2\t11\t4\t101\n")
    assert bad_lines == []
    assert baseline_disagreements(local, clean) == [1]
    assert duplicate_pairs(clean) == 0


def test_a_broken_line_is_the_grouplens_line_missing_locally():
    clean = read_clean_ratings("1\t10\t5\t100\n2\t11\t3\t101\n", 2)
    local, legacy, bad_lines = split_local_ratings(
        "1\t10\t5\t100\nnot-a-rating\n1\t12\t9\t0\n"
    )
    assert bad_lines == [2]
    assert len(legacy) == 1
    assert clean_lines_missing_locally(local, clean) == [2]
    assert baseline_disagreements(local, clean) == []


def test_warns_are_empty_and_the_log_has_five_commands():
    assert warn_row_count(ROOT / "database" / "database.db") == 0
    commands, other = command_log_counts(
        (ROOT / "discord.log").read_text(encoding="utf-8")
    )
    assert commands == 5
    assert other > 0
