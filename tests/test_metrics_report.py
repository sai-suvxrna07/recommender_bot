"""The metrics report uses rows this test inserts. Those rows are not resume numbers."""

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from db import (
    HEARTBEAT_INTERVAL_SECONDS,
    ensure_discord_user,
    fetch_activity,
    insert_heartbeat,
    insert_interaction_log,
    upsert_movie,
    upsert_movielens_rating,
)
from scripts.metrics_report import (
    _ms,
    _run,
    coverage_line_rate,
    format_report,
    heartbeat_continuity,
    main,
    parse_instant,
)

START = datetime(2026, 12, 1, tzinfo=timezone.utc)
END = START + timedelta(days=1)


def test_parse_instant_requires_a_timezone():
    with pytest.raises(Exception, match="timezone"):
        parse_instant("2026-12-01T00:00:00")
    with pytest.raises(Exception, match="ISO-8601"):
        parse_instant("not-a-time")


def test_run_rejects_an_empty_or_huge_range():
    start = datetime(2026, 12, 2, tzinfo=timezone.utc)
    end = datetime(2026, 12, 1, tzinfo=timezone.utc)
    with pytest.raises(SystemExit, match="later"):
        asyncio.run(_run(start, end, None))
    with pytest.raises(SystemExit, match="366"):
        asyncio.run(_run(start, start + timedelta(days=367), None))


def test_main_prints_and_exits_on_a_database_error(monkeypatch, capsys):
    async def fake_report(start, end, path):
        return "report body"

    monkeypatch.setattr("scripts.metrics_report._run", fake_report)
    main(
        [
            "--start",
            "2026-12-01T00:00:00-05:00",
            "--end",
            "2026-12-02T00:00:00-05:00",
        ]
    )
    assert capsys.readouterr().out.strip() == "report body"

    async def missing(start, end, path):
        raise RuntimeError("DATABASE_URL is not set")

    monkeypatch.setattr("scripts.metrics_report._run", missing)
    with pytest.raises(SystemExit) as raised:
        main(
            [
                "--start",
                "2026-12-01T00:00:00-05:00",
                "--end",
                "2026-12-02T00:00:00-05:00",
            ]
        )
    assert raised.value.code == 1
    assert "DATABASE_URL" in capsys.readouterr().err


def _empty_activity() -> dict:
    return {
        "commands": 0,
        "discord_users": 0,
        "errors": 0,
        "rate_limited": 0,
        "latency_rows": 0,
        "p50": None,
        "p95": None,
        "p99": None,
        "by_command": [{"command": "ping", "commands": 1, "latency_rows": 0}],
        "llm_calls": 0,
        "llm_latency_rows": 0,
        "llm_p50": None,
        "llm_p95": None,
        "llm_p99": None,
        "movielens_users": 0,
        "movielens_ratings": 0,
        "registered_discord_users": 0,
        "heartbeats": 0,
        "heartbeat_first": None,
        "heartbeat_last": None,
    }


def test_empty_report_does_not_invent_latency(tmp_path: Path):
    assert heartbeat_continuity(2, START, START, interval_seconds=0) is None
    assert _ms(None) == "not available"
    none = _empty_activity()
    none["by_command"] = []
    assert "per command: none" in format_report(START, END, none)
    text = format_report(START, END, _empty_activity())
    assert "error rate: not available (no commands in this range)" in text
    assert "command latency p50/p95/p99 ms: not available" in text
    assert "llm call latency p50/p95/p99 ms: not available" in text
    assert "uptime: not computed" in text
    assert "ping: commands 1; latency p50/p95/p99 ms not available" in text
    missing = tmp_path / "coverage.xml"
    missing.write_text("<coverage></coverage>", encoding="utf-8")
    labeled = format_report(START, END, _empty_activity(), missing)
    assert f"test coverage: {missing} has no line-rate" in labeled


def test_continuity_needs_two_beats_inside_the_interval():
    first = START
    last = first + timedelta(seconds=HEARTBEAT_INTERVAL_SECONDS * 2)
    assert heartbeat_continuity(3, first, last) == 1
    assert heartbeat_continuity(1, first, last) is None
    assert heartbeat_continuity(4, first, last) is None


def test_coverage_line_rate_reads_the_xml(tmp_path: Path):
    path = tmp_path / "coverage.xml"
    path.write_text(
        """<?xml version="1.0" ?>
<coverage line-rate="0.5">
  <packages>
    <package>
      <classes>
        <class>
          <lines>
            <line hits="1" number="1"/>
            <line hits="0" number="2"/>
          </lines>
        </class>
      </classes>
    </package>
  </packages>
</coverage>
""",
        encoding="utf-8",
    )
    assert coverage_line_rate(path) == (0.5, 2, 1)


@pytest.mark.asyncio
async def test_report_keeps_movielens_and_llm_latency_separate(db_ready):
    user_a = await ensure_discord_user("100")
    user_b = await ensure_discord_user("200")
    when = START + timedelta(hours=1)
    for latency in (10, 20, 30, 40, 100):
        await insert_interaction_log(
            user_a,
            "ping",
            "ok",
            latency_ms=latency,
            created_at=when,
        )
    await insert_interaction_log(
        user_b,
        "recommend",
        "error",
        latency_ms=500,
        llm_provider="openai",
        llm_latency_ms=40,
        created_at=when,
    )
    await insert_interaction_log(
        user_b,
        "chat",
        "rate_limited",
        latency_ms=5,
        created_at=when,
    )
    await upsert_movie(150010, "Metrics Fixture", 1997, ["Comedy"])
    await upsert_movielens_rating(865, 150010, 4, START)
    beat = when
    for _ in range(3):
        await insert_heartbeat(beat)
        beat += timedelta(seconds=HEARTBEAT_INTERVAL_SECONDS)

    activity = await fetch_activity(START, END)
    assert activity["discord_users"] == 2
    assert activity["commands"] == 7
    assert activity["errors"] == 1
    assert activity["rate_limited"] == 1
    assert activity["movielens_users"] >= 1
    assert activity["p50"] == pytest.approx(30)
    assert activity["llm_p50"] == pytest.approx(40)
    assert activity["llm_calls"] == 1
    assert activity["heartbeats"] == 3

    text = format_report(START, END, activity)
    assert "movielens baseline users" in text
    assert "discord users with at least one command in range: 2" in text
    assert (
        "discord users with a display name (registered; not the same as "
        f"a logged command): {activity['registered_discord_users']}"
    ) in text
    assert (
        "movielens baseline users (whole table, not Discord, "
        f"not filtered by the date range): {activity['movielens_users']}"
    ) in text
    assert "error rate: 1/7" in text
    assert "llm call latency p50/p95/p99 ms: 40.000 / 40.000 / 40.000" in text
    assert "500.000" not in text.split("llm call latency")[1].split("\n")[0]
    assert "heartbeat continuity: 100.000%" in text
    assert "test coverage: not read" in text
