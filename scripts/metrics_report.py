"""Print measured activity for a date range.

MovieLens baseline users are a separate line from Discord accounts.
Latency percentiles come from stored milliseconds. A missing value is
printed as not available. This script does not fill in a guess.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from pathlib import Path

from db import (
    HEARTBEAT_INTERVAL_SECONDS,
    assert_direct_database_url,
    database_url,
    fetch_activity,
    shutdown,
)


def parse_instant(value: str) -> datetime:
    """ISO-8601 with a timezone. Naive values are rejected."""
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "use an ISO-8601 time with a timezone, such as 2026-12-01T00:00:00-05:00"
        ) from exc
    if parsed.tzinfo is None:
        raise argparse.ArgumentTypeError("the time needs a timezone offset")
    return parsed


def heartbeat_continuity(
    count: int,
    first: datetime | None,
    last: datetime | None,
    interval_seconds: int = HEARTBEAT_INTERVAL_SECONDS,
) -> float | None:
    """Observed beats divided by beats expected between the first and last.

    Returns None when fewer than two beats exist, or when the count is
    larger than the interval predicts. This is continuity of the process
    that was writing beats, not 24/7 uptime.
    """
    if count < 2 or first is None or last is None or last <= first:
        return None
    if interval_seconds <= 0:
        return None
    span = (last - first).total_seconds()
    expected = int(span // interval_seconds) + 1
    if expected <= 0 or count > expected:
        return None
    return count / expected


def coverage_line_rate(path: Path) -> tuple[float, int, int] | None:
    """Line rate, statements, and missed lines from a coverage XML file."""
    root = ET.parse(path).getroot()
    rate = root.get("line-rate")
    if rate is None:
        return None
    statements = 0
    missed = 0
    for package in root.findall("./packages/package"):
        for clazz in package.findall("./classes/class"):
            for line in clazz.findall("./lines/line"):
                statements += 1
                if line.get("hits") == "0":
                    missed += 1
    return float(rate), statements, missed


def _ms(value: object) -> str:
    if value is None:
        return "not available"
    return f"{float(value):.3f}"


def format_report(
    start: datetime,
    end: datetime,
    activity: dict[str, object],
    coverage_path: Path | None = None,
) -> str:
    """Text report. Every number is taken from activity or the coverage file."""
    lines = [
        f"date range: {start.isoformat()} inclusive to {end.isoformat()} exclusive",
        (
            "movielens baseline users (whole table, not Discord, "
            f"not filtered by the date range): {activity['movielens_users']}"
        ),
        (
            "movielens ratings (whole table, not filtered by the date range): "
            f"{activity['movielens_ratings']}"
        ),
        (
            "discord users with a display name (registered; not the same as "
            f"a logged command): {activity['registered_discord_users']}"
        ),
        (
            "discord users with at least one command in range: "
            f"{activity['discord_users']}"
        ),
        f"commands in range: {activity['commands']}",
        f"errors: {activity['errors']}",
        f"rate_limited: {activity['rate_limited']}",
    ]
    commands = int(activity["commands"])
    errors = int(activity["errors"])
    if commands == 0:
        lines.append("error rate: not available (no commands in this range)")
    else:
        lines.append(f"error rate: {errors}/{commands}")
    if int(activity["latency_rows"]) == 0:
        lines.append(
            "command latency p50/p95/p99 ms: not available (no latency values)"
        )
    else:
        lines.append(
            "command latency p50/p95/p99 ms: "
            f"{_ms(activity['p50'])} / {_ms(activity['p95'])} / {_ms(activity['p99'])}"
        )
    by_command = activity["by_command"]
    if not by_command:
        lines.append("per command: none")
    else:
        lines.append("per command:")
        for row in by_command:
            if int(row["latency_rows"]) == 0:
                latency = "not available (no latency values)"
            else:
                latency = f"{_ms(row['p50'])} / {_ms(row['p95'])} / {_ms(row['p99'])}"
            lines.append(
                f"  {row['command']}: commands {row['commands']}; "
                f"latency p50/p95/p99 ms {latency}"
            )
    if int(activity["llm_latency_rows"]) == 0:
        lines.append(
            "llm call latency p50/p95/p99 ms: not available "
            "(no llm_latency_ms values; command latency is not used here)"
        )
    else:
        lines.append(
            "llm call latency p50/p95/p99 ms: "
            f"{_ms(activity['llm_p50'])} / {_ms(activity['llm_p95'])} / "
            f"{_ms(activity['llm_p99'])}"
        )
    lines.append(
        "llm rows with a stored provider in range: " + str(activity["llm_calls"])
    )
    lines.append(f"heartbeats in range: {activity['heartbeats']}")
    continuity = heartbeat_continuity(
        int(activity["heartbeats"]),
        activity["heartbeat_first"],
        activity["heartbeat_last"],
    )
    if continuity is None:
        lines.append(
            "uptime: not computed "
            f"(heartbeats {activity['heartbeats']}; need at least 2, "
            f"spaced by {HEARTBEAT_INTERVAL_SECONDS} seconds, and not more "
            "beats than that interval predicts). This is not 24/7 uptime, "
            "and no external monitor is configured."
        )
    else:
        lines.append(
            "heartbeat continuity: "
            f"{continuity * 100:.3f}% "
            f"({activity['heartbeats']} beats from "
            f"{activity['heartbeat_first'].isoformat()} to "
            f"{activity['heartbeat_last'].isoformat()}, "
            f"interval {HEARTBEAT_INTERVAL_SECONDS} seconds). "
            "This is continuity while beats were written, not 24/7 uptime. "
            "No external monitor is configured."
        )
    lines.append(
        "health endpoint: GET /health on 127.0.0.1 only when HEALTH_PORT is set. "
        "It is not a public URL."
    )
    if coverage_path is None:
        lines.append(
            "test coverage: not read. Pass --coverage-xml from a finished "
            "CI artifact. A failed collection is not suite coverage."
        )
    else:
        parsed = coverage_line_rate(coverage_path)
        if parsed is None:
            lines.append(f"test coverage: {coverage_path} has no line-rate")
        else:
            rate, statements, missed = parsed
            lines.append(
                f"test coverage from {coverage_path}: {rate * 100:.2f}% "
                f"line rate ({statements} statement lines, {missed} with zero hits)"
            )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=parse_instant)
    parser.add_argument("--end", required=True, type=parse_instant)
    parser.add_argument(
        "--coverage-xml",
        type=Path,
        help="coverage.py XML from a finished run. Omit to leave coverage unread.",
    )
    return parser


async def _run(start: datetime, end: datetime, coverage_path: Path | None) -> str:
    if end <= start:
        raise SystemExit("--end must be later than --start")
    if end - start > timedelta(days=366):
        raise SystemExit("--end must be within 366 days of --start")
    assert_direct_database_url(database_url())
    try:
        activity = await fetch_activity(start, end)
    finally:
        await shutdown()
    return format_report(start, end, activity, coverage_path)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        report = asyncio.run(_run(args.start, args.end, args.coverage_xml))
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    print(report)


if __name__ == "__main__":
    main()
