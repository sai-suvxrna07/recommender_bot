"""Centralized environment configuration and fail-fast secret validation."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Mapping

from dotenv import load_dotenv

REQUIRED_BOT_ENV_VARS: tuple[str, ...] = (
    "DISCORD_TOKEN",
    "OPENAI_API_KEY",
    "OPENAI_ASSISTANT_ID",
    "GEMINI_API_KEY",
)

REQUIRED_DB_ENV_VARS: tuple[str, ...] = ("DATABASE_URL",)

LEGACY_ENV_RENAMES: dict[str, str] = {
    "TOKEN": "DISCORD_TOKEN",
    "OPEN_AI_TOKEN": "OPENAI_API_KEY",
    "OPEN_AI_ASSISTANT_ID": "OPENAI_ASSISTANT_ID",
    "GENAI_API_KEY": "GEMINI_API_KEY",
}


class MissingConfigError(RuntimeError):
    """Raised when one or more required environment variables are missing."""

    def __init__(self, missing_vars: list[str], legacy_hints: list[str] | None = None) -> None:
        self.missing_vars = missing_vars
        self.legacy_hints = legacy_hints or []

        lines = [
            "Missing required environment variable(s): " + ", ".join(missing_vars),
        ]
        if self.legacy_hints:
            lines.append(
                "Detected legacy variable name(s) that were renamed: "
                + ", ".join(self.legacy_hints)
            )
        lines.append("Copy .env.example to .env and set all required values before starting the bot.")
        super().__init__("\n".join(lines))


@dataclass(frozen=True)
class Settings:
    """Runtime credentials and connection settings loaded from environment variables."""

    discord_token: str | None = None
    openai_api_key: str | None = None
    openai_assistant_id: str | None = None
    gemini_api_key: str | None = None
    youtube_api_key: str | None = None
    database_url: str | None = None
    database_direct_url: str | None = None
    supabase_url: str | None = None
    supabase_key: str | None = None

    def __repr__(self) -> str:
        """Never expose secret values in repr() or tracebacks."""
        def _status(value: str | None) -> str:
            return "<set>" if value else "<unset>"

        return (
            "Settings("
            f"discord_token={_status(self.discord_token)}, "
            f"openai_api_key={_status(self.openai_api_key)}, "
            f"openai_assistant_id={_status(self.openai_assistant_id)}, "
            f"gemini_api_key={_status(self.gemini_api_key)}, "
            f"youtube_api_key={_status(self.youtube_api_key)}, "
            f"database_url={_status(self.database_url)}, "
            f"database_direct_url={_status(self.database_direct_url)}, "
            f"supabase_url={self.supabase_url or '<unset>'}, "
            f"supabase_key={_status(self.supabase_key)})"
        )


def _clean_env(env: Mapping[str, str], name: str) -> str | None:
    raw = env.get(name)
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped or None


def load_settings(
    *,
    require_bot_secrets: bool = True,
    require_db: bool = False,
    load_env_file: bool = True,
    env_file: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Settings:
    """Load settings from .env / environment and fail fast on missing required vars."""
    if load_env_file and environ is None:
        load_dotenv(dotenv_path=env_file)

    source: Mapping[str, str] = os.environ if environ is None else environ

    required: list[str] = []
    if require_bot_secrets:
        required.extend(REQUIRED_BOT_ENV_VARS)
    if require_db:
        required.extend(REQUIRED_DB_ENV_VARS)

    missing = [var for var in required if _clean_env(source, var) is None]
    if missing:
        legacy_hints = [
            f"{old} -> {new}"
            for old, new in LEGACY_ENV_RENAMES.items()
            if new in missing and _clean_env(source, old) is not None
        ]
        raise MissingConfigError(missing, legacy_hints=legacy_hints)

    return Settings(
        discord_token=_clean_env(source, "DISCORD_TOKEN"),
        openai_api_key=_clean_env(source, "OPENAI_API_KEY"),
        openai_assistant_id=_clean_env(source, "OPENAI_ASSISTANT_ID"),
        gemini_api_key=_clean_env(source, "GEMINI_API_KEY"),
        youtube_api_key=_clean_env(source, "YOUTUBE_API_KEY"),
        database_url=_clean_env(source, "DATABASE_URL"),
        database_direct_url=_clean_env(source, "DATABASE_DIRECT_URL"),
        supabase_url=_clean_env(source, "SUPABASE_URL"),
        supabase_key=_clean_env(source, "SUPABASE_KEY"),
    )
