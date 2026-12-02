"""
Copyright © Krypton 2019-2023 - https://github.com/kkrypt0nn (https://krypton.ninja)
Description:
🐍 A simple template to start to code your own and personalized discord bot in Python programming language.

Version: 6.1.0
"""

import json
import logging
import os
import platform
import random
import sys
import time

import aiosqlite
import discord
from discord.ext import commands, tasks
from discord.ext.commands import Context
from dotenv import load_dotenv

from command_log import (
    elapsed_ms,
    provider_for_log,
    status_for,
    token_count,
    write_command_log,
)
from database import DatabaseManager
from db import HEARTBEAT_INTERVAL_SECONDS
from limits import BudgetConfigError, cooldown_phrase

if not os.path.isfile(f"{os.path.realpath(os.path.dirname(__file__))}/config.json"):
    sys.exit("'config.json' not found! Please add it and try again.")
else:
    with open(f"{os.path.realpath(os.path.dirname(__file__))}/config.json") as file:
        config = json.load(file)

"""	
Setup bot intents (events restrictions)
For more information about intents, please go to the following websites:
https://discordpy.readthedocs.io/en/latest/intents.html
https://discordpy.readthedocs.io/en/latest/intents.html#privileged-intents


Default Intents:
intents.bans = True
intents.dm_messages = True
intents.dm_reactions = True
intents.dm_typing = True
intents.emojis = True
intents.emojis_and_stickers = True
intents.guild_messages = True
intents.guild_reactions = True
intents.guild_scheduled_events = True
intents.guild_typing = True
intents.guilds = True
intents.integrations = True
intents.invites = True
intents.messages = True # `message_content` is required to get the content of the messages
intents.reactions = True
intents.typing = True
intents.voice_states = True
intents.webhooks = True

Privileged Intents (Needs to be enabled on developer portal of Discord), please use them only if you need them:
intents.members = True
intents.message_content = True
intents.presences = True
"""

intents = discord.Intents.default()

"""
Uncomment this if you want to use prefix (normal) commands.
It is recommended to use slash commands and therefore not use prefix commands.

If you want to use prefix commands, make sure to also enable the intent below in the Discord developer portal.
"""
intents.message_content = True

# Setup both of the loggers


class LoggingFormatter(logging.Formatter):
    # Colors
    black = "\x1b[30m"
    red = "\x1b[31m"
    green = "\x1b[32m"
    yellow = "\x1b[33m"
    blue = "\x1b[34m"
    gray = "\x1b[38m"
    # Styles
    reset = "\x1b[0m"
    bold = "\x1b[1m"

    COLORS = {
        logging.DEBUG: gray + bold,
        logging.INFO: blue + bold,
        logging.WARNING: yellow + bold,
        logging.ERROR: red,
        logging.CRITICAL: red + bold,
    }

    def format(self, record):
        log_color = self.COLORS[record.levelno]
        format = "(black){asctime}(reset) (levelcolor){levelname:<8}(reset) (green){name}(reset) {message}"
        format = format.replace("(black)", self.black + self.bold)
        format = format.replace("(reset)", self.reset)
        format = format.replace("(levelcolor)", log_color)
        format = format.replace("(green)", self.green + self.bold)
        formatter = logging.Formatter(format, "%Y-%m-%d %H:%M:%S", style="{")
        return formatter.format(record)


logger = logging.getLogger("discord_bot")
logger.setLevel(logging.INFO)

# Console handler
console_handler = logging.StreamHandler()
console_handler.setFormatter(LoggingFormatter())
# File handler
file_handler = logging.FileHandler(filename="discord.log", encoding="utf-8", mode="w")
file_handler_formatter = logging.Formatter(
    "[{asctime}] [{levelname:<8}] {name}: {message}", "%Y-%m-%d %H:%M:%S", style="{"
)
file_handler.setFormatter(file_handler_formatter)

# Add the handlers
logger.addHandler(console_handler)
logger.addHandler(file_handler)


class DiscordBot(commands.Bot):
    def __init__(self) -> None:
        super().__init__(
            command_prefix=commands.when_mentioned_or(config["prefix"]),
            intents=intents,
            help_command=None,
        )
        """
        This creates custom bot variables so that we can access these variables in cogs more easily.

        For example, The config is available using the following code:
        - self.config # In this class
        - bot.config # In this file
        - self.bot.config # In cogs
        """
        self.logger = logger
        self.config = config
        self.database = None
        self._command_started: dict[int, float] = {}
        self._health_runner = None

    async def init_db(self) -> None:
        async with aiosqlite.connect(
            f"{os.path.realpath(os.path.dirname(__file__))}/database/database.db"
        ) as db:
            with open(
                f"{os.path.realpath(os.path.dirname(__file__))}/database/schema.sql"
            ) as file:
                await db.executescript(file.read())
            await db.commit()

    async def close(self) -> None:
        from db import shutdown

        if self.heartbeat_task.is_running():
            self.heartbeat_task.cancel()
        runner = self._health_runner
        self._health_runner = None
        try:
            if runner is not None:
                await runner.cleanup()
            await shutdown()
        finally:
            await super().close()

    async def load_cogs(self) -> None:
        """
        The code in this function is executed whenever the bot will start.
        """
        for file in os.listdir(f"{os.path.realpath(os.path.dirname(__file__))}/cogs"):
            if file.endswith(".py"):
                extension = file[:-3]
                try:
                    await self.load_extension(f"cogs.{extension}")
                    self.logger.info(f"Loaded extension '{extension}'")
                except Exception as e:
                    exception = f"{type(e).__name__}: {e}"
                    self.logger.error(
                        f"Failed to load extension {extension}\n{exception}"
                    )

    @tasks.loop(minutes=1.0)
    async def status_task(self) -> None:
        """
        Setup the game status task of the bot.
        """
        statuses = ["with you!", "with Thanos!", "with humans!"]
        await self.change_presence(activity=discord.Game(random.choice(statuses)))

    @tasks.loop(seconds=HEARTBEAT_INTERVAL_SECONDS)
    async def heartbeat_task(self) -> None:
        """Insert one heartbeats row. The interval is HEARTBEAT_INTERVAL_SECONDS."""
        from db import insert_heartbeat

        try:
            await insert_heartbeat()
        except Exception as exc:
            self.logger.error("heartbeat failed: %s", type(exc).__name__)

    @heartbeat_task.before_loop
    async def before_heartbeat_task(self) -> None:
        await self.wait_until_ready()

    async def _start_health(self) -> None:
        """GET /health on 127.0.0.1 when HEALTH_PORT is set. The body is status only."""
        raw = (os.getenv("HEALTH_PORT") or "").strip()
        if not raw:
            return
        try:
            port = int(raw)
        except ValueError:
            self.logger.error("HEALTH_PORT is not an integer")
            return
        if port < 1 or port > 65535:
            self.logger.error("HEALTH_PORT is outside 1-65535")
            return
        from aiohttp import web

        async def health(_request: web.Request) -> web.Response:
            return web.json_response({"status": "ok"})

        app = web.Application()
        app.router.add_get("/health", health)
        runner = web.AppRunner(app)
        try:
            await runner.setup()
            await web.TCPSite(runner, "127.0.0.1", port).start()
        except Exception as exc:
            self.logger.error("health server failed: %s", type(exc).__name__)
            await runner.cleanup()
            return
        self._health_runner = runner

    @status_task.before_loop
    async def before_status_task(self) -> None:
        """
        Before starting the status changing task, we make sure the bot is ready
        """
        await self.wait_until_ready()

    async def setup_hook(self) -> None:
        """
        This will just be executed when the bot starts the first time.
        """
        self.logger.info(f"Logged in as {self.user.name}")
        self.logger.info(f"discord.py API version: {discord.__version__}")
        self.logger.info(f"Python version: {platform.python_version()}")
        self.logger.info(
            f"Running on: {platform.system()} {platform.release()} ({os.name})"
        )
        self.logger.info("-------------------")
        await self.init_db()
        await self.load_cogs()
        self.status_task.start()
        if (os.getenv("DATABASE_URL") or "").strip():
            from db import insert_heartbeat

            try:
                await insert_heartbeat()
            except Exception as exc:
                self.logger.error("heartbeat failed: %s", type(exc).__name__)
            self.heartbeat_task.start()
        await self._start_health()
        self.database = DatabaseManager(
            connection=await aiosqlite.connect(
                f"{os.path.realpath(os.path.dirname(__file__))}/database/database.db"
            )
        )

    async def on_ready(self):
        for guild in self.guilds:
            print(f"{self.user} is now running on server {guild.name}!")

    async def on_message(self, message: discord.Message) -> None:
        """
        The code in this event is executed every time someone sends a message, with or without the prefix

        :param message: The message that was sent.
        """
        if message.author == self.user or message.author.bot:
            return
        await self.process_commands(message)

    async def on_command(self, context: Context) -> None:
        """Remember when this command started so the log can store latency_ms."""
        self._command_started[id(context)] = time.perf_counter()

    async def _log_command(self, context: Context, error: Exception | None) -> None:
        """Write one interaction_logs row. A database failure does not change the reply."""
        if context.command is None:
            return
        started = self._command_started.pop(id(context), None)
        latency = None if started is None else elapsed_ms(started)
        provider = provider_for_log(getattr(context, "llm_provider", None))
        try:
            await write_command_log(
                discord_user_id=str(context.author.id),
                command=context.command.qualified_name,
                status=status_for(error),
                guild_id=None if context.guild is None else str(context.guild.id),
                channel_id=None
                if getattr(context, "channel", None) is None
                else str(context.channel.id),
                latency_ms=latency,
                error_code=None if error is None else type(error).__name__,
                llm_provider=provider,
                tokens_in=token_count(getattr(context, "llm_tokens_in", None)),
                tokens_out=token_count(getattr(context, "llm_tokens_out", None)),
                llm_latency_ms=token_count(getattr(context, "llm_latency_ms", None)),
            )
        except Exception as exc:
            self.logger.error("interaction log failed: %s", type(exc).__name__)

    async def on_command_completion(self, context: Context) -> None:
        """
        The code in this event is executed every time a normal command has been *successfully* executed.

        :param context: The context of the command that has been executed.
        """
        full_command_name = context.command.qualified_name
        split = full_command_name.split(" ")
        executed_command = str(split[0])
        if context.guild is not None:
            self.logger.info(
                f"Executed {executed_command} command in {context.guild.name} (ID: {context.guild.id}) by {context.author} (ID: {context.author.id})"
            )
        else:
            self.logger.info(
                f"Executed {executed_command} command by {context.author} (ID: {context.author.id}) in DMs"
            )
        await self._log_command(context, None)

    async def on_command_error(self, context: Context, error) -> None:
        """
        The code in this event is executed every time a normal valid command catches an error.

        :param context: The context of the normal command that failed executing.
        :param error: The error that has been faced.
        """
        await self._log_command(context, error)
        if getattr(error, "rate_limited", False) and not isinstance(
            error, commands.CommandOnCooldown
        ):
            scope = getattr(error, "scope", "user")
            wait = cooldown_phrase(float(error.retry_after))
            if scope == "daily":
                description = (
                    "**Please slow down** - Today's model allowance is used up. "
                    f"It resets in {wait}."
                )
            elif scope == "guild":
                description = (
                    "**Please slow down** - This server can use this command again "
                    f"in {wait}."
                )
            else:
                description = (
                    f"**Please slow down** - You can use this command again in {wait}."
                )
            embed = discord.Embed(description=description, color=0xE02B2B)
            await context.send(embed=embed)
        elif isinstance(error, BudgetConfigError):
            embed = discord.Embed(
                description="LLM_DAILY_TOKEN_BUDGET must be a positive integer.",
                color=0xE02B2B,
            )
            await context.send(embed=embed)
        elif isinstance(error, commands.CommandOnCooldown):
            minutes, seconds = divmod(error.retry_after, 60)
            hours, minutes = divmod(minutes, 60)
            hours = hours % 24
            embed = discord.Embed(
                description=f"**Please slow down** - You can use this command again in {f'{round(hours)} hours' if round(hours) > 0 else ''} {f'{round(minutes)} minutes' if round(minutes) > 0 else ''} {f'{round(seconds)} seconds' if round(seconds) > 0 else ''}.",
                color=0xE02B2B,
            )
            await context.send(embed=embed)
        elif isinstance(error, commands.NotOwner):
            embed = discord.Embed(
                description="You are not the owner of the bot!", color=0xE02B2B
            )
            await context.send(embed=embed)
            if context.guild:
                self.logger.warning(
                    f"{context.author} (ID: {context.author.id}) tried to execute an owner only command in the guild {context.guild.name} (ID: {context.guild.id}), but the user is not an owner of the bot."
                )
            else:
                self.logger.warning(
                    f"{context.author} (ID: {context.author.id}) tried to execute an owner only command in the bot's DMs, but the user is not an owner of the bot."
                )
        elif isinstance(error, commands.MissingPermissions):
            embed = discord.Embed(
                description="You are missing the permission(s) `"
                + ", ".join(error.missing_permissions)
                + "` to execute this command!",
                color=0xE02B2B,
            )
            await context.send(embed=embed)
        elif isinstance(error, commands.BotMissingPermissions):
            embed = discord.Embed(
                description="I am missing the permission(s) `"
                + ", ".join(error.missing_permissions)
                + "` to fully perform this command!",
                color=0xE02B2B,
            )
            await context.send(embed=embed)
        elif isinstance(error, commands.MissingRequiredArgument):
            embed = discord.Embed(
                title="Error!",
                # We need to capitalize because the command arguments have no capital letter in the code and they are the first word in the error message.
                description=str(error).capitalize(),
                color=0xE02B2B,
            )
            await context.send(embed=embed)
        else:
            raise error


# Names that must be set before the process logs in. DATABASE_URL is read
# when a command is logged or the recommend cog loads its catalog.
# YOUTUBE_API_KEY is checked when !!trailer runs.
REQUIRED_ENV = (
    "DISCORD_TOKEN",
    "OPENAI_API_KEY",
    "OPENAI_ASSISTANT_ID",
    "GEMINI_API_KEY",
)


def missing_required_env() -> list[str]:
    """Return required variable names that are unset or blank."""
    return [name for name in REQUIRED_ENV if not (os.getenv(name) or "").strip()]


def main() -> None:
    load_dotenv()
    missing = missing_required_env()
    if missing:
        sys.exit(
            "Missing required environment variables: "
            + ", ".join(missing)
            + ". Copy .env.example to .env and set them."
        )
    bot = DiscordBot()
    bot.run(os.environ["DISCORD_TOKEN"])


if __name__ == "__main__":
    main()
