import asyncio
import logging
import os
import time
from datetime import datetime, timezone

import discord
import google.generativeai as genai
import pandas as pd
from discord.ext import commands
from dotenv import load_dotenv
from fuzzywuzzy import process
from openai import OpenAI
from surprise import SVD, Dataset, Reader

from command_log import elapsed_ms
from db import (
    discord_model_user,
    discord_user_is_registered,
    friendly_db_message,
    get_discord_user,
    insert_recommendation,
    llm_tokens_since,
    movie_catalog,
    normalize_discord_rating,
    training_ratings,
    upsert_discord_rating,
    upsert_discord_user,
)
from external_calls import (
    EXTERNAL_TIMEOUT_SECONDS,
    OPENAI_SDK_RETRIES,
    requests_get,
)
from limits import (
    BudgetConfigError,
    LlmRateLimit,
    llm_limiter,
    parse_daily_budget,
    seconds_until_utc_midnight,
)

load_dotenv()

logger = logging.getLogger("discord_bot")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_ASSISTANT_ID = os.getenv("OPENAI_ASSISTANT_ID")
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not (OPENAI_API_KEY or "").strip():
    raise RuntimeError(
        "OPENAI_API_KEY is not set. Copy .env.example to .env and set it."
    )


def make_openai() -> OpenAI:
    """30s timeout. The SDK retries a 429 twice after the first attempt."""
    return OpenAI(
        api_key=OPENAI_API_KEY,
        timeout=EXTERNAL_TIMEOUT_SECONDS,
        max_retries=OPENAI_SDK_RETRIES,
    )


client = make_openai()

CATALOG_UNAVAILABLE = (
    "The movie catalog is unavailable right now. Please try again in a moment."
)
MODEL_NOT_LOADED = "The recommendation model is not loaded."


# Main recommend COG class
class Recommend(commands.Cog, name="recommend"):
    def __init__(self, bot) -> None:
        self.bot = bot
        self.movie_titles: dict[str, int] = {}
        self.algo = SVD()
        self._fitted = False
        self.db_error: str | None = None

    async def refresh(self) -> None:
        """Load titles and ratings from Postgres and fit SVD again."""
        catalog = await movie_catalog()
        self.movie_titles = {title: movie_id for movie_id, title in catalog}
        rows = await training_ratings()
        await asyncio.to_thread(self._fit, rows)
        self.db_error = None

    def _fit(self, rows: list[tuple[str, str, float]]) -> None:
        if not rows:
            self.algo = SVD()
            self._fitted = False
            return
        frame = pd.DataFrame(rows, columns=["user", "item", "rating"])
        reader = Reader(rating_scale=(0.5, 5.0))
        data = Dataset.load_from_df(frame, reader)
        self.algo = SVD()
        self.algo.fit(data.build_full_trainset())
        self._fitted = True

    async def guard_llm(self, ctx) -> None:
        """Stop an OpenAI or Gemini call when the person, server, or daily cap is empty."""
        try:
            budget = parse_daily_budget(os.getenv("LLM_DAILY_TOKEN_BUDGET"))
        except ValueError as exc:
            raise BudgetConfigError() from exc
        if budget is not None:
            now = datetime.now(timezone.utc)
            start = now.replace(hour=0, minute=0, second=0, microsecond=0)
            used = await llm_tokens_since(str(ctx.author.id), start)
            if used >= budget:
                raise LlmRateLimit(seconds_until_utc_midnight(now), "daily")
        guild = getattr(ctx, "guild", None)
        guild_id = None if guild is None else str(guild.id)
        decision = llm_limiter.allow(str(ctx.author.id), guild_id)
        if not decision.allowed:
            raise LlmRateLimit(decision.retry_after, decision.scope)

    # Function to add a user to the data
    async def add_user(self, discord_user):
        discord_user_id = str(discord_user.id)
        discord_username = discord_user.name
        try:
            if await discord_user_is_registered(discord_user_id):
                return False, (
                    f"Discord username '{discord_username}' is already registered."
                )
            await upsert_discord_user(discord_user_id, discord_username)
        except Exception as exc:
            logger.error("add_user failed: %s", type(exc).__name__)
            return False, friendly_db_message(exc)
        return True, f"Discord username '{discord_username}' registered."

    # Function to add a rating to a given movie name, requires a user to already be added to the database
    async def add_rating(self, discord_user, partial_movie_title: str, rating: float):
        discord_username = discord_user.name
        discord_user_id = str(discord_user.id)
        try:
            if not await discord_user_is_registered(discord_user_id):
                return False, "Discord user not found. Please register first."
            if self.db_error:
                return False, self.db_error
            if not self.movie_titles:
                return False, MODEL_NOT_LOADED
            try:
                stored = normalize_discord_rating(rating)
            except ValueError:
                return False, "Ratings must be between 0.5 and 5.0."
            closest_match = process.extractOne(
                partial_movie_title, self.movie_titles.keys(), score_cutoff=70
            )
            if not closest_match:
                return (
                    False,
                    "No close match found for the movie title. Please try again.",
                )
            print(closest_match[0])
            movie_title = closest_match[0]
            movie_id = self.movie_titles[movie_title]
            user = await get_discord_user(discord_user_id)
            if user is None:
                return False, "Discord user not found. Please register first."
            await upsert_discord_rating(user.id, movie_id, stored)
        except Exception as exc:
            logger.error("add_rating failed: %s", type(exc).__name__)
            return False, friendly_db_message(exc)
        try:
            await self.refresh()
        except Exception as exc:
            logger.error("retrain failed: %s", type(exc).__name__)
        return True, (
            f"Rating added for Discord user '{discord_username}' on movie '{movie_title}'."
        )

    # Executes the discord command to add a user
    @commands.hybrid_command(
        name="add_user",
        description="Register the Discord user in the recommendation system.",
    )
    async def add_user_command(self, ctx: commands.Context):
        success, message = await self.add_user(ctx.author)
        await ctx.send(message)

    # Executes the discord command to add a rating, requires user to already be added
    @commands.hybrid_command(
        name="add_rating",
        description="Add a movie rating for a Discord user.",
    )
    async def add_rating_command(
        self, ctx: commands.Context, movie_title: str, rating: float
    ):
        success, message = await self.add_rating(ctx.author, movie_title, rating)
        await ctx.send(message)

    # Executes the discord command to provide a recommendation to the user based on a movie they appear to be asking about, requires user to already be registered via the add_user command
    @commands.hybrid_command(
        name="recommend",
        description="Get recommendations based on username and partial movie name.",
    )
    async def recommend(self, ctx: commands.Context, *, partial_movie_name: str):
        discord_username = ctx.author.name
        discord_user_id = str(ctx.author.id)

        if self.db_error:
            await ctx.send(self.db_error)
            return
        if not await discord_user_is_registered(discord_user_id):
            await ctx.send("Discord user not found. Please register first.")
            return
        if not self.movie_titles or not self._fitted:
            await ctx.send(MODEL_NOT_LOADED)
            return

        await self.guard_llm(ctx)
        ctx.llm_provider = "openai"
        client = make_openai()

        llm_started = time.perf_counter()
        try:
            # Create a thread with the initial user message
            thread = await asyncio.to_thread(
                client.beta.threads.create,
                messages=[{"role": "user", "content": partial_movie_name}],
            )

            # Start a run with the assistant
            run = await asyncio.to_thread(
                client.beta.threads.runs.create,
                thread_id=thread.id,
                assistant_id=OPENAI_ASSISTANT_ID,
            )

            # Wait for the assistant's response
            assistant_response = await self.wait_for_response(thread.id)
            await self._record_openai_usage(ctx, client, thread.id, run.id)
        finally:
            ctx.llm_latency_ms = elapsed_ms(llm_started)

        if not assistant_response:
            await ctx.send("No response from the assistant. Please try again later.")
            return

        print("OpenAI's response from the bot: ", assistant_response[0].text.value)

        # Process the assistant's response
        closest_match = process.extractOne(
            assistant_response[0].text.value, self.movie_titles.keys(), score_cutoff=80
        )
        if not closest_match:
            embed = discord.Embed(
                title="No close match found for the movie name. Please try again.",
                color=0xE02B2B,
            )
            await ctx.send(embed=embed)
            return

        movie_name, movie_id = closest_match[0], self.movie_titles[closest_match[0]]
        prediction = self.algo.predict(
            discord_model_user(discord_user_id), str(movie_id)
        )
        user = await get_discord_user(discord_user_id)
        if user is not None:
            try:
                await insert_recommendation(
                    user.id, movie_id, "svd", score=prediction.est
                )
            except Exception as exc:
                logger.error("recommendation insert failed: %s", type(exc).__name__)

        embed = discord.Embed(
            title=f"Closest match: '{movie_name}'",
            description=f"Prediction for User '{discord_username}' on Movie '{movie_name}':\nRating Prediction: {prediction.est}",
            color=0x57F287,
        )

        await ctx.send(embed=embed)

    async def _record_openai_usage(
        self, ctx, openai_client, thread_id: str, run_id: str
    ) -> None:
        """Store token counts only when the run object includes them."""
        try:
            finished = await asyncio.to_thread(
                openai_client.beta.threads.runs.retrieve,
                thread_id=thread_id,
                run_id=run_id,
            )
        except Exception as exc:
            logger.error("openai usage read failed: %s", type(exc).__name__)
            return
        usage = getattr(finished, "usage", None)
        if usage is None:
            return
        prompt = getattr(usage, "prompt_tokens", None)
        completion = getattr(usage, "completion_tokens", None)
        if isinstance(prompt, int) and prompt >= 0:
            ctx.llm_tokens_in = prompt
        if isinstance(completion, int) and completion >= 0:
            ctx.llm_tokens_out = completion

    async def wait_for_response(self, thread_id):
        """Wait for the assistant's response in the given thread."""
        for _ in range(30):  # Wait up to 30 seconds for a response
            await asyncio.sleep(1)  # Correctly await the sleep
            messages = await asyncio.to_thread(
                client.beta.threads.messages.list, thread_id=thread_id
            )
            if (
                len(messages.data) > 1
            ):  # Assuming the first message is the user's and the second is the assistant's
                return messages.data[0].content  # Return the assistants content

        # Executes the discord command to provide a recommendation to the user based on a movie they appear to be asking about, requires user to already be registered via the add_user command

    @commands.hybrid_command(
        name="trailer",
        description="Get the trailer for a movie enter the title.",
    )
    async def trailer(self, ctx: commands.Context, partial_movie_title: str):
        if self.db_error:
            await ctx.send(self.db_error)
            return
        # Find the closest match for the movie title
        closest_match = process.extractOne(
            partial_movie_title, self.movie_titles.keys(), score_cutoff=70
        )
        if not closest_match:
            await ctx.send(
                "No close match found for the movie title. Please try again."
            )
            return

        if not (YOUTUBE_API_KEY or "").strip():
            await ctx.send(
                "YOUTUBE_API_KEY is not set. Add it to .env and restart the bot."
            )
            return

        movie_title = closest_match[0]
        search_url = "https://www.googleapis.com/youtube/v3/search"

        params = {
            "part": "snippet",
            "q": f"{movie_title} trailer",
            "type": "video",
            "key": YOUTUBE_API_KEY,  # Use environment variable for API key
            "maxResults": 1,
        }

        # Make the HTTP GET request to the YouTube Data API
        response = await asyncio.to_thread(requests_get, search_url, params)

        # Check if the request was successful
        if response.status_code == 200:
            search_results = response.json()
            items = search_results.get("items", [])

            # Check if we found any results
            if items:
                # Get the video ID of the first result
                video_id = items[0]["id"]["videoId"]
                # Construct the URL to the video
                video_url = f"https://www.youtube.com/watch?v={video_id}"
                await ctx.send(
                    f"Here is the link to the trailer for '{movie_title}': {video_url}"
                )
            else:
                await ctx.send("No trailer found.")
        else:
            await ctx.send(f"Error: {response.status_code}")

    @commands.hybrid_command(
        name="chat",
        description="Talk with Google Gemini itself to receive a more tailored movie recommendation experience. (Use Quotes!!!)",
    )
    async def chat(self, ctx: commands.Context, user_input: str):
        if not (GEMINI_API_KEY or "").strip():
            await ctx.send(
                "GEMINI_API_KEY is not set. Add it to .env and restart the bot."
            )
            return
        await self.guard_llm(ctx)
        ctx.llm_provider = "gemini"
        genai.configure(api_key=GEMINI_API_KEY)

        # Create the model
        generation_config = {
            "temperature": 1,
            "top_p": 0.95,
            "top_k": 64,
            "max_output_tokens": 8192,
            "response_mime_type": "text/plain",
        }

        model = genai.GenerativeModel(
            model_name="gemini-1.5-flash",
            generation_config=generation_config,
            # safety_settings = Adjust safety settings
            # See https://ai.google.dev/gemini-api/docs/safety-settings
        )

        chat_session = model.start_chat(history=[])

        from google.api_core import exceptions as google_exceptions
        from google.api_core import retry as google_retry

        gemini_retry = google_retry.Retry(
            predicate=google_retry.if_exception_type(
                google_exceptions.ResourceExhausted,
                google_exceptions.ServiceUnavailable,
                google_exceptions.DeadlineExceeded,
            ),
            initial=0.5,
            maximum=8,
            multiplier=2,
            timeout=EXTERNAL_TIMEOUT_SECONDS,
        )
        llm_started = time.perf_counter()
        try:
            response = await asyncio.to_thread(
                chat_session.send_message,
                user_input,
                request_options={
                    "timeout": EXTERNAL_TIMEOUT_SECONDS,
                    "retry": gemini_retry,
                },
            )
            usage = getattr(response, "usage_metadata", None)
            if usage is not None:
                prompt = getattr(usage, "prompt_token_count", None)
                completion = getattr(usage, "candidates_token_count", None)
                if isinstance(prompt, int) and prompt >= 0:
                    ctx.llm_tokens_in = prompt
                if isinstance(completion, int) and completion >= 0:
                    ctx.llm_tokens_out = completion
        finally:
            ctx.llm_latency_ms = elapsed_ms(llm_started)
        await ctx.send(f"{response.text}")


async def setup(bot) -> None:
    cog = Recommend(bot)
    try:
        await cog.refresh()
    except Exception as exc:
        logger.error("recommend catalog failed: %s", type(exc).__name__)
        cog.db_error = CATALOG_UNAVAILABLE
        cog._fitted = False
    await bot.add_cog(cog)
