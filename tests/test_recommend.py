"""Recommendation commands with a fake OpenAI client and a fixed SVD seed."""

import uuid
from types import SimpleNamespace

import pytest
from surprise import SVD as RealSVD

from limits import BudgetConfigError, LlmLimiter, LlmRateLimit


class FakeContent:
    def __init__(self, value):
        self.text = SimpleNamespace(value=value)


class FakeMessage:
    def __init__(self, value):
        self.content = [FakeContent(value)]


class FakeMessages:
    def __init__(self, owner):
        self.owner = owner

    def list(self, thread_id):
        self.owner.calls.append(("list", thread_id))
        return SimpleNamespace(data=[FakeMessage(value) for value in self.owner.texts])


class FakeRuns:
    def __init__(self, owner):
        self.owner = owner

    def create(self, thread_id, assistant_id):
        self.owner.calls.append(("run", thread_id, assistant_id))
        return SimpleNamespace(id="run-1")

    def retrieve(self, thread_id, run_id):
        self.owner.calls.append(("retrieve", thread_id, run_id))
        if self.owner.retrieve_error:
            raise RuntimeError("usage unavailable")
        return SimpleNamespace(usage=self.owner.usage)


class FakeThreads:
    def __init__(self, owner):
        self.owner = owner
        self.runs = FakeRuns(owner)
        self.messages = FakeMessages(owner)

    def create(self, messages):
        self.owner.calls.append(("thread", messages))
        return SimpleNamespace(id="thread-1")


class FakeOpenAI:
    def __init__(self, texts, usage=None, retrieve_error=False):
        self.texts = texts
        self.usage = usage
        self.retrieve_error = retrieve_error
        self.calls = []
        self.beta = SimpleNamespace(threads=FakeThreads(self))


class Ctx:
    def __init__(self, discord_id, name="Ada", guild_id=None):
        self.author = SimpleNamespace(id=discord_id, name=name)
        self.guild = None if guild_id is None else SimpleNamespace(id=guild_id)
        self.sent = []

    async def send(self, content=None, embed=None):
        self.sent.append((content, embed))


def _module():
    import cogs.recommend as recommend

    return recommend


def _limiter():
    return LlmLimiter(
        user_capacity=5,
        user_window_seconds=60,
        guild_capacity=20,
        guild_window_seconds=60,
        clock=lambda: 0,
    )


def _install_client(monkeypatch, recommend, client):
    monkeypatch.setattr(recommend, "make_openai", lambda: client)
    monkeypatch.setattr(recommend, "client", client)
    monkeypatch.setattr(recommend, "llm_limiter", _limiter())
    monkeypatch.delenv("LLM_DAILY_TOKEN_BUDGET", raising=False)

    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(recommend.asyncio, "sleep", no_sleep)


def test_svd_with_a_fixed_seed_repeats_the_same_estimate(monkeypatch):
    recommend = _module()
    monkeypatch.setattr(
        recommend,
        "SVD",
        lambda *args, **kwargs: RealSVD(n_factors=2, n_epochs=5, random_state=0),
    )
    cog = recommend.Recommend(SimpleNamespace())
    rows = [("1", "10", 5.0), ("1", "11", 1.0), ("2", "10", 4.0), ("2", "11", 2.0)]
    cog._fit(rows)
    first = cog.algo.predict("1", "11").est
    cog._fit(rows)
    assert cog.algo.predict("1", "11").est == first
    cog._fit([])
    assert cog._fitted is False


async def test_recommend_stores_the_svd_score_from_the_fake_client(
    db_ready, monkeypatch
):
    from db import get_discord_user, upsert_discord_user, upsert_movie

    recommend = _module()
    movie_id = 150_001
    await upsert_movie(movie_id, "Toy Story (1995)", 1995, ["Comedy"], None)
    discord_id = uuid.uuid4().hex
    await upsert_discord_user(discord_id, "Ada")
    usage = SimpleNamespace(prompt_tokens=11, completion_tokens=7)
    client = FakeOpenAI(["Toy Story (1995)", "user asked"], usage=usage)
    _install_client(monkeypatch, recommend, client)
    cog = recommend.Recommend(SimpleNamespace())
    cog.movie_titles = {"Toy Story (1995)": movie_id}
    cog._fitted = True
    cog.algo = SimpleNamespace(predict=lambda _user, _item: SimpleNamespace(est=4.5))
    ctx = Ctx(discord_id)
    await cog.recommend.callback(cog, ctx, partial_movie_name="toy story")
    assert ctx.llm_provider == "openai"
    assert ctx.llm_tokens_in == 11
    assert ctx.llm_tokens_out == 7
    _content, embed = ctx.sent[-1]
    assert embed is not None
    assert "Toy Story (1995)" in embed.title
    assert "4.5" in embed.description
    user = await get_discord_user(discord_id)
    assert user is not None

    from sqlalchemy import text

    from db import _write

    async def stored(session):
        result = await session.execute(
            text(
                "select model, score::text from recommendations where user_id = :user_id"
            ),
            {"user_id": user.id},
        )
        return result.one()

    model, score = await _write(stored)
    assert model == "svd"
    assert score == "4.5"
    assert client.calls[0][0] == "thread"
    assert client.calls[0][1][0]["content"] == "toy story"


async def test_an_unregistered_recommend_does_not_call_openai(monkeypatch):
    recommend = _module()
    client = FakeOpenAI(["Toy Story (1995)"])
    _install_client(monkeypatch, recommend, client)
    cog = recommend.Recommend(SimpleNamespace())
    cog.movie_titles = {"Toy Story (1995)": 1}
    cog._fitted = True

    async def unregistered(_discord_id):
        return False

    monkeypatch.setattr(recommend, "discord_user_is_registered", unregistered)
    ctx = Ctx("9001")
    await cog.recommend.callback(cog, ctx, partial_movie_name="toy")
    assert ctx.sent[-1][0] == "Discord user not found. Please register first."
    assert client.calls == []
    assert not hasattr(ctx, "llm_provider")


async def test_recommend_stops_for_a_missing_catalog_a_limit_and_a_bad_budget(
    monkeypatch,
):
    recommend = _module()
    client = FakeOpenAI(["Toy Story (1995)"])
    _install_client(monkeypatch, recommend, client)
    cog = recommend.Recommend(SimpleNamespace())
    ctx = Ctx("9002")
    cog.db_error = recommend.CATALOG_UNAVAILABLE
    await cog.recommend.callback(cog, ctx, partial_movie_name="toy")
    assert ctx.sent[-1][0] == recommend.CATALOG_UNAVAILABLE

    cog.db_error = None

    async def registered(_discord_id):
        return True

    monkeypatch.setattr(recommend, "discord_user_is_registered", registered)
    await cog.recommend.callback(cog, ctx, partial_movie_name="toy")
    assert ctx.sent[-1][0] == recommend.MODEL_NOT_LOADED

    cog.movie_titles = {"Toy Story (1995)": 1}
    cog._fitted = True
    cog.algo = SimpleNamespace(predict=lambda _user, _item: SimpleNamespace(est=3.0))
    empty = LlmLimiter(user_capacity=1, user_window_seconds=60, clock=lambda: 0)
    empty.allow("9002", None)
    monkeypatch.setattr(recommend, "llm_limiter", empty)
    with pytest.raises(LlmRateLimit):
        await cog.recommend.callback(cog, ctx, partial_movie_name="toy")
    assert client.calls == []

    monkeypatch.setattr(recommend, "llm_limiter", _limiter())
    monkeypatch.setenv("LLM_DAILY_TOKEN_BUDGET", "nope")
    with pytest.raises(BudgetConfigError):
        await cog.recommend.callback(cog, ctx, partial_movie_name="toy")
    assert client.calls == []


async def test_no_assistant_text_and_a_miss_still_record_usage(monkeypatch):
    recommend = _module()

    async def registered(_discord_id):
        return True

    async def no_user(_discord_id):
        return None

    monkeypatch.setattr(recommend, "discord_user_is_registered", registered)
    monkeypatch.setattr(recommend, "get_discord_user", no_user)
    cog = recommend.Recommend(SimpleNamespace())
    cog.movie_titles = {"Toy Story (1995)": 1}
    cog._fitted = True
    cog.algo = SimpleNamespace(predict=lambda _user, _item: SimpleNamespace(est=3.0))

    empty = FakeOpenAI(
        ["only the user"], usage=SimpleNamespace(prompt_tokens=2, completion_tokens=0)
    )
    _install_client(monkeypatch, recommend, empty)
    ctx = Ctx("9003")
    await cog.recommend.callback(cog, ctx, partial_movie_name="toy")
    assert ctx.sent[-1][0] == "No response from the assistant. Please try again later."
    assert ctx.llm_tokens_in == 2

    missed = FakeOpenAI(
        ["not a movie title at all", "user"],
        usage=None,
        retrieve_error=True,
    )
    _install_client(monkeypatch, recommend, missed)
    ctx = Ctx("9004")
    await cog.recommend.callback(cog, ctx, partial_movie_name="toy")
    embed = ctx.sent[-1][1]
    assert embed is not None
    assert "No close match" in embed.title
    assert not hasattr(ctx, "llm_tokens_in")


async def test_a_failed_recommendation_insert_still_sends_the_embed(monkeypatch):
    recommend = _module()

    async def registered(_discord_id):
        return True

    async def user(_discord_id):
        return SimpleNamespace(id=uuid.uuid4())

    async def fail(*_args, **_kwargs):
        raise RuntimeError("insert failed")

    monkeypatch.setattr(recommend, "discord_user_is_registered", registered)
    monkeypatch.setattr(recommend, "get_discord_user", user)
    monkeypatch.setattr(recommend, "insert_recommendation", fail)
    client = FakeOpenAI(
        ["Toy Story (1995)", "user"],
        usage=SimpleNamespace(prompt_tokens=-1, completion_tokens="x"),
    )
    _install_client(monkeypatch, recommend, client)
    cog = recommend.Recommend(SimpleNamespace())
    cog.movie_titles = {"Toy Story (1995)": 1}
    cog._fitted = True
    cog.algo = SimpleNamespace(predict=lambda _user, _item: SimpleNamespace(est=4.5))
    ctx = Ctx("9005")
    await cog.recommend.callback(cog, ctx, partial_movie_name="toy")
    assert "Toy Story (1995)" in ctx.sent[-1][1].title
    assert not hasattr(ctx, "llm_tokens_in")
    assert not hasattr(ctx, "llm_tokens_out")


async def test_add_user_and_add_rating_round_trip(db_ready, monkeypatch):
    from datetime import datetime, timezone

    from db import upsert_movie, upsert_movielens_rating

    recommend = _module()
    monkeypatch.setattr(recommend, "llm_limiter", _limiter())
    movie_id = 150_002
    await upsert_movie(movie_id, "Toy Story (1995)", 1995, ["Comedy"], None)
    other = 150_003
    await upsert_movie(other, "Other", 1994, ["Drama"], None)
    moment = datetime(1998, 1, 1, tzinfo=timezone.utc)
    await upsert_movielens_rating(1, movie_id, 5, moment)
    await upsert_movielens_rating(2, movie_id, 3, moment)
    await upsert_movielens_rating(1, other, 1, moment)
    await upsert_movielens_rating(2, other, 4, moment)
    cog = recommend.Recommend(SimpleNamespace())
    await cog.refresh()
    discord_user = SimpleNamespace(id=uuid.uuid4().hex, name="Ada")
    ctx = Ctx(discord_user.id, discord_user.name)
    ctx.author = discord_user
    await cog.add_user_command.callback(cog, ctx)
    assert "registered" in ctx.sent[-1][0]
    await cog.add_user_command.callback(cog, ctx)
    assert "already registered" in ctx.sent[-1][0]
    await cog.add_rating_command.callback(cog, ctx, "toy story", 4.25)
    assert "Toy Story (1995)" in ctx.sent[-1][0]
    failed, message = await cog.add_rating(discord_user, "zzzz-no-such-movie", 4)
    assert failed is False
    assert "No close match" in message
    failed, message = await cog.add_rating(discord_user, "toy", 9)
    assert failed is False
    assert message == "Ratings must be between 0.5 and 5.0."

    stranger = SimpleNamespace(id=uuid.uuid4().hex, name="Bea")
    failed, message = await cog.add_rating(stranger, "toy", 4)
    assert failed is False
    assert "register" in message


async def test_a_rating_stays_when_the_retrain_fails(db_ready, monkeypatch):
    from datetime import datetime, timezone

    from sqlalchemy import text

    from db import _write, upsert_movie, upsert_movielens_rating

    recommend = _module()
    movie_id = 150_004
    await upsert_movie(movie_id, "Toy Story (1995)", 1995, ["Comedy"], None)
    moment = datetime(1998, 1, 1, tzinfo=timezone.utc)
    await upsert_movielens_rating(1, movie_id, 5, moment)
    cog = recommend.Recommend(SimpleNamespace())
    cog.movie_titles = {"Toy Story (1995)": movie_id}
    discord_user = SimpleNamespace(id=uuid.uuid4().hex, name="Ada")
    await cog.add_user(discord_user)

    async def boom():
        raise RuntimeError("fit failed")

    cog.refresh = boom
    ok, message = await cog.add_rating(discord_user, "toy", 4)
    assert ok is True
    assert "Toy Story (1995)" in message

    async def stored(session):
        result = await session.execute(
            text(
                "select rating::text from ratings r "
                "join users u on u.id = r.user_id "
                "where u.discord_user_id = :discord_id"
            ),
            {"discord_id": discord_user.id},
        )
        return result.scalar_one()

    assert await _write(stored) == "4.0"


async def test_trailer_and_chat_use_the_fakes(monkeypatch):
    recommend = _module()
    monkeypatch.setattr(recommend, "llm_limiter", _limiter())
    monkeypatch.delenv("LLM_DAILY_TOKEN_BUDGET", raising=False)
    cog = recommend.Recommend(SimpleNamespace())
    cog.movie_titles = {"Toy Story (1995)": 1}
    ctx = Ctx("9010")

    cog.db_error = recommend.CATALOG_UNAVAILABLE
    await cog.trailer.callback(cog, ctx, "toy")
    assert ctx.sent[-1][0] == recommend.CATALOG_UNAVAILABLE
    cog.db_error = None
    await cog.trailer.callback(cog, ctx, "zzzz-no-such-movie")
    assert "No close match" in ctx.sent[-1][0]

    monkeypatch.setattr(recommend, "YOUTUBE_API_KEY", "")
    await cog.trailer.callback(cog, ctx, "toy")
    assert "YOUTUBE_API_KEY" in ctx.sent[-1][0]

    monkeypatch.setattr(recommend, "YOUTUBE_API_KEY", "test-youtube-key")

    class Response:
        def __init__(self, status, payload):
            self.status_code = status
            self._payload = payload

        def json(self):
            return self._payload

    seen = {}

    def fake_get(url, params):
        seen["url"] = url
        seen["key"] = params["key"]
        return Response(200, {"items": [{"id": {"videoId": "abc123"}}]})

    monkeypatch.setattr(recommend, "requests_get", fake_get)
    await cog.trailer.callback(cog, ctx, "toy")
    assert "watch?v=abc123" in ctx.sent[-1][0]
    assert seen["key"] == "test-youtube-key"
    assert "youtube" in seen["url"]

    def empty(_url, _params):
        return Response(200, {"items": []})

    monkeypatch.setattr(recommend, "requests_get", empty)
    await cog.trailer.callback(cog, ctx, "toy")
    assert ctx.sent[-1][0] == "No trailer found."

    def failed(_url, _params):
        return Response(503, {})

    monkeypatch.setattr(recommend, "requests_get", failed)
    await cog.trailer.callback(cog, ctx, "toy")
    assert "503" in ctx.sent[-1][0]

    monkeypatch.setattr(recommend, "GEMINI_API_KEY", "")
    await cog.chat.callback(cog, ctx, "hello")
    assert "GEMINI_API_KEY" in ctx.sent[-1][0]

    monkeypatch.setattr(recommend, "GEMINI_API_KEY", "test-placeholder")

    class FakeModel:
        def __init__(self, **_kwargs):
            pass

        def start_chat(self, history):
            assert history == []
            return self

        def send_message(self, user_input, request_options=None):
            assert user_input == "hello"
            assert request_options["timeout"] == 30
            return SimpleNamespace(
                text="try a comedy",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=4, candidates_token_count=6
                ),
            )

    monkeypatch.setattr(recommend.genai, "configure", lambda **_kwargs: None)
    monkeypatch.setattr(recommend.genai, "GenerativeModel", FakeModel)
    ctx = Ctx("9011")
    await cog.chat.callback(cog, ctx, "hello")
    assert ctx.sent[-1][0] == "try a comedy"
    assert ctx.llm_provider == "gemini"
    assert ctx.llm_tokens_in == 4
    assert ctx.llm_tokens_out == 6


async def test_setup_keeps_the_cog_when_the_catalog_fails(monkeypatch):
    recommend = _module()

    class Bot:
        def __init__(self):
            self.cog = None

        async def add_cog(self, cog):
            self.cog = cog

    async def boom():
        raise RuntimeError("catalog down")

    monkeypatch.setattr(recommend, "movie_catalog", boom)
    bot = Bot()
    await recommend.setup(bot)
    assert bot.cog is not None
    assert bot.cog.db_error == recommend.CATALOG_UNAVAILABLE
    assert bot.cog._fitted is False

    async def catalog():
        return [(1, "Toy Story (1995)")]

    async def rows():
        return [("1", "1", 5.0), ("2", "1", 1.0), ("1", "2", 4.0), ("2", "2", 2.0)]

    monkeypatch.setattr(recommend, "movie_catalog", catalog)
    monkeypatch.setattr(recommend, "training_ratings", rows)
    monkeypatch.setattr(
        recommend,
        "SVD",
        lambda *args, **kwargs: RealSVD(n_factors=2, n_epochs=2, random_state=1),
    )
    bot = Bot()
    await recommend.setup(bot)
    assert bot.cog.db_error is None
    assert bot.cog._fitted is True
    assert bot.cog.movie_titles["Toy Story (1995)"] == 1


async def test_add_user_reports_a_database_failure(monkeypatch):
    recommend = _module()

    async def unregistered(_discord_id):
        return False

    async def fail(_discord_id, _name):
        raise RuntimeError("postgresql://bot:secret@db.example/postgres")

    monkeypatch.setattr(recommend, "discord_user_is_registered", unregistered)
    monkeypatch.setattr(recommend, "upsert_discord_user", fail)
    cog = recommend.Recommend(SimpleNamespace())
    ok, message = await cog.add_user(SimpleNamespace(id="12", name="Ada"))
    assert ok is False
    assert "secret" not in message
    assert "unavailable" in message
