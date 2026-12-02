# Current state

Inspection date: 1 December 2026 (America/Toronto). Tree inspected: `main` at `b5fec38` ("Add files via upload"). This note is read-only findings. No application behavior was changed.

## 1. How the bot starts

Entry point is `bot.py`. It loads `config.json` from the same directory as `bot.py`, calls `load_dotenv()`, constructs `DiscordBot`, and blocks on `bot.run(os.getenv("DISCORD_TOKEN"))`.

`DiscordBot` is a `commands.Bot` (discord.py). The prefix is `commands.when_mentioned_or(config["prefix"])`. `config.json` sets `prefix` to `!!`. Intents are the discord.py defaults plus `message_content`. On startup `setup_hook` opens SQLite, runs `database/schema.sql`, loads every `cogs/*.py` extension, and starts a presence loop.

Dependency pins in `requirements.txt` and `environment.yaml`:

| Piece | Pin in the repo | What a real run recorded |
| --- | --- | --- |
| Python | `environment.yaml` pins `python=3.12.0` | Committed `discord.log` reports Python 3.12.9 on Darwin 25.4.0 |
| discord.py | `discord-py==2.5.2` (chosen 1 December 2026; the file previously pinned 2.3.2) | That same log reports discord.py API version 2.5.2 |
| Conda env name | `environment.yaml` name is `discord_bot` | README says `conda activate recommender_discord_bot` |

`requests` and `google-generativeai` are imported by `cogs/recommend.py` and are absent from both `requirements.txt` and `environment.yaml`.

### Where each external API is called

OpenAI, in `cogs/recommend.py`:

- Module import builds `OpenAI(api_key=os.getenv("OPEN_AI_TOKEN"))`. A missing key raises `OpenAIError` while the extension is loading, so the `recommend` cog does not register.
- `!!recommend` creates an Assistants thread (`client.beta.threads.create`), starts a run with `OPEN_AI_ASSISTANT_ID`, and polls `threads.messages.list`. The code does not set a model. The README tells a human to configure the assistant as `gpt-4-turbo-preview`. The returned text is fuzzy-matched to a MovieLens title, then scored with the in-memory SVD model.

Google Gemini, in `cogs/recommend.py` `chat`:

- `!!chat` calls `genai.configure(api_key=os.environ["GENAI_API_KEY"])` and `GenerativeModel(model_name="gemini-1.5-flash")`, then `send_message`. This is the only Gemini call. The handler also prints `GENAI_API_KEY` to stdout.

YouTube, in `cogs/recommend.py` `trailer`:

- `!!trailer` calls `https://www.googleapis.com/youtube/v3/search` with `YOUTUBE_API_KEY`.

Other HTTP calls, unrelated to recommendations:

- `!!randomfact` in `cogs/fun.py` calls `https://uselessfacts.jsph.pl/random.json?language=en`.
- `!!bitcoin` in `cogs/general.py` calls `https://api.coindesk.com/v1/bpi/currentprice/BTC.json`.

### MovieLens

The files under `ml-100k/` are the GroupLens MovieLens 100K dataset (`ml-100k`), described in `ml-100k/README` and `ml-100k/u.info` as 943 users, 1,682 movies, and 100,000 ratings collected September 1997 through April 1998. This is that release, shipped as the classic `u.data` / `u.user` / `u.item` split files (`u1`–`u5`, `ua`, `ub`). The Python code reads only:

- `ml-100k/u.data` (user, item, rating, timestamp, tab-separated)
- `ml-100k/u.user` (pipe-separated)
- `ml-100k/u.item` columns 0 and 1 (MovieLens id and title, ISO-8859-1)

Titles already include the year, for example `Toy Story (1995)`. Genres, IMDb URLs, occupations, and the pre-baked train/test splits are in the folder and are not read. Paths are relative to the process working directory, so the cog only finds them when the process is started from the repo root. `bot.py` itself resolves `config.json` and the SQLite file from `__file__`.

## 2. Where state is stored

No pickle files. No JSON document of users or ratings. `config.json` is static bot settings (159 bytes): `prefix` and `invite_link` (Discord application id `1264848439657762846`).

### `ml-100k/u.user` (22,675 bytes, 944 lines)

Holds MovieLens demographics plus one appended Discord row. Read in `Recommend.load_users`. Appended in `Recommend.add_user`.

- 943 lines have the dataset's 5 fields: `user_id|age|gender|occupation|zip`.
- Line 944 has 6 fields: `1|M|other|00000|xotic0666|766710156926386178`.

That Discord id is the same account as the command log below. The first field is MovieLens user id `1`, which is already the original MovieLens user 1. `add_user` in the current file computes `max(existing user ids)+1` and would write `944` on this file, so this row was not produced by a successful run of the function as it stands today. The placeholder shape (`M|other|00000|<username>|<discord id>`) matches the format string in `add_user`.

### `ml-100k/u.data` (1,979,234 bytes, 100,004 lines)

Holds ratings used to train SVD. Read in `Recommend.load_data`. Appended in `Recommend.add_rating` as `{user_id}\\t{movie_id}\\t{rating}\\t0`.

- 100,000 lines are the dataset, except line 100000, which has 7 tab-separated fields instead of 4. Its first field is `12` and its last field is `0`. This line is in commit `b5fec38`.
- Four extra well-formed rows, all user id `1` and timestamp `0`:

| Line | MovieLens id | Title | Rating |
| --- | --- | --- | --- |
| 100001 | 184 | Army of Darkness (1993) | 9.0 |
| 100002 | 520 | Great Escape, The (1963) | 9.0 |
| 100003 | 64 | Shawshank Redemption, The (1994) | 8.0 |
| 100004 | 64 | Shawshank Redemption, The (1994) | 8.0 |

Those ratings are outside the dataset's 1–5 scale. Because they reuse user id 1, they are mixed into MovieLens user 1's history. The committed command log does not contain `add_rating`. `discord.log` is opened with `mode="w"`, so a later start deletes earlier lines. These four rows can come from a session that the surviving log does not show.

The rest of `ml-100k/` (about 16 MB including splits) is the original GroupLens drop. No Python file reads `u1.*`, `ua.*`, or `ub.*`.

### `database/database.db` (SQLite, 8 KB) and `database/schema.sql`

`schema.sql` creates one table, `warns` (`id`, `user_id`, `server_id`, `moderator_id`, `reason`, `created_at`). `bot.py` runs that script on every startup and keeps a second connection on `DatabaseManager`. Current row count: 0.

`DatabaseManager` implements `add_warn`, `remove_warn`, and `get_warnings`. Call sites are `warning add`, `warning remove`, and `warning list` in `cogs/moderation.py`.

`cogs/owner.py` calls `get_blacklisted_users`, `is_blacklisted`, `add_user_to_blacklist`, and `remove_user_from_blacklist`. Those methods are not defined, and `schema.sql` has no blacklist table. `blacklist show`, `blacklist add`, and `blacklist remove` will raise `AttributeError` if they run.

### In memory, rebuilt on each start

`Recommend.__init__` builds:

- `user_id_mapping` and `username_mapping` from `u.user`
- `movie_titles` from `u.item` (1,682 titles)
- a `surprise` `Dataset` from `u.data`
- an SVD model (`surprise.prediction_algorithms.matrix_factorization.SVD`) fitted with default hyperparameters

`add_rating` refits that model. Nothing writes the model to disk.

### Remote and ephemeral

- Each `!!recommend` creates an OpenAI Assistants thread and does not store the thread id.
- `!!archive` in `cogs/moderation.py` writes `{channel_id}.log` with message content, uploads it, then `os.remove`s it.
- `discord.log` is the bot logger. The committed file is 1,797 bytes and 16 lines, from a Darwin run on 6 April 2026 (timestamps as written by that machine, no timezone in the file). It records login as `T-1000`, a failed `recommend` import, and five commands. The handler truncates this file every start.

### What the committed log shows about `recommend`

```text
Failed to load extension recommend
ImportError: numpy.core.multiarray failed to import
```

On that run the recommendation, rating, trailer, and chat commands were not registered. The import failed inside scikit-surprise's NumPy extension, before Gemini or the OpenAI request path ran.

## 3. Secret scan

History is four commits: `046d252`, `f910e89`, `c1d4a1d`, `b5fec38`.

- Manual scan of every text blob in those commits for `sk-…` OpenAI keys, `AIza…` Google keys, Discord token shapes (`xxx.xxx.xxx`), AWS access-key ids, PEM private keys, and quoted `api_key` / `token` / `secret` / `password` assignments. No matches. The only hits are `os.getenv` / `os.environ` names and README placeholder text (`YOUR_BOT_TOKEN_HERE`).
- `gitleaks` 8.28.0 (`gitleaks detect --source . --redact`) scanned 4 commits and about 16.2 MB. Result: no leaks found. It was not already installed; the binary was downloaded for this inspection and was not added to the repo.

There is no `.gitignore` and no `.env` or `.env.example` in the tree. The README tells you to copy `.env.example` and to set `TOKEN`. The code reads `DISCORD_TOKEN`. A local `.env` would be easy to commit by accident. No committed key turned up, so this inspection does not list keys to rotate.

`config.json` contains a Discord application id inside an invite URL. That id is not a bot token.

## 4. Gemini, and how users can be counted

Gemini is implemented. `!!chat` sends the user's quoted text to `gemini-1.5-flash` and replies with `response.text`. Nothing else calls Gemini. The committed log has no `chat` execution, and the `recommend` cog did not load in that session, so this repository has no recorded Gemini call.

Discord users who can be counted from data in the repo:

| Source | What it can count | Result |
| --- | --- | --- |
| Committed `discord.log` command lines | Distinct Discord accounts that completed a command in a session whose log survived | 1 account, 5 commands |
| `ml-100k/u.user` 6-field row | Discord accounts passed to `add_user` and still present in the file | The same 1 account |
| `database/database.db` `warns` | Accounts that received a warning | 0 |
| Guild member lists | Server members, including people who never ran a command | Not stored |

The one account is `xotic0666`, Discord user id `766710156926386178`, in guild `Movie Recommender Bot` (`1275178551875997746`). Commands in the surviving log: `help`, `ping`, `ping`, `say`, `coinflip`. All five ran on 6 April 2026 between 21:40:09 and 21:42:01 on the clock of that Darwin machine.

MovieLens contributes 943 baseline users in `u.user`. Those are GroupLens research users from 1997–1998. They are not Discord users. User id `1` is currently doing double duty: it is a MovieLens user (the 5-field row) and the id written on the Discord row and on the four timestamp-`0` ratings.

`serverinfo` can display `guild.member_count` at runtime. That number is not saved anywhere in the repo, so a member count for a resume would be a new measurement.

## 5. Why a checkout does not boot the bot by itself

Startup requires `DISCORD_TOKEN`, `OPENAI_API_KEY`, `OPENAI_ASSISTANT_ID`, and `GEMINI_API_KEY` (renamed from `OPEN_AI_TOKEN`, `OPEN_AI_ASSISTANT_ID`, and `GENAI_API_KEY`). `!!trailer` reads `YOUTUBE_API_KEY` when that command runs. `DATABASE_URL` is read by `scripts/load_movielens.py` and `scripts/migrate_legacy.py` when those scripts open the pool. The bot still starts without it. `SUPABASE_URL` and `SUPABASE_KEY` are in `.env.example` and are still not read.

The only login recorded in git is the Darwin run above. MovieLens paths resolve from the working directory, so starting the process outside the repo root makes `ml-100k/u.data` miss even when the token is set.

## Decisions (1 December 2026)

1. The extra `u.user` row and the four timestamp-`0` ratings came from an older script. Today's `add_user` is not the writer of user id `1`.
2. The migration targets discord.py 2.5.2, the version recorded in the Darwin log. `requirements.txt` and `environment.yaml` pin that version.
3. A later MovieLens load keeps the original GroupLens rows as the baseline, stores the four timestamp-`0` ratings apart from those baseline users, and repairs line 100000 of `u.data` from a fresh GroupLens copy.

## 6. Load scripts

`scripts/load_movielens.py` reads movies from `ml-100k/u.item` and the baseline ratings from a fresh GroupLens `u.data`. The default download is cached at `~/.cache/recommender_bot/ml-100k/u.data`. A local baseline row that does not match that copy stops the load. A local line that is not four fields is replaced by the same line number from the GroupLens copy. On this checkout that is line 100000: the GroupLens row is user 12, movie 203, rating 3, timestamp 879959583. The local line has seven fields and is not stored as its own rating. Movie 267 is titled `unknown` and has no year. The committed files are not rewritten.

`scripts/migrate_legacy.py` loads each 6-field `u.user` row into `users` and each timestamp-`0` rating into `legacy_discord_ratings`. It does not load the 943 GroupLens user rows, SQLite `warns`, or `discord.log`. Run the MovieLens load first. Both scripts take `--dry-run`, print counts before and after, and refuse port 6543. Running them again does not duplicate the Discord user or the two identical timestamp-`0` rows.

## 7. What the running bot reads and writes

`!!add_user`, `!!add_rating`, `!!recommend`, and `!!trailer` read Postgres. `!!add_user` stores `discord_user_id` and `display_name`. A display name is what makes the account registered. `!!add_rating` writes `ratings` (0.5–5.0, one decimal place). A second rating for the same account and movie replaces the row. SVD is fit in memory from `movielens_ratings` plus those Discord ratings. Surprise ids for Discord accounts are `discord:{discord_user_id}`. The four timestamp-`0` ratings stay in `legacy_discord_ratings` and are not training rows.

18 movie titles occur twice. The title lookup keeps the later movie id, which is what the old in-memory dict of `u.item` did. Both ids remain in `movies` and in the training rows.

`!!recommend` calls OpenAI, then writes one `recommendations` row with `model = svd` and `score` set to the predicted rating. `!!chat` calls Gemini and does not write `recommendations`, because that table requires a movie id and chat does not name one.

Every command that Discord.py actually runs writes `interaction_logs`: the qualified command name, guild id, channel id, `latency_ms` from `time.perf_counter()` around the handler, and status `ok`, `error`, or `rate_limited`. `llm_provider` is `openai` or `gemini` only when that call starts. The log does not store the message text. `discord.log` is still the same text log. A command that answers "please register" is status `ok`.

SQLite `warns` and `!!archive` are unchanged. The blacklist methods in `cogs/owner.py` are still missing. `DATABASE_URL` is not required for the process to start. Without it, the recommend cog has no catalog and command rows are not written.

## 8. Limits on model calls

`!!recommend` and `!!chat` share an in-memory token bucket: 5 calls per minute for one Discord account, and 20 calls per minute for one server. A direct message has no server bucket. A denial takes neither token. The reply says to slow down and how long to wait. The interaction status is `rate_limited`. The provider stays empty on that row because the HTTP call did not start.

`LLM_DAILY_TOKEN_BUDGET`, when set to a positive integer, stops those two commands after the stored prompt and completion tokens for that account, from UTC midnight, reach the number. Only counts the provider returns are stored. With the variable unset there is no daily cap.

OpenAI calls use a 30 second timeout. The OpenAI SDK retries a 429 twice after the first attempt. Gemini uses a 30 second timeout and retries `ResourceExhausted`, `ServiceUnavailable`, and `DeadlineExceeded` inside that same 30 seconds. YouTube, the random-fact request, and the Bitcoin price request use a 30 second timeout and retry a 429 up to three attempts. discord.py already sleeps for Discord's own `retry_after` on a 429.

## 9. Tests

`requirements.txt` pins `pytest==8.3.4`, `pytest-asyncio==0.25.2`, and `pytest-cov==6.0.0`. `python -m pytest --cov-fail-under=80` creates a disposable database on local Postgres, applies `supabase/migrations/0001_init.sql`, grants a throwaway login the `recommender_bot` role, and drops both at the end. It does not read a hosted `DATABASE_URL`. OpenAI, Gemini, YouTube, and the GroupLens zip are not called. The load test builds a clean `u.data` from the committed file's first 99999 lines plus the GroupLens replacement for line 100000 (`12`, movie `203`, rating `3`, timestamp `879959583`).

A second Discord rating for the same movie replaces the row. A rating outside a table's check is rejected. Deleting a user as a superuser removes that user's `ratings`, `recommendations`, `interaction_logs`, and `notifications`. The bot role cannot delete. A `legacy_discord_ratings` row has no user foreign key, so it stays. Running the two load scripts again adds 0 rows.

On 1 December 2026 the command reported 57 passed. Coverage.py reported 94.52% line coverage: 1204 statements, 66 missed, on `db`, `scripts`, `limits`, `command_log`, `external_calls`, and `cogs.recommend`.

## 10. CI

`.github/workflows/ci.yml` runs on push and pull request. `scikit-surprise==1.1.3` publishes a source distribution only, and that source does not build on CPython 3.12, so the job installs it from conda-forge and installs `requirements.txt` with pip. `ruff==0.17.6` checks rules `E`, `F`, and `I`, and checks formatting. A `postgres:16` service container receives every file in `supabase/migrations/`, then pytest runs with `--cov-fail-under=80` and uploads `coverage.xml`. Gitleaks 8.28.0 scans the checkout. The container password is `postgres` and is not a project secret.

After the Ruff format, the same local command on 1 December 2026 reported 58 passed and 94.36% line coverage (1205 statements, 68 missed). The extra test checks the CI admin URL. `cogs/moderation.py` bare `except` clauses now catch `Exception`.

## 11. README

The README now matches this note. The conda env name is `discord_bot`. The code does not set an OpenAI model. `!!chat` is the only Gemini call, model `gemini-1.5-flash`. `requests==2.31.0` and `google-generativeai==0.8.3` are pinned to the versions already installed in the local `discord_bot` env. The MovieLens terms in `ml-100k/README` are separate from the Apache 2.0 license on the code.

## 12. Metrics

`scripts/metrics_report.py` reads Postgres. On 1 December 2026 it was run against a disposable database after `load_movielens.py` and `migrate_legacy.py`, then that database was dropped. The script printed:

```
date range: 2026-12-01T00:00:00-05:00 inclusive to 2026-12-02T00:00:00-05:00 exclusive
movielens baseline users (whole table, not Discord, not filtered by the date range): 943
movielens ratings (whole table, not filtered by the date range): 100000
discord users with a display name (registered; not the same as a logged command): 1
discord users with at least one command in range: 0
commands in range: 0
errors: 0
rate_limited: 0
error rate: not available (no commands in this range)
command latency p50/p95/p99 ms: not available (no latency values)
per command: none
llm call latency p50/p95/p99 ms: not available (no llm_latency_ms values; command latency is not used here)
llm rows with a stored provider in range: 0
heartbeats in range: 0
uptime: not computed (heartbeats 0; need at least 2, spaced by 300 seconds, and not more beats than that interval predicts). This is not 24/7 uptime, and no external monitor is configured.
health endpoint: GET /health on 127.0.0.1 only when HEALTH_PORT is set. It is not a public URL.
test coverage: not read. Pass --coverage-xml from a finished CI artifact. A failed collection is not suite coverage.
```

`llm_latency_ms` is the OpenAI or Gemini call. `latency_ms` is the whole command. The report does not copy one into the other. Heartbeats are written at startup and every 300 seconds when `DATABASE_URL` is set. No external monitor is configured.

The same local pytest command on 1 December 2026 reported 65 passed and 94.23% line coverage (1352 statements, 78 missed). That file was not passed to the script, so the script did not print it.

The latest completed GitHub Actions run before this change is https://github.com/sai-suvxrna07/recommender_bot/actions/runs/46789625167 (1 December 2026, 8:45 PM America/Toronto). Collection failed with `ModuleNotFoundError: No module named 'requests'`. Coverage.py printed 23.55% (968 statements, 740 missed) and did not import `cogs.recommend`. That percentage is not the suite coverage.
