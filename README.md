# Discord movie recommender

Python 3.12 bot. discord.py 2.5.2. Movie scores come from Surprise SVD trained on MovieLens 100K. `!!recommend` asks an OpenAI Assistant to name one movie, then SVD scores that title. `!!chat` talks to Gemini. Ratings and command logs go to Postgres.

<p align="center">
  <a href="LICENSE.md"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="Apache 2.0"></a>
  <a href="https://github.com/sai-suvxrna07/recommender_bot/actions/workflows/ci.yml"><img src="https://github.com/sai-suvxrna07/recommender_bot/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
</p>

Line coverage on `db`, `scripts`, `limits`, `command_log`, `external_calls`, and `cogs.recommend` was **94.36%** on 1 December 2026 (`python -m pytest --cov-fail-under=80`: 58 passed, 1205 statements, 68 missed).

The code in this repository is under the Apache License 2.0 in [LICENSE.md](LICENSE.md). The files in `ml-100k/` are not. Their terms are in [ml-100k/README](ml-100k/README): research use, cite the paper below, do not imply an endorsement by the University of Minnesota or GroupLens, do not redistribute the data without permission, and do not use it for commercial or revenue-bearing purposes without permission from GroupLens.

## What it uses

| Piece | Role |
| --- | --- |
| Python 3.12 | `environment.yaml` pins `python=3.12.0`. The committed `discord.log` recorded Python 3.12.9. |
| discord.py 2.5.2 | Commands. Prefix `!!` from [config.json](config.json), or a mention. |
| OpenAI Assistants | `!!recommend` only. The code creates a thread and a run. It does not set the model or the assistant instructions. Those live on the assistant in the OpenAI dashboard. |
| Google Gemini `gemini-1.5-flash` | `!!chat` only. The reply is text. It does not write a `recommendations` row. |
| YouTube Data API v3 | `!!trailer` only, and only when `YOUTUBE_API_KEY` is set. |
| Surprise SVD 1.1.3 | In-memory model. Default hyperparameters. Rebuilt when the recommend cog loads and after a rating is saved. |
| Postgres | Supabase or any Postgres 16. SQLAlchemy 2.0 async and asyncpg. Row Level Security is on. Migrations are SQL files, not Alembic. |
| SQLite `database/database.db` | Warnings only. The schema has no blacklist table. |

`google-generativeai` and `requests` are imported and are not pinned in [requirements.txt](requirements.txt) or [environment.yaml](environment.yaml). This environment has `google-generativeai` 0.8.3 and `requests` 2.31.0. Without them the recommend cog does not load.

## Architecture

```mermaid
flowchart LR
  user[Discord user]
  bot[bot.py]
  rec[cogs/recommend.py]
  other[fun, general, moderation, owner]
  svd[Surprise SVD in memory]
  oa[OpenAI Assistant]
  gem[Gemini 1.5 Flash]
  yt[YouTube Data API]
  pg[(Postgres)]
  sql[(SQLite warns)]

  user --> bot
  bot --> rec
  bot --> other
  rec --> svd
  rec --> oa
  rec --> gem
  rec --> yt
  rec --> pg
  bot --> pg
  other --> sql
```

`!!recommend` and `!!chat` share an in-memory limit: 5 calls a minute for one Discord account, and 20 a minute for one server. A direct message has no server bucket. A denial does not call the model. The log status is `rate_limited`. `LLM_DAILY_TOKEN_BUDGET`, when set to a positive integer, counts only tokens the provider returns, from UTC midnight. Unset means no daily cap. OpenAI, Gemini, YouTube, the random-fact request, and the Bitcoin price request time out at 30 seconds.

## MovieLens 100K

The folder `ml-100k/` is the GroupLens MovieLens 100K release: 943 users, 1,682 movies, and 100,000 ratings collected from 19 September 1997 through 22 April 1998. It is that release, not `ml-latest-small` and not `ml-25m`.

Cite it as: F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems 5, 4, Article 19 (December 2015), 19 pages. DOI: https://doi.org/10.1145/2827872

`scripts/load_movielens.py` loads movies from `ml-100k/u.item` and the 100,000 baseline ratings from a fresh GroupLens `u.data`. The committed `u.data` is not rewritten. Line 100000 of the committed file is not four fields. The GroupLens line used in its place is user 12, movie 203, rating 3, timestamp 879959583. Movie 267 is titled `unknown` and has no year. Eighteen titles occur twice. The title lookup keeps the later movie id. Both ids stay in `movies` and in SVD training.

`scripts/migrate_legacy.py` loads the one 6-field `u.user` row (Discord user `766710156926386178`, display name `xotic0666`) and four timestamp-0 ratings into `legacy_discord_ratings` (movie 184 at 9.0, movie 520 at 9.0, movie 64 at 8.0 twice). Those scores are outside the 0.5–5.0 Discord scale, so they are not SVD training rows. The 943 GroupLens users are not Discord users. Run the MovieLens load first. Both scripts take `--dry-run`, print counts, refuse port 6543, and add 0 rows on a second run.

## Setup

The bot runs on your own machine. Copy [.env.example](.env.example) to `.env`. Never commit `.env`.

Required before login:

- `DISCORD_TOKEN`
- `OPENAI_API_KEY`
- `OPENAI_ASSISTANT_ID`
- `GEMINI_API_KEY`

`YOUTUBE_API_KEY` is read only by `!!trailer`. `DATABASE_URL` is read when the pool opens. The bot still starts without it. Without it, the recommend cog has no catalog and command rows are not written. `SUPABASE_URL` and `SUPABASE_KEY` are not read.

If an older `.env` uses `OPEN_AI_TOKEN`, `OPEN_AI_ASSISTANT_ID`, or `GENAI_API_KEY`, rename them to `OPENAI_API_KEY`, `OPENAI_ASSISTANT_ID`, and `GEMINI_API_KEY`.

`DATABASE_URL` on port 6543 is the Supavisor transaction pooler, for the running bot. Apply migrations on the direct host, port 5432. `LLM_DAILY_TOKEN_BUDGET` is optional. Leave it unset for no daily cap.

[config.json](config.json) has `prefix` (`!!`) and `invite_link`.

```bash
conda env create -f environment.yaml
conda activate discord_bot
```

`scikit-surprise` 1.1.3 publishes source only, and that source does not build on CPython 3.12. `environment.yaml` installs the conda-forge binary. CI does the same, then `pip install -r requirements.txt`.

Create the database and load it with a login that is a member of `recommender_bot` and is not `BYPASSRLS`. The password below is a placeholder, not a real secret.

```bash
psql -v ON_ERROR_STOP=1 -d postgres -f supabase/migrations/0001_init.sql
export DATABASE_URL='postgresql://USER:PASSWORD@HOST:5432/DATABASE'
python scripts/load_movielens.py
python scripts/migrate_legacy.py
python bot.py
```

Start `python bot.py` from the repository root. Details of the role and the policies are in [docs/security.md](docs/security.md).

## Commands

Prefix `!!`. Register before rating or recommending. A display name is what counts as registered. `!!ping` does not register you.

| Command | What it does |
| --- | --- |
| `!!add_user` | Stores your Discord id and display name. |
| `!!add_rating <title> <score>` | Score from 0.5 to 5.0, stored to one decimal. 4.25 is stored as 4.3. A second score for the same movie replaces the row. 8 and 9 are rejected. |
| `!!recommend <words>` | Requires registration. OpenAI names a title, fuzzy match picks a MovieLens movie, SVD writes `recommendations.model = svd` and the predicted score. |
| `!!trailer <title>` | YouTube search for that title. |
| `!!chat <words>` | Gemini. Use quotes when the words must stay one argument. |

The catalog is movies from 1997–1998 and earlier. A title that is not in MovieLens comes back as no match, or as a different close title. The commands do not read actors, directors, or mood.

Other cogs are still loaded: `fun` (`randomfact`, `coinflip`, `rps`, and the converters), `general` (`help`, `ping`, `bitcoin`, and the info commands), `moderation` (`kick`, `ban`, `warning`, `purge`, `archive`), and `owner`. `warning` still uses SQLite. `blacklist` calls methods that are not defined, so those commands raise `AttributeError` if they run. `!!archive` writes a channel log file, uploads it, and deletes the file.

## Metrics

```bash
python -m scripts.metrics_report \
  --start 2026-12-01T00:00:00-05:00 \
  --end 2026-12-02T00:00:00-05:00
```

The script reads Postgres and prints Discord accounts that ran a command in that range, separately from MovieLens baseline users. Command latency uses `latency_ms`. Model-call latency uses `llm_latency_ms` only. A missing value is printed as not available. Pass `--coverage-xml` with a coverage artifact to print that file's line rate.

When `DATABASE_URL` is set, the bot inserts a `heartbeats` row at startup and every 300 seconds. Uptime is not printed until at least two of those rows exist. `HEALTH_PORT` serves `GET /health` on `127.0.0.1` only. No external monitor is configured.

## Tests and CI

```bash
ruff check .
ruff format --check .
python -m pytest --cov-fail-under=80
```

Pytest needs local Postgres reachable as `sudo -u postgres`. It creates a database, applies [supabase/migrations/0001_init.sql](supabase/migrations/0001_init.sql), and drops the database and the login role. It does not open a hosted database, and it does not call OpenAI, Gemini, YouTube, or the GroupLens download.

[.github/workflows/ci.yml](.github/workflows/ci.yml) runs on push and pull request: gitleaks 8.28.0, Ruff, the migration on a Postgres 16 service container, and pytest with the same 80% gate. The coverage XML is uploaded as the `coverage` artifact. The container password is `postgres` and is only for that job.
