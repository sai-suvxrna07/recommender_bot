# Current State Audit (`recommender_bot`)

Date: 2026-12-01  
Branch baseline: `main` (`b5fec38`)  
Scope: Step 0 read-only inspection prior to migrating `recommender_bot` to Supabase Postgres + RLS.

---

## 1. Repository Map & Runtime Architecture

The repository is built on [Krypton's Python-Discord-Bot-Template](https://github.com/kkrypt0nn/Python-Discord-Bot-Template) (v6.1.0), extended with one custom cog (`cogs/recommend.py`) and a few extra commands in `cogs/fun.py` and `cogs/general.py`.

### Entry Point & Startup Flow
- **Entry point**: `bot.py` (`python bot.py`).
- **Bootstrap** (`bot.py:24-28`, `bot.py:294-297`):
  1. Reads `config.json` at import time (`prefix: "!!"`, `invite_link`).
  2. Enables `discord.Intents.default()` plus the privileged `intents.message_content = True`.
  3. Sets up a `discord_bot` logger writing to stdout and overwriting `discord.log` (`mode="w"`) on every run.
  4. Calls `load_dotenv()` and `bot.run(os.getenv("DISCORD_TOKEN"))`.
- **`DiscordBot.setup_hook()`** (`bot.py:185-204`):
  1. Runs `init_db()` — executes `database/schema.sql` against `database/database.db` via `aiosqlite`.
  2. Runs `load_cogs()` — auto-loads every `*.py` file in `cogs/`: `fun`, `general`, `moderation`, `owner`, `recommend`.
  3. Starts `status_task` (1-minute background loop cycling bot presence text).
  4. Opens a persistent `aiosqlite.Connection` wrapped in `DatabaseManager` (`database/__init__.py`) and attaches it to `self.database`. This connection is never explicitly closed on shutdown.

### Discord Library & Dependency Drift
| Source | Discord Library | Python | Notes |
|---|---|---|---|
| `requirements.txt` | `discord-py==2.3.2` | unspecified | Missing `requests`, `google-generativeai`; `numpy` not pinned `<2` |
| `environment.yaml` | `discord-py==2.3.2` | `3.12.0` | Conda env named `discord_bot` (README says `recommender_discord_bot`); also missing `requests` and `google-generativeai` |
| Last recorded run (`discord.log`, 2026-04-06) | `discord.py 2.5.2` | `3.12.9` (macOS/Darwin) | `cogs.recommend` **failed to load** with `ImportError: numpy.core.multiarray failed to import` (NumPy 2.x vs. `scikit-surprise==1.1.3` / `pandas==2.1.4` ABI mismatch) |

### External API Call Sites
1. **OpenAI API** (`openai==1.14.2`, synchronous `OpenAI` client)
   - **Env vars**: `OPEN_AI_TOKEN`, `OPEN_AI_ASSISTANT_ID` (`cogs/recommend.py:15-16`).
   - **Client creation**: Instantiated at module import (`cogs/recommend.py:19-21`) and re-instantiated on every command (`cogs/recommend.py:150-152`).
   - **Where called**: Only in `!!recommend` / `/recommend` (`cogs/recommend.py:141-207`).
   - **What it actually does**: Uses the legacy Assistants Beta API (`client.beta.threads.create`, `runs.create`, polling `messages.list` up to 30 seconds in `wait_for_response`). Per the README assistant prompt (`gpt-4-turbo-preview`), the assistant extracts a single movie title from the user's message. That title is fuzzy-matched (`fuzzywuzzy.process.extractOne`, cutoff `80`) against the 1,682 MovieLens 100K titles, and `surprise.SVD.predict(user_id, movie_id)` returns a single predicted star rating for that movie. It does **not** rank or recommend unseen movies.
   - **Issues**: Synchronous SDK calls block the `asyncio` event loop; `wait_for_response` checks `len(messages.data) > 1` without checking `run.status == "completed"`; every call creates a new throwaway thread that is never persisted or deleted.

2. **Google Gemini API** (`google.generativeai`, not declared in `requirements.txt` or `environment.yaml`)
   - **Env var**: `GENAI_API_KEY` (`cogs/recommend.py:256-257`).
   - **Actually called today?** **Yes**, in `!!chat` / `/chat` (`cogs/recommend.py:251-278`).
   - **What it actually does**: Configures `google.generativeai`, creates a `gemini-1.5-flash` `GenerativeModel`, starts an empty chat (`model.start_chat(history=[])`), sends `user_input` synchronously (`chat_session.send_message`), and posts `response.text` directly to Discord.
   - **Issues**:
     - Completely disconnected from MovieLens, `SVD`, and user ratings (no system prompt, no user preferences, no catalog grounding, no multi-turn memory).
     - **Prints `GENAI_API_KEY` to stdout** on every invocation (`cogs/recommend.py:257`).
     - Synchronous call blocks the event loop; `max_output_tokens=8192` with no check for Discord's 2,000-character message limit.
     - Both `google-generativeai` (SDK) and `gemini-1.5-flash` (model) are deprecated/superseded by `google-genai` and newer Gemini models.

3. **YouTube Data API v3** (`requests`, not declared in `requirements.txt` or `environment.yaml`)
   - **Env var**: `YOUTUBE_API_KEY` (`cogs/recommend.py:17`).
   - **Where called**: `!!trailer` / `/trailer` (`cogs/recommend.py:213-249`) — fuzzy-matches input against MovieLens 100K titles (cutoff `70`) and queries `https://www.googleapis.com/youtube/v3/search` synchronously (no timeout).

4. **Template Third-Party APIs** (from Krypton template)
   - `cogs/fun.py:111`: `https://uselessfacts.jsph.pl/random.json?language=en` (`!!randomfact`, async `aiohttp`).
   - `cogs/general.py:264`: `https://api.coindesk.com/v1/bpi/currentprice/BTC.json` (`!!bitcoin`, async `aiohttp`).

### MovieLens Dataset
- **Variant**: **MovieLens 100K (`ml-100k`)** — 943 baseline users, 1,682 movies (1998 and earlier; collected Sep 1997–Apr 1998), 100,000 baseline integer ratings (1–5).
- **Files in repo**: All 23 files from `ml-100k/` are committed directly to git (`16,101,004` bytes / `15.36 MB`), including unused CV splits (`u1..u5`, `ua`, `ub`) and Perl/shell helper scripts.
  - **License note**: `ml-100k/README` states *"The user may not redistribute the data without separate permission."* Redistributing the dataset in a public GitHub repository violates that term; a download/seed script should fetch it on demand instead of committing raw files.
- **How it is loaded**: `Recommend.__init__` (`cogs/recommend.py:25-40`) reads `ml-100k/u.user`, `ml-100k/u.item`, and `ml-100k/u.data` synchronously via relative paths (requires running from repo root), then fits `surprise.SVD()` on the full dataset at startup and **reloads `u.data` + retrains `SVD` synchronously on every `!!add_rating` call**.

---

## 2. Current State & Storage Inventory

| Storage Location | Type / Format | What It Holds | Read Call Sites | Write Call Sites | Size / Row Count | Known Issues |
|---|---|---|---|---|---|---|
| `ml-100k/u.user` | Pipe-delimited flat file (`\|`) | 943 MovieLens baseline users (5 cols: `user_id\|age\|gender\|occupation\|zip`) + 1 appended Discord user (6 cols) | `Recommend.load_users()` (`cogs/recommend.py:43-53`) | `Recommend.add_user()` (`cogs/recommend.py:86-87`, append) | 22,675 bytes; 944 lines (943 ML + 1 Discord) | **ID collision & column shift**: `load_users()` reads 6 column names over 5-col rows, putting MovieLens zip codes into `discord_username`. `add_user()` computes `max(discord_ids)+1`, assigning Discord user `xotic0666` `user_id = 1` — colliding with MovieLens baseline user `1`. |
| `ml-100k/u.data` | Tab-delimited flat file (`\t`) | 100,000 MovieLens baseline ratings (`user\titem\trating\ttimestamp`) + 5 ratings appended by `add_rating` | `Recommend.load_data()` (`cogs/recommend.py:62-64`) | `Recommend.add_rating()` (`cogs/recommend.py:109-110`, append) | 1,979,234 bytes; 100,004 lines | **File corruption & bad data**: Missing trailing newline fused the first bot rating onto line 100,000 (`12\t203\t3\t8799595831\t64\t8.0\t0`). All 5 bot ratings belong to colliding `user_id = 1`, use out-of-range values (`8.0`, `9.0` on a 1–5 scale), and contain duplicates (`movie_id = 64` rated 3×). |
| `ml-100k/u.item` | Pipe-delimited flat file (`\|`, ISO-8859-1) | 1,682 movies (`movie_id`, `title`, release dates, IMDb URL, 19 genre flags) | `Recommend.load_movie_titles()` (`cogs/recommend.py:56-59`, cols 0–1 only) | None (read-only) | 236,344 bytes; 1,682 lines | Titles/movies end in 1998; release year, IMDb URL, and genres are ignored. |
| `Recommend` cog memory (`cogs/recommend.py`) | Python `dict`s + Surprise `Dataset` / `SVD` | `user_id_mapping`, `username_mapping`, `movie_titles`, `data`, `algo` | `cogs/recommend.py` (`add_user`, `add_rating`, `recommend`, `trailer`) | `__init__`, `add_user`, `add_rating`, `retrain_model` | ~1,682 titles, ~944 username keys (943 polluted zip codes + 1 Discord username), trained SVD in RAM | Lookups key off mutable `discord_username` instead of immutable `discord_user_id`; lost on restart and rebuilt from flat files. |
| `database/database.db` | SQLite (`aiosqlite`) | Single table `warns(id, user_id, server_id, moderator_id, reason, created_at)` from `database/schema.sql` | `DatabaseManager.get_warnings()` (`cogs/moderation.py:263`) | `add_warn()`, `remove_warn()` (`cogs/moderation.py:202,243`) | 8,192 bytes; **0 rows** | Unused by recommender; committed binary DB in git; `cogs/owner.py` calls 4 nonexistent `blacklist` methods on `DatabaseManager`. |
| `config.json` | JSON | `prefix` (`"!!"`), `invite_link` (contains public app `client_id=1264848439657762846`) | `bot.py:27`, `cogs/general.py:76,116,180` | None | 159 bytes | Static config; committed directly. |
| `discord.log` | Plain text log | Startup metadata, cog load errors, successful command executions | None (manual inspection) | `bot.py:114` (`FileHandler(..., mode="w")`) | 1,797 bytes; 16 lines | Overwritten on every startup; committed to git; contains 1 test session (5 commands by 1 user). |
| OpenAI Assistant Threads | Remote OpenAI state | Single-message user prompts for `!!recommend` | `Recommend.wait_for_response()` (`cogs/recommend.py:204`) | `client.beta.threads.create()` (`cogs/recommend.py:155`) | Unbounded ephemeral threads on OpenAI account | Created per command, never stored, reused, or deleted. |
| `{channel_id}.log` (temp) | Temporary text file | Channel message archive for `!!archive` | `cogs/moderation.py:369` | `cogs/moderation.py:351` (deleted on line 371) | Ephemeral | Created in CWD and unlinked after upload. |

---

## 3. Git History & Secrets Scan

### Method
- Git history has **4 commits** (`046d252`, `f910e89`, `c1d4a1d`, `b5fec38`), all on `main`, authored on 2026-04-06. No other branches or tags exist.
- Ran **`gitleaks detect --source . --redact --verbose`** (gitleaks `v8.24.2`): scanned 4 commits (~16.21 MB) — **0 leaks found**.
- Ran a full-history regex scan across `git log --all -p` for OpenAI (`sk-`), Google/Gemini (`AIza`), Discord bot tokens, GitHub PATs, AWS keys, OpenAI Assistant IDs (`asst_`), JWTs, and generic `api_key`/`token`/`secret`/`password` patterns — **0 real secret values committed**.
- Inspected all 6 committed Python bytecode files (`cogs/__pycache__/*.pyc`, `database/__pycache__/__init__.pyc`) and raw strings inside `database/database.db` — **0 secrets embedded**.

### Keys Requiring Rotation
- **From git history**: **None.** No Discord token, OpenAI key, Gemini key, YouTube key, or Assistant ID was committed to git.
- **Precautionary note on `GENAI_API_KEY`**: `cogs/recommend.py:257` runs `print("GENAI_API_KEY:", os.getenv("GENAI_API_KEY"))` whenever `!!chat` is called. If terminal output from running `!!chat` was ever pasted into logs, screenshots, or shared terminals, rotate `GENAI_API_KEY` in Google AI Studio.

### Hygiene & Security Findings to Address
1. **Critical RCE in `cogs/fun.py:182`**: `!!calculator` runs `eval(formatted_string)` directly on arbitrary Discord user input. Any user in any server with the bot can execute arbitrary Python (e.g., dumping `os.environ` to exfiltrate `DISCORD_TOKEN`, LLM keys, and `DATABASE_URL`). Must be removed or replaced with a safe AST/numeric parser before hosting the bot anywhere.
2. **Runtime secret logging**: Remove `print("GENAI_API_KEY:", ...)` in `cogs/recommend.py:257`.
3. **Missing `.gitignore` and `.env.example`**: Neither file exists. Committed build/runtime artifacts include `__pycache__/*.pyc` (which expose local Windows paths `C:\Users\perso\Documents\AI-Course\...`), `database/database.db`, and `discord.log`.
4. **Env var naming mismatches**:
   - Code reads: `DISCORD_TOKEN`, `OPEN_AI_TOKEN`, `OPEN_AI_ASSISTANT_ID`, `YOUTUBE_API_KEY`, `GENAI_API_KEY`.
   - `README.md` says: `TOKEN` (for Discord) and instructs users to hardcode OpenAI credentials into `recommend.py`.
   - Step 1 will standardize on `DISCORD_TOKEN`, `OPENAI_API_KEY`, `OPENAI_ASSISTANT_ID` (if kept), `GEMINI_API_KEY`, `YOUTUBE_API_KEY`, `DATABASE_URL`, etc., with fail-fast validation.

---

## 4. Honest User Counting

### What Existing Repo Data Actually Supports Today
- **Registered Discord users (`ml-100k/u.user`)**: **1** (`xotic0666`, Discord ID `766710156926386178`).
- **Distinct Discord users who ran commands (`discord.log`)**: **1** (same user, 5 template commands during a 5-minute run on 2026-04-06; `cogs.recommend` did not load during that run).
- **Appended Discord ratings (`ml-100k/u.data`)**: **5** ratings across 3 movies (`The Shawshank Redemption`, `Army of Darkness`, `The Great Escape`), all attributed to colliding `user_id = 1` with out-of-range scores (`8.0` / `9.0`).
- **MovieLens baseline users (`ml-100k/u.user`)**: **943** historical GroupLens subjects from 1997–1998. These are training baseline rows and **must never be counted as bot users**.
- **Guild member count (`guild.member_count`)**: Counts everyone in a Discord server whether or not they ever touched the bot — **not** an honest user count.

### How to Count Users Honestly After Migration
- Keep MovieLens baseline ratings completely separate from Discord users (dedicated `movielens_ratings` table or `source = 'movielens'` vs. `'discord'`).
- Count **active users** as `COUNT(DISTINCT user_id)` in `interaction_logs` over an explicit date range (users who invoked ≥ 1 command).
- Separately report **registered users** (`COUNT(*)` in `users`, keyed by `discord_user_id`).
- Because `discord.log` is overwritten on every restart and nothing else logged commands, historical usage starts from zero once the upgraded bot is deployed.

---

## 5. Additional Bugs & Technical Debt Discovered

| Location | Issue |
|---|---|
| `cogs/recommend.py:102` | `print(closest_match[0])` runs **before** `if not closest_match:`, crashing `!!add_rating` with `TypeError` when no movie matches. |
| `cogs/recommend.py:79-85` | `add_user` collides with MovieLens user ID `1` and writes a 6-column row into a 5-column file without age. |
| `cogs/recommend.py:109-114` | `add_rating` does not validate rating bounds (1–5), does not ensure a leading newline, allows duplicates, and synchronously retrains `SVD` on every write. |
| `cogs/recommend.py:150-278` | Sync OpenAI, YouTube (`requests`), and Gemini calls block the Discord `asyncio` event loop and lack timeouts. |
| `cogs/general.py:284` | `!!hello` calls `datetime.now().hour` after `import datetime` (module, not class) → `AttributeError`. |
| `cogs/owner.py:248-319` | `blacklist show/add/remove` call 4 methods (`get_blacklisted_users`, `is_blacklisted`, `add_user_to_blacklist`, `remove_user_from_blacklist`) that do not exist on `DatabaseManager` (and no `blacklist` table exists). |
| `cogs/fun.py:182` | `!!calculator` calls `eval()` on unsanitized user input (RCE). |
| `bot.py:199` | Persistent `aiosqlite` connection is never closed cleanly on shutdown. |

---

## 6. Questions to Confirm Before Step 1

1. **Database target**: Confirm **Supabase Postgres + RLS** (primary plan) vs. plain Postgres + SQLAlchemy + Alembic. Do you already have a Supabase project created, or should we develop against local Postgres/Docker first?
2. **Scope of template cogs**: Keep the Krypton template cogs (`fun`, `general`, `moderation`, `owner` — fixing `!!calculator`'s `eval()` RCE, `!!hello`, and either migrating `warns` or dropping unused moderation/blacklist commands), or trim the bot down to the recommender + essential utility/owner commands?
3. **LLM / SDK modernization**: OpenAI Assistants Beta (`client.beta.threads`) and `google-generativeai` / `gemini-1.5-flash` are deprecated. Should we keep the existing calls untouched until Step 5 (DB swap only), or modernize OpenAI (Responses/Chat Completions with structured outputs) and Gemini (`google-genai` + current Flash model) during Step 5? Also, should `YOUTUBE_API_KEY` (`!!trailer`) be optional at startup?
4. **Recommender functionality & catalog**: Today `!!recommend` only predicts a star rating for one user-named movie from a 1998 dataset (`ml-100k`), and `!!chat` has no user/catalog context. Do you want to keep that exact behavior for the migration, or upgrade it (e.g., Top-N unseen recommendations + passing user rating history to Gemini, and/or moving from `ml-100k` to `ml-latest-small` via a download script instead of redistributing MovieLens files in git)?
5. **Hosting for Step 10 metrics**: Where do you plan to run the bot (e.g., Render/Fly/Railway/Oracle free tier/local) and do you have a Discord server with real users to collect genuine latency, active-user, and uptime metrics?
