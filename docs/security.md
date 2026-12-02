# Database access

The bot is a trusted backend. It talks to Postgres as the `recommender_bot` role created in `supabase/migrations/0001_init.sql`. That role can read and write the recommender tables. Row Level Security does not separate one Discord user from another inside that role, because one process handles every server.

## What must stay on the server

Supabase `service_role` bypasses Row Level Security. A browser, a mobile app, or a committed `.env` must not hold it. If the bot uses `service_role`, the policies in the migration do nothing for that connection.

Prefer a login that is a member of `recommender_bot` and does not have `BYPASSRLS`. Put that connection string in `DATABASE_URL` on the machine that runs `bot.py`. The migration creates `recommender_bot` as `NOLOGIN` so it does not contain a password. Create the login user in the Supabase dashboard, grant it `recommender_bot`, and do not commit the password.

The running bot may use Supavisor's transaction pooler, port 6543. That mode gives each transaction a different backend session, so `db` turns off asyncpg's prepared-statement cache for that port. A cached statement name from one session is missing on the next, and Postgres reports that the prepared statement does not exist. Migrations stay on the direct host, port 5432. `db.assert_direct_database_url` rejects a 6543 URL instead of guessing the direct hostname. `scripts/load_movielens.py` and `scripts/migrate_legacy.py` call that check, so a bulk load cannot go through the pooler.

`SUPABASE_KEY` in `.env.example` is unused. When something needs it, use the anon key only in a future dashboard, and keep `service_role` on the server.

## What the policies do

RLS is enabled on every table in the migration.

| Role | Access |
| --- | --- |
| `recommender_bot` | All rows in the recommender tables. Granted `SELECT`, `INSERT`, and `UPDATE` only. |
| `authenticated` | Created only when both `auth.uid()` and the `authenticated` role already exist (they do on Supabase). A signed-in dashboard user can read their own `users`, `ratings`, `recommendations`, `interaction_logs`, `notifications`, and `legacy_discord_ratings` rows, and can read every movie. They are not granted writes. `movielens_ratings` is not granted. |
| `anon` and `PUBLIC` | No grants and no policies. RLS denies them. |

`authenticated` matches `auth.uid()` to `users.auth_user_id`. Nothing fills that column yet. Until a dashboard links a Supabase Auth user to a Discord account, those policies return no personal rows.

`movielens_ratings` has no `authenticated` policy. Those rows are the GroupLens research set, not Discord users. The MovieLens 100K terms in `ml-100k/README` restrict redistribution, so the table is not opened through the anon or authenticated API.

## What is not stored

`interaction_logs.command` is the command name (`recommend`, `chat`, `ping`). It is not the text the person typed. Prompts sent to OpenAI or Gemini, trailer queries, and API keys are not columns.

`interaction_logs.user_id` is required. The command hook inserts the Discord account into `users` before it writes a log row, and it does not fill `display_name`. `!!add_user` and the legacy load are what set `display_name`. A null display name is an account that has run a command and is not registered for recommendations. People who only ran `ping` will be Discord users in `users`. The 943 MovieLens ids stay in `movielens_ratings.movielens_user_id` and are not Discord users.

`latency_ms` is `time.perf_counter()` around the handler. `error_code` is the exception class name. `llm_provider` is set only after an OpenAI or Gemini call is allowed to start. A rate-limited row has an empty provider. The qualified command name is stored (`warning add`), not the text the person typed.

The per-person and per-server buckets for `!!recommend` and `!!chat` stay in process memory. They are not a table, and they are not shared with a second process. The optional daily cap reads `tokens_in` and `tokens_out` only. It does not read the prompt.

`heartbeats` stores the time the process wrote a row. It has no user, command, or secret. `GET /health` listens on `127.0.0.1` only when `HEALTH_PORT` is set, and the body is `{"status":"ok"}`. It is not a public URL.

The test suite creates and drops its own local database. It does not open a hosted URL, and it does not call OpenAI, Gemini, YouTube, or the GroupLens download. GitHub Actions uses a `postgres:16` container whose password is `postgres` inside that job only. No project secret is stored in the workflow.

## Ratings that do not belong in one table

`ratings.rating` must be between 0.5 and 5.0, and `source` is only `discord`. That check rejects the four committed timestamp-`0` ratings (8.0, 9.0, 8.0, 8.0). Those rows go in `legacy_discord_ratings`, which accepts only values above 5.0, and they keep the MovieLens user id the old script wrote (`1`) instead of being merged into GroupLens user 1's baseline.

`movielens_ratings.rating` must be between 1.0 and 5.0, which is the scale in `ml-100k/README`.

`recommendations.model` is `openai`, `gemini`, or `svd`. Those are the three implementations in the repo: the Assistants call, `gemini-1.5-flash`, and Surprise `SVD`. `score` is nullable because only SVD currently returns a number.

`notifications` is unused. No command creates one.

SQLite `warns` is not in this schema. The blacklist methods called from `cogs/owner.py` still have no table.
