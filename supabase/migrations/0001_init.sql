-- Initial schema for the Discord movie recommender.
--
-- MovieLens 100K baseline ratings live in movielens_ratings, keyed by the
-- GroupLens user id. They are not rows in users, so Discord user counts stay
-- limited to real accounts.
--
-- The four timestamp-0 ratings appended by an older script (values 8.0 and
-- 9.0, stored under MovieLens user id 1) do not fit ratings' 0.5–5.0 check.
-- They belong in legacy_discord_ratings. Line 100000 of ml-100k/u.data is
-- malformed and is not represented here; repair it from a fresh GroupLens
-- copy before loading the baseline.
--
-- This file is written for Postgres 16 and for Supabase. Dashboard policies
-- that call auth.uid() are created only when that function already exists.

begin;

create extension if not exists pgcrypto;

do $$
begin
  if not exists (select 1 from pg_roles where rolname = 'recommender_bot') then
    create role recommender_bot nologin nobypassrls;
  end if;
end
$$;

create table public.users (
  id uuid primary key default gen_random_uuid(),
  discord_user_id text not null unique,
  display_name text,
  -- Set later if a Supabase Auth user is linked to this Discord account.
  auth_user_id uuid unique,
  created_at timestamptz not null default now(),
  last_seen_at timestamptz
);

create table public.movies (
  movie_id integer primary key,
  title text not null,
  year integer,
  genres text[] not null default '{}',
  -- u.item column "IMDb URL". This dataset has no TMDB id.
  imdb_url text
);

create table public.movielens_ratings (
  movielens_user_id integer not null,
  movie_id integer not null references public.movies (movie_id),
  rating numeric(2, 1) not null,
  rated_at timestamptz not null,
  primary key (movielens_user_id, movie_id),
  constraint movielens_ratings_rating_check
    check (rating >= 1.0 and rating <= 5.0)
);

create table public.ratings (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references public.users (id) on delete cascade,
  movie_id integer not null references public.movies (movie_id),
  rating numeric(2, 1) not null,
  source text not null default 'discord',
  created_at timestamptz not null default now(),
  unique (user_id, movie_id),
  constraint ratings_rating_check
    check (rating >= 0.5 and rating <= 5.0),
  constraint ratings_source_check
    check (source = 'discord')
);

create table public.legacy_discord_ratings (
  id uuid primary key default gen_random_uuid(),
  discord_user_id text not null,
  -- The MovieLens user id the older script wrote. For the committed rows this is 1.
  movielens_user_id integer not null,
  movie_id integer not null references public.movies (movie_id),
  rating numeric(2, 1) not null,
  source_timestamp integer not null,
  created_at timestamptz not null default now(),
  constraint legacy_discord_ratings_rating_check
    check (rating > 5.0 and rating <= 9.9)
);

create table public.recommendations (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references public.users (id) on delete cascade,
  movie_id integer not null references public.movies (movie_id),
  -- SVD writes prediction.est. The OpenAI and Gemini commands return text, not a number.
  score numeric,
  model text not null,
  prompt_version text,
  created_at timestamptz not null default now(),
  constraint recommendations_model_check
    check (model in ('openai', 'gemini', 'svd'))
);

create table public.interaction_logs (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references public.users (id) on delete cascade,
  -- Command name only (recommend, chat, ping). Not the user's message.
  command text not null,
  guild_id text,
  channel_id text,
  latency_ms integer,
  status text not null,
  error_code text,
  llm_provider text,
  tokens_in integer,
  tokens_out integer,
  created_at timestamptz not null default now(),
  constraint interaction_logs_status_check
    check (status in ('ok', 'error', 'rate_limited')),
  constraint interaction_logs_llm_provider_check
    check (llm_provider is null or llm_provider in ('openai', 'gemini')),
  constraint interaction_logs_latency_check
    check (latency_ms is null or latency_ms >= 0),
  constraint interaction_logs_tokens_check
    check (
      (tokens_in is null or tokens_in >= 0)
      and (tokens_out is null or tokens_out >= 0)
    )
);

create table public.notifications (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references public.users (id) on delete cascade,
  type text not null,
  payload jsonb not null default '{}'::jsonb,
  scheduled_for timestamptz,
  sent_at timestamptz,
  -- No command writes this table yet, so status is unconstrained text.
  status text not null,
  created_at timestamptz not null default now()
);

-- unique (user_id, movie_id) already indexes ratings.user_id
create index ratings_movie_id_idx on public.ratings (movie_id);
create index movielens_ratings_movie_id_idx on public.movielens_ratings (movie_id);
create index legacy_discord_ratings_discord_user_id_idx
  on public.legacy_discord_ratings (discord_user_id);
create index legacy_discord_ratings_movie_id_idx
  on public.legacy_discord_ratings (movie_id);
create index recommendations_user_id_idx on public.recommendations (user_id);
create index recommendations_movie_id_idx on public.recommendations (movie_id);
create index interaction_logs_user_id_idx on public.interaction_logs (user_id);
create index interaction_logs_created_at_idx on public.interaction_logs (created_at);
create index notifications_user_id_idx on public.notifications (user_id);

comment on table public.movielens_ratings is
  'GroupLens MovieLens 100K baseline. movielens_user_id is not a Discord user.';
comment on column public.interaction_logs.command is
  'Command name only. Do not store message text, prompts, or secrets.';
comment on column public.recommendations.score is
  'Filled for model svd from Surprise SVD.est. Null for openai and gemini until those calls return a number.';

grant usage on schema public to recommender_bot;

grant select, insert, update on public.users to recommender_bot;
grant select, insert, update on public.movies to recommender_bot;
grant select, insert, update on public.movielens_ratings to recommender_bot;
grant select, insert, update on public.ratings to recommender_bot;
grant select, insert, update on public.legacy_discord_ratings to recommender_bot;
grant select, insert, update on public.recommendations to recommender_bot;
grant select, insert, update on public.interaction_logs to recommender_bot;
grant select, insert, update on public.notifications to recommender_bot;

revoke all on table
  public.users,
  public.movies,
  public.movielens_ratings,
  public.ratings,
  public.legacy_discord_ratings,
  public.recommendations,
  public.interaction_logs,
  public.notifications
from public;

alter table public.users enable row level security;
alter table public.movies enable row level security;
alter table public.movielens_ratings enable row level security;
alter table public.ratings enable row level security;
alter table public.legacy_discord_ratings enable row level security;
alter table public.recommendations enable row level security;
alter table public.interaction_logs enable row level security;
alter table public.notifications enable row level security;

-- The bot process is trusted. It may read and write every row. Isolation
-- between Discord users is not enforced inside this role; do not use it from
-- a browser. service_role bypasses these policies entirely.
do $$
declare
  table_name text;
begin
  foreach table_name in array array[
    'users',
    'movies',
    'movielens_ratings',
    'ratings',
    'legacy_discord_ratings',
    'recommendations',
    'interaction_logs',
    'notifications'
  ]
  loop
    execute format(
      'create policy %I on public.%I for all to recommender_bot using (true) with check (true)',
      table_name || '_bot_all',
      table_name
    );
  end loop;
end
$$;

-- Supabase Auth policies. Skipped on a plain Postgres that has no auth.uid().
do $$
begin
  if to_regprocedure('auth.uid()') is null
     or not exists (select 1 from pg_roles where rolname = 'authenticated') then
    raise notice 'auth.uid() or role authenticated is absent; dashboard policies were not created';
    return;
  end if;

  grant select on
    public.users,
    public.movies,
    public.ratings,
    public.legacy_discord_ratings,
    public.recommendations,
    public.interaction_logs,
    public.notifications
  to authenticated;

  if to_regclass('auth.users') is not null then
    alter table public.users
      add constraint users_auth_user_id_fkey
      foreign key (auth_user_id) references auth.users (id) on delete set null;
  end if;

  execute $policy$
    create policy users_select_own on public.users
      for select to authenticated
      using (auth_user_id = auth.uid())
  $policy$;

  execute $policy$
    create policy movies_select_authenticated on public.movies
      for select to authenticated
      using (true)
  $policy$;

  execute $policy$
    create policy ratings_select_own on public.ratings
      for select to authenticated
      using (
        user_id in (
          select id from public.users where auth_user_id = auth.uid()
        )
      )
  $policy$;

  execute $policy$
    create policy recommendations_select_own on public.recommendations
      for select to authenticated
      using (
        user_id in (
          select id from public.users where auth_user_id = auth.uid()
        )
      )
  $policy$;

  execute $policy$
    create policy interaction_logs_select_own on public.interaction_logs
      for select to authenticated
      using (
        user_id in (
          select id from public.users where auth_user_id = auth.uid()
        )
      )
  $policy$;

  execute $policy$
    create policy notifications_select_own on public.notifications
      for select to authenticated
      using (
        user_id in (
          select id from public.users where auth_user_id = auth.uid()
        )
      )
  $policy$;

  execute $policy$
    create policy legacy_discord_ratings_select_own on public.legacy_discord_ratings
      for select to authenticated
      using (
        discord_user_id in (
          select discord_user_id from public.users where auth_user_id = auth.uid()
        )
      )
  $policy$;
end
$$;

commit;
