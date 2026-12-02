-- Heartbeats and a separate timer for the model call.
-- Apply on port 5432 after 0001_init.sql. Safe to run once on an existing database.

begin;

alter table public.interaction_logs
  add column llm_latency_ms integer;

alter table public.interaction_logs
  add constraint interaction_logs_llm_latency_check
  check (llm_latency_ms is null or llm_latency_ms >= 0);

comment on column public.interaction_logs.llm_latency_ms is
  'Milliseconds around the OpenAI or Gemini HTTP call. Null when that call did not start. latency_ms remains the whole command.';

create table public.heartbeats (
  id uuid primary key default gen_random_uuid(),
  created_at timestamptz not null default now()
);

create index heartbeats_created_at_idx on public.heartbeats (created_at);

comment on table public.heartbeats is
  'One row each time the bot process is alive. No user id, command, or secret.';

grant select, insert, update on public.heartbeats to recommender_bot;
revoke all on table public.heartbeats from public;
alter table public.heartbeats enable row level security;

create policy heartbeats_bot_all
  on public.heartbeats
  for all
  to recommender_bot
  using (true)
  with check (true);

commit;
