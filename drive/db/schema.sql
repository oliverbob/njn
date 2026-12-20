-- ─────────────────────────────────────────────────────────────────────────────
-- sophia user-drives database — schema
--
-- Target: YugabyteDB (YSQL, PostgreSQL wire/SQL compatible). Portable to plain
-- PostgreSQL 14+ as well.
--
-- Roles (created by bootstrap.sh):
--   sophia_owner — object owner; migrations run as this (or superuser) role
--   sophia_app   — the role applications connect as: DML only, subject to RLS
--
-- Isolation model: every owner-scoped table carries an `owner` column equal to
-- the account name. Application sessions announce themselves with
--   SET sophia.username = '<username>';        (per connection, or SET LOCAL in a txn)
-- and the fail-closed RLS policies below expose exactly that user's rows.
-- Unset/empty GUC → NULLIF(...,'') → NULL → policy evaluates to NULL → deny.
-- Tools that legitimately see everything (admin dashboards) may also set
--   SET sophia.admin = 'on';
-- which only widens the `users` table policy, never the drive tables.
-- ─────────────────────────────────────────────────────────────────────────────

-- accounts (durable mirror of .env ACCOUNTS; .env stays the login source of
-- truth until auth is migrated onto this database)
create table if not exists users (
  id            text primary key,
  salt          text not null,
  password_hash text not null,
  is_admin      boolean not null default false,
  created_at    timestamptz not null default now()
);

-- one cloud drive per user, backed by their private production container
create table if not exists drives (
  owner       text primary key references users(id) on delete cascade,
  container   text not null,                 -- docker-<random>
  image       text not null default 'ubuntu:24.04',
  ip          inet,
  quota_bytes bigint not null default 10737418240,
  used_bytes  bigint not null default 0,
  created_at  timestamptz not null default now()
);

-- file index for drive contents (bytes live in the container; this is the
-- queryable metadata: listings, quotas, search, sync state)
create table if not exists files (
  owner      text not null references users(id) on delete cascade,
  path       text not null,
  is_dir     boolean not null default false,
  size_bytes bigint not null default 0,
  mtime      timestamptz,
  updated_at timestamptz not null default now(),
  primary key (owner, path)
);
create index if not exists files_owner_mtime_idx on files (owner, mtime desc nulls last);

-- append-only audit of drive operations
create table if not exists drive_events (
  id     bigserial primary key,
  owner  text not null references users(id) on delete cascade,
  action text not null,                     -- upload|download|move|copy|delete|quota|...
  path   text,
  at     timestamptz not null default now()
);
create index if not exists drive_events_owner_at_idx on drive_events (owner, at desc);

-- durable mirror of the sandbox registry (sandboxd state.json → rows)
create table if not exists sandboxes (
  name       text primary key,
  owner      text not null references users(id) on delete cascade,
  image    text not null,
  ip         inet,
  status     text not null default 'created',
  production boolean not null default false,
  created_at timestamptz not null default now()
);
create index if not exists sandboxes_owner_idx on sandboxes (owner);

-- ── isolation: fail-closed RLS on every owner-scoped table ──────────────────

alter table users       enable row level security;
alter table drives      enable row level security;
alter table files       enable row level security;
alter table drive_events enable row level security;
alter table sandboxes    enable row level security;

drop policy if exists users_self on users;
create policy users_self on users for all to sophia_app
  using (
    id = nullif(current_setting('sophia.username', true), '')
    or coalesce(nullif(current_setting('sophia.admin', true), ''), 'off') = 'on'
  )
  with check (
    id = nullif(current_setting('sophia.username', true), '')
  );

drop policy if exists drives_own on drives;
create policy drives_own on drives for all to sophia_app
  using (owner = nullif(current_setting('sophia.username', true), ''))
  with check (owner = nullif(current_setting('sophia.username', true), ''));

drop policy if exists files_own on files;
create policy files_own on files for all to sophia_app
  using (owner = nullif(current_setting('sophia.username', true), ''))
  with check (owner = nullif(current_setting('sophia.username', true), ''));

drop policy if exists events_own on drive_events;
create policy events_own on drive_events for all to sophia_app
  using (owner = nullif(current_setting('sophia.username', true), ''))
  with check (owner = nullif(current_setting('sophia.username', true), ''));

drop policy if exists sandboxes_own on sandboxes;
create policy sandboxes_own on sandboxes for all to sophia_app
  using (owner = nullif(current_setting('sophia.username', true), ''))
  with check (owner = nullif(current_setting('sophia.username', true), ''));

-- ── grants: app role gets DML only; owner keeps DDL ─────────────────────────

grant usage on schema public to sophia_app;
grant select, insert, update, delete on all tables in schema public to sophia_app;
grant usage, select on all sequences in schema public to sophia_app;

-- ownership handoff (bootstrap applies this file as a superuser)
alter table users        owner to sophia_owner;
alter table drives       owner to sophia_owner;
alter table files        owner to sophia_owner;
alter table drive_events owner to sophia_owner;
alter table sandboxes    owner to sophia_owner;
alter sequence drive_events_id_seq owner to sophia_owner;

-- future tables created by the owner role are app-visible by default
alter default privileges for role sophia_owner in schema public
  grant select, insert, update, delete on tables to sophia_app;
alter default privileges for role sophia_owner in schema public
  grant usage, select on sequences to sophia_app;