# `drive/db/` — the user-drives database (production)

The sandboxed user drives (each account's private production container and its
file index) get a durable database that lives **inside the production docker
environment**, on the production drive, maintained by us — it must never reside
on a dev machine.

## Choice: YugabyteDB

**YugabyteDB** (pinned image `yugabytedb/yugabyte:2026.1.3.3-b3`, Apache 2.0)
is the pick. Requirements were: genuinely open source, *built to scale*
(horizontal, not just vertical), self-hostable ("physical", ours to operate),
docker-deployable, and a good fit for owner-scoped, isolation-sensitive data.

| candidate | verdict |
|---|---|
| **YugabyteDB** | **chosen.** Apache 2.0; distributed SQL by design (Raft-replicated, linearizable, scale-out by adding nodes); PostgreSQL wire/SQL compatible — RLS, `inet`, JSONB, `psql`/`ysqlsh`, and the standard PG drivers for Rust (sqlx/tokio-postgres) and Python (psycopg/asyncpg) all work, so the harness/sandboxd integration needs no bespoke client, and a later move to plain PostgreSQL is a DSN change. |
| TiDB | runner-up, Apache 2.0, but MySQL dialect (weaker fit for RLS-style row isolation + this repo's PG-friendly stack) and a heavier multi-process footprint (PD/TiKV/TiDB). |
| ScyllaDB | AGPL, enormous scale, but wide-column CQL — awkward for relational ownership/quota/ACL queries. |
| CockroachDB | commonly suggested, but BUSL-licensed since v22.2 — not open source. |
| MongoDB / Redis / Elastic | SSPL / RSAL / AGPL+ — license alone disqualifies them under "opensource". |
| plain PostgreSQL | excellent, and the fallback if scale-out never materializes — but it is not *built* to scale (partitioning + replication are bolt-ons), which was the stated requirement. |

## What lives in it

Verified against `yugabytedb/yugabyte:2026.1.3.3-b3` (PostgreSQL 15.12-YB):
bootstrap, schema, ownership handoff, and the fail-closed RLS isolation
(no identity → zero rows; `sophia.username` set → only that user's rows;
cross-user inserts rejected). The container runs as container-root
(`user: root` in the compose file): this stack is rootless docker, so uid 0
in the container maps to the host user, not host root — and the data dir on
the production drive needs no `chown 10001:10001` dance. Revisit that choice
only if the DB port ever faces untrusted networks.

`schema.sql` (portable PG/YSQL DDL):

- `users` — durable mirror of `.env` accounts (`.env` remains the login
  source of truth until auth migrates onto the database).
- `drives` — one cloud drive per user: their `docker-<random>` production
  container, image, IP, quota, usage.
- `files` — queryable index of drive contents (bytes stay in the container).
- `drive_events` — append-only audit of upload/download/move/delete/quota.
- `sandboxes` — durable mirror of the sandbox registry (`state.json`).

**Isolation:** every owner-scoped table carries `owner`; applications announce
themselves with `SET sophia.username = '<name>'` and **fail-closed RLS policies**
expose exactly that user's rows (`NULLIF(current_setting(...), '')` → unset GUC
denies everything). Apps connect as `sophia_app` (DML only, no RLS bypass);
migrations run as `sophia_owner`/superuser. This is the database-side echo of
the container-level tenant isolation in `tools/sandboxd.py`.

## Deploy (production host)

```bash
# 1. data dir on the production drive, then:
SOPHIA_DB_DATA=/mnt/production-db docker compose up -d

# 2. roles + database + schema (idempotent, re-runnable):
SOPHIA_DB_APP_PASSWORD='…' SOPHIA_DB_OWNER_PASSWORD='…' ./bootstrap.sh

# 3. hand the DSN to the apps (empty = feature disabled):
#    .env → DATABASE_URL=postgresql://sophia_app:…@127.0.0.1:5433/sophia_drives
```

`bootstrap.sh` waits for YSQL, creates the two roles, the database, and
applies `schema.sql` (ownership handoff + grants included). Re-running it is
safe; schema changes ship as new `schema.sql` revisions or migration files.

## Ops

- **Backups:** `ysql_dump` on a schedule (data is also container bytes — the
  DB is the index/registry, not the only copy); snapshot the production-drive
  volume for point-in-time recovery.
- **Monitoring:** `yugabyted` UI on the container's port 15433 (not exposed by
  the compose file on purpose); `ysqlsh -c 'select * from pg_stat_activity'`.
- **Scale-out:** start a 3-node cluster (one `yugabyte-db` instance per host,
  joined via `yugabyted`); clients connect to any node — YSQL is
  linearizable everywhere, so no app changes. Hash-partition `files`/
  `drive_events` on `owner` when a single table grows past comfort:
  `create table files (…) partition by hash (owner);` is a drop-in evolution.
- **Security:** port 5433 stays loopback-bound (compose binds 127.0.0.1);
  reach it from other hosts via SSH tunnel or a firewalled network. Never put
  this database on the public interface.