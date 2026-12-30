#!/usr/bin/env bash
# bootstrap.sh — one-shot setup of the sophia user-drives database.
#
# Runs on the PRODUCTION host (the database must not live on a dev machine):
# needs docker + a running YugabyteDB container (see docker-compose.yml).
# Idempotent: safe to re-run; schema.sql re-applies cleanly.
#
#   SOPHIA_DB_APP_PASSWORD=... SOPHIA_DB_OWNER_PASSWORD=... ./bootstrap.sh
#
# Env overrides:
#   YB_CONTAINER   container name          (default: yugabyte-db)
#   SOPHIA_DB      database name           (default: sophia_drives)
#   YSQL_USER      superuser inside the container (default: yugabyte)
set -euo pipefail

C="${YB_CONTAINER:-yugabyte-db}"
DB="${SOPHIA_DB:-sophia_drives}"
YSQL_USER="${YSQL_USER:-yugabyte}"
: "${SOPHIA_DB_APP_PASSWORD:?set SOPHIA_DB_APP_PASSWORD (login role for apps)}"
: "${SOPHIA_DB_OWNER_PASSWORD:?set SOPHIA_DB_OWNER_PASSWORD (owner role for migrations)}"
HERE="$(cd "$(dirname "$0")" && pwd)"

q() { docker exec -i "$C" ysqlsh -h "$CB_IP" -U "$YSQL_USER" -v ON_ERROR_STOP=1 "$@"; }

echo "[db] waiting for YSQL in container $C ..."
# yugabyted binds postgres to the container's own address, not localhost —
# resolve the container IP once and use it for every ysqlsh call.
CB_IP=""
up=0
for _ in $(seq 1 120); do
  CB_IP=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' "$C" 2>/dev/null || true)
  if [ -n "$CB_IP" ] && docker exec -i "$C" ysqlsh -h "$CB_IP" -U "$YSQL_USER" -c 'select 1' >/dev/null 2>&1; then
    up=1
    break
  fi
  sleep 2
done
[ "$up" = 1 ] || { echo "[db] ysqlsh not answering after 240s" >&2; exit 1; }

echo "[db] roles"
q <<SQL
DO \$\$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'sophia_app') THEN
    CREATE ROLE sophia_app LOGIN PASSWORD '${SOPHIA_DB_APP_PASSWORD//\'/\'\'}';
  END IF;
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'sophia_owner') THEN
    CREATE ROLE sophia_owner LOGIN PASSWORD '${SOPHIA_DB_OWNER_PASSWORD//\'/\'\'}';
  END IF;
END
\$\$;
SQL

echo "[db] database $DB"
if ! q -Atc "SELECT 1 FROM pg_database WHERE datname = '$DB'" | grep -qx 1; then
  q -c "CREATE DATABASE \"$DB\" OWNER sophia_owner"
fi

echo "[db] schema"
docker exec -i "$C" ysqlsh -h "$CB_IP" -U "$YSQL_USER" -d "$DB" -v ON_ERROR_STOP=1 \
  < "$HERE/schema.sql"

echo "[db] ready"
echo "  DSN: postgresql://sophia_app:<app-password>@127.0.0.1:5433/$DB"
echo "  put it in .env as DATABASE_URL (apps connect as sophia_app; RLS applies)"