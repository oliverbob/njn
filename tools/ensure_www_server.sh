#!/bin/sh
# ensure_www_server.sh — runs INSIDE the www container.
# Idempotent and non-destructive: never removes or overwrites anything.
# Goal: something is serving /var/www over HTTP on :8080 (or :80 if it already
# serves /var/www there). Prefers caddy; falls back to python3; installs caddy
# via apt only if neither is available.
set -u
WWW=/var/www
PORT=8080

serves_www() {
  # $1 = port; true if http://127.0.0.1:$1/ answers with something (any content)
  curl -s -m 2 -o /dev/null "http://127.0.0.1:$1/" 2>/dev/null
}

www_served() {
  # true if the given port serves /var/www (marker file probe)
  curl -s -m 2 "http://127.0.0.1:$1/.sophia-www-probe" 2>/dev/null | grep -q sophia-probe-ok
}

# publish a probe marker so we can detect "is :X serving /var/www?"
if [ -d "$WWW" ] && [ ! -f "$WWW/.sophia-www-probe" ]; then
  echo sophia-probe-ok > "$WWW/.sophia-www-probe" 2>/dev/null || true
fi

# 1) already serving /var/www somewhere?
if www_served 80 || www_served "$PORT"; then
  echo "already serving: ok"
  exit 0
fi

# 2) caddy available? use it on a dedicated port with its own config file
if command -v caddy >/dev/null 2>&1; then
  CFG=/etc/caddy/sophia-www.caddyfile
  if [ ! -f "$CFG" ]; then
    printf '{\n\tadmin off\n}\n\n:%s {\n\troot * %s\n\tfile_server\n}\n' "$PORT" "$WWW" > "$CFG"
  fi
  if ! www_served "$PORT"; then
    nohup caddy run --config "$CFG" --adapter caddyfile >/dev/null 2>&1 &
    sleep 1
  fi
  if www_served "$PORT"; then echo "caddy serving on :$PORT"; exit 0; fi
fi

# 3) python3 fallback
if command -v python3 >/dev/null 2>&1; then
  nohup python3 -m http.server "$PORT" --directory "$WWW" >/dev/null 2>&1 &
  sleep 1
  if curl -s -m 2 -o /dev/null "http://127.0.0.1:$PORT/"; then echo "python3 http.server on :$PORT"; exit 0; fi
fi

# 4) last resort: install caddy (additive; does not touch existing configs)
if command -v apt-get >/dev/null 2>&1; then
  DEBIAN_FRONTEND=noninteractive apt-get install -y caddy >/dev/null 2>&1 || true
  if command -v caddy >/dev/null 2>&1; then
    CFG=/etc/caddy/sophia-www.caddyfile
    if [ ! -f "$CFG" ]; then
      printf ':%s {\n\troot * %s\n\tfile_server\n}\n' "$PORT" "$WWW" > "$CFG"
    fi
    caddy start --config "$CFG" --adapter caddyfile >/dev/null 2>&1 || \
      nohup caddy run --config "$CFG" --adapter caddyfile >/dev/null 2>&1 &
    sleep 1
    www_served "$PORT" && { echo "caddy installed on :$PORT"; exit 0; }
  fi
fi

echo "could not serve $WWW"
exit 1
