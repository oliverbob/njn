#!/bin/sh
# sophia production box entrypoint: php-fpm in the background (if present),
# caddy in the foreground serving /var/www — the tenant's drive.
set -e
mkdir -p /var/www /run/php

PHP_FPM=""
for c in php-fpm8.3 php-fpm; do
    if command -v "$c" >/dev/null 2>&1; then PHP_FPM="$c"; break; fi
done
if [ -n "$PHP_FPM" ]; then
    "$PHP_FPM" --daemonize || echo "sophia-entry: php-fpm failed to start" >&2
fi

exec caddy run --config /etc/caddy/sophia.Caddyfile --adapter caddyfile