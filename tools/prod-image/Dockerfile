FROM ubuntu:24.04

# Production box for one sophia user: caddy serves the tenant's bind-mounted
# /var/www, php-fpm runs .php through it. Both preinstalled (no apt at runtime).
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      caddy php-fpm curl ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 # Ubuntu's pool defaults to a unix socket; caddy dials 127.0.0.1:9000.
 && sed -i 's|^listen = .*|listen = 127.0.0.1:9000|' /etc/php/*/fpm/pool.d/www.conf

COPY Caddyfile.sophia /etc/caddy/sophia.Caddyfile
COPY entrypoint.sh /usr/local/bin/sophia-entrypoint.sh
RUN chmod +x /usr/local/bin/sophia-entrypoint.sh

EXPOSE 80
ENTRYPOINT ["/usr/local/bin/sophia-entrypoint.sh"]