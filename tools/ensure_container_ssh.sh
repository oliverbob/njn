#!/bin/sh
# ensure_container_ssh.sh — runs INSIDE an incus container.
# Idempotent and non-destructive: installs/starts sshd and keeps key auth
# working. Never rewrites sshd_config or existing authorized_keys entries.
set -u

if command -v sshd >/dev/null 2>&1 && pgrep -x sshd >/dev/null 2>&1; then
  echo "sshd already running"
  exit 0
fi

if ! command -v sshd >/dev/null 2>&1; then
  if command -v apt-get >/dev/null 2>&1; then
    DEBIAN_FRONTEND=noninteractive apt-get update -qq >/dev/null 2>&1 || true
    DEBIAN_FRONTEND=noninteractive apt-get install -y openssh-server >/dev/null 2>&1 || true
  fi
fi
if ! command -v sshd >/dev/null 2>&1; then
  echo "openssh-server unavailable"
  exit 1
fi

mkdir -p /run/sshd /root/.ssh
chmod 700 /root/.ssh
touch /root/.ssh/authorized_keys
chmod 600 /root/.ssh/authorized_keys
ssh-keygen -A >/dev/null 2>&1 || true

service ssh start >/dev/null 2>&1 || /usr/sbin/sshd >/dev/null 2>&1 || true
sleep 1
if pgrep -x sshd >/dev/null 2>&1; then
  echo "sshd started"
else
  echo "sshd failed to start"
  exit 1
fi
