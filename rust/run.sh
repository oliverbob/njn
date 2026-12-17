#!/usr/bin/env bash
# Build and run the Rust client (sophia-rs) against the local server.
set -euo pipefail
cd "$(dirname "$0")"
cargo build --release -p sophia-cli
exec ./target/release/sophia-rs "$@"