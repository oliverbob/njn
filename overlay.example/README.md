# overlay.example — skeleton for a private layer

Copy this directory's patterns into your own gitignored private dir (this
deployment uses `.overlay/`). Nothing here is loaded by the public repo;
it only shows the contract. See [`docs/private-overlay.md`](../docs/private-overlay.md).

- `env.sh.example` — private config: domains, endpoints, and the overlay pointer.
  Your runner sources it (here: `run.sh` sources `.overlay/env.sh`).
- `extras/mod.rs.example` — private Rust features. The build probe in
  `rust/sophia-harness/build.rs` enables `cfg(local_extras)` only when
  `rust/sophia-harness/src/agent/extras/mod.rs` exists; tracked code calls
  exactly three functions when it is on:
  - `extend_schema(&mut Value)` — append your tool schemas
  - `withhold_owner_only(&mut Value, bool)` — hide them from non-owners
  - `call(name, args, ws, exec, sess, media_out) -> Option<ToolResult>` — dispatch
- `web/overlay.js.example` — private browser UI. Spliced into the served page
  only when `SOPHIA_WEB_OVERLAY` points at it; tracked code calls optional
  `window.sophiaOverlay.*` hooks when present.

Keep all of it gitignored. A clean clone without your private dir must build and
run with neutral behaviour — that is your regression test and your proof the
layer is invisible.