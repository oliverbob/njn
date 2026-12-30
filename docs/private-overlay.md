# Owning a private layer (open-core model)

Sophia is **open core**: the agent runtime, web UI and tooling are public; the
product-specific parts of a deployment (branded billing, proprietary models,
extra generation tools, private domains) live in a **private layer that never
enters the public tree**. This page explains the contract so you can own your
own private layer and still `git pull` upstream forever without conflicts.

See [`overlay.example/`](../overlay.example/) for a copy-and-adapt skeleton.

## Why it stays in sync

Everything private is **gitignored and out-of-tree**. Upstream only ever touches
tracked files. Your private layer touches only ignored paths plus a handful of
*neutral* hook points (one env var, one build probe, one optional script hook).
Because those hook points are tiny, named neutrally, and stable, upstream
changes rarely conflict with them — and when they do, the conflict is in core
code you want to adopt anyway. The rule: **private code lives in ignored paths;
tracked code knows only that a hook may exist, never what it is.**

## The three hook points

1. **Private config — sourced env.**
   `run.sh` sources `.overlay/env.sh` if present (name it whatever you
   like; the path is a convention, the content is yours): public domains,
   wallet URLs, private endpoints, and the pointer below. A clean clone has no
   such file and runs with neutral defaults.

2. **Private Rust features — build probe.**
   `rust/sophia-harness/build.rs` sets `cargo:rustc-cfg=local_extras` **only if**
   `rust/sophia-harness/src/agent/extras/mod.rs` exists on this machine. Tracked
   code contains `#[cfg(local_extras)]` touchpoints (tool schema extension,
   owner gating, dispatch hook, prompt paragraphs). No extras dir → the cfg is
   off → the crate builds without the feature and leaves no trace. Put your
   proprietary tools, models or integrations in `extras/`; keep it gitignored.

3. **Private web UI — overlay script.**
   The harness splices a private script into the served page only when
   `SOPHIA_WEB_OVERLAY` points at a readable file (set it from your env.sh).
   The tracked page calls optional hooks (`window.sophiaOverlay.*`) guarded by
   existence checks; no overlay file → hooks no-op. Put branded panels, billing
   surfaces or private controls in the overlay; keep it gitignored.

## Adopting it on your fork

1. Clone/fork Sophia; nothing extra is required to build or run.
2. Create your private dir (this deployment uses `.overlay/`; the name is
   yours): add it to `.gitignore`, drop in `env.sh`, `extras/`, `web/overlay.js`
   following `overlay.example/`.
3. Point `SOPHIA_WEB_OVERLAY` at your overlay from your env.sh; make sure your
   runner sources that env.sh.
4. `git pull` upstream whenever you want. Core updates land; your layer is
   untouched. If an upstream change moves a hook point, the diff is small by
   design (three hook sites total).

## Rules of thumb

- Private code never calls into tracked code except through the hooks; tracked
  code never names your product, your domains or your features.
- A clean checkout (no private dir) must build and run with neutral behaviour —
  this is your regression test, and it doubles as proof the layer is invisible.
- Secrets stay in env/files outside git, as always; the private layer is about
  *code*, not credentials.

## Commercial license (generation features)

Image / music / audio / video generation is gated in tracked code by an
ed25519 license token. Unlicensed installs answer generation tool calls with
"Buy the license to activate this feature."; everything else is unaffected.

- Token sources, in order: `SOPHIA_LICENSE_KEY` env, `./license.json`
  (`{"key": "<token>"}`), `~/.config/njn/license.json`. All gitignored.
- Issue: `.overlay/tools/license_sign.sh sign "<licensee>" [days]` (the
  private key lives in `.overlay/keys/` and never enters the repo).
- Verify offline: the embedded verifying key is in
  `rust/sophia-harness/src/license.rs`; `cargo test -p sophia-harness license`
  covers accept/reject paths with a throwaway key.