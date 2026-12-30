# automations/

Baked-in automation pieces for the sophia serving stack.

## sophia-agent/ — Chromium extension bridge (MV3, MIT)

A minimal Chrome/Chromium extension the harness loads into the browser it
owns (`--disable-extensions-except` + `--load-extension`), giving the agent
capabilities raw CDP does not provide cleanly:

- **persistent memory** across browser restarts (`chrome.storage.local`,
  ops `remember` / `recall` / `forget` / `notes` / `journal`),
- **frame-targeted DOM automation**: content scripts in every frame (isolated
  world, works under strict page CSPs), routed by the service worker
  (ops `frames` / `exec` with `click` / `type` / `text` / `url` / `title` / `js`),
- a stable protocol the harness calls over CDP (`Runtime.evaluate` on the
  extension's `service_worker` target → `__handleAgentOp(payload)`).

Harness surface: `browser` tool action `agent` (`{action:"agent", op, ...}`)
and the ops endpoint `POST /v1/browser/tool`.

Install permission: if a browser tool call finds the bridge not live, the
harness raises an install request (`GET /v1/browser/install-status`) and the
web UI prompts; only an approval force-installs (fresh browser with the
extension). Deny/timeout aborts the call. Env: `SOPHIA_BROWSER_PROFILE`
overrides the browser profile dir (default `/tmp/sophia-browser-shared`).

Env: `SOPHIA_BROWSER_EXT` overrides the extension directory.

### License survey (2026-12-19)

Looked for MIT-licensed upstreams to modify instead of writing from scratch:

| project | license | why not vendored |
|---|---|---|
| nanobrowser | Apache-2.0 | full side-panel agent app; not a embeddable bridge |
| Automa | AGPL/commercial | copyleft; incompatible with serving stack |
| browser-use/browser-harness, webclaw, FSB, BrowserKitten, browser-hands | MIT | MCP servers / side-panel agents: different integration shape (they expose MCP/UI, not a CDP-callable bridge inside a managed headless browser) |

The bridge here is original, MIT-licensed in-tree, and follows the same
content-script/service-worker patterns those projects use. Revisit vendoring
if one of the MIT projects ships an embeddable core.
