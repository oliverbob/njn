use crate::{cdp, install};
use serde_json::{json, Value};
use std::io::{BufRead, Write};
use std::sync::Mutex;

struct Srv {
    browser: Option<cdp::Browser>,
    shots_dir: std::path::PathBuf,
}

fn opts() -> cdp::LaunchOpts {
    cdp::LaunchOpts {
        executable: install::resolve_browser().unwrap_or_else(|| {
            eprintln!("sophia-browserd: no browser found; run `sophia install browser`");
            std::process::exit(1);
        }),
        headless: std::env::var("SOPHIA_BROWSERD_HEADLESS").is_ok()
            || install::mode().as_deref() == Some("headless"),
        width: 1280,
        height: 800,
        profile_dir: install::data_dir().join("profile"),
    }
}

fn ensure_browser(srv: &mut Srv) -> Result<&mut cdp::Browser, String> {
    if srv.browser.is_none() {
        let o = opts();
        eprintln!("sophia-browserd: launching {}", o.executable.display());
        let b = cdp::launch(&o, Some("about:blank"))?;
        srv.browser = Some(b);
    }
    Ok(srv.browser.as_mut().unwrap())
}

fn dispatch(srv: &mut Srv, method: &str, p: &Value) -> Result<Value, String> {
    match method {
        "status" => {
            let mut out = json!({"browser": srv.browser.is_some(), "resolve": install::resolve_browser()});
            if let Some(b) = &mut srv.browser {
                let url = b.eval("location.href").unwrap_or(Value::Null);
                out["url"] = url;
            }
            Ok(out)
        }
        "navigate" => {
            let url = p["url"].as_str().ok_or("missing url")?;
            ensure_browser(srv)?;
            if let Some(b) = &mut srv.browser {
                b.navigate(url)?;
                Ok(json!({"ok": true, "url": url}))
            } else {
                Ok(json!({"ok": true, "url": url}))
            }
        }
        "new_tab" => {
            let url = p["url"].as_str().ok_or("missing url")?;
            ensure_browser(srv)?;
            srv.browser.as_mut().unwrap().new_tab(url)?;
            Ok(json!({"ok": true}))
        }
        "screenshot" => {
            let dir = p["dir"]
                .as_str()
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| srv.shots_dir.clone());
            let b = ensure_browser(srv)?;
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            let name = p["name"].as_str().unwrap_or("shot").to_string();
            let path = if name.ends_with(".png") || name.ends_with(".jpg") {
                dir.join(&name)
            } else {
                dir.join(format!("{name}.png"))
            };
            let bytes = b.screenshot(path.to_str().unwrap())?;
            Ok(json!({"ok": true, "path": path, "bytes": bytes}))
        }
        "text" => {
            let b = ensure_browser(srv)?;
            let v = b.eval(
                "JSON.stringify({title: document.title, url: location.href, text: document.body ? document.body.innerText.slice(0, 6000) : ''})",
            )?;
            Ok(v)
        }
        "snapshot" => {
            let b = ensure_browser(srv)?;
            let t = b.ax_snapshot()?;
            Ok(json!({"tree": t}))
        }
        "click" => {
            let b = ensure_browser(srv)?;
            let sel = p["selector"].as_str().ok_or("missing selector")?;
            let r = b.eval(&format!(
                "(() => {{ const el = document.querySelector({}); if (!el) return 'missing'; el.scrollIntoView({{block:'center'}}); el.click(); return 'ok'; }})()",
                serde_json::to_string(sel).unwrap()
            ))?;
            Ok(json!({"result": r}))
        }
        "type" => {
            let b = ensure_browser(srv)?;
            let sel = p["selector"].as_str().ok_or("missing selector")?;
            let text = p["text"].as_str().ok_or("missing text")?;
            b.eval(&format!(
                "(() => {{ const el = document.querySelector({}); if (!el) return 'missing'; el.focus(); return 'ok'; }})()",
                serde_json::to_string(sel).unwrap()
            ))?;
            b.insert_text(text)?;
            Ok(json!({"ok": true}))
        }
        "press" => {
            let b = ensure_browser(srv)?;
            b.press_key(p["key"].as_str().ok_or("missing key")?)?;
            Ok(json!({"ok": true}))
        }
        "eval" => {
            let b = ensure_browser(srv)?;
            let v = b.eval(p["expression"].as_str().ok_or("missing expression")?)?;
            Ok(json!({"value": v}))
        }
        "close" => {
            srv.browser = None; // Drop kills chromium
            Ok(json!({"ok": true}))
        }
        "install" => {
            let name = p["item"].as_str().ok_or("missing item")?.to_string();
            let bg = name.clone();
            std::thread::spawn(move || {
                let _ = install::ensure(&bg, true);
            });
            Ok(json!({"started": true, "item": name}))
        }
        "install_status" => {
            let st = install::read_state();
            Ok(st.progress)
        }
        "list_installables" => Ok(json!(install::ITEMS.iter().map(|i| json!({"name": i.name, "desc": i.desc})).collect::<Vec<_>>())),
        other => Err(format!("unknown method {other}")),
    }
}

pub fn run() -> i32 {
    let srv = Mutex::new(Srv {
        browser: None,
        shots_dir: install::data_dir().join("shots"),
    });
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                let _ = writeln!(out, "{}", json!({"error": format!("bad json: {e}")}));
                let _ = out.flush();
                continue;
            }
        };
        let id = req["id"].clone();
        let method = req["method"].as_str().unwrap_or("").to_string();
        let params = req["params"].clone();
        let mut guard = srv.lock().unwrap();
        let resp = match dispatch(&mut guard, &method, &params) {
            Ok(v) => json!({"id": id, "ok": true, "result": v}),
            Err(e) => json!({"id": id, "ok": false, "error": e}),
        };
        let _ = writeln!(out, "{resp}");
        let _ = out.flush();
    }
    0
}