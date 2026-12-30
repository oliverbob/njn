use serde_json::{json, Value};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};
use tungstenite::{connect, Message};

pub struct Cdp {
    ws: tungstenite::WebSocket<tungstenite::stream::MaybeTlsStream<std::net::TcpStream>>,
    next_id: i64,
}

impl Cdp {
    pub fn call(&mut self, method: &str, params: Value, session: Option<&str>) -> Result<Value, String> {
        self.next_id += 1;
        let id = self.next_id;
        let mut msg = json!({"id": id, "method": method, "params": params});
        if let Some(s) = session {
            msg["sessionId"] = json!(s);
        }
        self.ws
            .write_message(Message::Text(msg.to_string()))
            .map_err(|e| e.to_string())?;
        loop {
            let m = self.ws.read_message().map_err(|e| e.to_string())?;
            let v: Value = match m {
                Message::Text(t) => serde_json::from_str(&t).map_err(|e| e.to_string())?,
                Message::Binary(_) => continue,
                Message::Close(_) => return Err("ws closed".into()),
                _ => continue,
            };
            if v["id"].as_i64() != Some(id) {
                continue; // events
            }
            if let Some(err) = v.get("error") {
                return Err(err.to_string());
            }
            return Ok(v.get("result").cloned().unwrap_or(Value::Null));
        }
    }
}

pub struct Browser {
    child: Option<Child>,
    pub cdp: Cdp,
    pub session: Option<String>,
    pub executable: std::path::PathBuf,
}

pub struct LaunchOpts {
    pub executable: std::path::PathBuf,
    pub headless: bool,
    pub width: u32,
    pub height: u32,
    pub profile_dir: std::path::PathBuf,
}

pub fn launch(opts: &LaunchOpts, url: Option<&str>) -> Result<Browser, String> {
    let port = 9300 + (std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .subsec_nanos() as u16
        % 500);
    fs_create(&opts.profile_dir)?;
    let mut cmd = Command::new(&opts.executable);
    cmd.arg(format!("--remote-debugging-port={port}"))
        .arg(format!("--user-data-dir={}", opts.profile_dir.display()))
        .arg("--no-first-run")
        .arg("--no-default-browser-check")
        .arg(format!("--window-size={},{}", opts.width, opts.height))
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if opts.headless {
        cmd.arg("--headless=new");
    }
    let child = cmd.spawn().map_err(|e| format!("spawn: {e}"))?;

    // wait for devtools endpoint
    let mut cdp = None;
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(30) {
        if let Ok(resp) = ureq::get(&format!("http://127.0.0.1:{port}/json/version")).call() {
            if let Ok(v) = resp.into_json::<Value>() {
                if let Some(ws_url) = v["webSocketDebuggerUrl"].as_str() {
                    let (ws, _) = connect(ws_url).map_err(|e| e.to_string())?;
                    cdp = Some(Cdp { ws, next_id: 0 });
                    break;
                }
            }
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    let mut cdp = cdp.ok_or("devtools endpoint never came up")?;

    let mut session = None;
    if let Some(url) = url {
        let t = cdp.call(
            "Target.createTarget",
            json!({"url": url}),
            None,
        )?;
        let target = t["targetId"].as_str().ok_or("no targetId")?.to_string();
        let a = cdp.call(
            "Target.attachToTarget",
            json!({"targetId": target, "flatten": true}),
            None,
        )?;
        session = Some(a["sessionId"].as_str().ok_or("no sessionId")?.to_string());
        cdp.call("Page.enable", json!({}), session.as_deref())?;
        cdp.call("Runtime.enable", json!({}), session.as_deref())?;
        // wait for load
        let _ = wait_loaded(&mut cdp, session.as_deref(), 20);
    }
    Ok(Browser {
        child: Some(child),
        cdp,
        session,
        executable: opts.executable.clone(),
    })
}

fn fs_create(p: &std::path::Path) -> Result<(), String> {
    std::fs::create_dir_all(p).map_err(|e| e.to_string())
}

fn wait_loaded(cdp: &mut Cdp, session: Option<&str>, timeout_s: u64) -> Result<(), String> {
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(timeout_s) {
        let r = cdp.call(
            "Runtime.evaluate",
            json!({"expression": "document.readyState", "returnByValue": true}),
            session,
        )?;
        if r["result"]["value"].as_str() == Some("complete") {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    Err("page not loaded in time".into())
}

impl Browser {
    pub fn navigate(&mut self, url: &str) -> Result<(), String> {
        let s = self.session.as_deref().ok_or("no tab")?;
        self.cdp
            .call("Page.navigate", json!({"url": url}), Some(s))?;
        wait_loaded(&mut self.cdp, Some(s), 30)
    }

    pub fn new_tab(&mut self, url: &str) -> Result<(), String> {
        let t = self.cdp.call("Target.createTarget", json!({"url": url}), None)?;
        let target = t["targetId"].as_str().ok_or("no targetId")?.to_string();
        let a = self.cdp.call(
            "Target.attachToTarget",
            json!({"targetId": target, "flatten": true}),
            None,
        )?;
        let session = a["sessionId"].as_str().ok_or("no sessionId")?.to_string();
        self.cdp.call("Page.enable", json!({}), Some(&session))?;
        self.cdp.call("Runtime.enable", json!({}), Some(&session))?;
        self.session = Some(session);
        let _ = wait_loaded(&mut self.cdp, self.session.as_deref(), 30);
        Ok(())
    }

    pub fn screenshot(&mut self, path: &str) -> Result<u64, String> {
        let s = self.session.as_deref().ok_or("no tab")?;
        let r = self
            .cdp
            .call("Page.captureScreenshot", json!({"format": "png"}), Some(s))?;
        let data = r["data"].as_str().ok_or("no data")?;
        use base64like::Engine;
        let bytes = Engine::decode(data)?;
        std::fs::write(path, &bytes).map_err(|e| e.to_string())?;
        Ok(bytes.len() as u64)
    }

    pub fn eval(&mut self, expr: &str) -> Result<Value, String> {
        let s = self.session.as_deref().ok_or("no tab")?;
        let r = self.cdp.call(
            "Runtime.evaluate",
            json!({"expression": expr, "returnByValue": true, "awaitPromise": true}),
            Some(s),
        )?;
        if let Some(ex) = r.get("exceptionDetails") {
            return Err(format!("js exception: {ex}"));
        }
        Ok(r["result"]["value"].clone())
    }

    pub fn ax_snapshot(&mut self) -> Result<String, String> {
        let r = self
            .cdp
            .call("Accessibility.getFullAXTree", json!({}), self.session.as_deref())?;
        let mut out = String::new();
        if let Some(nodes) = r["nodes"].as_array() {
            for n in nodes {
                let role = n["role"]["value"].as_str().unwrap_or("");
                let name = n["name"]["value"].as_str().unwrap_or("");
                let ignored = n["ignored"].as_bool().unwrap_or(false);
                if ignored || (role.is_empty() && name.is_empty()) {
                    continue;
                }
                out.push_str(&format!("{role}: {name}\n"));
            }
        }
        if out.is_empty() {
            return Err("empty accessibility tree".into());
        }
        Ok(out.chars().take(8000).collect())
    }

    pub fn insert_text(&mut self, text: &str) -> Result<(), String> {
        let s = self.session.as_deref().ok_or("no tab")?;
        self.cdp
            .call("Input.insertText", json!({"text": text}), Some(s))?;
        Ok(())
    }

    pub fn press_key(&mut self, key: &str) -> Result<(), String> {
        let s = self.session.as_deref().ok_or("no tab")?;
        let (code, vk, text) = match key {
            "Enter" => ("Enter", 13, "\r"),
            "Tab" => ("Tab", 9, "\t"),
            "Escape" => ("Escape", 27, ""),
            "Backspace" => ("Backspace", 8, ""),
            _ => return Err(format!("unsupported key {key}")),
        };
        self.cdp.call(
            "Input.dispatchKeyEvent",
            json!({"type": "keyDown", "key": key, "code": code, "windowsVirtualKeyCode": vk, "nativeVirtualKeyCode": vk}),
            Some(s),
        )?;
        self.cdp.call(
            "Input.dispatchKeyEvent",
            json!({"type": "keyUp", "key": key, "code": code, "windowsVirtualKeyCode": vk, "nativeVirtualKeyCode": vk}),
            Some(s),
        )?;
        let _ = text;
        Ok(())
    }
}

impl Drop for Browser {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

// tiny base64 decode (no extra dep)
mod base64like {
    pub struct Engine;
    impl Engine {
        pub fn decode(s: &str) -> Result<Vec<u8>, String> {
            const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut out = Vec::new();
            let mut buf = 0u32;
            let mut bits = 0;
            for &c in s.as_bytes() {
                if c == b'=' {
                    break;
                }
                let v = T
                    .iter()
                    .position(|&x| x == c)
                    .ok_or_else(|| format!("bad base64 char {}", c as char))? as u32;
                buf = (buf << 6) | v;
                bits += 6;
                if bits >= 8 {
                    bits -= 8;
                    out.push((buf >> bits) as u8);
                }
            }
            Ok(out)
        }
    }
}