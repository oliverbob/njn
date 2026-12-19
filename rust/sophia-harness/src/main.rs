//! sophia-harness — OpenAI-compatible harness proxy (Rust port of tools/harness.cpp).
//!
//! Serves /v1/chat/completions and /v1/models by forwarding to an upstream
//! OpenAI-compatible API (e.g. ollama) over plain HTTP, streaming the SSE back
//! to the caller, and appending a final harness event with generation details
//! (first-byte / total latency, upstream usage). Used by run.sh when no local
//! model weights are present: the harness itself holds no model; every request
//! names the model it wants in the OpenAI `model` field.

mod agent;
mod body;
mod browser;
mod skills;
mod terminal;
mod state;
mod sysinfo;
mod upstream;

use std::convert::Infallible;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use hyper::body::Incoming;
use hyper::{header, Method, Request, Response};
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};

use body::{one_shot, Chan};
use state::{json_res, with_status, Cfg, Shared, State};

struct Args {
    upstream: String,
    model: String,
    host: String,
    port: u16,
}

fn parse_args(argv: &[String]) -> Option<Args> {
    let mut args = Args {
        upstream: String::new(),
        model: String::new(),
        host: "127.0.0.1".into(),
        port: 8004,
    };
    let mut i = 0;
    while i < argv.len() {
        let next = |name: &str, i: &mut usize| -> Option<String> {
            if *i + 1 >= argv.len() {
                eprintln!("sophia-harness: {name} needs a value");
                std::process::exit(2);
            }
            *i += 1;
            Some(argv[*i].clone())
        };
        match argv[i].as_str() {
            "--upstream" => args.upstream = next("--upstream", &mut i)?,
            "--model" => args.model = next("--model", &mut i)?,
            "--host" => args.host = next("--host", &mut i)?,
            "--port" => {
                let raw = next("--port", &mut i)?;
                args.port = raw.parse().unwrap_or(8004);
            }
            "-h" | "--help" => {
                println!("usage: sophia-harness [--upstream URL] [--model NAME] [--host H] [--port N]");
                std::process::exit(0);
            }
            other => {
                eprintln!("sophia-harness: unknown argument {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    Some(args)
}

fn cfg_path() -> Option<std::path::PathBuf> {
    std::env::var("HOME").ok().map(|home| std::path::Path::new(&home).join(".config").join("sophia").join("harness-upstream.json"))
}

fn load_cfg_file() -> (String, String) {
    let (mut base, mut model) = (String::new(), String::new());
    let Some(path) = cfg_path() else { return (base, model) };
    let Ok(text) = std::fs::read_to_string(path) else { return (base, model) };
    let Ok(value) = serde_json::from_str::<Value>(&text) else { return (base, model) };
    base = value.get("upstream").and_then(Value::as_str).unwrap_or("").to_string();
    model = value.get("model").and_then(Value::as_str).unwrap_or("").to_string();
    (base, model)
}

fn save_cfg_file(base: &str, model: &str) {
    let Some(path) = cfg_path() else { return };
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(path, json!({"upstream": base, "model": model}).to_string());
}

fn own_ips() -> Vec<String> {
    let mut ips = vec!["127.0.0.1".to_string(), "0.0.0.0".into(), "localhost".into()];
    if let Ok(out) = std::process::Command::new("hostname").arg("-I").output() {
        ips.extend(String::from_utf8_lossy(&out.stdout).split_whitespace().map(|s| s.to_string()));
    }
    ips
}

fn load_web_ui() -> String {
    let mut paths: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("NJN_WEB_DIR") {
        paths.push(std::path::Path::new(&dir).join("index.html"));
    }
    paths.push(std::path::Path::new("web/index.html").to_path_buf());
    paths.push(std::path::Path::new("index.html").to_path_buf());
    for path in paths {
        if let Ok(text) = std::fs::read_to_string(path) {
            return text;
        }
    }
    String::new()
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' if i + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
                match u8::from_str_radix(hex, 16) {
                    Ok(byte) => {
                        out.push(byte);
                        i += 3;
                    }
                    Err(_) => {
                        out.push(b'%');
                        i += 1;
                    }
                }
            }
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            other => {
                out.push(other);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn query_param(uri: &hyper::Uri, name: &str) -> Option<String> {
    uri.query()?.split('&').find_map(|pair| {
        let (key, value) = pair.split_once('=')?;
        (key == name).then(|| percent_decode(value))
    })
}

fn auth_header(parts: &hyper::header::HeaderMap) -> Option<String> {
    let raw = parts.get(header::AUTHORIZATION)?.to_str().ok()?;
    Some(raw.strip_prefix("Bearer ").unwrap_or(raw).to_string())
}

async fn read_json(body: Incoming) -> Option<Value> {
    use http_body_util::BodyExt;
    let bytes = body.collect().await.ok()?.to_bytes();
    if bytes.is_empty() {
        return Some(json!({}));
    }
    serde_json::from_slice(&bytes).ok()
}

async fn route(req: Request<Incoming>, st: Shared) -> Response<Chan> {
    let (parts, body) = req.into_parts();
    let path = parts.uri.path();
    let method = parts.method;

    if method == Method::GET && path.starts_with("/assets/") {
        let rel = &path["/assets/".len()..];
        if rel.is_empty() || rel.contains("..") || rel.contains('\\') {
            return with_status(json!({"error": "bad asset path"}), 400);
        }
        let file = std::path::Path::new("web").join("assets").join(rel);
        return match std::fs::read(&file) {
            Ok(bytes) => Response::builder()
                .header("cache-control", "no-cache")
                .header("content-type", mime_for(rel))
                .body(crate::body::from_bytes(Bytes::from(bytes)))
                .expect("static response"),
            Err(_) => with_status(json!({"error": format!("no asset {path}")}), 404),
        }
    } else if method == Method::GET && path == "/" {
        let ui = load_web_ui();
        if !ui.is_empty() {
            return Response::builder()
                .header("cache-control", "no-cache")
                .header("content-type", "text/html; charset=utf-8")
                .body(one_shot(ui))
                .expect("static response");
        }
        let cfg = st.cfg.lock().expect("cfg lock");
        return json_res(json!({"harness": true, "upstream": cfg.base}));
    }
    if method == Method::GET && path == "/v1/browser/stream" {
        return browser::stream_response().await;
    }
    if method == Method::GET && path == "/v1/browser/install-status" {
        return json_res(browser::install_status().await);
    }
    if method == Method::POST && path == "/v1/browser/install" {
        let Some(body) = read_json(body).await else { return with_status(json!({"error": "bad json"}), 400) };
        let approve = body.get("approve").and_then(Value::as_bool).unwrap_or(false);
        return json_res(browser::resolve_install(approve).await);
    }
    if method == Method::GET && path == "/v1/browser/wake" {
        return hyper::Response::builder()
            .header("content-type", "text/html; charset=utf-8")
            .body(crate::body::one_shot("<!doctype html><meta charset=\"utf-8\"><title>sophia agent</title>".into()))
            .expect("static response");
    }
    if method == Method::GET && path == "/v1/browser/shot" {
        return browser::shot().await;
    }
    if method == Method::GET && path == "/health" {
        let cfg = st.cfg.lock().expect("cfg lock");
        return json_res(json!({"status": "ok", "harness": true, "upstream": cfg.base, "terminal_ws": st.ws_port}));
    }
    if method == Method::GET && path == "/v1/stats" {
        let (model, base) = {
            let cfg = st.cfg.lock().expect("cfg lock");
            (cfg.model.clone(), cfg.base.clone())
        };
        let kv_max = sysinfo::kv_max_tokens(&base, &model).await;
        let mut out = json!({
            "model": if model.is_empty() { "harness" } else { model.as_str() },
            "has_vision": false,
            "agent": {"enabled": true},
            "system": sysinfo::system_stats(),
            "gpu": sysinfo::gpu_stats(),
            "kv": {"used_tokens": st.prompt_tokens.load(Ordering::Relaxed), "max_tokens": kv_max},
            "queue": {"running": st.active.load(Ordering::Relaxed), "waiting": 0},
            "terminal_ws": st.ws_port,
        });
        // Merge engine-side stats (kv format/capacity, precision, drafter, parking, vision);
        // keep our own system/gpu/queue collectors.
        let client = reqwest::Client::builder().timeout(std::time::Duration::from_secs(2)).build();
        if let Ok(client) = client {
            let url = format!("{}/stats", base.trim_end_matches('/'));
            if let Ok(res) = client.get(url).send().await {
                if res.status().is_success() {
                    if let Ok(up) = res.json::<serde_json::Value>().await {
                        if let (Some(obj), Some(upobj)) = (out.as_object_mut(), up.as_object()) {
                            for (k, v) in upobj {
                                if k == "system" || k == "gpu" || k == "queue" { continue; }
                                obj.insert(k.clone(), v.clone());
                            }
                        }
                    }
                }
            }
        }
        return json_res(out);
    }
    if method == Method::GET && (path == "/v1/upstream" || path == "/v1/models" || path == "/v1/upstream/models") {
        let cfg = {
            let cfg = st.cfg.lock().expect("cfg lock");
            Cfg { base: cfg.base.clone(), model: cfg.model.clone(), key: cfg.key.clone() }
        };
        if path == "/v1/upstream" {
            return json_res(json!({"upstream": cfg.base, "model": cfg.model, "key_set": !cfg.key.is_empty()}));
        }
        let base0 = if path == "/v1/upstream/models" {
            match query_param(&parts.uri, "base") {
                Some(base) if upstream::usable_base(&base) => base,
                Some(_) => return with_status(json!({"error": "bad base url"}), 400),
                None => cfg.base.clone(),
            }
        } else {
            cfg.base.clone()
        };
        let base = match upstream::resolve(&base0).await {
            Some(b) => b,
            None => {
                return with_status(json!({"error": "no OpenAI-compatible backend found (upstream points at this server)"}), 502)
            }
        };
        let key = if path == "/v1/upstream/models" {
            auth_header(&parts.headers).unwrap_or(cfg.key.clone())
        } else {
            cfg.key.clone()
        };
        let mut req = reqwest_client().get(format!("{base}/models"));
        if !key.is_empty() {
            req = req.bearer_auth(key);
        }
        return match req.send().await {
            Ok(res) => match res.text().await {
                Ok(text) if !text.is_empty() => Response::builder()
                    .header("content-type", "application/json")
                    .body(one_shot(text))
                    .expect("static response"),
                _ => with_status(json!({"error": "upstream models fetch failed"}), 502),
            },
            Err(_) => with_status(json!({"error": "upstream models fetch failed"}), 502),
        }
    } else if method == Method::POST && path == "/v1/upstream/test" {
        let Some(body) = read_json(body).await else { return with_status(json!({"error": "bad json"}), 400) };
        let base = body.get("base").and_then(Value::as_str).unwrap_or("");
        if !upstream::usable_base(base) {
            return with_status(json!({"error": "bad base url"}), 400);
        }
        let base = match upstream::resolve(base).await {
            Some(b) => b,
            None => return with_status(json!({"error": "no OpenAI-compatible backend found (upstream points at this server)"}), 502),
        };
        let key = body.get("key").and_then(Value::as_str).unwrap_or("").to_string();
        let mut model = body.get("model").and_then(Value::as_str).unwrap_or("").to_string();
        if model.is_empty() {
            model = st.cfg.lock().expect("cfg lock").model.clone();
        }
        let mut probe = json!({"messages": [{"role": "user", "content": "ping"}], "stream": false, "max_tokens": 1});
        if !model.is_empty() {
            probe["model"] = json!(model);
        }
        let started = std::time::Instant::now();
        let reply = upstream::chat_once(&base, &key, &probe, &st.prompt_tokens).await;
        let ms = started.elapsed().as_secs_f64() * 1000.0;
        let ok = match &reply {
            Some(r) => !r.as_object().is_some_and(|o| o.contains_key("error")),
            None => false,
        };
        let mut out = json!({"ok": ok, "latency_ms": ms});
        if !ok {
            let err = match reply.as_ref().and_then(|r| r.get("error")) {
                Some(Value::Object(obj)) => obj.get("message").and_then(Value::as_str).unwrap_or("").to_string(),
                Some(Value::String(s)) => s.clone(),
                _ => "no response from upstream".to_string(),
            };
            out["error"] = json!(err);
        } else if let Some(usage) = reply.and_then(|r| r.get("usage").cloned()) {
            out["usage"] = usage;
        }
        return json_res(out);
    } else if method == Method::POST && path == "/v1/upstream" {
        let Some(body) = read_json(body).await else { return with_status(json!({"error": "bad json"}), 400) };
        let base = body.get("upstream").and_then(Value::as_str).unwrap_or("");
        if !upstream::usable_base(base) {
            return with_status(json!({"error": "upstream must be an http(s) url"}), 400);
        }
        let (up_port, up_host) = split_host_port(base);
        let self_reference = up_port == Some(st.port) && up_host.as_deref().is_some_and(|h| st.own_ips.iter().any(|ip| ip == h));
        // Self-as-upstream is allowed: it is the default configuration, and
        // upstream::resolve() routes inference to a real OpenAI-compatible API.
        // Only probe reachability when the base points somewhere else.
        if !self_reference {
            let probe = reqwest_client().get(format!("{base}/models")).send().await;
            if probe.is_err() {
                return with_status(json!({"error": format!("upstream unreachable: {base}")}), 400);
            }
        }
        {
            let mut cfg = st.cfg.lock().expect("cfg lock");
            cfg.base = base.to_string();
            cfg.model = body.get("model").and_then(Value::as_str).unwrap_or("").to_string();
            if let Some(key) = body.get("api_key").and_then(Value::as_str) {
                cfg.key = key.to_string();
            }
            save_cfg_file(&cfg.base, &cfg.model);
        }
        return json_res(json!({"ok": true}));
    } else if method == Method::POST && path == "/v1/agent" {
        let Some(body) = read_json(body).await else { return with_status(json!({"error": "bad json"}), 400) };
        return agent::run(st, body).await;
    } else if method == Method::POST && path == "/v1/browser/tool" {
        let Some(args) = read_json(body).await else { return with_status(json!({"error": "bad json"}), 400) };
        return match browser::run(&args).await {
            Ok(out) => json_res(json!({"ok": true, "output": out})),
            Err(e) => json_res(json!({"ok": false, "error": e})),
        };
    } else if method == Method::POST && path == "/v1/chat/completions" {
        let Some(mut body) = read_json(body).await else { return with_status(json!({"error": "bad json"}), 400) };
        let requested = body.get("model").and_then(Value::as_str).unwrap_or("");
        if requested.is_empty() {
            let cfg_model = st.cfg.lock().expect("cfg lock").model.clone();
            if cfg_model.is_empty() {
                return with_status(json!({"error": "no model: set 'model' in the request or --model"}), 400);
            }
            body["model"] = json!(cfg_model);
        }
        return upstream::stream_chat(st, body, auth_header(&parts.headers)).await;
    }
    with_status(json!({"error": format!("no route for {method} {path}")}), 404)
}

fn mime_for(name: &str) -> &'static str {
    match name.rsplit_once('.').map(|(_, ext)| ext) {
        Some("png") => "image/png",
        Some("svg") => "image/svg+xml",
        Some("ico") => "image/x-icon",
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("woff2") => "font/woff2",
        Some("css") => "text/css",
        Some("js") => "text/javascript",
        _ => "application/octet-stream",
    }
}

fn split_host_port(base: &str) -> (Option<u16>, Option<String>) {
    let rest = base.split_once("://").map(|(_, r)| r).unwrap_or("");
    let hostport = rest.split(['/', '?']).next().unwrap_or("");
    match hostport.rsplit_once(':') {
        Some((host, port)) => (port.parse().ok(), Some(host.to_string())),
        None => (None, Some(hostport.to_string())),
    }
}

fn reqwest_client() -> reqwest::Client {
    reqwest::Client::builder().connect_timeout(std::time::Duration::from_secs(5)).build().unwrap_or_default()
}

struct Svc {
    st: Shared,
}

impl hyper::service::Service<Request<Incoming>> for Svc {
    type Response = Response<Chan>;
    type Error = Infallible;
    type Future = Pin<Box<dyn Future<Output = Result<Response<Chan>, Infallible>> + Send>>;

    fn call(&self, req: Request<Incoming>) -> Self::Future {
        let st = self.st.clone();
        Box::pin(async move {
            // Browser clients on other machines talk to this harness directly
            // (Models dialog Test/Fetch), so every response carries CORS and
            // preflights are answered here.
            if req.method() == Method::OPTIONS {
                let mut resp = Response::new(body::from_bytes(Bytes::new()));
                *resp.status_mut() = hyper::StatusCode::NO_CONTENT;
                cors_headers(&mut resp);
                return Ok(resp);
            }
            let mut resp = route(req, st).await;
            cors_headers(&mut resp);
            Ok(resp)
        })
    }
}

fn cors_headers(resp: &mut Response<Chan>) {
    let h = resp.headers_mut();
    h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*".parse().expect("static header"));
    h.insert(header::ACCESS_CONTROL_ALLOW_METHODS, "GET, POST, PUT, DELETE, OPTIONS".parse().expect("static header"));
    h.insert(header::ACCESS_CONTROL_ALLOW_HEADERS, "content-type, authorization".parse().expect("static header"));
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some(args) = parse_args(&argv) else { return Ok(()) };

    let (file_base, file_model) = load_cfg_file();
    let base = if !file_base.is_empty() {
        file_base
    } else if !args.upstream.is_empty() {
        args.upstream
    } else {
        // default: this server itself; upstream::resolve() detects the
        // self-reference and routes inference to a real OpenAI-compatible API
        format!("http://127.0.0.1:{}/v1", args.port)
    };
    upstream::set_self_port(args.port);
    let model = if !file_model.is_empty() { file_model } else { args.model };

    let st = Arc::new(State {
        workspace: std::sync::Mutex::new(None),
        ws_port: terminal::ws_port(args.port),
        cfg: Mutex::new(Cfg { base, model, key: String::new() }),
        active: AtomicI64::new(0),
        prompt_tokens: AtomicI64::new(0),
        own_ips: own_ips(),
        port: args.port,
    });
    let upstream = st.cfg.lock().expect("cfg lock").base.clone();
    eprintln!("[harness] serving on {}:{}, upstream {upstream}", args.host, args.port);
    tokio::spawn(terminal::serve(st.clone(), terminal::ws_port(args.port)));
    crate::browser::set_port(args.port);

    let listener = tokio::net::TcpListener::bind((args.host.as_str(), args.port)).await?;
    let builder = hyper_util::server::conn::auto::Builder::new(hyper_util::rt::TokioExecutor::new());
    loop {
        let (stream, _) = listener.accept().await?;
        let svc = Svc { st: st.clone() };
        let builder = builder.clone();
        tokio::spawn(async move {
            let _ = builder.serve_connection(TokioIo::new(stream), svc).await;
        });
    }
}
