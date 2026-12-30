use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout(std::time::Duration::from_secs(30))
        .build()
}

/// Print a live "\r{msg} … Ns" ticker until the returned closure runs.
fn spin(msg: &str) -> Box<dyn FnOnce()> {
    if msg.is_empty() {
        return Box::new(|| {});
    }
    let stop = Arc::new(AtomicBool::new(false));
    let stop2 = stop.clone();
    let m = msg.to_string();
    std::thread::spawn(move || {
        let t0 = std::time::Instant::now();
        while !stop.load(Ordering::Relaxed) {
            eprint!("\r{m} … {:>3}s ", t0.elapsed().as_secs());
            std::thread::sleep(std::time::Duration::from_millis(250));
        }
        eprint!("\r\x1b[K");
    });
    Box::new(move || stop2.store(true, Ordering::Relaxed))
}
use std::io::{Read, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

#[derive(Clone)]
pub struct Item {
    pub name: &'static str,
    pub artifact: &'static str, // chrome-for-testing download key
    pub binary: &'static str,
    pub deps: &'static [&'static str],
    pub desc: &'static str,
}

pub const ITEMS: &[Item] = &[
    Item {
        name: "headless",
        artifact: "chrome-headless-shell",
        binary: "chrome-headless-shell",
        deps: &[],
        desc: "small headless-only Chromium build",
    },
    Item {
        name: "browser",
        artifact: "chrome",
        binary: "chrome",
        deps: &["headless"],
        desc: "full headed Chromium (pulls headless too)",
    },
];

pub fn data_dir() -> PathBuf {
    if let Ok(x) = std::env::var("XDG_DATA_HOME") {
        if !x.is_empty() {
            return PathBuf::from(x).join("sophia-browserd");
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| "/root".into());
    PathBuf::from(home).join(".local/share/sophia-browserd")
}

pub fn browsers_dir() -> PathBuf {
    data_dir().join("browsers")
}

pub fn state_path() -> PathBuf {
    data_dir().join("state.json")
}

fn item(name: &str) -> Result<Item, String> {
    ITEMS
        .iter()
        .find(|i| i.name == name)
        .cloned()
        .ok_or_else(|| {
            format!(
                "unknown item '{name}'; known: {}",
                ITEMS.iter().map(|i| i.name).collect::<Vec<_>>().join(", ")
            )
        })
}

pub fn platform_key() -> Result<String, String> {
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    let key = match (os, arch) {
        ("linux", "x86_64") => "linux64",
        ("linux", "aarch64") => "linux-arm64",
        ("macos", "x86_64") => "mac-x64",
        ("macos", "aarch64") => "mac-arm64",
        _ => return Err(format!("unsupported platform {os}/{arch}")),
    };
    Ok(key.to_string())
}

pub fn fetch_versions() -> Result<Value, String> {
    // cache for an hour: repeated installs shouldn't re-fetch (and it was slow once)
    let cache = data_dir().join("cft-last-good.json");
    if let Ok(meta) = fs::metadata(&cache) {
        let fresh = meta
            .modified()
            .map(|m| {
                m.elapsed()
                    .map(|e| e.as_secs() < 3600)
                    .unwrap_or(false)
            })
            .unwrap_or(false);
        if fresh {
            if let Ok(s) = fs::read_to_string(&cache) {
                if let Ok(v) = serde_json::from_str::<Value>(&s) {
                    return Ok(v);
                }
            }
        }
    }
    let url = "https://googlechromelabs.github.io/chrome-for-testing/last-known-good-versions-with-downloads.json";
    let resp = agent().get(url).call().map_err(|e| e.to_string())?;
    let v: Value = resp.into_json().map_err(|e| e.to_string())?;
    let _ = fs::write(&cache, v.to_string());
    Ok(v)
}

#[derive(Serialize, Deserialize, Default)]
pub struct State {
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub installs: serde_json::Map<String, Value>,
    #[serde(default)]
    pub progress: Value,
}

pub fn read_state() -> State {
    fs::read_to_string(state_path())
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

pub fn write_state(st: &State) {
    let p = state_path();
    fs::create_dir_all(p.parent().unwrap()).ok();
    let tmp = p.with_extension("tmp");
    if fs::write(&tmp, serde_json::to_string_pretty(st).unwrap()).is_ok() {
        let _ = fs::rename(&tmp, &p);
    }
}

fn set_progress(phase: &str, item: &str, bytes: u64, total: u64) {
    let mut st = read_state();
    st.progress = json!({
        "phase": phase, "item": item, "bytes": bytes, "total": total,
        "pct": if total > 0 { (bytes as f64 / total as f64 * 100.0) as u32 } else { 0 },
        "ts": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs(),
    });
    write_state(&st);
}

fn find_named(dir: &Path, name: &str) -> Option<PathBuf> {
    for entry in fs::read_dir(dir).ok()? {
        let p = entry.ok()?.path();
        if p.is_dir() {
            if let Some(f) = find_named(&p, name) {
                return Some(f);
            }
        } else if p.file_name().map(|f| f == name).unwrap_or(false) {
            return Some(p);
        }
    }
    None
}

/// Ensure an install item (and its deps) are present. Returns binary path of the item.
pub fn ensure(name: &str, quiet: bool) -> Result<PathBuf, String> {
    let it = item(name)?;
    let stop = spin(if quiet { "" } else { "resolving latest Chrome for Testing version" });
    let versions = match fetch_versions() {
        Ok(v) => v,
        Err(e) => {
            stop();
            return Err(e);
        }
    };
    let key = platform_key()?;
    let bin = ensure_artifact(&it.artifact, &it.binary, &versions, &key, quiet)?;
    for dep in it.deps {
        ensure(dep, quiet)?;
    }
    Ok(bin)
}

fn ensure_artifact(
    artifact: &str,
    binary: &str,
    versions: &Value,
    key: &str,
    quiet: bool,
) -> Result<PathBuf, String> {
    let stable = &versions["channels"]["Stable"];
    let version = stable["version"].as_str().ok_or("no version in CfT json")?;
    let url = stable["downloads"][artifact]
        .as_array()
        .and_then(|a| {
            a.iter()
                .find(|d| d["platform"].as_str() == Some(key))
                .map(|d| d["url"].as_str().unwrap_or("").to_string())
        })
        .filter(|u| !u.is_empty())
        .ok_or_else(|| format!("no {artifact} build for {key}"))?;

    let dir = browsers_dir().join(format!("{artifact}-{version}"));
    let mut bin_path = dir.join(binary);
    // CfT zips nest the binary (chrome-linux64/chrome); check the nested layout too
    if !bin_path.exists() {
        if let Some(found) = find_named(&dir, binary) {
            bin_path = found;
        }
    }
    if bin_path.exists() {
        eprintln!("{artifact}: already installed");
        let mut st = read_state();
        st.installs.insert(
            artifact.to_string(),
            json!({"version": version, "dir": dir, "binary": bin_path}),
        );
        st.progress = json!({"phase": "done", "item": artifact});
        write_state(&st);
        return Ok(bin_path);
    }
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;

    // single-flight: never let two installs append to the same .part
    let lock_path = browsers_dir().join(format!("{artifact}.lock"));
    let t0 = std::time::Instant::now();
    let _lock = loop {
        match fs::OpenOptions::new().create_new(true).write(true).open(&lock_path) {
            Ok(f) => break f,
            Err(_) => {
                let mut p = dir.join(binary);
                if !p.exists() {
                    if let Some(f) = find_named(&dir, binary) {
                        p = f;
                    }
                }
                if p.exists() {
                    eprintln!("{artifact}: installed by the other process");
                    return Ok(p);
                }
                if t0.elapsed() > std::time::Duration::from_secs(600) {
                    return Err(format!("{artifact}: install lock stuck"));
                }
                std::thread::sleep(std::time::Duration::from_millis(1000));
            }
        }
    };

    eprintln!("{artifact} {version}: downloading…");
    // resumable download
    let zip_path = browsers_dir().join(format!("{artifact}-{version}.zip.part"));
    let mut start = fs::metadata(&zip_path).map(|m| m.len()).unwrap_or(0);
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&zip_path)
        .map_err(|e| e.to_string())?;

    let mut req = agent().get(&url);
    if start > 0 {
        req = req.set("Range", &format!("bytes={start}-"));
    }
    let resp = req.call().map_err(|e| e.to_string())?;
    let total = start
        + resp
            .header("Content-Length")
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
    let mut reader = resp.into_reader();
    let mut buf = vec![0u8; 1024 * 256];
    let mut done = start;
    let t0 = std::time::Instant::now();
    let mut last_report = std::time::Instant::now();
    loop {
        let n = reader.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n]).map_err(|e| e.to_string())?;
        done += n as u64;
        if last_report.elapsed().as_millis() > 250 {
            last_report = std::time::Instant::now();
            set_progress("downloading", artifact, done, total);
            if !quiet && total > 0 {
                let secs = t0.elapsed().as_secs_f64().max(0.001);
                let mb = done as f64 / 1048576.0;
                let tmb = total as f64 / 1048576.0;
                eprint!(
                    "\r{artifact}: {:.1}/{:.1} MiB ({:.0}%)  {:.1} MiB/s   ",
                    mb,
                    tmb,
                    mb * 100.0 / tmb,
                    mb / secs
                );
            }
        }
    }
    if !quiet {
        eprintln!("\r{artifact}: downloaded ✓");
    }
    drop(file);
    set_progress("extracting", artifact, 0, 0);

    // extract
    let zf = fs::File::open(&zip_path).map_err(|e| e.to_string())?;
    let mut archive = zip::ZipArchive::new(zf).map_err(|e| e.to_string())?;
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).map_err(|e| e.to_string())?;
        let name = entry.name().to_string();
        let out = dir.join(&name);
        if name.ends_with('/') {
            fs::create_dir_all(&out).map_err(|e| e.to_string())?;
        } else {
            if let Some(p) = out.parent() {
                fs::create_dir_all(p).map_err(|e| e.to_string())?;
            }
            let mode = entry.unix_mode();
            let mut f = fs::File::create(&out).map_err(|e| e.to_string())?;
            std::io::copy(&mut entry, &mut f).map_err(|e| e.to_string())?;
            drop(f);
            if let Some(m) = mode {
                fs::set_permissions(&out, fs::Permissions::from_mode(m)).ok();
            }
        }
    }
    let _ = fs::remove_file(&zip_path);
    let _ = fs::remove_file(&lock_path);
    // CfT zips nest the binary beside its data files (icudtl.dat, *.pak);
    // keep that layout so the engine finds them — don't lift the binary alone.
    if !bin_path.exists() {
        if let Some(found) = find_named(&dir, binary) {
            bin_path = found;
        }
    }
    if !bin_path.exists() {
        return Err(format!("binary {binary} not found after extract"));
    }
    #[cfg(unix)]
    {
        fs::set_permissions(&bin_path, fs::Permissions::from_mode(0o755)).ok();
    }

    // record in state
    let mut st = read_state();
    st.installs.insert(
        artifact.to_string(),
        json!({"version": version, "dir": dir, "binary": bin_path}),
    );
    st.progress = json!({"phase": "done", "item": artifact});
    write_state(&st);
    Ok(bin_path)
}

/// Find a browser binary: env override > managed install > system.
pub fn resolve_browser() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("SOPHIA_BROWSERD_EXEC") {
        if Path::new(&p).exists() {
            return Some(PathBuf::from(p));
        }
    }
    let st = read_state();
    for art in ["chrome", "chrome-headless-shell"] {
        if let Some(v) = st.installs.get(art) {
            let b = PathBuf::from(v["binary"].as_str()?);
            if b.exists() {
                return Some(b);
            }
        }
    }
    // system browsers
    let mut candidates: Vec<String> = vec![
        "/usr/lib/chromium/chromium".into(),
        "/usr/bin/chromium".into(),
        "/usr/bin/chromium-browser".into(),
        "/usr/bin/google-chrome".into(),
        "/usr/bin/google-chrome-stable".into(),
    ];
    if let Ok(path) = std::env::var("PATH") {
        for d in path.split(':') {
            candidates.push(format!("{d}/chromium"));
            candidates.push(format!("{d}/google-chrome"));
        }
    }
    for c in candidates {
        if Path::new(&c).exists() {
            return Some(PathBuf::from(c));
        }
    }
    None
}

pub fn cmd_install(args: &[String]) -> i32 {
    let name = args.first().cloned().unwrap_or_default();
    let quiet = args.iter().any(|a| a == "--quiet");
    match ensure(&name, quiet) {
        Ok(bin) => {
            println!("installed: {name} -> {}", bin.display());
            0
        }
        Err(e) => {
            eprintln!("install failed: {e}");
            1
        }
    }
}

pub fn mode() -> Option<String> {
    read_state().mode
}

pub fn set_mode(m: &str) {
    let mut st = read_state();
    st.mode = Some(m.to_string());
    write_state(&st);
}

pub fn cmd_use(args: &[String]) -> i32 {
    match args.first().map(|s| s.as_str()) {
        Some(m @ ("browser" | "headless")) => {
            set_mode(m);
            println!("mode set to: {m}");
            0
        }
        _ => {
            eprintln!("usage: sophia use <browser|headless>");
            2
        }
    }
}

pub fn cmd_status() -> i32 {
    let st = read_state();
    println!("mode: {}", st.mode.as_deref().unwrap_or("browser (default)"));
    println!("managed installs:");
    if st.installs.is_empty() {
        println!("  (none)");
    } else {
        for (k, v) in &st.installs {
            println!("  {k} {} -> {}", v["version"], v["binary"]);
        }
    }
    println!("system resolve: {:?}", resolve_browser());
    println!("manifest:");
    for i in ITEMS {
        println!("  {:<8} {} (deps: {})", i.name, i.desc, i.deps.join(", "));
    }
    0
}