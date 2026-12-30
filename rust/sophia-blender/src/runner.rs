//! Rust port of the upstream `run_in_blender.py` host contract.
//! Upstream: EL4CTEO/blender-skills (MIT) — see blender-skills/ATTRIBUTION.md.
//!
//! The bpy tool scripts stay Python (bpy only exists inside Blender); this
//! module replaces the Python host runner: tool catalog, Blender resolution,
//! process spawning, `@@JSON@@` forwarding and the 0/1/2/3 exit-code contract.

use std::collections::VecDeque;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub const MARK: &str = "@@JSON@@";

pub fn home() -> Option<PathBuf> {
    std::env::var_os("HOME").map(PathBuf::from)
}

/// Directories that may contain `blender-*/SKILL.md` skill trees.
pub fn skills_roots(explicit: Option<&Path>) -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    let mut add = |p: PathBuf| {
        if !roots.contains(&p) {
            roots.push(p);
        }
    };
    if let Some(p) = explicit {
        add(p.to_path_buf());
    }
    if let Ok(v) = std::env::var("SOPHIA_BLENDER_SKILLS") {
        if !v.is_empty() {
            add(PathBuf::from(v));
        }
    }
    if let Some(h) = home() {
        add(h.join(".config").join("njn").join("skills"));
        add(h.join(".config").join("sophia-code").join("skills"));
    }
    roots
}

/// Discover installed headless tools: `<root>/blender-*/scripts/<tool>.py`
/// with a sibling SKILL.md. Earlier roots win on duplicate names.
pub fn catalog(roots: &[PathBuf]) -> Vec<(String, PathBuf)> {
    let mut tools: Vec<(String, PathBuf)> = Vec::new();
    for root in roots {
        let listing = match fs::read_dir(root) {
            Ok(r) => r,
            Err(_) => continue,
        };
        let mut skill_dirs: Vec<PathBuf> = Vec::new();
        for entry in listing {
            let entry = match entry {
                Ok(e) => e,
                Err(_) => continue,
            };
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            if let Some(n) = path.file_name() {
                if n.to_string_lossy().starts_with("blender-") {
                    skill_dirs.push(path);
                }
            }
        }
        skill_dirs.sort();
        for sd in skill_dirs {
            if !sd.join("SKILL.md").is_file() {
                continue;
            }
            let scripts = match fs::read_dir(sd.join("scripts")) {
                Ok(r) => r,
                Err(_) => continue,
            };
            for entry in scripts {
                let entry = match entry {
                    Ok(e) => e,
                    Err(_) => continue,
                };
                let name = match entry.file_name().into_string() {
                    Ok(n) => n,
                    Err(_) => continue,
                };
                if !name.ends_with(".py") || name.starts_with('_') {
                    continue;
                }
                let stem = name.trim_end_matches(".py").to_string();
                if stem == "run_in_blender" || stem == "track_camera" {
                    continue;
                }
                if tools.iter().any(|(n, _)| n == &stem) {
                    continue;
                }
                tools.push((stem, entry.path()));
            }
        }
    }
    tools
}

fn which(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn expand_tilde(v: &str) -> PathBuf {
    if let Some(rest) = v.strip_prefix("~/") {
        if let Some(h) = home() {
            return h.join(rest);
        }
    }
    PathBuf::from(v)
}

/// Resolve the Blender executable: $BLENDER_EXE > PATH > managed install >
/// standard locations (mirrors upstream `find_blender`, Linux/macOS scope).
pub fn find_blender() -> Result<Option<PathBuf>, String> {
    if let Ok(v) = std::env::var("BLENDER_EXE") {
        let v = v.trim().trim_matches('"').trim_matches('\'').to_string();
        if !v.is_empty() {
            let p = expand_tilde(&v);
            if p.is_file() {
                return Ok(Some(p));
            }
            return Err(format!("BLENDER_EXE is not a file: {v}. Fix or unset it"));
        }
    }
    if let Some(p) = which("blender") {
        return Ok(Some(p));
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(h) = home() {
        // Newest managed install dir wins.
        let managed = h.join(".local").join("share").join("sophia-blender");
        if let Ok(rd) = fs::read_dir(&managed) {
            let mut dirs: Vec<PathBuf> = Vec::new();
            for entry in rd.flatten() {
                let path = entry.path();
                if path.is_dir() && path.join("blender").is_file() {
                    dirs.push(path);
                }
            }
            dirs.sort();
            for d in dirs.into_iter().rev() {
                candidates.push(d.join("blender"));
            }
        }
        candidates.push(h.join("blender").join("blender"));
    }
    if let Ok(rd) = fs::read_dir("/opt") {
        let mut opts: Vec<PathBuf> = Vec::new();
        for entry in rd.flatten() {
            let path = entry.path();
            let hit = path.is_dir()
                && path
                    .file_name()
                    .map(|n| n.to_string_lossy().to_lowercase().contains("blender"))
                    .unwrap_or(false);
            if hit {
                opts.push(path);
            }
        }
        opts.sort();
        for o in opts.into_iter().rev() {
            candidates.push(o.join("blender"));
        }
    }
    candidates.push(PathBuf::from("/usr/bin/blender"));
    candidates.push(PathBuf::from("/snap/bin/blender"));
    for c in candidates {
        if c.is_file() {
            return Ok(Some(c));
        }
    }
    Ok(None)
}

pub struct RunArgs {
    pub blend: Option<PathBuf>,
    pub empty: bool,
    pub user_prefs: bool,
    pub require_pass: bool,
    pub tool: Option<String>,
    pub expr: Option<String>,
    pub script: Option<PathBuf>,
    pub rest: Vec<String>,
    pub skills: Option<PathBuf>,
}

/// Run a tool/script in headless Blender. Exit codes follow the upstream
/// contract: 0 ran, 1 execution failed, 2 invalid request / Blender missing,
/// 3 --require-pass was requested and the last record lacks pass=true.
pub fn run(args: &RunArgs) -> i32 {
    let roots = skills_roots(args.skills.as_deref());
    let mut script: Option<PathBuf> = args.script.clone();
    if let Some(tool) = args.tool.as_deref() {
        match catalog(&roots).into_iter().find(|(n, _)| n == tool) {
            Some((_, p)) => script = Some(p),
            None => {
                emit_err(&format!(
                    "Unknown headless tool '{tool}'. Run `sophia-blender list`."
                ));
                return 2;
            }
        }
    }
    let exe = match find_blender() {
        Ok(Some(p)) => p,
        Ok(None) => {
            emit_err("Blender not found; run `sophia install blender-skills` or set BLENDER_EXE");
            return 2;
        }
        Err(e) => {
            emit_err(&e);
            return 2;
        }
    };
    let mut cmd = Command::new(&exe);
    cmd.arg("-b");
    if !args.user_prefs {
        cmd.arg("--factory-startup");
    }
    if let Some(b) = &args.blend {
        cmd.arg(b);
    }
    cmd.args(["--python-exit-code", "1"]);
    if args.empty {
        cmd.args([
            "--python-expr",
            "import bpy; bpy.ops.wm.read_factory_settings(use_empty=True)",
        ]);
    }
    match (&args.expr, &script) {
        (Some(e), _) => {
            cmd.args(["--python-expr", e]);
        }
        (None, Some(s)) => {
            cmd.arg("-P");
            cmd.arg(s);
        }
        (None, None) => {
            emit_err("no --tool, script or --expr given");
            return 2;
        }
    }
    cmd.arg("--");
    cmd.args(&args.rest);

    let mut child = match cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn() {
        Ok(c) => c,
        Err(e) => {
            emit_err(&format!("Blender process error: {e}"));
            return 2;
        }
    };
    let stdout = child.stdout.take().expect("stdout is piped");
    let stderr = child.stderr.take();
    // Drain stderr in the background so a full pipe can't deadlock Blender.
    let drain = std::thread::spawn(move || {
        let mut sink: Vec<u8> = Vec::new();
        if let Some(mut es) = stderr {
            let _ = es.read_to_end(&mut sink);
        }
    });

    let mut tail: VecDeque<String> = VecDeque::new();
    let mut free_text: Vec<String> = Vec::new();
    let mut last_ok: Option<bool> = None;
    let mut last_pass: Option<bool> = None;
    for line in BufReader::new(stdout).lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        if line.is_empty() {
            continue;
        }
        if let Some(payload) = line.strip_prefix(MARK) {
            last_ok = json_bool(payload, "ok");
            last_pass = json_bool(payload, "pass");
            println!("{payload}");
            let _ = std::io::stdout().flush();
        } else {
            tail.push_back(line.chars().take(1000).collect());
            if tail.len() > 15 {
                tail.pop_front();
            }
            if args.expr.is_some()
                && !line.starts_with("Blender ")
                && !line.starts_with("Read ")
                && !line.starts_with("Color management")
            {
                free_text.push(line);
            }
        }
    }
    let _ = drain.join();
    let code = match child.wait() {
        Ok(s) => s.code().unwrap_or(1),
        Err(_) => 1,
    };
    if args.expr.is_some() && last_ok.is_none() && !free_text.is_empty() {
        for line in &free_text {
            println!("{line}");
        }
    }
    if code != 0 {
        if last_ok != Some(false) {
            let joined = tail
                .iter()
                .map(|t| format!("\"{}\"", json_escape(t)))
                .collect::<Vec<_>>()
                .join(",");
            println!("{{\"ok\": false, \"returncode\": {code}, \"log_tail\": [{joined}]}}");
        }
        return 1;
    }
    if last_ok.is_none() && args.expr.is_none() {
        emit_err("Script emitted no @@JSON@@ result");
        return 1;
    }
    if args.require_pass && last_pass != Some(true) {
        return 3;
    }
    0
}

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn emit_err(msg: &str) {
    println!("{{\"ok\": false, \"error\": \"{}\"}}", json_escape(msg));
}

/// Cheap field scan of the flat JSON records the tools emit.
fn json_bool(s: &str, key: &str) -> Option<bool> {
    let pat = format!("\"{key}\"");
    let idx = s.find(&pat)? + pat.len();
    let rest = s[idx..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}