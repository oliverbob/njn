use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::runner;

pub fn cmd(args: &[String]) -> i32 {
    let mut bundle: Option<String> = None;
    let mut skills_dir: Option<String> = None;
    let mut no_blender = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bundle" => {
                i += 1;
                bundle = args.get(i).cloned();
            }
            "--skills-dir" => {
                i += 1;
                skills_dir = args.get(i).cloned();
            }
            "--no-blender" => no_blender = true,
            other => {
                eprintln!("sophia-blender install: unknown argument {other}");
                return 2;
            }
        }
        i += 1;
    }
    let bundle = match bundle {
        Some(b) => PathBuf::from(b),
        None => match std::env::var_os("SOPHIA_BLENDER_SKILLS") {
            Some(v) => PathBuf::from(v),
            None => match std::env::var_os("SOPHIA_REPO") {
                Some(r) => PathBuf::from(r).join("blender-skills"),
                None => {
                    eprintln!("sophia-blender install: --bundle DIR required (or set SOPHIA_REPO)");
                    return 2;
                }
            },
        },
    };
    let src = bundle.join("skills");
    if !src.is_dir() {
        eprintln!("sophia-blender install: {} has no skills/ dir", bundle.display());
        return 2;
    }
    let dest_root = match skills_dir {
        Some(d) => PathBuf::from(d),
        None => match runner::home() {
            Some(h) => h.join(".config").join("njn").join("skills"),
            None => {
                eprintln!("sophia-blender install: no HOME and no --skills-dir");
                return 2;
            }
        },
    };
    if let Err(e) = fs::create_dir_all(&dest_root) {
        eprintln!("sophia-blender install: create {}: {e}", dest_root.display());
        return 1;
    }
    let entries = match fs::read_dir(&src) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("sophia-blender install: read {}: {e}", src.display());
            return 1;
        }
    };
    let mut copied = 0usize;
    for ent in entries {
        let ent = match ent {
            Ok(e) => e,
            Err(_) => continue,
        };
        let path = ent.path();
        if !path.is_dir() {
            continue;
        }
        let name = match path.file_name() {
            Some(n) => n.to_string_lossy().to_string(),
            None => continue,
        };
        if !name.starts_with("blender-") {
            continue;
        }
        let dest = dest_root.join(&name);
        if dest.exists() {
            if let Err(e) = fs::remove_dir_all(&dest) {
                eprintln!("sophia-blender install: remove {}: {e}", dest.display());
                return 1;
            }
        }
        if let Err(e) = copy_tree(&path, &dest) {
            eprintln!("sophia-blender install: copy {name}: {e}");
            return 1;
        }
        copied += 1;
    }
    println!("installed {copied} skills -> {}", dest_root.display());
    if !no_blender {
        ensure_blender();
    }
    0
}

fn copy_tree(src: &Path, dst: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dst)?;
    for ent in fs::read_dir(src)? {
        let ent = ent?;
        let to = dst.join(ent.file_name());
        if ent.file_type()?.is_dir() {
            copy_tree(&ent.path(), &to)?;
        } else {
            fs::copy(ent.path(), &to)?;
        }
    }
    Ok(())
}

fn ensure_blender() {
    if let Ok(Some(p)) = runner::find_blender() {
        println!("blender already present: {}", p.display());
        return;
    }
    if pkg_install() {
        return;
    }
    portable_install();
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

fn uid() -> Option<u32> {
    let out = Command::new("id").arg("-u").output().ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

/// Try the system package manager first. Returns true on success.
fn pkg_install() -> bool {
    let pm: Option<(&str, &[&str])> = if which("pacman").is_some() {
        Some(("pacman", &["-S", "--noconfirm", "blender"]))
    } else if which("apt-get").is_some() {
        Some(("apt-get", &["install", "-y", "blender"]))
    } else if which("dnf").is_some() {
        Some(("dnf", &["install", "-y", "blender"]))
    } else if which("zypper").is_some() {
        Some(("zypper", &["--non-interactive", "install", "blender"]))
    } else {
        None
    };
    let (name, extra) = match pm {
        Some(x) => x,
        None => return false,
    };
    let mut cmd = match uid() {
        Some(0) => {
            let mut c = Command::new(name);
            c.args(extra);
            c
        }
        _ => {
            let sudo_ok = Command::new("sudo")
                .arg("-n")
                .arg("true")
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if sudo_ok {
                let mut c = Command::new("sudo");
                c.arg(name);
                c.args(extra);
                c
            } else if which("pkexec").is_some() {
                let mut c = Command::new("pkexec");
                c.arg(name);
                c.args(extra);
                c
            } else {
                eprintln!("no privilege escalation for {name}; falling back to portable install");
                return false;
            }
        }
    };
    eprintln!("running: {cmd:?}");
    let ok = cmd.status().map(|s| s.success()).unwrap_or(false);
    ok && which("blender").is_some()
}

/// Root-free fallback: official portable tarball into ~/.local/share.
fn portable_install() {
    let Some(h) = runner::home() else {
        eprintln!("no HOME for portable install");
        return;
    };
    let dest = h.join(".local").join("share").join("sophia-blender");
    if let Err(e) = fs::create_dir_all(&dest) {
        eprintln!("portable install: create {}: {e}", dest.display());
        return;
    }
    let url = "https://download.blender.org/release/Blender5.3/blender-5.3.0-linux-x64.tar.xz";
    let tarball = dest.join("blender-5.3.0-linux-x64.tar.xz");
    let mut dl = if which("curl").is_some() {
        let mut c = Command::new("curl");
        c.arg("-fL").arg("-o").arg(&tarball).arg(url);
        c
    } else if which("wget").is_some() {
        let mut c = Command::new("wget");
        c.arg("-O").arg(&tarball).arg(url);
        c
    } else {
        eprintln!("portable install: need curl or wget");
        return;
    };
    if !dl.status().map(|s| s.success()).unwrap_or(false) {
        eprintln!("portable install: download failed: {url}");
        return;
    }
    let ok = Command::new("tar")
        .arg("-xJf")
        .arg(&tarball)
        .arg("-C")
        .arg(&dest)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if ok {
        let _ = fs::remove_file(&tarball);
        println!("portable Blender extracted to {}", dest.display());
        println!("binary: {}/blender-5.3.0-linux-x64/blender", dest.display());
    } else {
        eprintln!("portable install: extraction failed");
    }
}