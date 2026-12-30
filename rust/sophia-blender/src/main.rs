mod install;
mod render;
mod runner;

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let code = match argv.first().map(|s| s.as_str()) {
        None => {
            usage();
            0
        }
        Some("install") => install::cmd(&argv[1..]),
        Some("list") => list_cmd(&argv[1..]),
        Some("which") => which_cmd(),
        Some("run") => run_cmd(&argv[1..]),
        Some("render") => render::cmd(&argv[1..]),
        Some("-h") | Some("--help") => {
            usage();
            0
        }
        Some(s) if s.starts_with('-') => run_cmd(&argv),
        Some(_) => {
            usage();
            2
        }
    };
    std::process::exit(code);
}

fn usage() {
    println!("sophia-blender — Rust host for the vendored Blender agent skills");
    println!("(upstream: EL4CTEO/blender-skills, MIT — see blender-skills/ATTRIBUTION.md)");
    println!();
    println!("usage:");
    println!("  sophia-blender install [--bundle DIR] [--skills-dir DIR] [--no-blender]");
    println!("  install the skill bundle into the user skill dirs and provision Blender");
    println!("  sophia-blender list [--skills DIR]");
    println!("  list installed headless tools as JSON");
    println!("  sophia-blender which");
    println!("  print the resolved Blender executable");
    println!("  sophia-blender run [--blend F | --empty] [--user-prefs] [--require-pass]");
    println!("                   [--tool NAME | --expr EXPR | SCRIPT.py] [-- ARGS...]");
    println!("  sophia-blender render [--blend F | --empty] --quality preview|standard|high");
    println!("                   [--seconds 1-10] [--fps N] --out FILE.mp4  (queued, capped)");
}

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    let prefix = format!("{flag}=");
    let mut i = 0;
    while i < args.len() {
        if args[i] == flag {
            return args.get(i + 1).cloned();
        }
        if let Some(rest) = args[i].strip_prefix(&prefix) {
            return Some(rest.to_string());
        }
        i += 1;
    }
    None
}

fn list_cmd(args: &[String]) -> i32 {
    let skills = arg_val(args, "--skills").map(std::path::PathBuf::from);
    let roots = runner::skills_roots(skills.as_deref());
    let mut parts: Vec<String> = Vec::new();
    for (name, path) in runner::catalog(&roots) {
        let skill = path
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        parts.push(format!("\"{name}\": \"{skill}\""));
    }
    println!("{{\"ok\": true, \"tools\": {{{}}}}}", parts.join(","));
    0
}

fn which_cmd() -> i32 {
    match runner::find_blender() {
        Ok(Some(p)) => {
            println!("{}", p.display());
            0
        }
        Ok(None) => {
            println!("Blender not found; run `sophia install blender-skills`");
            2
        }
        Err(e) => {
            println!("{e}");
            2
        }
    }
}

fn run_cmd(args: &[String]) -> i32 {
    let mut ra = runner::RunArgs {
        blend: None,
        empty: false,
        user_prefs: false,
        require_pass: false,
        tool: None,
        expr: None,
        script: None,
        rest: Vec::new(),
        skills: None,
    };
    let mut after_dd = false;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].clone();
        if after_dd {
            ra.rest.push(a);
            i += 1;
            continue;
        }
        match a.as_str() {
            "--" => after_dd = true,
            "--blend" => {
                i += 1;
                ra.blend = args.get(i).map(std::path::PathBuf::from);
            }
            "--empty" => ra.empty = true,
            "--user-prefs" => ra.user_prefs = true,
            "--require-pass" => ra.require_pass = true,
            "--tool" => {
                i += 1;
                ra.tool = args.get(i).cloned();
            }
            "--expr" => {
                i += 1;
                ra.expr = args.get(i).cloned();
            }
            "--skills" => {
                i += 1;
                ra.skills = args.get(i).map(std::path::PathBuf::from);
            }
            other => {
                if let Some(rest) = other.strip_prefix("--blend=") {
                    ra.blend = Some(std::path::PathBuf::from(rest));
                } else if let Some(rest) = other.strip_prefix("--tool=") {
                    ra.tool = Some(rest.to_string());
                } else if let Some(rest) = other.strip_prefix("--expr=") {
                    ra.expr = Some(rest.to_string());
                } else if let Some(rest) = other.strip_prefix("--skills=") {
                    ra.skills = Some(std::path::PathBuf::from(rest));
                } else if other.starts_with('-') {
                    eprintln!("sophia-blender: unknown flag {other}");
                    return 2;
                } else if ra.script.is_none() {
                    ra.script = Some(std::path::PathBuf::from(other));
                } else {
                    ra.rest.push(other.to_string());
                }
            }
        }
        i += 1;
    }
    runner::run(&ra)
}