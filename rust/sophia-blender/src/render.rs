//! Headless Blender animation render: quality caps, single-flight queue and
//! MP4 output. Quality tiers: preview = EEVEE (GPU, cheap), standard = 360p
//! Cycles, high = 480p Cycles. Max 10 seconds, enforced here and by the
//! harness tool description.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const SCRIPT: &str = r#"
import bpy, os, math
scene = bpy.context.scene
eng = os.environ.get("SB_ENGINE", "CYCLES")
# guarantee a camera + light so bare scenes render
if not any(o.type == 'CAMERA' for o in scene.objects):
    cam = bpy.data.objects.new("RenderCam", bpy.data.cameras.new("RenderCam"))
    scene.collection.objects.link(cam)
    cam.location = (0, -6, 2)
    cam.rotation_euler = (math.radians(80), 0, 0)
    scene.camera = cam
if not any(o.type == 'LIGHT' for o in scene.objects):
    sun = bpy.data.objects.new("RenderSun", bpy.data.lights.new("RenderSun", 'SUN'))
    sun.data.energy = 3
    sun.rotation_euler = (math.radians(50), 0, math.radians(30))
    scene.collection.objects.link(sun)
scene.render.engine = eng
if eng == "CYCLES":
    c = scene.cycles
    c.samples = int(os.environ.get("SB_SAMPLES", "24"))
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.05
    c.use_denoising = True
scene.render.resolution_x = int(os.environ["SB_W"])
scene.render.resolution_y = int(os.environ["SB_H"])
scene.render.resolution_percentage = 100
scene.render.fps = int(os.environ.get("SB_FPS", "24"))
scene.frame_start = 1
scene.frame_end = int(os.environ["SB_FRAMES"])
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = os.path.join(os.environ["SB_OUT"], "frame_")
bpy.ops.render.render(animation=True)
"#;

pub fn cmd(args: &[String]) -> i32 {
    let mut blend: Option<PathBuf> = None;
    let mut empty = false;
    let mut quality = "standard".to_string();
    let mut seconds: u32 = 4;
    let mut fps: u32 = 24;
    let mut out: Option<PathBuf> = None;
    let mut queue_wait: u64 = 600;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--blend" => {
                i += 1;
                blend = args.get(i).map(PathBuf::from);
            }
            "--empty" => empty = true,
            "--quality" => {
                i += 1;
                quality = args.get(i).cloned().unwrap_or_default();
            }
            "--seconds" => {
                i += 1;
                seconds = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(4);
            }
            "--fps" => {
                i += 1;
                fps = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(24);
            }
            "--out" => {
                i += 1;
                out = args.get(i).map(PathBuf::from);
            }
            "--queue-wait" => {
                i += 1;
                queue_wait = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(600);
            }
            other => {
                eprintln!("sophia-blender render: unknown argument {other}");
                return 2;
            }
        }
        i += 1;
    }

    let seconds = seconds.clamp(1, 10);
    let fps = fps.clamp(1, 30);
    let quality = match quality.as_str() {
        "preview" => "preview",
        "high" => "high",
        _ => "standard",
    };
    let (w, h) = if quality == "high" { (854, 480) } else { (640, 360) };
    let out = match out {
        Some(o) => o,
        None => {
            eprintln!("sophia-blender render: --out FILE.mp4 required");
            return 2;
        }
    };
    let exe = match crate::runner::find_blender() {
        Ok(Some(p)) => p,
        Ok(None) => {
            emit(false, "Blender not found; run `sophia install blender-skills`", "");
            return 2;
        }
        Err(e) => {
            emit(false, &e, "");
            return 2;
        }
    };

    // single-flight queue: one render at a time on this host
    let lock = match acquire_lock(queue_wait) {
        Some(l) => l,
        None => {
            emit(false, "render queue busy; retry later", "");
            return 2;
        }
    };
    let queued = Instant::now();

    let tmp = std::env::temp_dir().join(format!("sophia-blender-render-{}", std::process::id()));
    if let Err(e) = fs::create_dir_all(&tmp) {
        release(&lock);
        emit(false, &format!("temp dir: {e}"), "");
        return 1;
    }
    let script = tmp.join("render_anim.py");
    if let Err(e) = fs::write(&script, SCRIPT) {
        release(&lock);
        emit(false, &format!("script: {e}"), "");
        return 1;
    }
    let frames = seconds * fps;
    let mut engine = if quality == "preview" { "BLENDER_EEVEE" } else { "CYCLES" };
    let samples = if quality == "preview" { 0 } else { 24 };

    let ok = run_one(&exe, &blend, empty, &script, engine, w, h, fps, frames, samples, &tmp);
    let mut note = String::new();
    let ok = if ok.is_none() && engine == "BLENDER_EEVEE" {
        note = "EEVEE unavailable headless; fell back to Cycles 360p.".into();
        engine = "CYCLES";
        run_one(&exe, &blend, empty, &script, engine, w, h, fps, frames, 16, &tmp)
    } else {
        ok
    };
    if ok.is_none() {
        release(&lock);
        let _ = fs::remove_dir_all(&tmp);
        emit(false, &format!("render failed{note}"), "");
        return 1;
    }

    // encode frames -> mp4
    let enc = Command::new("ffmpeg")
        .args([
            "-y", "-loglevel", "error", "-framerate", &fps.to_string(),
            "-i", tmp.join("frame_%04d.png").to_str().unwrap(),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
            "-movflags", "+faststart",
        ])
        .arg(&out)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    let _ = fs::remove_dir_all(&tmp);
    release(&lock);
    if !enc {
        emit(false, "ffmpeg encode failed", "");
        return 1;
    }
    println!(
        "{{\"ok\": true, \"out\": \"{}\", \"engine\": \"{}\", \"resolution\": \"{}x{}\", \"frames\": {}, \"seconds\": {}, \"queued_s\": {}}}",
        out.display(), engine, w, h, frames, seconds, queued.elapsed().as_secs()
    );
    0
}

#[allow(clippy::too_many_arguments)]
fn run_one(
    exe: &Path, blend: &Option<PathBuf>, empty: bool, script: &Path,
    engine: &str, w: u32, h: u32, fps: u32, frames: u32, samples: u32, tmp: &Path,
) -> Option<()> {
    let mut c = Command::new(exe);
    c.arg("-b");
    match blend {
        Some(b) => { c.arg(b); }
        None if empty => {
            c.args(["--python-expr", "import bpy; bpy.ops.wm.read_factory_settings(use_empty=True)"]);
        }
        None => {}
    }
    c.arg("--python-exit-code").arg("1");
    c.arg("--python").arg(script);
    c.env("SB_ENGINE", engine);
    c.env("SB_W", w.to_string());
    c.env("SB_H", h.to_string());
    c.env("SB_FPS", fps.to_string());
    c.env("SB_FRAMES", frames.to_string());
    c.env("SB_SAMPLES", samples.to_string());
    c.env("SB_OUT", tmp);
    let out = c.stdout(Stdio::null()).stderr(Stdio::piped()).output().ok()?;
    if out.status.success() { Some(()) } else { None }
}

fn acquire_lock(wait_secs: u64) -> Option<PathBuf> {
    let home = crate::runner::home()?;
    let dir = home.join(".config").join("njn");
    if fs::create_dir_all(&dir).is_err() {
        return None;
    }
    let lock = dir.join("blender-render.lock");
    let deadline = Instant::now() + Duration::from_secs(wait_secs);
    loop {
        match fs::OpenOptions::new().create_new(true).write(true).open(&lock) {
            Ok(mut f) => {
                let _ = writeln!(f, "pid {}", std::process::id());
                return Some(lock);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                if let Ok(md) = fs::metadata(&lock) {
                    let stale = md
                        .modified()
                        .map(|m| m.elapsed().map(|e| e > Duration::from_secs(900)).unwrap_or(true))
                        .unwrap_or(true);
                    if stale {
                        let _ = fs::remove_file(&lock);
                        continue;
                    }
                }
                if Instant::now() >= deadline {
                    return None;
                }
                std::thread::sleep(Duration::from_secs(2));
            }
            Err(_) => return None,
        }
    }
}

fn release(lock: &Path) {
    let _ = fs::remove_file(lock);
}

fn emit(ok: bool, msg: &str, _extra: &str) {
    println!("{{\"ok\": {ok}, \"error\": \"{}\"}}", msg.replace('\\', "\\\\").replace('"', "\\\""));
}