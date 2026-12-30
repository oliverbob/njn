//! Speech-to-text backend resolution shared by both sophia frontends.
//!
//! Three interchangeable whisper CLI dialects are supported (full story in
//! `docs/voice.md`):
//!
//! | backend       | binary                 | notes                                        |
//! |---------------|------------------------|----------------------------------------------|
//! | `whisper`     | `whisper`              | OpenAI whisper CLI (PyTorch) — the           |
//! |               |                        | historical default                           |
//! | `ctranslate2` | `whisper-ctranslate2`  | same flags, CTranslate2 runtime, ~4x faster  |
//! |               |                        | on CPU, no GPU needed                        |
//! | `whisper-cpp` | `whisper-cli`          | fastest CPU inference; different flag        |
//! |               |                        | dialect (`-m -l -f -otxt -of`)               |
//!
//! `SOPHIA_STT_BACKEND` in `.env` picks one (`auto`/unset probes in table
//! order); `tools/voice-setup.sh` installs whichever is chosen. Both
//! frontends — the TUI mic key (sophia-cli) and the harness voice loop /
//! attachment transcriber (sophia-harness) — resolve through here, so a
//! voice utterance gets the same treatment no matter where it came from.
//!
//! Everything the setup script installs lives under [`stt_dir`]
//! (`~/.local/share/sophia/stt` by default): a python venv, the whisper.cpp
//! build, and pre-downloaded models. Nothing goes into the repo.

use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    /// OpenAI whisper CLI (PyTorch). Flags: `--model`, `--language`,
    /// `--task`, `--output_format`, `--output_dir`, `--device`, `--fp16`.
    OpenaiWhisper,
    /// whisper-ctranslate2 (CTranslate2). Same flag surface as above plus
    /// `--model_directory` / `--local_files_only`; no `--fp16`.
    Ctranslate2,
    /// whisper.cpp (`whisper-cli`). Flags: `-m`, `-l`, `-f`, `-otxt`, `-of`.
    WhisperCpp,
}

impl Backend {
    pub fn name(self) -> &'static str {
        match self {
            Backend::OpenaiWhisper => "whisper",
            Backend::Ctranslate2 => "ctranslate2",
            Backend::WhisperCpp => "whisper-cpp",
        }
    }

    /// Parse a `SOPHIA_STT_BACKEND` value (case-insensitive, a few aliases).
    pub fn parse(s: &str) -> Option<Backend> {
        match s.trim().to_ascii_lowercase().as_str() {
            "whisper" | "openai" | "openai-whisper" => Some(Backend::OpenaiWhisper),
            "ctranslate2" | "ct2" | "faster-whisper" => Some(Backend::Ctranslate2),
            "whisper-cpp" | "whispercpp" | "whisper_cpp" | "cpp" => Some(Backend::WhisperCpp),
            _ => None,
        }
    }
}

/// Where `tools/voice-setup.sh` installs things (venv, whisper.cpp build,
/// pre-downloaded models). `SOPHIA_STT_DIR` overrides.
pub fn stt_dir() -> PathBuf {
    let from_env = std::env::var("SOPHIA_STT_DIR")
        .unwrap_or_default()
        .trim()
        .to_string();
    if !from_env.is_empty() {
        return PathBuf::from(from_env);
    }
    match std::env::var("HOME") {
        Ok(home) => PathBuf::from(home).join(".local/share/sophia/stt"),
        Err(_) => PathBuf::from(".local/share/sophia/stt"),
    }
}

/// A resolved backend + model, ready to transcribe with.
#[derive(Debug)]
pub struct Plan {
    pub backend: Backend,
    pub bin: PathBuf,
    /// Model as configured (`SOPHIA_WHISPER_MODEL`, default `base`).
    pub model: String,
    /// Pre-downloaded model location when the setup script has put one on
    /// disk: a CTranslate2 model directory, or the whisper.cpp ggml file.
    /// `None` = let the backend resolve/download the model by name.
    pub model_path: Option<PathBuf>,
}

fn model_name() -> String {
    let m = std::env::var("SOPHIA_WHISPER_MODEL")
        .unwrap_or_default()
        .trim()
        .to_string();
    if m.is_empty() {
        "base".to_string()
    } else {
        m
    }
}

/// Spoken-language policy, straight from the environment (`.env` is the
/// source of truth): `SOPHIA_WHISPER_LANGUAGE` — "auto"/empty means let
/// whisper detect (the models are multilingual, 99 languages except the .en
/// variants); any other value pins that language. Unset defaults to "en" so
/// existing setups keep their behaviour.
pub fn language_from_env() -> Option<String> {
    match std::env::var("SOPHIA_WHISPER_LANGUAGE") {
        Ok(v) => {
            let v = v.trim();
            if v.is_empty() || v.eq_ignore_ascii_case("auto") || v.eq_ignore_ascii_case("detect") {
                None
            } else {
                Some(v.to_string())
            }
        }
        Err(_) => Some("en".to_string()),
    }
}

/// Resident STT server (`SOPHIA_WHISPER_SERVER`, e.g. http://127.0.0.1:8290):
/// when set, turns transcribe over HTTP instead of spawning the CLI, so the
/// model (and its CUDA context) stays loaded between turns. None when unset.
pub fn server_url() -> Option<String> {
    std::env::var("SOPHIA_WHISPER_SERVER")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
}

/// Find `name` on PATH.
fn on_path(name: &str) -> Option<PathBuf> {
    let path = std::env::var("PATH").unwrap_or_default();
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

/// First hit among `names`, searched on PATH first, then in `extra_dirs`.
fn find(names: &[&str], extra_dirs: &[PathBuf]) -> Option<PathBuf> {
    for name in names {
        if let Some(p) = on_path(name) {
            return Some(p);
        }
        for dir in extra_dirs {
            let cand = dir.join(name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

/// whisper.cpp model aliases: `turbo` is the short name for large-v3-turbo.
/// Everything else passes through (quantized suffixes like `medium-q5_0`
/// are valid ggml model names too).
fn ggml_name(model: &str) -> &str {
    if model == "turbo" {
        "large-v3-turbo"
    } else {
        model
    }
}

/// Resolve the STT backend for this process.
///
/// Order:
/// 1. hard binary override — `SOPHIA_WHISPER_BIN`, then `SOPHIA_WHISPER`
///    (legacy knobs; an explicit binary always speaks the openai-whisper CLI)
/// 2. `SOPHIA_STT_BACKEND` — `whisper` / `ctranslate2` / `whisper-cpp`,
///    or `auto`/unset: probe in that order and take the first hit
///
/// `None` means nothing is installed: the caller should tell the user to run
/// `./run.sh voice`.
pub fn resolve() -> Option<Plan> {
    let dir = stt_dir();
    let model = model_name();

    // Hard binary override wins over everything (legacy knobs); an explicit
    // binary always speaks the openai-whisper CLI.
    for var in ["SOPHIA_WHISPER_BIN", "SOPHIA_WHISPER"] {
        let Ok(value) = std::env::var(var) else {
            continue;
        };
        let value = value.trim().to_string();
        if value.is_empty() {
            continue;
        }
        let bin = if value.contains('/') {
            let p = Path::new(&value);
            if p.is_file() {
                Some(p.to_path_buf())
            } else {
                None
            }
        } else {
            on_path(&value)
        };
        if let Some(bin) = bin {
            return Some(Plan {
                backend: Backend::OpenaiWhisper,
                bin,
                model,
                model_path: None,
            });
        }
    }

    let wanted = std::env::var("SOPHIA_STT_BACKEND")
        .unwrap_or_default()
        .trim()
        .to_string();
    let order: Vec<Backend> = if wanted.is_empty() || wanted == "auto" {
        // Compatibility first: whatever a previous sophia install used.
        vec![
            Backend::OpenaiWhisper,
            Backend::Ctranslate2,
            Backend::WhisperCpp,
        ]
    } else {
        match Backend::parse(&wanted) {
            Some(b) => vec![b],
            None => return None,
        }
    };

    for backend in order {
        let names: Vec<&str> = match backend {
            Backend::OpenaiWhisper => vec!["whisper"],
            Backend::Ctranslate2 => vec!["whisper-ctranslate2"],
            Backend::WhisperCpp => vec!["whisper-cli", "whisper-cpp"],
        };
        let extra_dirs: Vec<PathBuf> = match backend {
            Backend::WhisperCpp => vec![dir.join("src/whisper.cpp/build/bin")],
            _ => vec![dir.join("venv/bin")],
        };
        let Some(bin) = find(&names, &extra_dirs) else {
            continue;
        };
        // Pre-downloaded model, when the setup script has put one on disk.
        let model_path = match backend {
            Backend::Ctranslate2 => {
                let d = dir.join("models/ctranslate2").join(&model);
                if d.is_dir() {
                    Some(d)
                } else {
                    None
                }
            }
            Backend::WhisperCpp => {
                let f = dir
                    .join("models/whisper-cpp")
                    .join(format!("ggml-{}.bin", ggml_name(&model)));
                if f.is_file() {
                    Some(f)
                } else {
                    None
                }
            }
            Backend::OpenaiWhisper => None,
        };
        return Some(Plan {
            backend,
            bin,
            model,
            model_path,
        });
    }
    None
}

/// Build the argument list for transcribing `wav` into `out_dir`; the
/// transcript lands in `<out_dir>/<wav stem>.txt` for every backend.
///
/// `lang`: spoken language, `None` = auto-detect. `device`: only meaningful
/// for the PyTorch/CTranslate2 backends (`cpu`/`cuda`); whisper.cpp is
/// CPU-only as built by the setup script.
pub fn argv(
    plan: &Plan,
    wav: &Path,
    out_dir: &Path,
    lang: Option<&str>,
    device: Option<&str>,
) -> Vec<String> {
    let mut a: Vec<String> = Vec::new();
    match plan.backend {
        Backend::OpenaiWhisper => {
            a.push(wav.display().to_string());
            a.push("--model".to_string());
            a.push(plan.model.clone());
            if let Some(l) = lang {
                a.push("--language".to_string());
                a.push(l.to_string());
            }
            a.push("--task".to_string());
            a.push("transcribe".to_string());
            a.push("--output_format".to_string());
            a.push("txt".to_string());
            a.push("--output_dir".to_string());
            a.push(out_dir.display().to_string());
            if let Some(d) = device {
                a.push("--device".to_string());
                a.push(d.to_string());
                if d == "cpu" {
                    // fp16 is meaningless (and an error) on CPU
                    a.push("--fp16".to_string());
                    a.push("False".to_string());
                }
            }
        }
        Backend::Ctranslate2 => {
            a.push(wav.display().to_string());
            a.push("--model".to_string());
            a.push(plan.model.clone());
            if let Some(l) = lang {
                a.push("--language".to_string());
                a.push(l.to_string());
            }
            a.push("--task".to_string());
            a.push("transcribe".to_string());
            a.push("--output_format".to_string());
            a.push("txt".to_string());
            a.push("--output_dir".to_string());
            a.push(out_dir.display().to_string());
            if let Some(p) = &plan.model_path {
                a.push("--model_directory".to_string());
                a.push(p.display().to_string());
                a.push("--local_files_only".to_string());
                a.push("True".to_string());
            }
            if let Some(d) = device {
                a.push("--device".to_string());
                a.push(d.to_string());
            }
        }
        Backend::WhisperCpp => {
            let model = match &plan.model_path {
                Some(p) => p.display().to_string(),
                None => ggml_name(&plan.model).to_string(),
            };
            a.push("--model".to_string());
            a.push(model);
            a.push("--language".to_string());
            a.push(lang.unwrap_or("auto").to_string());
            a.push("--file".to_string());
            a.push(wav.display().to_string());
            a.push("--output-txt".to_string());
            let stem = wav
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "utterance".to_string());
            a.push("--output-file".to_string());
            a.push(out_dir.join(stem).display().to_string());
        }
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_backend_names() {
        assert_eq!(Backend::parse("whisper"), Some(Backend::OpenaiWhisper));
        assert_eq!(Backend::parse("ctranslate2"), Some(Backend::Ctranslate2));
        assert_eq!(Backend::parse("whisper-cpp"), Some(Backend::WhisperCpp));
        assert_eq!(Backend::parse("nonsense"), None);
    }

    #[test]
    fn turbo_aliases_to_large_v3_turbo() {
        assert_eq!(ggml_name("turbo"), "large-v3-turbo");
        assert_eq!(ggml_name("base"), "base");
        assert_eq!(ggml_name("medium-q5_0"), "medium-q5_0");
    }

    fn plan(backend: Backend, model_path: Option<&str>) -> Plan {
        Plan {
            backend,
            bin: PathBuf::from("/bin/true"),
            model: "base".to_string(),
            model_path: model_path.map(PathBuf::from),
        }
    }

    #[test]
    fn argv_whisper_cpp_shape() {
        let p = plan(Backend::WhisperCpp, Some("/m/ggml-base.bin"));
        let a = argv(&p, Path::new("/tmp/utt-1.wav"), Path::new("/tmp/out"), Some("en"), None);
        assert_eq!(
            a,
            vec![
                "--model",
                "/m/ggml-base.bin",
                "--language",
                "en",
                "--file",
                "/tmp/utt-1.wav",
                "--output-txt",
                "--output-file",
                "/tmp/out/utt-1"
            ]
        );
    }

    #[test]
    fn argv_openai_shape_with_device() {
        let p = plan(Backend::OpenaiWhisper, None);
        let a = argv(&p, Path::new("/tmp/u.wav"), Path::new("/tmp/out"), Some("en"), Some("cpu"));
        assert_eq!(
            a,
            vec![
                "/tmp/u.wav",
                "--model",
                "base",
                "--language",
                "en",
                "--task",
                "transcribe",
                "--output_format",
                "txt",
                "--output_dir",
                "/tmp/out",
                "--device",
                "cpu",
                "--fp16",
                "False",
            ]
        );
    }

    #[test]
    fn argv_ctranslate2_uses_local_model_dir() {
        let p = plan(Backend::Ctranslate2, Some("/m/ctr2/base"));
        let a = argv(&p, Path::new("/tmp/u.wav"), Path::new("/tmp/out"), None, None);
        assert!(a.contains(&"--model_directory".to_string()));
        assert!(a.contains(&"/m/ctr2/base".to_string()));
        assert!(a.contains(&"--local_files_only".to_string()));
        assert!(!a.iter().any(|x| x == "--fp16"));
    }
}
