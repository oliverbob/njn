//! SKILL.md discovery, mirroring tools/skills.h.
use std::path::{Path, PathBuf};

pub struct Skill {
    pub name: String,
    pub description: String,
    pub file: PathBuf,
}

fn trim(s: &str) -> &str {
    s.trim_matches(|c: char| c == ' ' || c == '\t' || c == '\r' || c == '\n')
}

pub fn parse_skill_file(file: &Path) -> Skill {
    let mut skill = Skill {
        name: file.parent().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        description: String::new(),
        file: file.to_path_buf(),
    };
    let Ok(text) = std::fs::read_to_string(file) else { return skill };
    let mut lines = text.lines();
    if lines.next() != Some("---") {
        return skill;
    }
    for line in lines {
        if line.starts_with("---") {
            break;
        }
        let Some(colon) = line.find(':') else { continue };
        let key = trim(&line[..colon]);
        let value = trim(&line[colon + 1..]);
        match key {
            "name" => skill.name = value.into(),
            "description" => skill.description = value.into(),
            _ => {}
        }
    }
    skill
}

pub fn load_skills(dirs: &[PathBuf], cap: usize) -> Vec<Skill> {
    let mut skills = Vec::new();
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(dir) else { continue };
        for entry in entries.flatten() {
            if skills.len() >= cap {
                return skills;
            }
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let skill_file = path.join("SKILL.md");
            if !skill_file.is_file() {
                continue;
            }
            skills.push(parse_skill_file(&skill_file));
        }
    }
    skills
}

pub fn default_dirs(workspace: &Path, home: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(home) = home {
        dirs.push(home.join(".config").join("sophia-code").join("skills"));
        dirs.push(home.join(".config").join("njn").join("skills"));
    }
    dirs.push(workspace.join(".sophia").join("skills"));
    dirs.push(workspace.join(".njn").join("skills"));
    dirs
}
