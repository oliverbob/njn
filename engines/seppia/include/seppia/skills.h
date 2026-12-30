#pragma once

#include <fstream>
#include <filesystem>
#include <string>
#include <vector>

namespace seppia::skills {

struct Skill {
    std::string name;
    std::string description;
    std::filesystem::path file;
};

inline Skill parse_skill_file(const std::filesystem::path& file) {
    Skill skill;
    skill.file = file;
    skill.file = file;
    skill.name = file.parent_path().filename().string();
    std::ifstream in(file);
    std::string line;
    if (!std::getline(in, line) || line.find("---") != 0) return skill;
    while (std::getline(in, line)) {
        if (line.find("---") == 0) break;
        const std::size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string key = line.substr(0, colon);
        std::string value = line.substr(colon + 1);
        const auto trim = [](std::string& s) {
            const auto b = s.find_first_not_of(" \t");
            const auto e = s.find_last_not_of(" \t\r\n");
            s = b == std::string::npos ? "" : s.substr(b, e - b + 1);
        };
        trim(key);
        trim(value);
        if (key == "name") skill.name = value;
        else if (key == "description") skill.description = value;
    }
    return skill;
}

inline std::vector<Skill> load_skills(const std::vector<std::filesystem::path>& dirs,
                                      std::size_t cap = 24) {
    std::vector<Skill> skills;
    for (const auto& dir : dirs) {
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
            if (skills.size() >= cap) return skills;
            if (!entry.is_directory()) continue;
            const auto skill_file = entry.path() / "SKILL.md";
            std::error_code fec;
            if (!std::filesystem::is_regular_file(skill_file, fec)) continue;
            skills.push_back(parse_skill_file(skill_file));
        }
    }
    return skills;
}

inline std::vector<std::filesystem::path> default_dirs(
    const std::filesystem::path& workspace, const std::filesystem::path& home = {}) {
    std::vector<std::filesystem::path> dirs;
    if (!home.empty()) {
        dirs.push_back(home / ".config" / "sophia-code" / "skills");
        dirs.push_back(home / ".config" / "seppia" / "skills");
    }
    dirs.push_back(workspace / ".sophia" / "skills");
    dirs.push_back(workspace / ".seppia" / "skills");
    return dirs;
}

}  // namespace seppia::skills