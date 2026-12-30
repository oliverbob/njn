#pragma once

#include "serve/openai.h"

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::serve {

struct AgentOptions {
    bool enabled = false;
    std::filesystem::path workspace;
    std::vector<std::filesystem::path> extra_roots;
    bool bash = false;
    int max_turns = 32;
    int bash_timeout_s = 120;
    std::vector<std::filesystem::path> skill_dirs;
    std::string session_name;  // unique per-server identity for cross-agent communication
    int session_num = 0;       // client-supplied session ordinal; >0 → "Sophia Agent-<dir>-s<N><tag>"
    std::string session_tag;   // short random suffix appended to the session ordinal (e.g. "as5")
    bool read_only = false;    // plan mode: read/search tools only, no writes or bash
    int subagent_depth = 2;    // `task` nesting cap (0 disables the tool); mirrors AGENT_SUBAGENT_DEPTH
    int subagent_turns = 16;   // per-subagent turn cap; mirrors AGENT_SUBAGENT_TURNS
};

// Generates a unique session name (e.g. "sophia-3f9a2c") for one agent server instance.
std::string make_agent_session_name();

struct AgentSkill {
    std::string name;
    std::string description;
    std::filesystem::path file;
};

struct ToolOutcome {
    bool ok = false;
    std::string output;
};

Json agent_tool_schemas(bool include_bash, bool read_only = false, bool allow_task = false);

ToolOutcome agent_execute_tool(std::string_view name, const Json& arguments,
                               const AgentOptions& options);

std::vector<AgentSkill> load_agent_skills(const AgentOptions& options);

std::string agent_system_prompt(const AgentOptions& options, std::string_view model_id,
                                const std::vector<AgentSkill>& skills);

}  // namespace seppia::serve