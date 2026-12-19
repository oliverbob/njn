#pragma once
// HTTP transport: curl process management, SSE streaming, and the chat/agent
// request helpers. Owns no UI state; streaming coordination lives in
// sophon::stream.

#include <cstdio>
#include <string>
#include <functional>
#include <vector>

#include <nlohmann/json.hpp>

#include "sophon/stream.h"

namespace sophon::transport {

using json = nlohmann::json;

struct Config {
    std::string url = "http://127.0.0.1:8003";
    std::string model;
    std::string verbosity;    // reasoning effort: low|medium|high|max ("" = server default)
    long compact_in = 0;      // tokens; >0 → auto-compact once the context exceeds it
    long compact_out = 4096;  // max chars for a compaction recap
    std::vector<std::string> recent_models;  // recently selected models, newest first
};

Config load_config();
void save_config(const Config& c);

struct Proc {
    pid_t pid = -1;
    FILE* fp = nullptr;
    std::string body_path;
};

Proc spawn_curl(const std::string& url, const std::string& body, bool stream, int max_time = 0);
void reap(Proc& p);
void stream_sse(Proc& p, const std::function<void(const std::string&, const json&)>& on);
std::string fetch_text(const std::string& url);

bool chat_stream(const Config& cfg, const json& body,
                 const std::function<void(const std::string&, const json&)>& on);
bool agent_stream(const Config& cfg, const std::string& task, const std::string& workspace,
                  const std::function<void(const std::string&, const json&)>& on,
                  const std::vector<json>& history = {},
                  int session = 0, const std::string& session_tag = "",
                  bool read_only = false, const std::vector<std::string>& images = {});
bool chat_oneshot(const Config& cfg, const json& body, std::string& answer, int max_time = 0);

}  // namespace sophon::transport