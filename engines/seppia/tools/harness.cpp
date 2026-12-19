// sophia_harness — OpenAI-compatible harness proxy.
//
// Serves /v1/chat/completions and /v1/models by forwarding to an upstream
// OpenAI-compatible API (e.g. ollama) over plain HTTP, streaming the SSE back
// to the caller, and appending a final harness event with generation details
// (first-byte / total latency, upstream usage). Used by run.sh when no local
// model weights are present: the harness itself holds no model; every request
// names the model it wants in the OpenAI `model` field.
//
// Copyright © 2026 Bob Reyes | Datu Gyud. Licensed under the Sophia Business
// License 1.0 (SBL-1.0, see LICENSE-SOPHIA): free for personal, academic, and
// sub-$1M-total-finance production use; converts to Apache-2.0 after 4 years.
#include <httplib.h>

#include <nlohmann/json.hpp>

#include "seppia/skills.h"

#include <atomic>
#include <atomic>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <ifaddrs.h>
#include <mutex>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <algorithm>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unistd.h>
#include <vector>

namespace {

using json = nlohmann::json;
using clock = std::chrono::steady_clock;

std::atomic<int> g_active{0};

struct UpstreamConfig {
    std::string base;
    std::string model;
    std::string key;
};

std::mutex g_cfg_mtx;
UpstreamConfig g_cfg;
int g_port = 0;
std::vector<std::string> g_own_ips{"127.0.0.1", "0.0.0.0", "localhost"};
std::vector<std::filesystem::path> g_skill_roots;

void collect_own_ips() {
    ifaddrs* ifa = nullptr;
    if (getifaddrs(&ifa) != 0) return;
    for (ifaddrs* it = ifa; it != nullptr; it = it->ifa_next) {
        if (!it->ifa_addr || it->ifa_addr->sa_family != AF_INET) continue;
        char buf[INET_ADDRSTRLEN] = {0};
        if (inet_ntop(AF_INET, &reinterpret_cast<sockaddr_in*>(it->ifa_addr)->sin_addr, buf, sizeof(buf)) == nullptr) continue;
        g_own_ips.push_back(buf);
    }
    freeifaddrs(ifa);
}

UpstreamConfig get_cfg() {
    std::lock_guard<std::mutex> lk(g_cfg_mtx);
    return g_cfg;
}

std::string cfg_path() {
    const char* home = std::getenv("HOME");
    if (!home || !*home) return {};
    return std::string(home) + "/.config/sophia/harness-upstream.json";
}

void load_cfg_file(std::string& base, std::string& model) {
    const std::string path = cfg_path();
    if (path.empty()) return;
    std::ifstream f(path);
    if (!f) return;
    json j;
    try {
        f >> j;
    } catch (...) {
        return;
    }
    if (!j.is_object()) return;
    base = j.value("upstream", base);
    model = j.value("model", model);
}

void save_cfg_file(const std::string& base, const std::string& model) {
    const std::string path = cfg_path();
    if (path.empty()) return;
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(path).parent_path());
    json out = {{"upstream", base}, {"model", model}};
    std::ofstream f(path);
    if (f) f << out.dump();
}

bool usable_base(const std::string& base) {
    if (base.rfind("http://", 0) != 0 && base.rfind("https://", 0) != 0) return false;
    return base.find('\'') == std::string::npos && base.find('\n') == std::string::npos;
}

std::string read_all(FILE* f);
void note_usage(const json& reply);

bool chat_once_with(const std::string& base, const std::string& key, const json& body, json& out) {
    char tpl[] = "/tmp/sophia-harness-XXXXXX";
    const int tfd = mkstemp(tpl);
    if (tfd < 0) return false;
    const std::string payload = body.dump();
    if (write(tfd, payload.data(), payload.size()) < 0) {
        close(tfd);
        unlink(tpl);
        return false;
    }
    close(tfd);
    for (int attempt = 0; attempt < 2; ++attempt) {
        std::string cmd = "curl -sS -m 300 --connect-timeout 5";
        if (!key.empty()) cmd += " -H 'Authorization: Bearer " + key + "'";
        cmd += " --data-binary @" + std::string(tpl) + " '" + base + "/chat/completions'";
        FILE* pipe = popen(cmd.c_str(), "r");
        if (!pipe) {
            unlink(tpl);
            return false;
        }
        std::string raw = read_all(pipe);
        pclose(pipe);
        if (!raw.empty()) {
            try {
                out = json::parse(raw);
                if (out.is_object()) {
                    unlink(tpl);
                    note_usage(out);
                    return true;
                }
            } catch (...) {
            }
        }
        if (attempt == 0) std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    unlink(tpl);
    return false;
}

bool upstream_chat_once(const json& body, json& out) {
    const UpstreamConfig cfg = get_cfg();
    if (cfg.base.empty()) return false;
    return chat_once_with(cfg.base, cfg.key, body, out);
}

struct ActiveGuard {
    std::atomic<int>& n;
    ~ActiveGuard() { --n; }
};

std::string load_web_ui() {
    std::string paths[3];
    if (const char* dir = std::getenv("SEPPIA_WEB_DIR")) paths[0] = std::string(dir) + "/index.html";
    paths[1] = "web/index.html";
    paths[2] = "index.html";
    for (const std::string& path : paths) {
        if (path.empty()) continue;
        std::ifstream f(path, std::ios::binary);
        if (!f) continue;
        std::ostringstream buf;
        buf << f.rdbuf();
        return buf.str();
    }
    return {};
}

struct State {
    FILE* pipe = nullptr;
    std::string tpl;
    clock::time_point start{};
    bool first_byte = false;
    double first_byte_ms = -1.0;
    json usage = json::object();
};

// Spawn `curl -sN` against the upstream and hand back the read end.
FILE* open_upstream_stream(const std::string& upstream_base, const std::string& body_path,
                           const std::string& auth) {
    std::string cmd = "curl -sN -H 'Content-Type: application/json'";
    if (!auth.empty()) cmd += " -H 'Authorization: Bearer " + auth + "'";
    cmd += " --data-binary @" + body_path + " '" + upstream_base + "/chat/completions'";
    return popen(cmd.c_str(), "r");
}

std::string read_all(FILE* f) {
    std::string out;
    char buf[16384];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) out.append(buf, n);
    return out;
}

// Scan SSE lines for the last embedded usage object.
void scan_usage(State* st, const char* data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        if (data[i] != '{') continue;
        size_t j = i;
        int depth = 0;
        bool in_str = false, esc = false;
        for (; j < len; ++j) {
            char c = data[j];
            if (in_str) {
                if (esc) esc = false;
                else if (c == '\\') esc = true;
                else if (c == '"') in_str = false;
                continue;
            }
            if (c == '"') in_str = true;
            else if (c == '{') ++depth;
            else if (c == '}') {
                --depth;
                if (depth == 0) break;
            }
        }
        if (depth != 0 || j >= len) continue;
        std::string obj(data + i, j - i + 1);
        if (obj.find("\"usage\"") == std::string::npos) continue;
        try {
            json parsed = json::parse(obj);
            if (parsed.contains("usage") && parsed["usage"].is_object())
                st->usage = parsed["usage"];
        } catch (...) {}
        i = j;
    }
}

void handle_chat(const httplib::Request& req, httplib::Response& res, const std::string& auth) {
    const UpstreamConfig cfg = get_cfg();
    json body;
    try {
        body = json::parse(req.body.empty() ? std::string("{}") : req.body);
    } catch (...) {
        res.status = 400;
        res.set_content("{\"error\":\"bad json\"}", "application/json");
        return;
    }
    if (body.contains("model") && !body["model"].get<std::string>().empty()) {
        // caller chose the model via the api
    } else if (!cfg.model.empty()) {
        body["model"] = cfg.model;
    } else {
        res.status = 400;
        res.set_content("{\"error\":\"no model: set 'model' in the request or --model\"}",
                        "application/json");
        return;
    }

    char tpl[] = "/tmp/sophia-harness-XXXXXX";
    int tfd = mkstemp(tpl);
    if (tfd < 0) {
        res.status = 500;
        res.set_content("{\"error\":\"mkstemp failed\"}", "application/json");
        return;
    }
    std::string body_str = body.dump();
    if (write(tfd, body_str.data(), body_str.size()) < 0) {}
    close(tfd);
    FILE* pipe = open_upstream_stream(cfg.base, tpl, auth.empty() ? cfg.key : auth);
    if (!pipe) {
        res.status = 502;
        res.set_content("{\"error\":\"upstream spawn failed\"}", "application/json");
        return;
    }

    auto state = std::make_shared<State>();
    state->pipe = pipe;
    state->tpl = tpl;
    state->start = clock::now();

    res.set_header("Cache-Control", "no-cache");
    auto guard = std::make_shared<ActiveGuard>(ActiveGuard{g_active});
    res.set_content_provider(
        "text/event-stream",
        [state, guard](size_t, httplib::DataSink& sink) {
            std::string line;
            while (line.size() < 4096) {
                int c = std::fgetc(state->pipe);
                if (c == EOF) break;
                line.push_back(static_cast<char>(c));
                if (c == '\n') break;
            }
            if (line.empty()) {
                std::remove(state->tpl.c_str());
                double total_ms = std::chrono::duration<double, std::milli>(
                                      clock::now() - state->start).count();
                json detail = {{"first_byte_ms", state->first_byte_ms},
                               {"total_ms", total_ms},
                               {"usage", state->usage}};
                std::string tail = "data: {\"harness\":" + detail.dump() + "}\n\n";
                sink.write(tail.data(), tail.size());
                sink.done();
                return false;
            }
            if (!state->first_byte) {
                state->first_byte = true;
                state->first_byte_ms = std::chrono::duration<double, std::milli>(
                                           clock::now() - state->start).count();
            }
            scan_usage(state.get(), line.data(), line.size());
            return sink.write(line.data(), line.size());
        });
}

constexpr int k_agent_max_turns_default = 16;
constexpr int k_agent_timeout_s = 900;
constexpr std::size_t k_agent_result_bytes = 4096;
constexpr std::size_t k_agent_total_bytes = 256 * 1024;

struct ToolResult {
    bool ok = false;
    std::string output;
};

std::string agent_expand(const std::string& p) {
    if (p == "~" || p.rfind("~/", 0) == 0) {
        const char* home = std::getenv("HOME");
        if (home && *home) return std::string(home) + p.substr(1);
    }
    return p;
}

std::string agent_canon(const std::string& p) {
    std::error_code ec;
    const std::filesystem::path c = std::filesystem::weakly_canonical(std::filesystem::path(p), ec);
    if (ec) return {};
    return c.string();
}

json agent_tools_schema() {
    return json::array({
        {{"type", "function"}, {"function", {{"name", "list_dir"},
                                            {"description", "List entries of a directory."},
                                            {"parameters", {{"type", "object"},
                                                             {"properties",
                                                              {{"path", {{"type", "string"}}}}}}}}}},
        {{"type", "function"}, {"function", {{"name", "read_file"},
                                            {"description", "Read a text file (max 64 KiB)."},
                                            {"parameters",
                                             {{"type", "object"},
                                              {"properties", {{"path", {{"type", "string"}}}}},
                                              {"required", json::array({"path"})}}}}}},
        {{"type", "function"}, {"function", {{"name", "write_file"},
                                            {"description", "Write a text file."},
                                            {"parameters",
                                             {{"type", "object"},
                                              {"properties",
                                               {{"path", {{"type", "string"}}},
                                                {"content", {{"type", "string"}}}}},
                                              {"required", json::array({"path", "content"})}}}}}},
        {{"type", "function"}, {"function", {{"name", "bash"},
                                            {"description",
                                             "Run a shell command with the workspace as cwd "
                                             "(10 s timeout)."},
                                            {"parameters",
                                             {{"type", "object"},
                                              {"properties",
                                               {{"command", {{"type", "string"}}}}},
                                              {"required", json::array({"command"})}}}}}},
        {{"type", "function"}, {"function", {{"name", "set_workspace"},
                                            {"description",
                                             "Change the active workspace directory."},
                                            {"parameters",
                                             {{"type", "object"},
                                              {"properties",
                                               {{"path", {{"type", "string"}}}}},
                                              {"required", json::array({"path"})}}}}}},
    });
}

ToolResult agent_run_tool(const std::string& name, const json& args, const std::string& ws) {
    if (name == "set_workspace") {
        const std::string want = agent_expand(args.value("path", std::string()));
        const std::string canon = agent_canon(want);
        if (canon.empty() || !std::filesystem::is_directory(canon))
            return {false, "not a directory: " + want};
        return {true, canon};
    }
    std::string joined = args.value("path", std::string("."));
    std::string target;
    if (name != "bash") {
        if (!joined.empty() && joined[0] != '/') joined = ws + "/" + joined;
        target = agent_canon(agent_expand(joined));
        const bool in_ws = !target.empty() && (target == ws || target.rfind(ws + "/", 0) == 0);
        bool in_skill = false;
        for (const auto& root : g_skill_roots) {
            if (!target.empty() && target.rfind(root.string() + "/", 0) == 0) in_skill = true;
        }
        const bool read_only_tool = (name == "read_file" || name == "list_dir");
        if (target.empty() || !(in_ws || (in_skill && read_only_tool)))
            return {false, "outside workspace: " + args.value("path", std::string("."))};
    }
    if (name == "list_dir") {
        std::string out;
        std::size_t n = 0;
        try {
            for (const auto& e : std::filesystem::directory_iterator(target)) {
                if (++n > 200) {
                    out += "... (truncated)\n";
                    break;
                }
                out += e.path().filename().string() + (e.is_directory() ? "/" : "") + "\n";
            }
        } catch (const std::exception& e) {
            return {false, e.what()};
        }
        return {true, out.empty() ? "(empty)" : out};
    }
    if (name == "read_file") {
        std::ifstream f(target, std::ios::binary);
        if (!f) return {false, "cannot open: " + joined};
        std::string out;
        std::string line;
        while (out.size() < 64 * 1024 && std::getline(f, line)) {
            out += line;
            out += '\n';
        }
        return {true, out.empty() ? "(empty)" : out};
    }
    if (name == "write_file") {
        std::ofstream f(target, std::ios::binary);
        if (!f) return {false, "cannot open: " + joined};
        f << args.value("content", std::string());
        return {true, "wrote " + joined};
    }
    if (name == "bash") {
        char tpl[] = "/tmp/sophia-agent-XXXXXX";
        const int tfd = mkstemp(tpl);
        if (tfd < 0) return {false, "mkstemp failed"};
        const std::string cmd = args.value("command", std::string());
        if (write(tfd, cmd.data(), cmd.size()) < 0) {
            close(tfd);
            unlink(tpl);
            return {false, "write failed"};
        }
        close(tfd);
        std::string quoted = "'";
        for (const char ch : ws) {
            if (ch == '\'') quoted += "'\\''";
            else quoted += ch;
        }
        quoted += "'";
        FILE* pipe =
            popen(("cd " + quoted + " && timeout 10 /bin/bash " + tpl).c_str(), "r");
        if (!pipe) {
            unlink(tpl);
            return {false, "spawn failed"};
        }
        std::string out;
        char buf[8192];
        std::size_t n;
        while (out.size() < 64 * 1024 && (n = fread(buf, 1, sizeof(buf), pipe)) > 0) out.append(buf, n);
        pclose(pipe);
        unlink(tpl);
        return {true, out.empty() ? "(no output)" : out};
    }
    return {false, "unknown tool: " + name};
}

std::atomic<long long> g_prompt_tokens{0};

void note_usage(const json& reply) {
    const json u = reply.value("usage", json::object());
    if (u.is_object() && u.contains("prompt_tokens") && u["prompt_tokens"].is_number())
        g_prompt_tokens += u["prompt_tokens"].get<long long>();
}

json system_stats_json() {
    json out = json::object();
    {
        std::ifstream mi("/proc/meminfo");
        std::string line;
        long long total_kb = 0, avail_kb = 0, swap_total_kb = 0, swap_free_kb = 0;
        while (std::getline(mi, line)) {
            std::istringstream ls(line);
            std::string key, value;
            ls >> key >> value;
            if (key == "MemTotal:") total_kb = std::atoll(value.c_str());
            else if (key == "MemAvailable:") avail_kb = std::atoll(value.c_str());
            else if (key == "SwapTotal:") swap_total_kb = std::atoll(value.c_str());
            else if (key == "SwapFree:") swap_free_kb = std::atoll(value.c_str());
        }
        if (total_kb > 0) {
            out["ram_total_bytes"] = total_kb * 1024;
            out["ram_used_bytes"] = (total_kb - avail_kb) * 1024;
        }
        if (swap_total_kb > 0) {
            out["swap_total_bytes"] = swap_total_kb * 1024;
            out["swap_used_bytes"] = (swap_total_kb - swap_free_kb) * 1024;
        }
    }
    {
        std::ifstream ci("/proc/cpuinfo");
        std::string line;
        while (std::getline(ci, line)) {
            if (line.rfind("model name", 0) == 0) {
                const std::size_t colon = line.find(':');
                if (colon != std::string::npos) out["cpu_name"] = line.substr(colon + 2);
                break;
            }
        }
    }
    {
        std::ifstream st("/proc/stat");
        std::string line;
        if (st && std::getline(st, line)) {
            std::istringstream ls(line);
            std::string tag;
            long long user = 0, nice = 0, system = 0, idle = 0;
            long long iowait = 0, irq = 0, softirq = 0, steal = 0;
            ls >> tag >> user >> nice >> system >> idle >> iowait >> irq >> softirq >> steal;
            const long long total = user + nice + system + idle + iowait + irq + softirq + steal;
            const long long idle_all = idle + iowait;
            static long long prev_total = 0;
            static long long prev_idle = 0;
            if (prev_total > 0 && total > prev_total) {
                const long long d_total = total - prev_total;
                const long long d_idle = idle_all - prev_idle;
                if (d_total > 0)
                    out["cpu_pct"] = 100.0 * (1.0 - static_cast<double>(d_idle) / d_total);
            }
            prev_total = total;
            prev_idle = idle_all;
        }
    }
    return out;
}

json gpu_stats_json() {
    json out = json::object();
    FILE* f = popen("nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,"
                    "power.draw,power.limit,temperature.gpu --format=csv,noheader,nounits "
                    "2>/dev/null",
                    "r");
    if (!f) return out;
    char buf[512] = {0};
    const bool got = fgets(buf, sizeof(buf), f) != nullptr;
    pclose(f);
    if (!got) return out;
    std::vector<std::string> parts;
    std::string cur;
    for (const char* p = buf; *p; ++p) {
        if (*p == ',') {
            parts.push_back(cur);
            cur.clear();
        } else {
            cur += *p;
        }
    }
    parts.push_back(cur);
    const auto num = [&parts](std::size_t i) {
        return parts.size() > i && !parts[i].empty() ? std::atof(parts[i].c_str()) : -1.0;
    };
    if (!parts.empty() && !parts[0].empty()) out["name"] = parts[0];
    if (num(1) >= 0) out["vram_used_bytes"] = static_cast<long long>(num(1) * 1024 * 1024);
    if (num(2) > 0) out["vram_total_bytes"] = static_cast<long long>(num(2) * 1024 * 1024);
    if (num(3) >= 0) out["util_pct"] = num(3);
    if (num(4) >= 0) out["power_w"] = num(4);
    if (num(5) > 0) out["power_limit_w"] = num(5);
    if (num(6) >= 0) out["temp_c"] = num(6);
    return out;
}

long long kv_max_tokens() {
    const std::string model = get_cfg().model;
    if (model.empty()) return 0;
    static std::unordered_map<std::string, long long> cache;
    static std::mutex mtx;
    std::lock_guard<std::mutex> lk(mtx);
    const auto it = cache.find(model);
    if (it != cache.end()) return it->second;
    std::string base = get_cfg().base;
    std::string native = base;
    if (base.size() > 3 && base.compare(base.size() - 3, 3, "/v1") == 0) native.resize(base.size() - 3);
    std::string cmd = "curl -s -m 5 -H 'Content-Type: application/json' -d '{\"model\":\"" + model +
                      "\"}' '" + native + "/api/show'";
    FILE* f = popen(cmd.c_str(), "r");
    std::string raw = f ? read_all(f) : std::string();
    if (f) pclose(f);
    long long value = 0;
    try {
        const json j = json::parse(raw);
        const json mi = j.value("model_info", json::object());
        for (auto it = mi.begin(); it != mi.end(); ++it) {
            if (std::string(it.key()).ends_with("context_length") && it.value().is_number()) {
                value = it.value().get<long long>();
                break;
            }
        }
    } catch (...) {
        value = 0;
    }
    cache[model] = value;
    return value;
}

}  // namespace

int main(int argc, char** argv) {
    std::string cli_upstream;
    std::string cli_model;
    std::string host = "127.0.0.1";
    int port = 8004;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "sophia_harness: %s needs a value\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--upstream") cli_upstream = next("--upstream");
        else if (a == "--model") cli_model = next("--model");
        else if (a == "--host") host = next("--host");
        else if (a == "--port") port = std::atoi(next("--port").c_str());
        else if (a == "-h" || a == "--help") {
            std::printf("usage: sophia_harness [--upstream URL] [--model NAME] [--host H] [--port N]\n");
            return 0;
        }
    }

    g_port = port;
    collect_own_ips();
    const std::string ui_html = load_web_ui();
    {
        std::string base;
        std::string model;
        load_cfg_file(base, model);
        if (base.empty()) base = cli_upstream.empty() ? "http://127.0.0.1:11434/v1" : cli_upstream;
        if (model.empty()) model = cli_model;
        std::lock_guard<std::mutex> lk(g_cfg_mtx);
        g_cfg = UpstreamConfig{base, model, std::string()};
    }

    httplib::Server svr;

    svr.Get("/", [&](const httplib::Request&, httplib::Response& res) {
        if (!ui_html.empty()) {
            res.set_content(ui_html, "text/html; charset=utf-8");
            return;
        }
        res.set_content("{\"harness\":true,\"upstream\":\"" + get_cfg().base + "\"}", "application/json");
    });

    svr.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
        res.set_content("{\"status\":\"ok\",\"harness\":true,\"upstream\":\"" + get_cfg().base + "\"}",
                        "application/json");
    });

    svr.Get("/v1/stats", [&](const httplib::Request&, httplib::Response& res) {
        const std::string model = get_cfg().model;
        json stats = {{"model", model.empty() ? std::string("harness") : model},
                      {"has_vision", false},
                      {"agent", {{"enabled", true}}},
                      {"system", system_stats_json()},
                      {"gpu", gpu_stats_json()},
                      {"kv", {{"used_tokens", g_prompt_tokens.load()},
                              {"max_tokens", kv_max_tokens()}}},
                      {"queue", {{"running", g_active.load()}, {"waiting", 0}}}};
        res.set_content(stats.dump(), "application/json");
    });

    svr.Post("/v1/upstream/test", [&](const httplib::Request& req, httplib::Response& res) {
        json body;
        try {
            body = json::parse(req.body.empty() ? std::string("{}") : req.body);
        } catch (...) {
            res.status = 400;
            res.set_content("{\"error\":\"bad json\"}", "application/json");
            return;
        }
        const std::string base = body.value("base", std::string());
        if (!usable_base(base)) {
            res.status = 400;
            res.set_content("{\"error\":\"bad base url\"}", "application/json");
            return;
        }
        const std::string key = body.value("key", std::string());
        std::string model = body.value("model", std::string());
        if (model.empty()) model = get_cfg().model;
        json probe = {{"messages", json::array({json{{"role", "user"}, {"content", "ping"}}})},
                      {"stream", false},
                      {"max_tokens", 1}};
        if (!model.empty()) probe["model"] = model;
        const auto t0 = std::chrono::steady_clock::now();
        json reply;
        bool ok = chat_once_with(base, key, probe, reply);
        if (ok && reply.contains("error")) ok = false;
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        json out = {{"ok", ok}, {"latency_ms", ms}};
        if (!ok) {
            std::string err;
            if (reply.contains("error")) {
                const json& e = reply["error"];
                err = e.is_object() ? e.value("message", std::string()) : e.get<std::string>();
            } else if (reply.empty()) {
                err = "no response from upstream";
            }
            out["error"] = err;
        } else if (reply.contains("usage")) {
            out["usage"] = reply["usage"];
        }
        res.set_content(out.dump(), "application/json");
    });

    svr.Get("/v1/upstream", [&](const httplib::Request&, httplib::Response& res) {
        const UpstreamConfig cfg = get_cfg();
        json out = {{"upstream", cfg.base}, {"model", cfg.model}, {"key_set", !cfg.key.empty()}};
        res.set_content(out.dump(), "application/json");
    });

    svr.Post("/v1/upstream", [&](const httplib::Request& req, httplib::Response& res) {
        json body;
        try {
            body = json::parse(req.body.empty() ? std::string("{}") : req.body);
        } catch (...) {
            res.status = 400;
            res.set_content("{\"error\":\"bad json\"}", "application/json");
            return;
        }
        const std::string base = body.value("upstream", std::string());
        if (!usable_base(base)) {
            res.status = 400;
            res.set_content("{\"error\":\"upstream must be an http(s) url\"}", "application/json");
            return;
        }
        int up_port = -1;
        std::string up_host;
        {
            const std::size_t s = base.find("://");
            if (s != std::string::npos) {
                const std::size_t h0 = s + 3;
                const std::size_t h1 = base.find('/', h0);
                const std::string hostport =
                    base.substr(h0, h1 == std::string::npos ? std::string::npos : h1 - h0);
                const std::size_t c = hostport.rfind(':');
                up_host = c == std::string::npos ? hostport : hostport.substr(0, c);
                if (c != std::string::npos) up_port = std::atoi(hostport.c_str() + c + 1);
                else up_port = base.compare(0, 5, "https") == 0 ? 443 : 80;
            }
        }
        const bool self_reference =
            up_port == g_port &&
            std::find(g_own_ips.begin(), g_own_ips.end(), up_host) != g_own_ips.end();
        if (self_reference) {
            res.status = 400;
            res.set_content(
                "{\"error\":\"refusing to use this server as its own upstream (infinite recursion)\"}",
                "application/json");
            return;
        }
        {
            const std::string probe_cmd =
                "curl -s -m 8 --connect-timeout 5 -o /dev/null -w '%{http_code}' '" + base + "/models'";
            FILE* pf = popen(probe_cmd.c_str(), "r");
            const int code = pf ? std::atoi(read_all(pf).c_str()) : 0;
            if (pf) pclose(pf);
            if (code == 0) {
                res.status = 400;
                res.set_content("{\"error\":\"upstream unreachable: " + base + "\"}", "application/json");
                return;
            }
        }
        {
            std::lock_guard<std::mutex> lk(g_cfg_mtx);
            g_cfg.base = base;
            g_cfg.model = body.value("model", std::string());
            if (body.contains("api_key")) g_cfg.key = body.value("api_key", std::string());
            save_cfg_file(g_cfg.base, g_cfg.model);
        }
        res.set_content("{\"ok\":true}", "application/json");
    });

    svr.Get("/v1/upstream/models", [&](const httplib::Request& req, httplib::Response& res) {
        const UpstreamConfig cfg = get_cfg();
        std::string base = cfg.base;
        if (req.has_param("base")) {
            base = req.get_param_value("base");
            if (!usable_base(base)) {
                res.status = 400;
                res.set_content("{\"error\":\"bad base url\"}", "application/json");
                return;
            }
        }
        std::string cmd = "curl -sS --connect-timeout 5";
        std::string key = cfg.key;
        const std::string auth = req.get_header_value("Authorization");
        if (!auth.empty()) key = auth.starts_with("Bearer ") ? auth.substr(7) : auth;
        if (!key.empty()) cmd += " -H 'Authorization: Bearer " + key + "'";
        cmd += " '" + base + "/models'";
        FILE* f = popen(cmd.c_str(), "r");
        std::string out = f ? read_all(f) : std::string();
        if (f) pclose(f);
        if (out.empty()) {
            res.status = 502;
            res.set_content("{\"error\":\"upstream models fetch failed\"}", "application/json");
            return;
        }
        res.set_content(out, "application/json");
    });

    svr.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        const UpstreamConfig cfg = get_cfg();
        std::string cmd = "curl -sS";
        if (!cfg.key.empty()) cmd += " -H 'Authorization: Bearer " + cfg.key + "'";
        cmd += " '" + cfg.base + "/models'";
        FILE* f = popen(cmd.c_str(), "r");
        std::string out = f ? read_all(f) : std::string();
        if (f) pclose(f);
        if (out.empty()) {
            res.status = 502;
            res.set_content("{\"error\":\"upstream models fetch failed\"}", "application/json");
            return;
        }
        res.set_content(out, "application/json");
    });

    svr.Post("/v1/agent", [&](const httplib::Request& req, httplib::Response& res) {
        json body;
        try {
            body = json::parse(req.body.empty() ? std::string("{}") : req.body);
        } catch (...) {
            res.status = 400;
            res.set_content("{\"error\":\"bad json\"}", "application/json");
            return;
        }
        const std::string task = body.value("task", std::string());
        if (task.empty()) {
            res.status = 400;
            res.set_content("{\"error\":\"task required\"}", "application/json");
            return;
        }
        const std::string ws = agent_canon(agent_expand(body.value("workspace", std::string("."))));
        if (ws.empty() || !std::filesystem::is_directory(ws)) {
            res.status = 400;
            res.set_content("{\"error\":\"workspace is not a directory\"}", "application/json");
            return;
        }
        int max_turns = body.value("max_turns", k_agent_max_turns_default);
        if (max_turns < 1) max_turns = 1;
        if (max_turns > 64) max_turns = 64;
        const char* home_env = std::getenv("HOME");
        const auto skills = seppia::skills::load_skills(seppia::skills::default_dirs(
            ws, home_env ? std::filesystem::path(home_env) : std::filesystem::path{}));
        g_skill_roots.clear();
        std::string sys = std::string("You are a local coding agent. Tools run on the machine "
                                      "hosting you; the workspace is ") +
                          ws + ". Prefer tools over guessing; answer concisely.";
        if (!skills.empty()) {
            sys += "\n\nSkills — read the listed file before applying the skill:";
            for (const auto& s : skills) {
                g_skill_roots.push_back(s.file.parent_path());
                sys += "\n- " + s.name + ": " + s.description + " (" + s.file.string() + ")";
            }
        }
        auto messages = std::make_shared<json>(json::array());
        messages->push_back({{"role", "system"}, {"content", sys}});
        messages->push_back({{"role", "user"}, {"content", task}});
        res.set_header("Cache-Control", "no-cache");
        res.set_content_provider(
            "text/event-stream",
            [messages, max_turns, ws](std::size_t, httplib::DataSink& sink) -> bool {
              try {
                auto emit = [&sink](const char* event, const json& data) {
                    std::string line =
                        std::string("event: ") + event + "\ndata: " + data.dump() + "\n\n";
                    sink.write(line.data(), line.size());
                };
                emit("start", {{"workspace", ws},
                               {"roots", json::array({ws})},
                               {"max_turns", max_turns},
                               {"bash", true},
                               {"tools", json::array({"list_dir", "read_file", "write_file", "bash",
                                                      "set_workspace"})}});
                const json tools = agent_tools_schema();
                std::string workspace = ws;
                std::size_t bytes = 0;
                int turn = 0;
                const auto start = std::chrono::steady_clock::now();
                double first_ms = -1.0;
                json usage_sum = {{"prompt_tokens", 0}, {"completion_tokens", 0}, {"total_tokens", 0}};
                const auto deadline = std::chrono::steady_clock::now() +
                                      std::chrono::seconds(k_agent_timeout_s);
                auto note_tail = [&](const json& reply) {
                    const json u = reply.value("usage", json::object());
                    for (const char* key : {"prompt_tokens", "completion_tokens", "total_tokens"})
                        usage_sum[key] = usage_sum[key].get<long long>() + u.value(key, 0LL);
                    if (first_ms < 0)
                        first_ms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - start)
                                       .count();
                };
                auto finish = [&](const char* status, int turns) -> bool {
                    const double total_ms = std::chrono::duration<double, std::milli>(
                                              std::chrono::steady_clock::now() - start)
                                              .count();
                    emit("harness", {{"first_byte_ms", first_ms},
                                     {"total_ms", total_ms},
                                     {"usage", usage_sum}});
                    emit("done", {{"status", status}, {"turns", turns}});
                    return false;
                };
                while (turn < max_turns) {
                    if (std::chrono::steady_clock::now() >= deadline) {
                        return finish("timeout", turn);
                    }
                    ++turn;
                    emit("turn", {{"turn", turn}});
                    json up = {{"messages", *messages}, {"tools", tools}, {"stream", false}};
                    const std::string model = get_cfg().model;
                    if (!model.empty()) up["model"] = model;
                    json reply;
                    if (!upstream_chat_once(up, reply)) {
                        emit("error", {{"message", "upstream chat failed"}});
                        return finish("error", turn - 1);
                    }
                    note_tail(reply);
                    const json choices = reply.value("choices", json::array());
                    if (!choices.is_array() || choices.empty()) {
                        emit("error", {{"message", "upstream returned no choices"}});
                        return finish("error", turn - 1);
                    }
                    const json msg = choices[0].value("message", json::object());
                    std::string content;
                    if (msg.contains("content") && msg["content"].is_string())
                        content = msg["content"].get<std::string>();
                    if (!content.empty()) {
                        bytes += content.size();
                        emit("delta", {{"content", content}});
                        messages->push_back({{"role", "assistant"}, {"content", content}});
                    }
                    const json calls = msg.value("tool_calls", json::array());
                    if (!calls.is_array() || calls.empty()) {
                        return finish("complete", turn);
                    }
                    messages->push_back(
                        {{"role", "assistant"},
                         {"content", content},
                         {"tool_calls", calls}});
                    for (const json& call : calls) {
                        const std::string id = call.value("id", std::string());
                        const json fn = call.value("function", json::object());
                        std::string name;
                        if (fn.contains("name") && fn["name"].is_string()) name = fn["name"].get<std::string>();
                        std::string arg_str = "{}";
                        if (fn.contains("arguments") && fn["arguments"].is_string())
                            arg_str = fn["arguments"].get<std::string>();
                        json args = json::parse(arg_str, nullptr, false);
                        if (args.is_discarded()) args = json::object();
                        emit("tool_call", {{"name", name}, {"arguments", arg_str}});
                        ToolResult tr = agent_run_tool(name, args, workspace);
                        if (name == "set_workspace" && tr.ok) {
                            workspace = tr.output;
                            emit("workspace_changed", {{"workspace", workspace}});
                        }
                        std::string shown = tr.output;
                        if (bytes > k_agent_total_bytes) shown = "[omitted: budget exhausted]";
                        else if (shown.size() > k_agent_result_bytes)
                            shown.resize(k_agent_result_bytes);
                        bytes += tr.output.size();
                        emit("tool_result", {{"name", name}, {"ok", tr.ok}, {"output", shown}});
                        messages->push_back(
                            {{"role", "tool"},
                             {"tool_call_id", id},
                             {"content", tr.ok ? tr.output : "error: " + tr.output}});
                    }
                }
                return finish("max_turns", max_turns);
              } catch (const std::exception& e) {
                std::fprintf(stderr, "[harness] agent provider exception: %s\n", e.what());
                std::string line = "event: error\ndata: {\"message\":\"internal agent error\"}\n\n"
                                   "event: done\ndata: {\"status\":\"error\"}\n\n";
                sink.write(line.data(), line.size());
                return false;
              }
            });
    });

    svr.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
        handle_chat(req, res, req.get_header_value("Authorization"));
    });

    std::fprintf(stderr, "[harness] serving on %s:%d, upstream %s\n", host.c_str(), port,
                 get_cfg().base.c_str());
    if (!svr.listen(host.c_str(), port)) {
        std::fprintf(stderr, "[harness] listen failed on %s:%d\n", host.c_str(), port);
        return 1;
    }
    return 0;
}