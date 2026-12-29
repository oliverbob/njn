// sophia code (sophiacode) — terminal client for the sophia agent server.
//
// Interactive REPL and headless (-p) mode against a sophia server's
// OpenAI-compatible API. Build mode reuses the server-side agent loop
// (tools + workspace) via /v1/agent; Plan mode is plain chat completions.
//
// Copyright © 2026 Bob Reyes | Datu Gyud. Licensed under the Sophia Business
// License 1.0 (SBL-1.0, see LICENSE-SOPHIA): free for personal, academic, and
// sub-$1M-total-finance production use; converts to Apache-2.0 after 4 years.
#include <nlohmann/json.hpp>

#include "seppia/skills.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <array>
#include <csignal>
#include <cstdint>
#include <map>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <random>
#include <set>
#include <signal.h>
#include <sstream>
#include <string>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <termios.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "sophon/codehl.h"
#include "sophon/markdown.h"
#include "sophon/palette.h"
#include "sophon/session.h"
#include "sophon/stream.h"
#include "sophon/style.h"
#include "sophon/term.h"
#include "sophon/text.h"
#include "sophon/transport.h"

using json = nlohmann::json;

constexpr const char* k_sophia_version = "0.0.1";  // pre-alpha

namespace {

using namespace sophon;
using namespace sophon::md;
using namespace sophon::transport;
using namespace sophon::session;
namespace strm = sophon::stream;


void on_sigint(int) { strm::cancel.store(true); }

// AI session-title generation: a background thread asks the model for a short
// title; the main loop applies it when ready (epoch guards against /new races).
std::mutex g_title_mtx;
std::string g_title_result;
uint64_t g_title_epoch = 0;  // guarded by g_title_mtx
bool g_title_ready = false;
std::atomic<uint64_t> g_session_epoch{0};  // bumped on /new; stale titles are dropped
std::atomic<uint64_t> g_title_req_epoch{~0ull};  // epoch a title was already requested for
std::thread g_title_thread;                // joined before exit (dtor would terminate)

// Ask the model for a concise session title on a background thread. The result
// (or a truncated-message fallback if the model call fails) is published under
// g_title_mtx for the main loop to apply; the epoch tag lets the loop drop it if
// the user started a new session meanwhile.
void request_ai_title(const Config& cfg, std::string first_msg, uint64_t epoch) {
    if (g_title_thread.joinable()) g_title_thread.join();  // serialize title requests
    g_title_thread = std::thread([cfg, first_msg = std::move(first_msg), epoch]() {
        std::string msg = first_msg;  // captured copy is const; truncate a local
        if (msg.size() > 600) msg.resize(600);
        const json body = {
            {"messages", json::array({
                json{{"role", "system"},
                     {"content",
                      "You write concise chat-session titles. Reply with ONLY the title: "
                      "2 to 6 words, title case, no quotes, no trailing period."}},
                json{{"role", "user"},
                     {"content",
                      "Give a short title for a conversation that begins with this message:\n\n" +
                          first_msg}},
            })},
            {"stream", false},
            {"max_tokens", 24},
            {"temperature", 0.2},
        };
        std::string answer;
        std::string result;
        if (chat_oneshot(cfg, body, answer, 20)) {
            // first line, trimmed
            const std::size_t nl = answer.find('\n');
            std::string line = (nl == std::string::npos) ? answer : answer.substr(0, nl);
            const auto is_sp = [](char c) {
                return c == ' ' || c == '\t' || c == '\r' || c == '\v' || c == '\f';
            };
            std::size_t b = 0;
            while (b < line.size() && is_sp(line[b])) ++b;
            std::size_t e = line.size();
            while (e > b && is_sp(line[e - 1])) --e;
            line = line.substr(b, e - b);
            // strip wrapping quotes
            if (line.size() >= 2 && ((line.front() == '"' && line.back() == '"') ||
                                     (line.front() == '\'' && line.back() == '\'')))
                line = line.substr(1, line.size() - 2);
            // strip a leading "Title:" label some models add
            if (line.size() > 6 && (line.compare(0, 6, "Title:") == 0 ||
                                    line.compare(0, 6, "TITLE:") == 0)) {
                line = line.substr(6);
                std::size_t s2 = 0;
                while (s2 < line.size() && is_sp(line[s2])) ++s2;
                line = line.substr(s2);
            }
            if (!line.empty() && line.size() <= 60) result = line;
        }
        if (result.empty()) result = session_title(first_msg);  // fallback keeps the bar meaningful
        std::lock_guard<std::mutex> lk(g_title_mtx);
        g_title_result = result;
        g_title_epoch = epoch;
        g_title_ready = true;
    });
}

// Voice input (STT): the composer's mic toggle records to a temp WAV; a worker
// transcribes it with whisper on the CPU (the GPU is normally held by the server,
// so CUDA would OOM). The transcript is published under g_mic_mtx for the main
// loop to insert at the caret.
std::mutex g_mic_mtx;
std::string g_mic_result;
bool g_mic_ready = false;  // guarded by g_mic_mtx

// Transcribe `wav` with the whisper CLI; returns the transcript, or "" on failure.
// SOPHIA_WHISPER overrides the binary; SOPHIA_WHISPER_MODEL the model (default base).
std::string whisper_transcribe(const std::string& wav) {
    const char* bin_env = std::getenv("SOPHIA_WHISPER");
    const char* model_env = std::getenv("SOPHIA_WHISPER_MODEL");
    const std::string bin = (bin_env && *bin_env) ? bin_env : "whisper";
    const std::string model = (model_env && *model_env) ? model_env : "base";
    const std::string cmd = bin + " '" + wav + "' --model " + model +
                            " --device cpu --fp16 False --output_format txt >/dev/null 2>&1";
    if (std::system(cmd.c_str()) != 0) return {};
    std::string txt = wav;
    const auto dot = txt.rfind('.');
    if (dot != std::string::npos) txt = txt.substr(0, dot);
    txt += ".txt";
    std::string result;
    if (FILE* f = std::fopen(txt.c_str(), "rb")) {
        char buf[4096];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) result.append(buf, n);
        std::fclose(f);
    }
    unlink(txt.c_str());
    const auto b = result.find_first_not_of(" \t\r\n");
    const auto e = result.find_last_not_of(" \t\r\n");
    return (b == std::string::npos) ? std::string() : result.substr(b, e - b + 1);
}

void print_banner(const Config& cfg) {
    printf("sophia code (sophiacode) — %s\n", cfg.url.c_str());
    printf("type /help for commands, /exit to quit\n\n");
}
void print_help() {
    puts("/help              this text");
    puts("/exit, /quit       leave the REPL");
    puts("/clear             drop conversation history");
    puts("/model <name>      switch model (empty = server default)");
    puts("/models            list models from the server");
    puts("/status            server stats (model, ctx, queue)");
    puts("/agent [on|off]    tool-using agent mode (server-side loop)");
    puts("/compact           summarize history into a recap message");
    puts("/skills            list skills loaded from skill dirs");
    puts("/save [path]       write session JSON (default: sessions dir)");
}

int repl(const Config& cfg, const std::string& resume_path) {
    Config c = cfg;
    std::vector<json> history;
    std::vector<std::string> contexts;
    bool agent_mode = false;
    print_banner(c);
    if (!resume_path.empty()) {
        std::ifstream f(resume_path);
        json j;
        if (f && (f >> j) && j.is_object() && j.contains("messages") && j["messages"].is_array()) {
            history = j["messages"].get<std::vector<json>>();
            printf("resumed %zu messages from %s\n", history.size(), resume_path.c_str());
        } else {
            printf("could not resume %s\n", resume_path.c_str());
        }
    }
    char line_buf[8192];
    while (true) {
        fputs(agent_mode ? "sophia(agent)> " : "sophia> ", stdout);
        fflush(stdout);
        if (!fgets(line_buf, sizeof(line_buf), stdin)) break;
        const std::string input = trim(line_buf);
        if (input.empty()) continue;
        if (input[0] == '/') {
            const std::string cmd = trim(input.substr(1));
            const std::size_t sp = cmd.find(' ');
            const std::string name = sp == std::string::npos ? cmd : cmd.substr(0, sp);
            const std::string arg = sp == std::string::npos ? "" : trim(cmd.substr(sp + 1));
            if (name == "exit" || name == "quit" || name == "q") break;
            if (name == "help") print_help();
            else if (name == "clear") { history.clear(); contexts.clear(); puts("history and context cleared"); }
            else if (name == "model") { c.model = arg; save_config(c); printf("model: %s\n", arg.empty() ? "(server default)" : arg.c_str()); }
            else if (name == "models") {
                const json j = json::parse(fetch_text(c.url + "/v1/models"), nullptr, false);
                if (j.is_discarded()) { puts("could not reach server"); continue; }
                for (const json& m : j.value("data", json::array()))
                    printf("  %s\n", m.value("id", "?").c_str());
            } else if (name == "status") {
                const json j = json::parse(fetch_text(c.url + "/v1/stats"), nullptr, false);
                if (j.is_discarded()) { puts("could not reach server"); continue; }
                printf("  model: %s\n  ctx: %s / %s\n  queue: %s run / %s wait\n",
                       j.value("model", "?").c_str(),
                       std::to_string(j.value("kv", json::object()).value("used_tokens", 0)).c_str(),
                       std::to_string(j.value("kv", json::object()).value("max_tokens", 0)).c_str(),
                       std::to_string(j.value("queue", json::object()).value("running", 0)).c_str(),
                       std::to_string(j.value("queue", json::object()).value("waiting", 0)).c_str());
            } else if (name == "agent") {
                if (arg == "on") agent_mode = true;
                else if (arg == "off") agent_mode = false;
                else agent_mode = !agent_mode;
                printf("agent mode: %s\n", agent_mode ? "on" : "off");
            } else if (name == "save") {
                const std::string dir = sessions_dir();
                std::error_code ec;
                std::filesystem::create_directories(dir, ec);
                const std::string path = arg.empty()
                    ? dir + "/" + std::to_string(std::chrono::system_clock::now().time_since_epoch().count()) + ".json"
                    : arg;
                std::ofstream f(path);
                if (f) f << json{{"url", c.url}, {"messages", history}}.dump(2);
                if (f) printf("saved %s\n", path.c_str());
                else printf("could not write %s\n", path.c_str());
            } else if (name == "add") {
                std::string block;
                std::size_t total = 0;
                add_path(arg, block, total, 0);
                if (total > 0) {
                    contexts.push_back(block);
                    printf("added context from %s (%zu bytes)\n", arg.c_str(), total);
                } else {
                    printf("nothing added for %s\n", arg.c_str());
                }
            } else if (name == "skills") {
                const auto found = seppia::skills::load_skills(
                    seppia::skills::default_dirs(std::filesystem::current_path(), home_dir()));
                if (found.empty()) {
                    puts("no skills found");
                } else {
                    for (const auto& s : found)
                        printf("  %-28s %s\n", s.name.c_str(), s.description.c_str());
                }
            } else if (name == "compact") {
                if (history.empty()) {
                    puts("nothing to compact");
                } else {
                    std::string transcript;
                    for (const json& m : history) {
                        transcript += m.value("role", "?") + ": " + m.value("content", std::string()) + "\n";
                    }
                    const json cbody = {{"messages",
                                         {json{{"role", "user"},
                                               {"content",
                                                "Summarize this conversation for continuation. "
                                                "Keep goals, decisions, file paths, and open questions. "
                                                "Conversation:\n" + transcript}}}},
                                        {"stream", false}};
                    std::string recap;
                    const std::size_t before = history.size();
                    if (chat_oneshot(c, cbody, recap) && !recap.empty()) {
                        history = {json{{"role", "system"}, {"content", "[compact recap]\n" + recap}}};
                        printf("compacted %zu messages into a recap\n", before);
                    } else {
                        puts("compaction failed");
                    }
                }
            } else {
                printf("unknown command: /%s (try /help)\n", name.c_str());
            }
            continue;
        }

        const std::string expanded = expand_mentions(input);
        if (agent_mode) {
            std::string answer;
            MdStream md;
            std::string rendered;
            const bool ok = agent_stream(c, expanded, std::filesystem::current_path().string(),
                [&](const std::string& event, const json& obj) {
                    if (event == "delta") {
                        const std::string piece = obj.value("content", std::string());
                        answer += piece;
                        md.feed(piece, rendered);
                        if (!rendered.empty()) {
                            fputs(rendered.c_str(), stdout);
                            rendered.clear();
                            fflush(stdout);
                        }
                    } else if (event == "tool_call") {
                        printf("\n  \033[2m• %s %s\033[0m\n",
                               obj.value("name", "?").c_str(),
                               obj.value("arguments", std::string()).c_str());
                    } else if (event == "tool_result") {
                        std::string out = obj.value("output", std::string());
                        const std::size_t nl = out.find('\n');
                        if (nl != std::string::npos) out = out.substr(0, nl) + " …";
                        printf("  \033[2m%s %s\033[0m\n",
                               obj.value("ok", false) ? "✓" : "✗", out.c_str());
                    } else if (event == "error") {
                        printf("\n  error: %s\n", obj.value("message", "?").c_str());
                    }
                });
            md.finish(rendered);
            if (!rendered.empty()) {
                fputs(rendered.c_str(), stdout);
                rendered.clear();
            }
            if (!ok) puts("\n  (interrupted)");
            else if (!answer.empty()) puts("");
            continue;
        }

        history.push_back({{"role", "user"}, {"content", expanded}});
        json msgs = json::array();
        if (!contexts.empty()) {
            std::string sys;
            for (const std::string& b : contexts) {
                if (!sys.empty()) sys += "\n\n";
                sys += b;
            }
            msgs.push_back({{"role", "system"}, {"content", sys}});
        }
        for (const json& m : history) msgs.push_back(m);
        json body = {{"messages", msgs}, {"stream", true}};
        if (!c.model.empty()) body["model"] = c.model;
        std::string answer;
        MdStream md;
        std::string rendered;
        const bool ok = chat_stream(c, body, [&](const std::string&, const json& obj) {
            const json choices = obj.value("choices", json::array());
            if (!choices.is_array() || choices.empty()) return;
            const std::string piece = choices[0].value("delta", json::object()).value("content", std::string());
            if (!piece.empty()) {
                answer += piece;
                md.feed(piece, rendered);
                if (!rendered.empty()) {
                    fputs(rendered.c_str(), stdout);
                    rendered.clear();
                    fflush(stdout);
                }
            }
        });
        md.finish(rendered);
        if (!rendered.empty()) {
            fputs(rendered.c_str(), stdout);
            rendered.clear();
        }
        if (!ok) puts("\n  (interrupted)");
        else puts("");
        if (!answer.empty()) history.push_back({{"role", "assistant"}, {"content", answer}});
    }
    return 0;
}

int headless(const Config& cfg, const std::string& prompt_in) {
    const std::string prompt = expand_mentions(prompt_in);
    json body = {{"messages", {json{{"role", "user"}, {"content", prompt}}}}, {"stream", true}};
    if (!cfg.model.empty()) body["model"] = cfg.model;
    std::string answer;
    const bool ok = chat_stream(cfg, body, [&](const std::string&, const json& obj) {
        const json choices = obj.value("choices", json::array());
        if (!choices.is_array() || choices.empty()) return;
        const std::string piece = choices[0].value("delta", json::object()).value("content", std::string());
        answer += piece;
    });
    MdStream md;
    std::string rendered;
    md.feed(answer, rendered);
    md.finish(rendered);
    if (rendered.empty()) rendered = answer;
    fputs(rendered.c_str(), stdout);
    if (!rendered.empty() && rendered.back() != '\n') fputc('\n', stdout);
    return ok ? 0 : 2;
}

// ─── TUI (opencode-style full-screen interface) ─────────────────────────────
namespace tui {

// uniform 6-wide block glyphs (5 rows), word order s o p h i a c o d e
constexpr const char* k_glyph[10][5] = {
    {"█████ ", "█     ", "█████ ", "    █ ", "█████ "},  // s
    {"█████ ", "█   █ ", "█   █ ", "█   █ ", "█████ "},  // o
    {"█████ ", "█   █ ", "█████ ", "█     ", "█     "},  // p
    {"█   █ ", "█   █ ", "█████ ", "█   █ ", "█   █ "},  // h
    {"  █   ", "      ", "  █   ", "  █   ", "  █   "},  // i
    {"█████ ", "    █ ", "█████ ", "█   █ ", "█████ "},  // a
    {"█████ ", "█     ", "█     ", "█     ", "█████ "},  // c
    {"    █ ", "█████ ", "█   █ ", "█   █ ", "█████ "},  // o
    {"    █ ", "█████ ", "█   █ ", "█   █ ", "█████ "},  // d
    {"█████ ", "█   █ ", "█████ ", "█     ", "█████ "},  // e
};
std::string logo_row(int r) {
    std::string s;
    for (const auto& g : k_glyph) s += g[r];
    return s;
}

struct ToolUse {
    std::string name;
    std::string note;   // full detail (command/path/etc.); the summary row truncates for display
    std::string stats;  // "+A -D" line-change summary for file-modifying tools
    std::string args;   // full tool arguments (raw JSON); shown when the row is clicked open
    std::string result; // tool output (capped); shown when the row is clicked open
    bool ok = false;
    bool done = false;
    bool expanded = false;    // click the row to reveal full args/result detail
    bool has_result = false;  // a tool_result arrived (vs. never captured / restored session)
};
struct Msg {
    std::string role;  // user | assistant | system | error
    std::string text;
    std::string meta;
    std::string reasoning;      // model thinking/reasoning trail (rendered collapsibly)
    bool think_open = false;    // collapsed by default; expanded by clicking the "Thought" header
    double think_t0 = 0;        // steady-clock s when reasoning began (0 = no reasoning yet)
    double think_secs = 0;      // reasoning elapsed time; live while streaming, persisted on save
    std::vector<ToolUse> tools;   // tool calls this turn (rendered as an activity summary)
    bool tools_open = true;       // activity list open by default so the commands are visible
    // user-message attachments: "file:<path>", "clip:<payload>", "imagefile:<path>"
    std::vector<std::string> attachments;
};

struct State {
    Config cfg;
    std::vector<json> history;
    std::vector<Msg> log;
    std::vector<std::string> contexts;
    std::string input;
    std::size_t caret = 0;
    std::vector<std::string> pastes;  // paste chips: input holds one marker byte per chip
    int scroll = 0;
    bool plan_mode = false;  // Shift+Tab: Build (tools via /v1/agent) <-> Plan (plain chat)
    bool streaming = false;
    std::string title = "New session";
    long ctx_tokens = 0;
    long ctx_max = 1048576;
    std::string branch;
    std::string cwd;
};

// Random 8-hex-char session identifier.
inline std::string gen_id() {
    static std::mt19937_64 rng(std::random_device{}());
    static const char* hex = "0123456789abcdef";
    std::uniform_int_distribution<int> dist(0, 15);
    std::string s;
    for (int i = 0; i < 8; ++i) s += hex[dist(rng)];
    return s;
}

// Short random alphanumeric suffix for a session identity (e.g. "s9" + "k3m9").
inline std::string rand_tag() {
    static thread_local std::mt19937_64 rng{std::random_device{}()};
    static const char* alnum = "abcdefghijklmnopqrstuvwxyz0123456789";
    std::uniform_int_distribution<int> dist(0, 35);
    std::string s;
    for (int i = 0; i < 4; ++i) s += alnum[dist(rng)];
    return s;
}

// One tab = one independent conversation. Tabs are switched from the tab bar and
// persisted to tabs.json so they survive restarts.
struct Tab {
    std::string id = gen_id();  // stable session id (target of "Copy session ID")
    std::string title = "New session";
    std::vector<json> history;
    std::vector<Msg> log;
    std::vector<std::string> contexts;
    std::string input;
    std::size_t caret = 0;
    std::vector<std::string> pastes;  // payload of each paste chip marker in `input`
    int scroll = 0;
    bool plan_mode = false;
    long ctx_tokens = 0;
    int session_num = 0;      // persistent session ordinal (drives "Sophia Agent-<dir>-s<N>")
    std::string session_tag;  // short random suffix, stable for this session's lifetime
    std::string cwd;          // workspace root for this session ("" = launch dir)
};

inline json msg_to_json(const Msg& m) {
    json tools = json::array();
    for (const auto& t : m.tools)
        tools.push_back(json{{"name", t.name}, {"note", t.note}, {"stats", t.stats},
                             {"args", t.args}, {"result", t.result},
                             {"ok", t.ok},     {"done", t.done},
                             {"expanded", t.expanded},
                             {"has_result", t.has_result}});
    return json{{"role", m.role},   {"text", m.text},        {"meta", m.meta},
                {"reasoning", m.reasoning}, {"think_open", m.think_open},
                {"think_secs", m.think_secs},
                {"tools", tools}, {"tools_open", m.tools_open}, {"attachments", m.attachments}};
}
inline Msg msg_from_json(const json& j) {
    Msg m;
    m.role = j.value("role", std::string());
    m.text = j.value("text", std::string());
    m.meta = j.value("meta", std::string());
    m.reasoning = j.value("reasoning", std::string());
    m.think_open = j.value("think_open", false);
    m.think_secs = j.value("think_secs", 0.0);
    if (j.contains("tools") && j["tools"].is_array())
        for (const auto& tj : j["tools"]) {
            ToolUse t;
            t.name = tj.value("name", std::string());
            t.note = tj.value("note", std::string());
            t.stats = tj.value("stats", std::string());
            t.ok = tj.value("ok", false);
            t.done = tj.value("done", false);
            t.args = tj.value("args", std::string());
            t.result = tj.value("result", std::string());
            t.expanded = tj.value("expanded", false);
            t.has_result = tj.value("has_result", false);
            m.tools.push_back(t);
        }
    m.tools_open = j.value("tools_open", true);
    if (j.contains("attachments") && j["attachments"].is_array())
        m.attachments = j["attachments"].get<std::vector<std::string>>();
    return m;
}
inline json tab_to_json(const Tab& t) {
    json log = json::array();
    for (const auto& m : t.log) log.push_back(msg_to_json(m));
    // image chips persist as placeholders — base64 blobs don't belong in tabs.json
    json pastes = json::array();
    for (const auto& p : t.pastes)
        pastes.push_back(p.rfind("IMG:", 0) == 0 ? std::string("[image]") : p);
    return json{{"id", t.id}, {"title", t.title}, {"history", t.history}, {"log", log},
                {"contexts", t.contexts}, {"input", t.input}, {"caret", t.caret},
                {"pastes", pastes},
                {"scroll", t.scroll}, {"plan_mode", t.plan_mode}, {"ctx_tokens", t.ctx_tokens},
                {"session_num", t.session_num}, {"session_tag", t.session_tag}, {"cwd", t.cwd}};
}
inline Tab tab_from_json(const json& j) {
    Tab t;
    t.id = j.value("id", std::string());
    if (t.id.empty()) t.id = gen_id();
    t.title = j.value("title", std::string("New session"));
    if (j.contains("history") && j["history"].is_array())
        t.history = j["history"].get<std::vector<json>>();
    if (j.contains("log") && j["log"].is_array())
        for (const auto& m : j["log"]) t.log.push_back(msg_from_json(m));
    if (j.contains("contexts") && j["contexts"].is_array())
        t.contexts = j["contexts"].get<std::vector<std::string>>();
    t.input = j.value("input", std::string());
    t.caret = j.value("caret", (std::size_t)0);
    if (j.contains("pastes") && j["pastes"].is_array())
        t.pastes = j["pastes"].get<std::vector<std::string>>();
    t.scroll = j.value("scroll", 0);
    t.plan_mode = j.value("plan_mode", false);
    t.ctx_tokens = j.value("ctx_tokens", (long)0);
    t.session_num = j.value("session_num", 0);
    t.session_tag = j.value("session_tag", std::string());
    t.cwd = j.value("cwd", std::string());
    return t;
}

inline std::string tabs_file() {
    const char* env = std::getenv("SOPHIA_TABS_FILE");
    if (env && *env) return env;
    return home_dir() + "/.local/share/sophia-code/tabs.json";
}
inline std::vector<Tab> load_tabs_json() {
    std::vector<Tab> tabs;
    std::ifstream f(tabs_file());
    if (!f.good()) return tabs;  // no file yet → no tabs
    json j;
    try {
        f >> j;
    } catch (...) {
        return tabs;  // empty/malformed → no tabs
    }
    if (!j.is_object() || !j.contains("tabs") || !j["tabs"].is_array()) return tabs;
    for (const auto& tj : j["tabs"]) tabs.push_back(tab_from_json(tj));
    return tabs;
}
inline int load_tabs_active() {
    std::ifstream f(tabs_file());
    if (!f.good()) return -1;
    json j;
    try {
        f >> j;
    } catch (...) {
        return -1;
    }
    if (!j.is_object()) return -1;
    return j.value("active", -1);
}
inline int load_tabs_seq() {
    std::ifstream f(tabs_file());
    if (!f.good()) return 0;
    json j;
    try {
        f >> j;
    } catch (...) {
        return 0;
    }
    if (!j.is_object()) return 0;
    return j.value("seq", 0);
}
inline void save_tabs_json(const std::vector<Tab>& tabs, int active, int seq) {
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(tabs_file()).parent_path(), ec);
    json arr = json::array();
    for (const auto& t : tabs) arr.push_back(tab_to_json(t));
    std::ofstream f(tabs_file());
    if (f) f << json{{"active", active}, {"seq", seq}, {"tabs", arr}}.dump(2);
}

// Markdown horizontal rule: 3+ of the same -, *, or _ character (spaces allowed).
bool is_hrule(const std::string& s) {
    char c = 0;
    int count = 0;
    for (char ch : s) {
        if (ch == ' ' || ch == '\t') continue;
        if (ch != '-' && ch != '*' && ch != '_') return false;
        if (c == 0) c = ch;
        if (ch != c) return false;
        ++count;
    }
    return count >= 3;
}

// Markdown table delimiter row: | --- | :---: | (dashes/colons, at least one pipe).
bool is_table_sep(const std::string& s) {
    bool dash = false, pipe = false;
    for (char ch : s) {
        if (ch == ' ' || ch == '\t') continue;
        if (ch == '-') dash = true;
        else if (ch == ':') continue;
        else if (ch == '|') pipe = true;
        else return false;
    }
    return dash && pipe;
}

// Split a table row on '|' and trim each cell.
std::vector<std::string> split_row(const std::string& line) {
    std::size_t b = 0, e = line.size();
    while (b < line.size() && line[b] == ' ') ++b;
    while (e > b && line[e - 1] == ' ') --e;
    std::string s = line.substr(b, e - b);
    if (!s.empty() && s.front() == '|') s.erase(s.begin());
    if (!s.empty() && s.back() == '|') s.pop_back();
    std::vector<std::string> cells;
    std::string cur;
    for (char ch : s) {
        if (ch == '|') {
            std::size_t a = 0, z = cur.size();
            while (a < cur.size() && cur[a] == ' ') ++a;
            while (z > a && cur[z - 1] == ' ') --z;
            cells.push_back(cur.substr(a, z - a));
            cur.clear();
        } else {
            cur += ch;
        }
    }
    std::size_t a = 0, z = cur.size();
    while (a < cur.size() && cur[a] == ' ') ++a;
    while (z > a && cur[z - 1] == ' ') --z;
    cells.push_back(cur.substr(a, z - a));
    return cells;
}

// Render parsed table rows (row 0 = header) as a bordered grid (opencode style):
// ┌─┬─┐ top, ├─┼─┤ header separator, ├─┼─┤ mid, └─┴─┘ bottom, │ cell separators.
// Cells are padded to a uniform width per column; the header row is bold.
void render_table(const std::vector<std::vector<std::string>>& rows, int width,
                  std::vector<std::string>& out) {
    if (rows.empty()) return;
    std::size_t ncols = 0;
    for (const auto& r : rows) ncols = std::max(ncols, r.size());
    if (ncols == 0) return;

    // Measure each column from its raw cells, then cap the total to the width.
    std::vector<std::size_t> cw(ncols, 0);
    for (std::size_t r = 0; r < rows.size(); ++r)
        for (std::size_t c = 0; c < rows[r].size(); ++c)
            cw[c] = std::max(cw[c], disp_width(rows[r][c]));
    // A row is: │ + for each cell [ ' ' + content + ' ' + │ ]  =>  1 + 3*ncols chars of
    // border/padding beyond the cell content. Shrink the widest columns first,
    // proportionally, until the table fits the available width.
    std::size_t total = 0;
    for (auto w : cw) total += w;
    const std::size_t border = 1 + 3 * ncols;
    if (total + border > (std::size_t)width) {
        std::size_t excess = total + border - (std::size_t)width;
        while (excess > 0) {
            std::size_t widest = 0;
            for (std::size_t c = 1; c < ncols; ++c)
                if (cw[c] > cw[widest]) widest = c;
            if (cw[widest] <= 4) break;  // keep cells readable
            const std::size_t take = std::min(excess, cw[widest] - 4);
            cw[widest] -= take;
            excess -= take;
        }
    }

    // Build styled cells (header bold, body inline-markdown), padded to column width.
    std::vector<std::vector<std::string>> styled(rows.size(), std::vector<std::string>(ncols));
    for (std::size_t r = 0; r < rows.size(); ++r) {
        for (std::size_t c = 0; c < ncols; ++c) {
            std::string cell = c < rows[r].size() ? clip_cols(rows[r][c], cw[c]) : std::string();
            cell = (r == 0) ? md_bold(cell) : md_inline(cell);
            const int pad = (int)cw[c] - disp_width(cell);
            if (pad > 0) cell += std::string((std::size_t)pad, ' ');
            styled[r][c] = cell;
        }
    }

    // Border helper: a run of `n` box-drawing dashes between two junction glyphs.
    auto border_row = [&](const char* left, const char* mid, const char* right) {
        std::string s = std::string(C::dim) + left;
        for (std::size_t c = 0; c < ncols; ++c) {
            s += hline((int)cw[c] + 2);  // ' ' + content + ' '
            s += (c + 1 < ncols) ? std::string(mid) : right;
        }
        s += C::reset;
        return s;
    };

    out.push_back(border_row("┌", "┬", "┐"));
    for (std::size_t r = 0; r < rows.size(); ++r) {
        std::string line = std::string(C::dim) + "│" + C::reset;
        for (std::size_t c = 0; c < ncols; ++c) {
            line += " " + styled[r][c] + " ";
            line += std::string(C::dim) + "│" + C::reset;
        }
        out.push_back(line);
        if (r == 0) out.push_back(border_row("├", "┼", "┤"));
    }
    out.push_back(border_row("└", "┴", "┘"));
}

// Line-level LCS diff of `a` -> `b`. Each output line is prefixed with ' '
// (context), '-' (removed), or '+' (added). Falls back to remove-all/add-all
// when the DP table would be too large.
std::vector<std::string> line_diff(const std::string& a, const std::string& b) {
    auto split = [](const std::string& s) {
        std::vector<std::string> v;
        std::string cur;
        for (char c : s) {
            if (c == '\n') { v.push_back(cur); cur.clear(); }
            else cur += c;
        }
        if (!cur.empty() || v.empty()) v.push_back(cur);  // trailing line (no trailing \n)
        return v;
    };
    std::vector<std::string> la = split(a), lb = split(b);
    const std::size_t n = la.size(), m = lb.size();
    std::vector<std::string> out;
    if (n * m > 250000) {  // DP too large; fall back to remove-all/add-all
        for (const auto& l : la) out.push_back("-" + l);
        for (const auto& l : lb) out.push_back("+" + l);
        return out;
    }
    std::vector<std::vector<int>> dp(n + 1, std::vector<int>(m + 1, 0));
    for (std::size_t i = n; i-- > 0;)
        for (std::size_t j = m; j-- > 0;) {
            if (la[i] == lb[j]) dp[i][j] = dp[i + 1][j + 1] + 1;
            else dp[i][j] = std::max(dp[i + 1][j], dp[i][j + 1]);
        }
    std::size_t i = 0, j = 0;
    while (i < n && j < m) {
        if (la[i] == lb[j]) { out.push_back(" " + la[i]); ++i; ++j; }
        else if (dp[i + 1][j] >= dp[i][j + 1]) { out.push_back("-" + la[i]); ++i; }
        else { out.push_back("+" + lb[j]); ++j; }
    }
    while (i < n) { out.push_back("-" + la[i]); ++i; }
    while (j < m) { out.push_back("+" + lb[j]); ++j; }
    return out;
}

// Builds the wire-format diff block for an `edit_file` tool call; consumed by
// render_diff_block (via render_md's ```diff fence). `start_line` is the 1-based file
// line where old_str begins (0 = unknown). Each line encodes its kind plus its file
// line number(s) so the renderer can lay out a two-column (old | new) view with
// correct numbering on both sides:
//   C <old> <new> | <content>   context (present in both files)
//   D <old>         | <content>   removed line
//   A <new>         | <content>   added line
// Runs of 4+ consecutive added/removed lines collapse into one "N lines" summary so
// large edits stay skimmable. The header carries the path plus the +/− line counts.
std::string format_edit_diff(const std::string& path, const std::string& old_str,
                             const std::string& new_str, int start_line) {
    const std::vector<std::string> d = line_diff(old_str, new_str);
    int add = 0, rem = 0;
    for (const auto& l : d) {
        if (!l.empty() && l[0] == '+') ++add;
        else if (!l.empty() && l[0] == '-') ++rem;
    }
    struct Row { char kind; int a, b; std::string content; };  // C: a=old,b=new; D: a=old; A: b=new
    std::vector<Row> rows;
    const bool number = start_line > 0;
    int ln_old = start_line, ln_new = start_line;
    for (std::size_t i = 0; i < d.size();) {
        const char sign = d[i].empty() ? ' ' : d[i][0];
        if (sign == '+' || sign == '-') {
            std::size_t j = i;
            while (j < d.size() && !d[j].empty() && d[j][0] == sign) ++j;
            const std::size_t run = j - i;
            if (run >= 4) {  // collapsed summary row
                if (sign == '+') { rows.push_back(Row{'A', ln_old, ln_new, std::to_string(run) + " lines"}); ln_new += (int)run; }
                else { rows.push_back(Row{'D', ln_old, ln_new, std::to_string(run) + " lines"}); ln_old += (int)run; }
            } else {
                for (std::size_t k = i; k < j; ++k) {
                    const std::string c = d[k].size() > 1 ? d[k].substr(1) : std::string();
                    if (sign == '+') { rows.push_back(Row{'A', ln_old, ln_new, c}); ++ln_new; }
                    else { rows.push_back(Row{'D', ln_old, ln_new, c}); ++ln_old; }
                }
            }
            i = j;
        } else {  // context line
            const std::string content = d[i].size() > 1 ? d[i].substr(1) : std::string();
            rows.push_back(Row{'C', ln_old, ln_new, content});
            ++ln_old;
            ++ln_new;
            ++i;
        }
    }
    std::string out = "**Edit** `" + path + "`  +" + std::to_string(add) + " -" +
                      std::to_string(rem) + "\n```diff\n";
    const auto num = [&](int v) { return number ? std::to_string(v) : std::string("-1"); };
    for (const auto& r : rows) {
        if (r.kind == 'C') out += "C " + num(r.a) + " " + num(r.b) + " | " + r.content + "\n";
        else if (r.kind == 'D') out += "D " + num(r.a) + " | " + r.content + "\n";
        else out += "A " + num(r.b) + " | " + r.content + "\n";
    }
    out += "```\n";
    return out;
}

// Full human-readable detail for a tool call. The summary row truncates it for
// display; the expanded detail and the persisted session keep the whole string.
inline std::string tool_note(const json& parsed, const std::string& raw_args) {
    if (parsed.is_object()) {
        for (const char* key : {"command", "path", "file", "pattern", "query", "url"}) {
            const auto it = parsed.find(key);
            if (it != parsed.end() && it->is_string()) return it->get<std::string>();
        }
    }
    return raw_args;
}

// Map server tool names to short opencode-style labels shown in the activity feed.
inline std::string tool_display(const std::string& nm) {
    if (nm == "read_file") return "read";
    if (nm == "write_file") return "write";
    if (nm == "edit_file") return "edit";
    if (nm == "list_dir") return "ls";
    if (nm == "web_search") return "search";
    if (nm == "web_fetch") return "fetch";
    if (nm == "set_workspace") return "cd";
    return nm;
}

// "+A -D" line-change summary for file-modifying tools (empty for the rest).
inline std::string tool_stats(const std::string& nm, const json& parsed) {
    if (!parsed.is_object()) return {};
    if (nm == "edit_file") {
        const auto df = line_diff(parsed.value("old_string", std::string()),
                                parsed.value("new_string", std::string()));
        int add = 0, del = 0;
        for (const auto& l : df) {
            if (!l.empty() && l[0] == '+') ++add;
            else if (!l.empty() && l[0] == '-') ++del;
        }
        return "+" + std::to_string(add) + " -" + std::to_string(del);
    }
    if (nm == "write_file") {
        const std::string c = parsed.value("content", std::string());
        int lines = 0;
        for (char ch : c)
            if (ch == '\n') ++lines;
        if (!c.empty() && c.back() != '\n') ++lines;
        return "+" + std::to_string(lines);
    }
    return {};
}

// Color a "+A -D" stat string: additions green, deletions red.
inline std::string color_stats(const std::string& s) {
    std::string out;
    for (char ch : s) {
        if (ch == '+') out += C::green;
        else if (ch == '-') out += C::red;
        out += ch;
    }
    return out + C::reset;
}

// Deterministic FNV-1a hash — same input always hashes the same, so a tab's
// gradient color can be "random" yet stable across restarts (tab ids persist).
inline unsigned long long fnv1a(const std::string& s) {
    unsigned long long h = 1469598103934665603ULL;
    for (const char* p = s.c_str(); *p; ++p) {
        h ^= (unsigned char)(*p);
        h *= 1099511628211ULL;
    }
    return h;
}

// Calm peak color for a tab's animated gradient, derived from its persisted id:
// each tab gets its own hue, but the same tab always gets the same hue. Hues are
// confined to one cool blue→violet band (not the full 360° wheel) so the tabs read
// as one spectrum instead of a rainbow.
inline void tab_peak_rgb(const std::string& id, int& r, int& g, int& b) {
    const int hue = 205 + (int)(fnv1a(id) % 70);  // 205..274 — azure→blue→violet
    const int s = 420;                       // saturation ‰ (0.42) — calm, not neon
    const int v = 200;                       // peak brightness on the 0..255 channel scale
    const int hh = hue / 60;                 // HSV sector 0..5
    const int f = (hue % 60) * 1000 / 60;    // fraction within the sector, ‰
    const int p = v * (1000 - s) / 1000;
    const int q = v * (1000 - s * f / 1000) / 1000;
    const int t = v * (1000 - s * (1000 - f) / 1000) / 1000;
    switch (hh) {
        case 0: r = v; g = t; b = p; break;
        case 1: r = q; g = v; b = p; break;
        case 2: r = p; g = v; b = t; break;
        case 3: r = p; g = q; b = v; break;
        case 4: r = t; g = p; b = v; break;
        default: r = v; g = p; b = q; break;
    }
}

// Busy-tab background: one soft band of light drifts slowly left→right→left
// (ping-pong) across the tab — a single wave, no fast repeating pattern. The
// peak color is assigned per tab from its id (see tab_peak_rgb).
// Pure integer arithmetic (no <cmath>). UTF-8 aware: per displayed character.
inline std::string gradient_bg(const std::string& s, long now_ms, int ar, int ag, int ab,
                               bool dim_last = false) {
    const int dr = 38, dg = 42, db = 56;  // base — dark slate, matches the strip
    int n = 0;
    for (std::size_t k = 0; k < s.size();) {
        const unsigned char c = (unsigned char)s[k];
        std::size_t len = 1;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        if (k + len > s.size()) len = 1;
        k += len;
        ++n;
    }
    if (n < 1) n = 1;
    // Ping-pong sweep: the band travels left->right, then back right->left, at a
    // calm constant speed (~1 col / 256 ms). A triangle wave keeps the band on
    // screen the whole time -- no off-screen gap -- so the tab always reads alive.
    const long travel = (long)n * 256;             // one-way distance, in 1/256 cols
    const long period = (travel > 0) ? 2 * travel : 1;
    const long pos = now_ms % period;              // speed: 1 unit per ms
    const long center = (pos < travel) ? pos : (period - pos);
    std::string out;
    std::size_t i = 0;
    int col = 0;
    while (i < s.size()) {
        const unsigned char c = (unsigned char)s[i];
        std::size_t len = 1;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        if (i + len > s.size()) len = 1;
        long d = (long)col * 256 - center;
        if (d < 0) d = -d;
        int v = 0;
        if (d < 768) v = 1000 - (int)(d * 1000 / 768);  // soft single hump
        const int r = dr + (ar - dr) * v / 1000;
        const int g = dg + (ag - dg) * v / 1000;
        const int b = db + (ab - db) * v / 1000;
        if (dim_last && col == n - 1) out += "\033[2m";  // dim the trailing × glyph
        out += "\033[48;2;" + std::to_string(r) + ";" + std::to_string(g) + ";" +
               std::to_string(b) + "m";
        out.append(s, i, len);
        i += len;
        ++col;
    }
    return out;
}

// Render markdown into ANSI-colored lines wrapped to `width`. Preserves paragraph
// breaks, code fences, headings, lists, blockquotes, and inline bold/italic/code.
// A link detected inside a rendered markdown line: visible column span
// [col0, col1) (0-based, col1 exclusive) plus the link target text.
struct MdLink {
    int col0;
    int col1;
    std::string url;
};
// A link mapped to the screen: row (1-based) + column span, for click hit-testing.
struct ClickLink {
    int row;
    int col0;
    int col1;
    std::string url;
};

// Scan one rendered (ANSI-colored) line for links — http(s)/ftp/file URLs and
// absolute/~ paths — wrap each in underline + link blue, and record its visible
// column span. ANSI escapes pass through untouched; a link never spans an escape.
std::string style_md_links(const std::string& s, std::vector<MdLink>& out) {
    if (s.find("http") == std::string::npos && s.find("ftp") == std::string::npos &&
        s.find("file:") == std::string::npos && s.find('/') == std::string::npos)
        return s;  // no link candidate at all
    const std::string ON = "\033[4;38;2;92;156;245m";  // underline + #5c9cf5
    const std::string OFF = "\033[24;39m";             // underline off, default fg
    auto is_scheme = [&](std::size_t i) {
        return s.compare(i, 8, "https://") == 0 || s.compare(i, 7, "http://") == 0 ||
               s.compare(i, 7, "file://") == 0 || s.compare(i, 6, "ftp://") == 0;
    };
    std::string res;
    res.reserve(s.size() + 32);
    std::size_t i = 0, vis = 0;
    char prev = 0;  // last visible byte (0 = line start)
    auto alnum = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
    };
    while (i < s.size()) {
        if (s[i] == '\033' && i + 1 < s.size() && s[i + 1] == '[') {  // copy an escape verbatim
            std::size_t j = i + 2;
            while (j < s.size() && !(s[j] >= 0x40 && s[j] <= 0x7E)) ++j;
            if (j < s.size()) ++j;
            res.append(s, i, j - i);
            i = j;
            continue;
        }
        bool cand = false, is_path = false;
        // A path must begin at an ASCII token boundary. A `/`/`~` right after a
        // multi-byte UTF-8 char is part of an expression (unit N·m²/kg²), not a path.
        const bool ascii_boundary = (prev == 0 || (unsigned char)prev < 0x80);
        if (prev == 0 || !alnum(prev)) {  // only at a token boundary
            if (is_scheme(i)) cand = true;
            else if (ascii_boundary &&
                     ((s[i] == '/' && prev != '<') ||  // `/` after '<' closes a tag (</tag>)
                      (s[i] == '~' && i + 1 < s.size() && s[i + 1] == '/'))) {
                cand = true;
                is_path = true;
            }
        }
        if (cand) {
            std::size_t j = i;
            while (j < s.size()) {
                const char c = s[j];
                if (j + 1 < s.size() && c == '\033' && s[j + 1] == '[') break;  // escape ends it
                if ((unsigned char)c <= ' ') break;                             // whitespace/control
                if (c == '<' || c == '>' || c == '"' || c == '\'' || c == ')' || c == ']') break;
                ++j;
            }
            while (j > i && (s[j - 1] == '.' || s[j - 1] == ',' || s[j - 1] == ';' ||
                             s[j - 1] == ':' || s[j - 1] == '!' || s[j - 1] == '?'))
                --j;  // trim trailing sentence punctuation
            const std::size_t len = j - i;
            bool ok = len > 0;
            if (is_path) {
                if (s[i] == '/') {
                    // A bare "/token" (e.g. "/4", "/compact") is prose, not a
                    // filesystem path; require a second "/" so real paths
                    // (/home/...) stay clickable while stray slashes stay plain.
                    const std::string probe = s.substr(i, len);
                    if (len < 2 || probe.find('/', 1) == std::string::npos) ok = false;
                } else if (len < 3) {  // a lone "~"
                    ok = false;
                }
            }
            if (ok) {
                const std::string url = s.substr(i, len);
                const int w = (int)disp_width(url);
                res += ON;
                res.append(s, i, len);
                res += OFF;
                out.push_back({(int)vis, (int)(vis + w), url});
                vis += w;
                prev = s[j - 1];
                i = j;
                continue;
            }
        }
        {  // copy one UTF-8 character
            const unsigned char c0 = (unsigned char)s[i];
            std::size_t len = 1;
            if ((c0 & 0xE0) == 0xC0) len = 2;
            else if ((c0 & 0xF0) == 0xE0) len = 3;
            else if ((c0 & 0xF8) == 0xF0) len = 4;
            if (i + len > s.size()) len = 1;
            res.append(s, i, len);
            prev = s[i];
            ++vis;
            i += len;
        }
    }
    return res;
}

// ── rich code view ──────────────────────────────────────────────────────────
// Code fences (```lang … ```) render as a contained card: dark background, a
// dimmed line-number gutter, and lightweight syntax colouring (strings,
// comments, numbers, keywords). The highlighter is deliberately conservative —
// worst case is a slightly off colour, never mangled code.

// Collapse state for code views: keys (content hashes) of blocks the user has
// expanded. Long blocks start collapsed; this tracks the exceptions. Session-scoped.
std::set<std::string> g_code_expanded;
// render_md's side channel: each entry is (output-line index, block key) for a code
// block's expand/collapse toggle, consumed by the draw loop right after the call.
std::vector<std::pair<int, std::string>> g_code_toggles;
// Each rendered code block's (first output-line index, height, key), so a click anywhere
// inside the block can activate live-edit mode for it.
struct CodeBlockRegion { int start; int height; std::string key; };
std::vector<CodeBlockRegion> g_code_blocks;

// Live in-place code editing. When a code block is activated (clicked), its content is
// loaded here and edited composer-style; render_code_block renders `buf` instead of the
// original lines while `key` matches, drawing a cursor at `caret`.
struct CodeEdit {
    bool active = false;
    std::string key;          // block identity (content hash) this edit belongs to
    std::string buf;          // edited content
    std::size_t caret = 0;    // byte offset into buf
    std::vector<std::string> undo, redo;  // buf snapshots
    std::string path;         // file to save to (when known)
    void push_undo() { undo.push_back(buf); if (undo.size() > 200) undo.erase(undo.begin()); redo.clear(); }
};
CodeEdit g_code_edit;

// Renders a buffered code fence as a contained card: dark card background, a dimmed
// line-number gutter, and syntax-coloured source. Mirrors the diff card so code and
// diffs read as the same family of views. Blocks longer than kCodeCollapseAt are
// collapsible: collapsed they show the first kCodePreview lines plus a toggle row;
// `key` identifies the block against `expanded`, and the toggle row's index (within
// the returned vector) is written to *toggle_row, or -1 when not collapsible.
std::vector<std::string> render_code_block(const std::vector<std::string>& lines,
                                           const std::string& lang, int width,
                                           const std::set<std::string>& expanded,
                                           const std::string& key, int* toggle_row) {
    *toggle_row = -1;
    if (lines.empty() || width < 8) return {};
    constexpr std::size_t kCodeCollapseAt = 14, kCodePreview = 6;
    const bool collapsible = lines.size() > kCodeCollapseAt;
    const bool is_open = !collapsible || expanded.count(key) > 0;
    const std::size_t shown = (collapsible && !is_open) ? kCodePreview : lines.size();
    int numw = 0;
    for (std::size_t t = lines.size(); t > 0; t /= 10) ++numw;
    if (numw == 0) numw = 1;
    const std::string box = md_diff_box_bg();
    const std::string R = "\033[0m";
    const int pad = 1;                 // card side padding
    const int gutter = numw + 1;       // line number + trailing space
    const int code_w = width - 2 * pad - gutter - 1;
    std::vector<std::string> out;
    out.push_back(box + std::string((size_t)width, ' ') + R);  // top margin
    CodeHlState st;
    for (std::size_t i = 0; i < shown; ++i) {
        const std::string num = std::to_string(i + 1);
        const std::string padnum = std::string(numw - num.size(), ' ') + num;
        std::string hl = highlight_code_line(lines[i], st, lang);
        if (code_w > 0 && (int)disp_width(hl) > code_w)
            hl = clip_cols(hl, (size_t)(code_w - 1)) + "…";
        std::string line = box + std::string((size_t)pad, ' ') +
                           "\033[2m" + padnum + "\033[22m" + " " + hl;
        const int vis = pad + numw + 1 + (int)disp_width(hl);
        if (vis < width) line += std::string((size_t)(width - vis), ' ');
        line += R;
        out.push_back(line);
    }
    if (collapsible) {
        const std::string label =
            is_open ? std::string("▾  click to collapse")
                    : "▸  +" + std::to_string(lines.size() - kCodePreview) + " lines  ·  click to expand";
        std::string line = box + std::string((size_t)pad, ' ') + std::string(C::dim) + label;
        const int vis = pad + (int)disp_width(label);
        if (vis < width) line += std::string((size_t)(width - vis), ' ');
        line += C::reset + R;
        out.push_back(line);
        *toggle_row = (int)out.size() - 1;
    }
    out.push_back(box + std::string((size_t)width, ' ') + R);  // bottom margin
    return out;
}

// Renders a buffered ```diff block (the wire format emitted by format_edit_diff) as
// a contained code card. When the available width is >= 100 columns — opencode's
// MIN_SPLIT_WIDTH — it lays the diff out as two side-by-side columns (old file left,
// new on the right), each with its own dimmed line-number gutter; removed lines get a
// maroon band on the left, added lines an olive band on the right. Narrower widths fall
// back to a single banded column. The whole block sits on a dark card with side padding
// so the code reads as a distinct view rather than floating text.
std::vector<std::string> render_diff_block(const std::vector<std::string>& lines, int width) {
    struct Entry { char kind; int oldn, newnum; std::string content; };
    std::vector<Entry> es;
    for (const auto& ln : lines) {
        Entry e{'C', -1, -1};
        if (ln.size() > 1 && (ln[0] == 'C' || ln[0] == 'D' || ln[0] == 'A') && ln[1] == ' ') {
            const std::size_t bar = ln.find('|');
            const std::string head = (bar == std::string::npos) ? ln.substr(1) : ln.substr(1, bar - 1);
            e.content = (bar == std::string::npos) ? std::string() : ln.substr(bar + 1);
            std::vector<long> nums;  // integer fields before the '|'
            long cur = 0;
            bool in = false;
            for (char c : head) {
                if (c >= '0' && c <= '9') { cur = cur * 10 + (c - '0'); in = true; }
                else { if (in) { nums.push_back(cur); cur = 0; in = false; } }
            }
            if (in) nums.push_back(cur);
            e.kind = ln[0];
            if (e.kind == 'C' && nums.size() >= 2) { e.oldn = (int)nums[0]; e.newnum = (int)nums[1]; }
            else if (e.kind == 'D' && nums.size() >= 1) { e.oldn = (int)nums[0]; e.newnum = (int)nums[0]; }
            else if (e.kind == 'A' && nums.size() >= 1) { e.newnum = (int)nums[0]; e.oldn = (int)nums[0]; }
        } else {
            // plain unified line (model-authored): sign + content, no numbering
            e.kind = (ln.empty() || ln[0] == ' ') ? 'C' : (ln[0] == '-' ? 'D' : (ln[0] == '+' ? 'A' : 'C'));
            e.content = ln.empty() ? std::string() : ln.substr(1);
        }
        es.push_back(e);
    }
    if (es.empty() || width < 12) return {};

    int numw = 1;
    for (const auto& e : es) {
        if (e.oldn >= 0) numw = std::max(numw, (int)std::to_string(e.oldn).size());
        if (e.newnum >= 0) numw = std::max(numw, (int)std::to_string(e.newnum).size());
    }
    const std::string box = md_diff_box_bg();
    const std::string addbg = md_diff_add_bg();
    const std::string delbg = md_diff_del_bg();
    const std::string R = "\033[0m";
    std::vector<std::string> out;
    const auto cardrow = [&]() { return box + std::string((size_t)width, ' ') + R; };
    out.push_back(cardrow());  // top margin of the card

    const auto clipnum = [&](int n) {
        if (n < 0) return std::string((size_t)numw, ' ');
        const std::string s = std::to_string(n);
        return std::string((size_t)numw - s.size(), ' ') + s;
    };
    const auto clip = [](const std::string& s, int w) {
        if (w <= 0) return std::string();
        if ((int)disp_width(s) <= w) return s;
        return clip_cols(s, (size_t)(w - 1)) + "…";
    };

    const bool split = width >= 100;  // opencode's MIN_SPLIT_WIDTH
    if (split) {
        const int pad = 1, gap = 3;
        const int pane_w = (width - 2 * pad - gap) / 2;
        const int right_pad = width - pad - gap - 2 * pane_w;  // absorb remainder → card is exactly `width`
        const int code_w = pane_w - numw - 2;  // room for "<num> <content>"
        const auto cell = [&](int num, const std::string& content, const std::string& bg) {
            const std::string c = clip(content, code_w);
            std::string s = bg + " " + "\033[2m" + clipnum(num) + "\033[22m" + " " + c;
            const int vis = 1 + numw + 1 + (int)disp_width(c);
            if (vis < pane_w) s += std::string((size_t)(pane_w - vis), ' ');
            return s;
        };
        const auto blankcell = [&]() { return box + std::string((size_t)pane_w, ' '); };
        for (std::size_t i = 0; i < es.size();) {
            if (es[i].kind == 'C') {  // context: same content, both columns
                out.push_back(box + std::string(pad, ' ') +
                              cell(es[i].oldn, es[i].content, box) +
                              box + std::string(gap, ' ') +
                              cell(es[i].newnum, es[i].content, box) +
                              box + std::string(right_pad, ' ') + R);
                ++i;
            } else {  // a run of removes/adds: pair them row by row
                std::vector<const Entry*> dels, adds;
                while (i < es.size() && es[i].kind != 'C') {
                    (es[i].kind == 'D' ? dels : adds).push_back(&es[i]);
                    ++i;
                }
                const std::size_t n = std::max(dels.size(), adds.size());
                for (std::size_t r = 0; r < n; ++r) {
                    const std::string L = r < dels.size() ? cell(dels[r]->oldn, dels[r]->content, delbg) : blankcell();
                    const std::string Rt = r < adds.size() ? cell(adds[r]->newnum, adds[r]->content, addbg) : blankcell();
                    out.push_back(box + std::string(pad, ' ') + L + box + std::string(gap, ' ') + Rt +
                                  box + std::string(right_pad, ' ') + R);
                }
            }
        }
    } else {
        // single-column fallback: banded lines on the card
        for (const auto& e : es) {
            const std::string bg = (e.kind == 'D') ? delbg : (e.kind == 'A') ? addbg : box;
            const char marker = (e.kind == 'D') ? '-' : (e.kind == 'A') ? '+' : ' ';
            const int n = (e.kind == 'A') ? e.newnum : e.oldn;
            const std::string c = clip(e.content, width - numw - 6);
            std::string line = bg + " " + std::string(1, marker) + " " +
                               "\033[2m" + clipnum(n) + "\033[22m" + " | " + c;
            const int vis = 1 + 1 + 1 + numw + 3 + (int)disp_width(c);
            if (vis < width) line += std::string((size_t)(width - vis), ' ');
            line += R;
            out.push_back(line);
        }
    }
    out.push_back(cardrow());  // bottom margin of the card
    return out;
}

std::vector<std::string> render_md(const std::string& text, int width) {
    std::vector<std::string> out;
    std::vector<std::string> src;
    {
        std::string cur;
        for (char c : text) {
            if (c == '\r') continue;
            if (c == '\n') {
                src.push_back(cur);
                cur.clear();
            } else {
                cur += c;
            }
        }
        src.push_back(cur);
    }
    bool fence = false;
    bool diff_fence = false;
    std::string fence_lang;             // language tag of the open fence
    std::vector<std::string> diff_buf;  // collects ```diff lines for render_diff_block
    std::vector<std::string> code_buf;  // collects plain code-fence lines for render_code_block
    g_code_toggles.clear();             // repopulated below; the draw loop consumes it per call
    for (std::size_t si = 0; si < src.size(); ++si) {
        const std::string& ln = src[si];
        if (ln.rfind("```", 0) == 0) {
            if (fence) {
                if (diff_fence) {
                    if (!diff_buf.empty())
                        for (const auto& s : render_diff_block(diff_buf, width)) out.push_back(s);
                    diff_buf.clear();
                } else if (!code_buf.empty()) {
                    std::string joined;
                    for (const auto& c : code_buf) { joined += c; joined += '\n'; }
                    const std::string key = std::to_string(std::hash<std::string>{}(joined));
                    int toggle_rel = -1;
                    auto block = render_code_block(code_buf, fence_lang, width, g_code_expanded, key, &toggle_rel);
                    const int base = (int)out.size();
                    for (const auto& s : block) out.push_back(s);
                    if (toggle_rel >= 0) g_code_toggles.push_back({base + toggle_rel, key});
                    code_buf.clear();
                }
                fence = false;
                diff_fence = false;
                fence_lang.clear();
            } else {
                fence = true;
                std::string lang = ln.substr(3);
                std::size_t b = 0, e = lang.size();
                while (b < e && lang[b] == ' ') ++b;
                while (e > b && lang[e - 1] == ' ') --e;
                fence_lang = lang.substr(b, e - b);
                diff_fence = (fence_lang == "diff");
            }
            continue;
        }
        if (fence) {
            if (diff_fence) diff_buf.push_back(ln);  // rendered as a block once the fence closes
            else code_buf.push_back(ln);
            continue;
        }
        if (ln.empty()) {
            out.push_back("");
            continue;
        }
        if (is_hrule(ln)) {
            out.push_back(md_dim(hline(width)));
            continue;
        }
        // table: a header line followed by a | --- | delimiter line
        if (si + 1 < src.size() && ln.find('|') != std::string::npos && is_table_sep(src[si + 1])) {
            std::vector<std::vector<std::string>> rows;
            rows.push_back(split_row(ln));
            std::size_t j = si + 2;
            while (j < src.size() && !src[j].empty()) {
                rows.push_back(split_row(src[j]));
                ++j;
            }
            render_table(rows, width, out);
            si = j - 1;
            continue;
        }
        if (ln[0] == '#') {
            std::size_t h = 0;
            while (h < ln.size() && ln[h] == '#' && h < 6) ++h;
            std::size_t p = h;
            while (p < ln.size() && ln[p] == ' ') ++p;
            for (const auto& w : wrap_ansi(md_heading(ln.substr(p)), width)) out.push_back(w);
            continue;
        }
        if (ln.rfind("> ", 0) == 0) {
            for (const auto& w : wrap_ansi(md_yellow(ln.substr(2)), width)) out.push_back(w);
            continue;
        }
        // list item: optional indent + "- "/"* "/"+ " or "N. "
        std::size_t p = 0;
        while (p < ln.size() && ln[p] == ' ') ++p;
        std::string indent(p, ' ');
        std::string rest = ln.substr(p);
        bool is_list = false, ordered = false;
        std::string bullet, content;
        if (rest.size() >= 2 && (rest[0] == '-' || rest[0] == '*' || rest[0] == '+') && rest[1] == ' ') {
            is_list = true;
            bullet = "•";
            content = rest.substr(2);
        } else {
            std::size_t d = 0;
            while (d < rest.size() && rest[d] >= '0' && d <= '9') ++d;
            if (d > 0 && d + 1 < rest.size() && rest[d] == '.' && rest[d + 1] == ' ') {
                is_list = true;
                ordered = true;
                bullet = rest.substr(0, d + 1);
                content = rest.substr(d + 2);
            }
        }
        if (is_list) {
            const std::string cb = ordered ? md_enum(bullet) : md_bullet(bullet);
            for (const auto& w : wrap_ansi(indent + cb + " " + md_inline(content), width))
                out.push_back(w);
            continue;
        }
        for (const auto& w : wrap_ansi(md_inline(ln), width)) out.push_back(w);
    }
    if (fence) {  // unterminated fence: flush whatever we buffered
        if (diff_fence) {
            for (const auto& s : render_diff_block(diff_buf, width)) out.push_back(s);
        } else if (!code_buf.empty()) {
            std::string joined;
            for (const auto& c : code_buf) { joined += c; joined += '\n'; }
            const std::string key = std::to_string(std::hash<std::string>{}(joined));
            int toggle_rel = -1;
            auto block = render_code_block(code_buf, fence_lang, width, g_code_expanded, key, &toggle_rel);
            const int base = (int)out.size();
            for (const auto& s : block) out.push_back(s);
            if (toggle_rel >= 0) g_code_toggles.push_back({base + toggle_rel, key});
        }
    }
    if (out.empty()) out.push_back("");
    return out;
}

std::atomic<bool> g_winch{false};
void on_winch(int) { g_winch.store(true); }

// ─── opencode-style wordmark ───────────────────────────────────────────────
// Left word "sophia" (muted) + right word "code" (opencode's glyphs, bold).
// Row 0 = ascender row (the 'h' in "sophia" and the 'd' in "code" rise into
// it); rows 1-3 = bodies. Words are joined by a single 1-column gap.
// Shadow markers: '_' = shadowed space, '^' = block-over-shadow (recessed).
static const char* k_logo_left[4] = {
    "               █    ▀",
    "█▀▀▀ █▀▀█ █▀▀█ █▀▀█ █  ▀▀█",
    "▀▀▀▄ █__█ █__█ █  █ █ █^^█",
    "▀▀▀▀ ▀▀▀▀ █▀▀▀ ▀  ▀ ▀ ▀▀▀▀",
};
static const char* k_logo_right[4] = {
    "             █     ",
    "█▀▀▀ █▀▀█ █▀▀█ █▀▀█",
    "█___ █__█ █__█ █^^^",
    "▀▀▀▀ ▀▀▀▀ ▀▀▀▀ ▀▀▀▀",
};

static void emit_logo_row(std::string& out, const std::string& row,
                           const std::string& fg) {
    std::size_t i = 0;
    while (i < row.size()) {
        const unsigned char b = static_cast<unsigned char>(row[i]);
        if (b == '_') {                       // shadowed space
            out += C::shadow; out += ' '; out += C::reset; ++i;
        } else if (b == '^') {                // block over shadow
            out += fg; out += C::shadow; out += "▀"; out += C::reset; ++i;
        } else if (b == '~') {                // shadow-fg block
            out += C::shadow_fg; out += "▀"; out += C::reset; ++i;
        } else if (b == ',') {                // shadow-fg lower block
            out += C::shadow_fg; out += "▄"; out += C::reset; ++i;
        } else {
            const int len = b >= 0xF0 ? 4 : b >= 0xE0 ? 3 : b >= 0xC0 ? 2 : 1;
            out += fg; out.append(row, i, len); out += C::reset; i += len;
        }
    }
}
static std::string seppia_repeat(const std::string& unit, int n) {
    std::string r; r.reserve((size_t)(n > 0 ? n : 0) * unit.size());
    for (int k = 0; k < n; ++k) r += unit; return r;
}

// TUI state types, hoisted to file scope so the TuiRef context below (and the
// draw/submit helpers lifted out of run()) can reference them.
struct Snap {
    std::vector<Msg> log;
    std::vector<json> history;
    int before = 0;  // log size when taken = index the next user message gets
};
struct ComposerSnap {
    std::string input;
    std::size_t caret = 0;
    std::vector<std::string> pastes;
};
enum class MicMode { Idle, Recording, Transcribing };

// Reference view over run()'s mutable state. run() keeps its own declarations;
// this lets the extracted draw/submit helpers operate on the same objects
// without copying. Constructed once per run() via designated initializers.
struct TuiRef {
    State& st;
    std::vector<Tab>& tabs;
    int& session_seq;
    int& active_tab;
    std::string& title;
    int& scroll;
    std::vector<Snap>& undo_stack;
    std::vector<Snap>& redo_stack;
    std::vector<ComposerSnap>& cundo;
    std::vector<ComposerSnap>& credoo;
    MicMode& mic_mode;
    long& mic_pid;
    std::string& mic_wav;
    std::chrono::steady_clock::time_point& mic_start;
    int& mic_hit_row;
    int& mic_col0;
    int& mic_hit_col1;
    std::vector<std::array<int, 3>>& tab_hits;
    std::vector<std::array<int, 3>>& close_hits;
    int& plus_col;
    bool& ctx_open;
    int& ctx_tab;
    int& ctx_sel;
    bool& renaming;
    std::string& rename_buf;
    int& rename_idx;
    int& ctx_menu_x;
    int& ctx_menu_w;
    std::vector<std::pair<int, int>>& thought_rows;
    std::vector<std::pair<int, int>>& slash_rows;  // (screen row, slash-match idx) clickable '/' menu rows
    std::vector<std::pair<int, int>>& activity_rows;
    std::vector<std::array<int, 3>>& tool_rows;  // (screen row, msg idx, tool idx) clickable tool rows
    std::vector<std::pair<int, int>>& user_rows;
    std::vector<std::pair<int, std::string>>& code_rows;
    std::vector<std::array<int, 4>>& copy_rows;
    std::vector<std::array<int, 5>>& attach_rows;
    std::vector<ClickLink>& link_rows;
    int& copied_msg;
    std::chrono::steady_clock::time_point& copied_tp;
    bool& copied_attach;
    std::chrono::steady_clock::time_point& copied_attach_tp;
    int& jump_row;
    bool& palette;
    int& pal_sel;
    bool& slash_open;
    int& slash_sel;
    std::vector<std::pair<std::string, std::string>>& slash_matches;
    bool& slash_dismissed;
    std::string& slash_dismissed_on;
    bool& sidebar_on;
    bool& settings_open;
    int& settings_sel;
    bool& settings_add;
    std::string& settings_add_buf;
    bool& model_picker_open;
    std::string& mp_query;
    std::vector<std::string>& mp_available;
    std::vector<std::string>& mp_ids;
    std::vector<bool>& mp_ids_recent;
    std::vector<std::string>& mp_rows;
    std::vector<int>& mp_row_idx;
    int& mp_sel;
    bool& msg_menu_open;
    int& msg_menu_msg;
    int& msg_menu_sel;
    int& msg_menu_x;
    int& msg_menu_y;
    bool& mention_open;
    int& mention_sel;
    std::vector<std::string>& mention_cands;
    bool& mention_dismissed;
    std::string& mention_dismissed_on;
    bool& quit;
    std::string& busy_status;
    bool& stream_agent;
    std::string& stream_expanded;
    std::chrono::steady_clock::time_point& stream_t0;
    std::thread& stream_worker;
    std::string& stream_tab_id;
    std::vector<std::string>& prompt_hist;
    int& hist_idx;
    std::string& hist_draft;
    Size& sz;
    const std::string& launch_cwd;  // fallback workspace for tabs with no saved cwd
    std::function<void()>& redraw;  // repaint hook for the extracted stream/command helpers
    long rendered_lines = -1;  // lines rendered in the previous draw; -1 = invalid (tab switch)
};

    const std::vector<std::pair<std::string, std::string>> pal_cmds = {
        {"new session", "new"},     {"/help", "help"},
        {"/clear", "clear"},        {"/compact", "compact"},
        {"/models", "models"},      {"/connect", "connect"},
        {"/webui", "webui"},        {"/status", "status"},
        {"/settings", "settings"},  {"/skills", "skills"},
        {"/save", "save"},          {"/mode", "mode"},
        {"/exit", "exit"},
    };

void draw_screen(TuiRef& r) {
    auto& st = r.st;
    auto& tabs = r.tabs;
    auto& session_seq = r.session_seq;
    auto& active_tab = r.active_tab;
    auto& title = r.title;
    auto& scroll = r.scroll;
    auto& undo_stack = r.undo_stack;
    auto& redo_stack = r.redo_stack;
    auto& cundo = r.cundo;
    auto& credoo = r.credoo;
    auto& mic_mode = r.mic_mode;
    auto& mic_pid = r.mic_pid;
    auto& mic_wav = r.mic_wav;
    auto& mic_start = r.mic_start;
    auto& mic_hit_row = r.mic_hit_row;
    auto& mic_col0 = r.mic_col0;
    auto& mic_hit_col1 = r.mic_hit_col1;
    auto& tab_hits = r.tab_hits;
    auto& close_hits = r.close_hits;
    auto& plus_col = r.plus_col;
    auto& ctx_open = r.ctx_open;
    auto& ctx_tab = r.ctx_tab;
    auto& ctx_sel = r.ctx_sel;
    auto& renaming = r.renaming;
    auto& rename_buf = r.rename_buf;
    auto& rename_idx = r.rename_idx;
    auto& ctx_menu_x = r.ctx_menu_x;
    auto& ctx_menu_w = r.ctx_menu_w;
    auto& thought_rows = r.thought_rows;
    auto& slash_rows = r.slash_rows;
    auto& activity_rows = r.activity_rows;
    auto& tool_rows = r.tool_rows;
    auto& user_rows = r.user_rows;
    auto& code_rows = r.code_rows;
    auto& copy_rows = r.copy_rows;
    auto& attach_rows = r.attach_rows;
    auto& link_rows = r.link_rows;
    auto& copied_msg = r.copied_msg;
    auto& copied_tp = r.copied_tp;
    auto& copied_attach = r.copied_attach;
    auto& copied_attach_tp = r.copied_attach_tp;
    auto& jump_row = r.jump_row;
    auto& palette = r.palette;
    auto& pal_sel = r.pal_sel;
    auto& slash_open = r.slash_open;
    auto& slash_sel = r.slash_sel;
    auto& slash_matches = r.slash_matches;
    auto& slash_dismissed = r.slash_dismissed;
    auto& slash_dismissed_on = r.slash_dismissed_on;
    auto& sidebar_on = r.sidebar_on;
    auto& settings_open = r.settings_open;
    auto& settings_sel = r.settings_sel;
    auto& settings_add = r.settings_add;
    auto& settings_add_buf = r.settings_add_buf;
    auto& model_picker_open = r.model_picker_open;
    auto& mp_query = r.mp_query;
    auto& mp_available = r.mp_available;
    auto& mp_ids = r.mp_ids;
    auto& mp_ids_recent = r.mp_ids_recent;
    auto& mp_rows = r.mp_rows;
    auto& mp_row_idx = r.mp_row_idx;
    auto& mp_sel = r.mp_sel;
    auto& msg_menu_open = r.msg_menu_open;
    auto& msg_menu_msg = r.msg_menu_msg;
    auto& msg_menu_sel = r.msg_menu_sel;
    auto& msg_menu_x = r.msg_menu_x;
    auto& msg_menu_y = r.msg_menu_y;
    auto& mention_open = r.mention_open;
    auto& mention_sel = r.mention_sel;
    auto& mention_cands = r.mention_cands;
    auto& mention_dismissed = r.mention_dismissed;
    auto& mention_dismissed_on = r.mention_dismissed_on;
    auto& quit = r.quit;
    auto& busy_status = r.busy_status;
    auto& stream_agent = r.stream_agent;
    auto& stream_expanded = r.stream_expanded;
    auto& stream_t0 = r.stream_t0;
    auto& stream_worker = r.stream_worker;
    auto& stream_tab_id = r.stream_tab_id;
    auto& prompt_hist = r.prompt_hist;
    auto& hist_idx = r.hist_idx;
    auto& hist_draft = r.hist_draft;
    auto& sz = r.sz;
    auto draw_slash_menu = [&](std::string& o, int bottom, int left, int width) {
        slash_rows.clear();
        if (!slash_open || width < 6) return;
        int rows = slash_matches.empty() ? 1 : (int)slash_matches.size();
        int top = bottom - rows - 1;  // borders at `top` and `top + rows + 1` == bottom
        if (top < 2) { top = 2; rows = bottom - 3; }
        if (rows < 1) return;
        const std::string bar = std::string(C::dim) + "║" + C::reset + C::panel +
                                std::string((size_t)(width - 2), ' ') +
                                std::string(C::dim) + "║" + C::reset;
        o += "\033[" + std::to_string(top) + ";" + std::to_string(left) + "H" + bar;
        const int avail = width - 4;  // dim ║ borders + 2-space indent
        for (int i = 0; i < rows; ++i) {
            std::string row;
            if (i >= (int)slash_matches.size()) {
                row = std::string(C::dim) + "no matching commands" + C::reset;
            } else {
                const bool sel = i == slash_sel;
                const std::string& name = slash_matches[(size_t)i].first;
                const std::string& desc = slash_matches[(size_t)i].second;
                row = sel ? std::string(C::red) + "▸ " + C::text + "/" + name + C::reset
                          : std::string(C::dim) + "  /" + name;
                if (!desc.empty()) row += std::string(C::dim) + "  " + desc + C::reset;
            }
            int used = (int)disp_width(row);
            if (used > avail) {
                row = clip_cols(row, (std::size_t)(avail - 1)) + "…";
                used = avail - 1;
            }
            const int pad = avail - used > 0 ? avail - used : 0;
            o += "\033[" + std::to_string(top + 1 + i) + ";" + std::to_string(left) + "H" +
                 std::string(C::dim) + "║" + C::reset + C::panel + "  " + row +
                 std::string(C::panel) + std::string((size_t)pad, ' ') +
                 std::string(C::dim) + "║" + C::reset;
            if (i < (int)slash_matches.size()) slash_rows.push_back({top + 1 + i, i});
        }
        o += "\033[" + std::to_string(bottom) + ";" + std::to_string(left) + "H" + bar;
    };
    auto draw_mention_menu = [&](std::string& o, int bottom, int left, int width) {
        if (!mention_open || width < 6) return;
        int rows = mention_cands.empty() ? 1 : (int)mention_cands.size();
        int top = bottom - rows - 1;
        if (top < 2) {
            top = 2;
            rows = bottom - 3;
        }
        if (rows < 1) return;
        const std::string bar = std::string(C::dim) + "║" + C::reset + C::panel +
                                std::string((size_t)(width - 2), ' ') +
                                std::string(C::dim) + "║" + C::reset;
        o += "\033[" + std::to_string(top) + ";" + std::to_string(left) + "H" + bar;
        const int avail = width - 4;  // dim ║ borders + 2-space indent
        for (int i = 0; i < rows; ++i) {
            std::string row;
            if (i >= (int)mention_cands.size()) {
                row = std::string(C::dim) + "no matching files" + C::reset;
            } else {
                const bool sel = i == mention_sel;
                row = sel ? std::string(C::red) + "▸ " + C::text + mention_cands[(size_t)i] + C::reset
                          : std::string(C::dim) + "  " + mention_cands[(size_t)i];
            }
            int used = (int)disp_width(row);
            if (used > avail) {
                row = clip_cols(row, (std::size_t)(avail - 1)) + "…";
                used = avail - 1;
            }
            const int pad = avail - used > 0 ? avail - used : 0;
            o += "\033[" + std::to_string(top + 1 + i) + ";" + std::to_string(left) + "H" +
                 std::string(C::dim) + "║" + C::reset + C::panel + "  " + row +
                 std::string(C::panel) + std::string((size_t)pad, ' ') +
                 std::string(C::dim) + "║" + C::reset;
        }
        o += "\033[" + std::to_string(bottom) + ";" + std::to_string(left) + "H" + bar;
    };

        const int W = sz.w, H = sz.h;
        const long now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count();
        // Mic toggle glyph (recomputed each frame for the recording timer).
        std::string mic_str;
        int mic_w = 0;
        if (mic_mode == MicMode::Recording) {
            const long secs = (long)std::chrono::duration_cast<std::chrono::seconds>(
                                  std::chrono::steady_clock::now() - mic_start).count();
            char timer[16];
            std::snprintf(timer, sizeof timer, "%ld:%02ld", secs / 60, secs % 60);
            mic_str = std::string("\033[1;38;2;224;108;117m") + "\u25CF " + timer;
            mic_w = 2 + (int)std::strlen(timer);  // "● " + timer
        } else if (mic_mode == MicMode::Transcribing) {
            mic_str = std::string(C::muted) + "\u2026";
            mic_w = 1;
        } else {
            mic_str = std::string(C::dim) + "\xF0\x9F\x8E\xA4";
            mic_w = 2;  // emoji occupies two columns
        }
        // Busy indicator: a row of 12 squares with a bright head sweeping back
        // and forth and a fading green trail behind it (opencode's "knight rider"
        // motion). The head ping-pongs across the row; cells just behind it fade
        // through the trail, the rest stay a dim ember.
        const int k_cells = 12;
        const int k_trail = 5;
        const int k_cycle = 2 * (k_cells - 1);
        const int k_step = (int)((now_ms / 70) % k_cycle);
        const bool k_right = k_step < k_cells;
        const int k_head = k_right ? k_step : (k_cycle - k_step);
        std::string busy_bar;
        for (int c = 0; c < k_cells; ++c) {
            const int dist = k_right ? (k_head - c) : (c - k_head);
            double inten = 0.0;
            if (dist >= 0 && dist < k_trail) inten = 1.0 - (double)dist / (double)k_trail;
            // Muted spring-green comet — a deep-ember green rising to a softer,
            // eye-friendly green head (toned down from the electric version).
            const int rr = (int)(14 + 44 * inten);
            const int gg = (int)(46 + 126 * inten);
            const int bb = (int)(32 + 52 * inten);
            busy_bar += "\033[38;2;" + std::to_string(rr) + ";" + std::to_string(gg) + ";" +
                        std::to_string(bb) + "m\u25A0";
        }
        busy_bar += "\033[0m";
        // braille spinner that cycles on the tab owning the in-flight stream
        static const char* k_tab_spin[] = {"⠋", "⠙", "⠹", "⠸", "⠼",
                                           "⠴", "⠦", "⠧", "⠇", "⠏"};
        const char* tab_spin = k_tab_spin[(int)((now_ms / 100) % 10)];
        const bool any_stream = strm::running.load() && !stream_tab_id.empty();
        std::string o;
        // tab bar (row 1): one segment per session; active tab uses the live title, "+" opens a
        // new tab. Shared by the welcome and chat views so the bar is always reachable.
        auto draw_tabs = [&]() {
            tab_hits.clear();
            close_hits.clear();
            const int n = (int)tabs.size();
            std::vector<int> lw(n);
            long sum = 0;
            for (int i = 0; i < n; ++i) {
                lw[i] = (int)disp_width(i == active_tab ? title : tabs[i].title);
                sum += lw[i];
            }
            std::vector<int> aw = lw;  // allocated widths (shrunk when tight)
            // fixed chrome: 3 cols/tab (" x "), 3/separator, 3 for the trailing "  +",
            // plus 2 cols for the busy spinner when a stream is in flight
            const long overhead = 3LL * n + 3 * (n > 0 ? n - 1 : 0) + 3 + (any_stream ? 2 : 0);
            // if everything fits render full labels; otherwise shrink labels
            // (distributed) so no tab is silently dropped
            bool shrink = false;
            if (sum + overhead > W && n > 0) {
                const long avail = (long)W - overhead;
                if (avail >= n) {  // each tab can get ~1 col; else fall back to dropping
                    shrink = true;
                    // The active tab gets ~2x the width of an inactive one so its title
                    // stays the most legible; each is capped by its real width, and
                    // unit*(n+1) <= avail keeps the bar from overflowing.
                    const long unit = std::max<long>(1, avail / (n + 1));
                    for (int i = 0; i < n; ++i) {
                        const long cap = (i == active_tab) ? 2 * unit : unit;
                        aw[i] = (int)std::min<long>((long)lw[i], cap);
                    }
                }
            }
            int col = 1;  // next visible column (1-based)
            for (int i = 0; i < n; ++i) {
                const bool active = (i == active_tab);
                const std::string full = (i == active_tab) ? title : tabs[i].title;
                std::string label;
                if (!shrink) {
                    if (col + (int)disp_width(full) + 8 > W) break;  // extreme: drop
                    label = full;
                } else if ((int)disp_width(full) <= aw[i]) {
                    label = full;
                } else if (aw[i] <= 0) {
                    label = "";
                } else if (aw[i] == 1) {
                    label = "…";
                } else {
                    label = clip_cols(full, (std::size_t)(aw[i] - 1)) + "…";
                }
                const int seg_start = col;
                const bool busy_tab = any_stream && tabs[i].id == stream_tab_id;
                // spinner sits on the LEFT edge of the tab
                if (busy_tab) {
                    o += std::string(C::secondary) + tab_spin + " ";
                    col += 2;
                }
                // tab body: the label AND its × close button ride one background —
                // an animated gradient when busy, a raised tile when active, a
                // recessed one when idle — so the whole tab reads as a single
                // physical unit instead of plain text with a floating ×
                if (busy_tab) {
                    int pr = 70, pg = 104, pb = 150;  // fallback blue
                    tab_peak_rgb(tabs[(size_t)i].id, pr, pg, pb);
                    o += std::string("\033[1m") + C::text +
                         gradient_bg(" " + label + " × ", now_ms, pr, pg, pb, true) + C::reset;
                } else if (active) {
                    o += std::string("\033[48;2;44;46;58m\033[1m") + C::text + " " + label + " " +
                         std::string(C::dim) + "× " + C::reset;
                } else {
                    o += std::string("\033[48;2;28;26;32m") + std::string(C::dim) + " " + label +
                         " × " + C::reset;
                }
                col += 2 + (int)disp_width(label);
                tab_hits.push_back({seg_start, col, i});  // label click → switch
                const int x0 = col;
                col += 2;  // × glyph + trailing padding already drawn above, on the tab background
                close_hits.push_back({x0, col, i});      // × click → close tab
                if (i + 1 < n) {
                    o += std::string(C::dim) + " │ ";
                    col += 3;
                }
            }
            o += std::string(C::reset) + "  ";
            col += 2;
            plus_col = col;
            o += std::string(C::secondary) + "+" + std::string(C::reset);
        };
        o += "\033[2J\033[H";
        auto draw_ctx_menu = [&]() {
            if (!ctx_open || ctx_tab < 0 || ctx_tab >= (int)tabs.size()) return;
            const char* k_ctx_items[] = {"New Session", "Rename", "Copy session ID", "Close"};
            for (int j = 0; j < 4; ++j) {
                const bool sel = (j == ctx_sel);
                const std::string item = k_ctx_items[j];
                const int pad = ctx_menu_w - 2 - (int)disp_width(item);
                o += "\033[" + std::to_string(2 + j) + ";" + std::to_string(ctx_menu_x) + "H";
                o += std::string(C::panel) + (sel ? std::string(C::text) : std::string(C::muted));
                o += (sel ? std::string("▸ ") : std::string("  ")) + item;
                if (pad > 0) o += std::string((size_t)pad, ' ');
                o += C::reset;
            }
        };
        if (st.log.empty()) {
            // opencode-style welcome: centered wordmark, composer box, footer
            draw_tabs();
            const bool full_logo = W >= 48;
            const int logo_w = full_logo ? 46 : 26;
            const int lpad = (W - logo_w) / 2;
            const int ltop = (H - 8) / 3;
            const std::string fg_l = C::dim;
            const std::string fg_r = std::string("\033[1m") + C::text;
            for (int r = 0; r < 4; ++r) {
                if (!full_logo && r == 0) continue;
                std::string line;
                const std::string lrow = k_logo_left[r];
                emit_logo_row(line, lrow, fg_l);
                if (full_logo) {
                    int lc = cells(lrow, lrow.size());
                    for (; lc < 26; ++lc) line += " ";
                    line += " ";
                    emit_logo_row(line, k_logo_right[r], fg_r);
                }
                o += "\033[" + std::to_string(ltop + r) + ";1H" +
                     std::string(lpad > 0 ? (size_t)lpad : 0, ' ') + line;
            }            const int cw = std::min(W - 8, 72);
            const int cl = (W - cw) / 2;
            const int ctop = (H - 8) / 3 + 7;
            const std::string ph = "Ask anything…  \"What is the tech stack of this project?\"";
            // composer box grows with the input's line count (opencode-style)
            const std::string model =
                st.cfg.model.empty() ? "qwen4-dflash (seppia)" : st.cfg.model + " (seppia)";
            const std::string mode = st.plan_mode ? "Plan" : "Build";
            const int meta_vis = 2 + (int)mode.size() + 3 + (int)model.size();
            const ComposerWrap wwrap = wrap_composer(st.input, st.caret, st.pastes,
                                                     cw - 3 > 0 ? cw - 3 : 1);
            const std::vector<std::string>& ilines = wwrap.lines;
            const int nl = (int)ilines.size();
            const int w_caret_line = wwrap.caret_line;
            const int w_caret_col = wwrap.caret_col;
            const int w_max = std::max(6, H / 3);
            const int w_vis = nl < w_max ? nl : w_max;
            int w_first = 0;
            if (nl > w_max) {
                w_first = w_caret_line - (w_max - 1);
                if (w_first < 0) w_first = 0;
                if (w_first > nl - w_max) w_first = nl - w_max;
            }
            o += "\033[" + std::to_string(ctop) + ";1H" + std::string(cl, ' ') + C::blue + "┃" +
                 C::reset + C::panel + std::string((size_t)(cw - 1 > 0 ? cw - 1 : 0), ' ') + C::reset;
            for (int li = 0; li < w_vis; ++li) {
                const bool phl = (li == 0 && st.input.empty());
                const std::string& raw = phl ? ph : ilines[w_first + li];
                const int avail = cw - 3 > 0 ? cw - 3 : 0;
                std::string content;
                const int raw_w = (int)disp_width(raw);
                if (raw_w <= avail) {
                    content = raw;
                } else if (avail >= 1) {
                    content = clip_cols(raw, (std::size_t)(avail - 1)) + "…";
                }
                const int lw = (int)disp_width(content);
                const int pad = avail - lw > 0 ? avail - lw : 0;
                o += "\033[" + std::to_string(ctop + 1 + li) + ";1H" + std::string(cl, ' ') + C::blue + "┃" +
                     C::reset + C::panel + "  " +
                     (phl ? (std::string(C::dim) + content) : (std::string(C::text) + content)) +
                     std::string((size_t)pad, ' ') + C::reset;
            }
            o += "\033[" + std::to_string(ctop + w_vis +1) + ";1H" + std::string(cl, ' ') + C::blue + "┃" +
                 C::reset + C::panel + std::string((size_t)(cw - 1 > 0 ? cw - 1 : 0), ' ') + C::reset;
            {
                const std::string meta = std::string(C::red) + mode + std::string(C::dim) + " · " +
                                         std::string(C::text) + model;
                const int meta_w = (int)disp_width(meta);
                int gap = cw - 5 - meta_w - mic_w;  // match main-composer padding (┃ + 2 pad + 2 trailing)
                if (gap < 1) gap = 1;
                o += "\033[" + std::to_string(ctop + w_vis + 2) + ";1H" + std::string(cl, ' ') +
                     C::blue + "┃" + C::reset + C::panel + "  " + meta +
                     std::string((size_t)gap, ' ') + mic_str + "  " + C::reset;
                mic_hit_row = ctop + w_vis + 2;
                mic_col0 = cl + 3 + meta_w + gap;
                mic_hit_col1 = mic_col0 + mic_w + 2;
            }
            o += "\033[" + std::to_string(ctop + w_vis +3) + ";1H" + std::string(cl, ' ') + C::blue + "┃" +
                 C::reset + C::panel + std::string((size_t)(cw - 1 > 0 ? cw - 1 : 0), ' ') + C::reset;
            // prompt footer under the box
            const std::string loc = st.cwd + (st.branch.empty() ? "" : ":" + st.branch);
            const std::string hints = "shift+tab agents   / commands   @ files   ctrl+p";
            o += "\033[" + std::to_string(ctop + w_vis +4) + ";1H" + std::string(cl, ' ') + C::dim + loc;
            if (cw >= (int)loc.size() + (int)hints.size() + 2)
                o += std::string((size_t)(cw - loc.size() - hints.size()), ' ') + hints;
            o += C::reset;
            // version badge, bottom-right (opencode-style), muted
            if (W >= 64) {
                const std::string ver = k_sophia_version;
                o += "\033[" + std::to_string(H) + ";1H" +
                     std::string((size_t)(W - 2 - (int)ver.size()), ' ') + std::string(C::dim) + ver +
                     C::reset;
            }
            draw_slash_menu(o, ctop - 1, cl + 1, cw);
            draw_mention_menu(o, ctop - 1, cl + 1, cw);
            draw_ctx_menu();
            // place the cursor at the caret's line/column inside the (scrolled) composer
            int wcl = w_caret_line - w_first;
            if (wcl < 0) wcl = 0;
            if (wcl >= w_vis) wcl = w_vis - 1;
            o += "\033[" + std::to_string(ctop + 1 + wcl) + ";" +
                 std::to_string(cl + 4 + w_caret_col) + "H";
            write(STDOUT_FILENO, o.data(), o.size());
            return;
        }
        // hide the sidebar on narrow/tight terminals so the main pane stays readable
        const int side_w = (st.log.empty() || W < 100 || !sidebar_on) ? 0 : 30;
        const int main_w = W - side_w - 1;
        // Composer input, soft-wrapped to the available width so typing past the edge
        // flows to the next line instead of clipping. Paste chips stay atomic (never
        // split). Also tracks the caret's display line/col so the cursor lands on the
        // right wrapped row. `caret_line`/`first_line` are both in display-row units,
        // so the scroll + cursor math below is unchanged.
        const int wrap_w = main_w - 3 > 0 ? main_w - 3 : 1;
        const ComposerWrap cwrap = wrap_composer(st.input, st.caret, st.pastes, wrap_w);
        std::vector<std::string> dlines = cwrap.lines;
        const int caret_line = cwrap.caret_line;
        const int caret_col = cwrap.caret_col;
        const int nl = (int)dlines.size();
        // opencode caps the composer at max(6, height/3) rows; scroll past that, caret stays visible
        const int max_lines = std::max(6, H / 3);
        const int vis = nl < max_lines ? nl : max_lines;
        int first_line = 0;
        if (nl > max_lines) {
            first_line = caret_line - (max_lines - 1);
            if (first_line < 0) first_line = 0;
            if (first_line > nl - max_lines) first_line = nl - max_lines;
        }
        // composer panel: top pad + input + gap + meta + bottom pad. Sits directly
        // above the footer stack: token-usage row (H-1), then the processing /
        // busy-indicator row (H) — so the animation reads as coming after the tokens.
        const int composer_top = H - vis - 5;
        const int body_h = composer_top - 4;    // row 2 is a margin below the tab bar; message rows shrink to fit, plus a gap row for "Jump to latest"
        // true when a stream is running AND the user is viewing the tab that owns it
        const auto stream_busy_here = [&]() {
            return !stream_tab_id.empty() && strm::running.load() && active_tab >= 0 &&
                   active_tab < (int)tabs.size() && tabs[(size_t)active_tab].id == stream_tab_id;
        };
        std::vector<std::string> lines;
        std::vector<std::pair<int, int>> thought_hdrs;   // (line index, msg index) of "Thought" headers
        std::vector<std::pair<int, int>> activity_hdrs;  // (line index, msg idx) of activity summaries
        std::vector<std::array<int, 3>> tool_hdrs;       // (line index, msg idx, tool idx) of tool rows
        std::vector<std::pair<int, int>> copy_hdrs;     // (line index, msg idx) of "[ copy ]" pills
        std::vector<std::pair<int, int>> user_hdrs;    // (line index, msg idx) of sent user messages
        std::vector<std::pair<int, std::string>> code_hdrs;  // (line index, block key) of code-view toggles
        std::vector<std::array<int, 5>> attach_hdrs;  // {line, msg, col0, col1, kind}
        std::vector<ClickLink> link_hdrs;            // links found in rendered lines {line, col0, col1, url}
        for (size_t mi = 0; mi < st.log.size(); ++mi) {
            const Msg& m = st.log[mi];
            if (m.role == "user") {
                // sent message rendered as a full-width composer-style box: blue ┃ bar +
                // panel background stretching to the pane edge, with top/bottom padding
                // rows so it reads as a distinct block (matches the input composer)
                user_hdrs.push_back({(int)lines.size(), (int)mi});
                std::string us = green_image_tags(strip_md(m.text));
                std::vector<std::string> wl = wrap_ansi(us, std::max(8, main_w - 4));
                if (wl.empty()) wl.push_back("");
                const std::string padrow = std::string(C::blue) + "┃" + C::reset + C::panel +
                                           std::string((size_t)std::max(0, main_w - 1), ' ') +
                                           C::reset;
                lines.push_back(padrow);  // top padding
                for (const auto& l : wl) {
                    const int used = (int)disp_width(l);
                    const int pad = (main_w - 3) - used;
                    lines.push_back(std::string(C::blue) + "┃" + C::reset + C::panel + "  " +
                                    std::string(C::text) + l + C::panel +
                                    (pad > 0 ? std::string((size_t)pad, ' ') : std::string()) +
                                    C::reset);
                }
                if (!m.attachments.empty()) {
                    lines.push_back(padrow);  // gap between the message text and the chips
                    // attachment chips (file / clipboard), styled as clickable buttons.
                    // Each chip is a self-contained background block and the row keeps
                    // the panel background between chips, so the message box's background
                    // stays consistent (a bare reset would drop it to the terminal default).
                    bool has_file = false, has_clip = false;
                    for (const auto& a : m.attachments) {
                        if (a.rfind("file:", 0) == 0)
                            has_file = true;   // @-mentioned file
                        else
                            has_clip = true;   // pasted content: clip: text or imagefile: image
                    }
                    const bool tick =
                        copied_attach &&
                        std::chrono::steady_clock::now() - copied_attach_tp <
                            std::chrono::milliseconds(2500);
                    const std::string chip_bg = "\033[48;2;52;60;78m";  // slate button fill
                    std::string styled;
                    std::string plain;
                    int col = 4;  // chips align with the message text (┃ + 2-space indent)
                    bool first = true;
                    auto chip = [&](const char* label, int kind) {
                        if (!first) {
                            styled += "  ";
                            plain += "  ";
                            col += 2;
                        }
                        first = false;
                        const std::string s = std::string(" ") + label + " ";
                        styled += chip_bg + std::string(C::text) + s + C::reset + C::panel;
                        plain += s;
                        attach_hdrs.push_back(
                            {(int)lines.size(), (int)mi, col, col + (int)s.size(), kind});
                        col += (int)s.size();
                    };
                    if (has_file) chip("file", 0);
                    if (has_clip) chip("clipboard", 1);
                    if (tick) {
                        styled += std::string(C::green) + "  ✓" + C::reset;
                        plain += "  ✓";
                    }
                    const int used = (int)disp_width(plain) + 2;  // +2 for the ┃ indent
                    const int pad = (main_w - 1) - used > 0 ? (main_w - 1) - used : 0;
                    lines.push_back(std::string(C::blue) + "┃" + C::reset + C::panel + "  " +
                                    styled + std::string(C::panel) +
                                    std::string((size_t)pad, ' ') + C::reset);
                }
                lines.push_back(padrow);  // bottom padding
                lines.push_back("");      // gap to the next message
            } else if (m.role == "compact") {
                // recap, then the "Compacted" divider as a closing marker, then the
                // usual Copy pill + inference meta so it reads like any response.
                const int w = std::max(8, main_w - 2);
                const std::string label = " Compacted ";
                const int fill = (int)label.size() < w ? w - (int)label.size() : 0;
                const std::string div = std::string(C::dim) + std::string((size_t)(fill / 2), '-') +
                                        C::reset + std::string(C::label) + label + C::reset +
                                        std::string(C::dim) + std::string((size_t)(fill - fill / 2), '-') +
                                        C::reset;
                // Render the recap as markdown (bold/bullets/code) like any other
                // message, instead of showing raw markup.
                for (const auto& l : render_md(m.text, main_w - 2))
                    lines.push_back(l);
                lines.push_back("");  // gap so the divider doesn't butt against the recap
                lines.push_back(div);
                lines.push_back("");
                // Copy pill under the divider: clicking it copies the recap text.
                {
                    const bool show_tick =
                        copied_msg == mi &&
                        std::chrono::steady_clock::now() - copied_tp <
                            std::chrono::milliseconds(2500);
                    std::string pill = std::string(C::panel) + std::string(C::secondary) +
                                       " Copy " + C::reset;
                    if (show_tick)
                        pill += std::string(C::green) + "  ✓ copied" + C::reset;
                    const int top = (int)lines.size();
                    lines.push_back(pill);
                    copy_hdrs.push_back({top, (int)mi});
                }
                if (!m.meta.empty()) {
                    lines.push_back("");
                    lines.push_back(m.meta);
                }
                lines.push_back("");
            } else {
                if (!m.reasoning.empty()) {
                    thought_hdrs.push_back({(int)lines.size(), (int)mi});
                    std::string dur;
                    if (m.think_secs >= 0.05) {
                        char buf[24];
                        if (m.think_secs < 10.0) std::snprintf(buf, sizeof buf, " · %.1fs", m.think_secs);
                        else std::snprintf(buf, sizeof buf, " · %.0fs", m.think_secs);
                        dur = std::string(C::muted) + buf + C::reset;
                    }
                    lines.push_back(std::string(C::label) + (m.think_open ? "▾" : "▸") +
                                    " Thought" + C::reset + dur);
                    if (m.think_open) {
                        // preserve the reasoning's line/paragraph structure: wrap each
                        // source line on its own and keep blank lines as breaks — wrap()
                        // alone collapses every newline into one continuous flow
                        std::istringstream is(strip_md(m.reasoning));
                        std::string ln;
                        while (std::getline(is, ln)) {
                            if (ln.empty()) {
                                lines.push_back("");
                                continue;
                            }
                            for (const auto& w : wrap(ln, main_w - 3))
                                lines.push_back(std::string(C::dim) + "▎ " + C::reset +
                                                std::string(C::muted) + w + C::reset);
                        }
                    }
                }
                if (!m.tools.empty()) {
                    // keep a blank line above the activity cards so they don't butt
                    // against the prose that precedes them — but never stack blanks
                    // when the previous message already ended on one
                    if (!lines.empty() && !lines.back().empty()) lines.push_back("");
                    activity_hdrs.push_back({(int)lines.size(), (int)mi});
                    int n_read = 0, n_cmd = 0, n_edit = 0, n_tool = 0;
                    for (const auto& t : m.tools) {
                        if (t.name == "read" || t.name == "read_file") ++n_read;
                        else if (t.name == "bash" || t.name == "shell" || t.name == "command")
                            ++n_cmd;
                        else if (t.name == "edit" || t.name == "write" || t.name == "patch" ||
                                 t.name == "edit_file" || t.name == "write_file")
                            ++n_edit;
                        else ++n_tool;
                    }
                    // opencode counts the step's reasoning alongside its tools in the
                    // activity tally ("1 thought, 1 read"), not just the tools.
                    const int n_thought = m.reasoning.empty() ? 0 : 1;
                    auto plural = [](int n, const char* s) {
                        return std::to_string(n) + " " + s + (n == 1 ? "" : "s");
                    };
                    std::vector<std::string> parts;
                    // noun order matches opencode: command, edit, thought, read, tool
                    if (n_cmd) parts.push_back(plural(n_cmd, "command"));
                    if (n_edit) parts.push_back(plural(n_edit, "edit"));
                    if (n_thought) parts.push_back(plural(n_thought, "thought"));
                    if (n_read) parts.push_back(plural(n_read, "read"));
                    if (n_tool) parts.push_back(plural(n_tool, "tool"));
                    std::string label;
                    for (size_t i = 0; i < parts.size(); ++i) {
                        if (i) label += ", ";
                        label += parts[i];
                    }
                    lines.push_back(std::string(C::label) + (m.tools_open ? "−" : "+") + " " +
                                    label + C::reset);
                    if (m.tools_open) {
                        const std::string pad = std::string(C::dim) + "        " + C::reset;
                        for (std::size_t ti = 0; ti < m.tools.size(); ++ti) {
                            const auto& t = m.tools[ti];
                            const char* mark = t.done ? (t.ok ? "✓" : "✗") : "…";
                            std::string row = std::string(C::dim) + "  " + mark + "  " + C::reset +
                                              std::string(C::secondary) + tool_display(t.name) +
                                              C::reset;
                            if (!t.note.empty()) {
                                std::string note = t.note;
                                if (note.size() > 60) note = note.substr(0, 60) + "…";
                                row += "  " + std::string(C::text) + note + C::reset;
                            }
                            if (!t.stats.empty()) row += "  " + color_stats(t.stats);
                            tool_hdrs.push_back({(int)lines.size(), (int)mi, (int)ti});
                            lines.push_back(row);
                            if (!t.expanded) continue;
                            auto push_detail = [&](const char* label, const std::string& body) {
                                if (body.empty()) return;
                                bool first = true;
                                std::size_t pos = 0;
                                while (true) {
                                    const std::size_t nl = body.find('\n', pos);
                                    const std::string seg = body.substr(
                                        pos, nl == std::string::npos ? std::string::npos : nl - pos);
                                    pos = nl == std::string::npos ? body.size() : nl + 1;
                                    for (const auto& w : wrap(seg, main_w - 10)) {
                                        std::string lbl(label);
                                        lbl += ':';
                                        while (lbl.size() < 8) lbl += ' ';
                                        lines.push_back(pad + (first ? lbl : std::string(8, ' ')) +
                                                        " " + std::string(C::muted) + w + C::reset);
                                        first = false;
                                    }
                                    if (nl == std::string::npos) break;
                                }
                            };
                            // always lead with the full command/detail string, then the
                            // complete argument JSON (skipped when it adds nothing beyond
                            // the cmd line, e.g. a bash call whose only arg is the command)
                            push_detail("cmd", t.note);
                            if (!t.args.empty()) {
                                std::string args_body = t.args;
                                bool redundant = false;
                                if (const json ap = json::parse(t.args, nullptr, false);
                                    ap.is_object() && ap.size() == 1 &&
                                    ap.begin().value().is_string() &&
                                    ap.begin().value().get<std::string>() == t.note)
                                    redundant = true;
                                if (!redundant) {
                                    if (const json ap = json::parse(t.args, nullptr, false);
                                        ap.is_object())
                                        args_body = ap.dump(2);
                                    push_detail("args", args_body);
                                }
                            }
                            if (!t.done)
                                push_detail("result", "(pending)");
                            else if (!t.has_result)
                                push_detail("result", "(result not captured)");
                            else
                                push_detail("result", t.result.empty()
                                                        ? std::string("(no output)")
                                                        : t.result);
                        }
                    }
                }
                if ((!m.reasoning.empty() || !m.tools.empty()) &&
                    (lines.empty() || !lines.back().empty()))
                    lines.push_back("");  // keep the meta block clear of the response
                {
                    // render markdown, then underline + click-enable any links in it.
                    // Code/diff cards (recognisable by their card background) are emitted
                    // verbatim — never link-styled — because `/`, `<tag>` and URLs inside
                    // code would otherwise be mis-detected as paths/links and painted blue.
                    auto mdlines = render_md(m.text, main_w - 2);
                    const int md_base = (int)lines.size();
                    const std::string card_bg = md_diff_box_bg();
                    for (auto& l : mdlines) {
                        const int li = (int)lines.size();
                        if (!card_bg.empty() && l.find(card_bg) != std::string::npos) {
                            lines.push_back(l);
                            continue;
                        }
                        std::vector<MdLink> mds;
                        const std::string styled = style_md_links(l, mds);
                        lines.push_back(styled);
                        for (const auto& md : mds)
                            link_hdrs.push_back({li, md.col0, md.col1, md.url});
                    }
                    for (const auto& tg : g_code_toggles)
                        code_hdrs.push_back({md_base + tg.first, tg.second});
                }
                if (!m.text.empty()) {
                    lines.push_back("");  // breathe between the response and its actions
                    // per-response action pill: a compact single-line button with even
                    // horizontal padding (" Copy ") and no extra vertical padding, so the
                    // spacing around the label stays equal. Clicking it copies the
                    // response, then a green "✓ copied" tick shows briefly.
                    const bool show_tick =
                        copied_msg == mi &&
                        std::chrono::steady_clock::now() - copied_tp <
                            std::chrono::milliseconds(2500);
                    std::string pill = std::string(C::panel) + std::string(C::secondary) +
                                       " Copy " + C::reset;
                    if (show_tick)
                        pill += std::string(C::green) + "  ✓ copied" + C::reset;
                    const int top = (int)lines.size();
                    lines.push_back(pill);
                    copy_hdrs.push_back({top, (int)mi});
                }
                if (!m.meta.empty()) {
                    lines.push_back("");  // gap between the response and the inference details
                    lines.push_back(m.meta);
                }
                // trailing gap, but never stacked: consecutive tool-only steps
                // otherwise drift apart by several blank rows each
                if (lines.empty() || !lines.back().empty()) lines.push_back("");
            }
        }
        // opencode-style "Thinking…" indicator at the bottom of the conversation:
        // while the stream is in flight and this tab owns it, show the live status
        // (Thinking… / Writing… / Processing…) with a small rotating-dots spinner,
        // so it reads as the newest entry in the transcript.
        if (stream_busy_here()) {
            static const char* k_dot[] = {"⠋", "⠙", "⠹", "⠸", "⠼",
                                          "⠴", "⠦", "⠧", "⠇", "⠏"};
            const char* dot = k_dot[(int)((now_ms / 100) % 10)];
            const std::string think_label =
                busy_status.empty() ? std::string("Thinking…") : busy_status;
            lines.push_back("");
            lines.push_back("  " + std::string(C::green) + dot + C::reset + "  " +
                            std::string(C::muted) + think_label + C::reset);
        }
        // Keep the viewport stable while the user reads higher up: content added
        // below (streaming tokens, expanded details) would otherwise drag the
        // bottom-relative scroll along with it and the user's position "skips"
        // past. Shift the scroll by the growth so their view stays put; scroll == 0
        // (bottom) keeps following the stream — that's what "Jump to latest" re-engages.
        {
            const long nlines = (long)lines.size();
            if (r.rendered_lines >= 0) {
                const long delta = nlines - r.rendered_lines;
                if (delta > 0 && scroll > 0) scroll += (int)delta;
            }
            r.rendered_lines = nlines;
        }
        // clamp scroll to the actual scrollable range so "Jump to latest" never
        // appears when all content already fits (wheel/page keys can set scroll
        // past the content height)
        {
            const long hi = std::max(0L, (long)lines.size() - (long)body_h);
            scroll = (int)std::clamp((long)scroll, 0L, hi);
        }
        const size_t start = lines.size() > (size_t)body_h + (size_t)scroll
                                 ? lines.size() - (size_t)body_h - (size_t)scroll : 0;
        // map visible "Thought" headers to screen rows so a click can collapse/expand them
        thought_rows.clear();
        for (const auto& th : thought_hdrs) {
            const int sr = th.first - (int)start + 3;
            if (sr >= 3 && sr <= 2 + body_h) thought_rows.push_back({sr, th.second});
        }
        activity_rows.clear();
        for (const auto& ah : activity_hdrs) {
            const int sr = ah.first - (int)start + 3;
            if (sr >= 3 && sr <= 2 + body_h) activity_rows.push_back({sr, ah.second});
        }
        tool_rows.clear();
        for (const auto& th : tool_hdrs) {
            const int sr = th[0] - (int)start + 3;
            if (sr >= 3 && sr <= 2 + body_h) tool_rows.push_back({sr, th[1], th[2]});
        }
        user_rows.clear();
        for (const auto& uh : user_hdrs) {
            const int sr = uh.first - (int)start + 3;
            if (sr >= 3 && sr <= 2 + body_h) user_rows.push_back({sr, uh.second});
        }
        code_rows.clear();
        for (const auto& ch : code_hdrs) {
            const int sr = ch.first - (int)start + 3;
            if (sr >= 3 && sr <= 2 + body_h) code_rows.push_back({sr, ch.second});
        }
        // map "[ copy ]" pills to screen rows + column span so a click copies that response
        copy_rows.clear();
        for (const auto& ch : copy_hdrs) {
            const int sr = ch.first - (int)start + 3;
            if (sr >= 3 && sr <= 2 + body_h) copy_rows.push_back({sr, 1, 12, ch.second});
        }
        attach_rows.clear();
        for (const auto& ah : attach_hdrs) {
            const int sr = ah[0] - (int)start + 3;
            if (sr >= 3 && sr <= 2 + body_h)
                attach_rows.push_back({sr, ah[2], ah[3], ah[1], ah[4]});
        }
        // map links to screen rows; body lines draw at column 1, so visible col p
        // lands at screen column p+1 (mouse columns are 1-based)
        link_rows.clear();
        for (const auto& lh : link_hdrs) {
            const int sr = lh.row - (int)start + 3;
            if (sr >= 3 && sr <= 2 + body_h)
                link_rows.push_back({sr, lh.col0 + 1, lh.col1 + 1, lh.url});
        }
        std::vector<std::string> side;
        if (side_w > 0) {
            for (auto& l : wrap(title, side_w - 4))
                side.push_back(std::string("\033[1m") + C::text + l + C::reset);
            side.push_back("");
            side.push_back(std::string(C::dim) + "Context" + C::reset);
            side.push_back(fmt_commas(st.ctx_tokens) + " tokens");
            if (st.ctx_max > 0)
                side.push_back(std::to_string(st.ctx_tokens * 100 / st.ctx_max) + "% used");
        }
        // license notice pinned to the bottom of the sidebar, above the cwd row
        std::vector<std::string> lic;
        if (side_w > 0) {
            static const std::string k_license =
                "Sophia Code is Sophia Business License 1.0 (SBL-1.0) by Bob Reyes @oliverbob on github. "
                "Non-commercial or small business use only for companies not exceeding "
                "$1M capital. For usage beyond $1M business, requires an enterprise license.";
            for (const auto& l : wrap(std::string(k_license), side_w - 4))
                lic.push_back(std::string(C::dim) + l + C::reset);
        }
        jump_row = -1;
        for (int r = 1; r <= H; ++r) {
            o += "\033[" + std::to_string(r) + ";1H";
            if (r == 1) {
                draw_tabs();
                continue;
            }
            // main pane: confined to the left of the sidebar
            if (r >= 3 && r <= 2 + body_h) {
                const size_t li = start + (size_t)(r - 3);
                if (li < lines.size()) o += lines[li];
            } else if (r == composer_top - 1) {
                // gap row: "Jump to latest" button when scrolled up
                if (scroll > 0) {
                    const std::string btn = "Jump to latest ↓";
                    const int blen = (int)disp_width(btn);
                    const int lead = main_w - blen > 0 ? main_w - blen : 0;
                    jump_row = r;
                    o += std::string((size_t)lead, ' ') +
                         std::string(C::secondary) + btn + C::reset;
                }
            } else if (r == composer_top) {
                // composer panel: top padding row (welcome-screen composer style)
                o += std::string(C::blue) + "┃" + C::reset + C::panel +
                     std::string((size_t)(main_w - 1), ' ') + C::reset;
            } else if (r > composer_top && r <= composer_top + vis) {
                const int li = r - composer_top - 1;
                std::string content;
                if (st.input.empty() && li == 0) {  // placeholder guard (clipped to fit)
                    const std::string ph = "Ask anything…  \"Fix a TODO in the codebase\"";
                    const int avail = main_w - 3 > 0 ? main_w - 3 : 0;
                    std::string phc;
                    if ((int)disp_width(ph) <= avail) {
                        phc = ph;
                    } else if (avail >= 1) {
                        phc = clip_cols(ph, (std::size_t)(avail - 1)) + "…";
                    }
                    content = std::string(C::dim) + phc + C::reset;
                } else
                    content = clip_cols(dlines[first_line + li], (std::size_t)(main_w - 3));
                const int used = (int)disp_width(content);
                const int pad = main_w - 3 - used;
                o += std::string(C::blue) + "┃" + C::reset + C::panel + "  " +
                     std::string(C::text) + content + C::panel +
                     (pad > 0 ? std::string((size_t)pad, ' ') : std::string()) + C::reset;
            } else if (r == composer_top + vis + 1) {
                // gap row between input and meta (opencode-style spacing)
                o += std::string(C::blue) + "┃" + C::reset + C::panel +
                     std::string((size_t)(main_w - 1), ' ') + C::reset;
            } else if (r == composer_top + vis + 2) {
                // meta row: mode · model on the left, mic toggle on the right
                const std::string model =
                    st.cfg.model.empty() ? "qwen4-dflash (seppia)" : st.cfg.model + " (seppia)";
                const std::string meta = std::string(C::primary) + (st.plan_mode ? "Plan" : "Build") +
                                         std::string(C::dim) + " · " + std::string(C::muted) + model;
                const int meta_w = (int)disp_width(meta);
                int gap = main_w - 5 - meta_w - mic_w;  // spaces between meta and mic
                if (gap < 1) gap = 1;
                o += std::string(C::blue) + "┃" + C::reset + C::panel + "  " + meta +
                     std::string((size_t)gap, ' ') + mic_str + "  " + C::reset;
                mic_hit_row = r;
                mic_col0 = 3 + meta_w + gap;        // 1-based, one column of left padding
                mic_hit_col1 = mic_col0 + mic_w + 2;  // one column of right padding (exclusive)
            } else if (r == composer_top + vis + 3) {
                // composer panel: bottom padding row
                o += std::string(C::blue) + "┃" + C::reset + C::panel +
                     std::string((size_t)(main_w - 1), ' ') + C::reset;
            } else if (r == H - 1) {
                // breathing room between the composer and the footer (intentionally blank)
            } else if (r == H) {
                // footer, left→right: token usage, then (when busy) the processing
                // animation + status, then key hints right-aligned.
                const std::string usage = st.ctx_tokens > 0
                                              ? fmt_short(st.ctx_tokens) + " (" +
                                                    std::to_string(st.ctx_tokens * 100 / st.ctx_max) + "%)"
                                              : std::string();
                o += std::string(C::text) + usage + C::reset;
                int left_w = (int)disp_width(usage);
                if (stream_busy_here()) {
                    const std::string status =
                        busy_status.empty() ? std::string("Thinking…") : busy_status;
                    o += "  " + busy_bar + "  " + std::string(C::muted) + status + C::reset +
                         "  " + std::string(C::dim) + "esc interrupt" + C::reset;
                    left_w += 2 + (int)disp_width(busy_bar) + 2 + (int)disp_width(status) + 2 +
                              (int)disp_width("esc interrupt");
                }
                const std::string right = "shift+tab agents   / commands   @ files   ctrl+p";
                const int gap = main_w - left_w - (int)right.size();
                if (gap >= 2) o += std::string((size_t)gap, ' ') + right;
                o += C::reset;
            }
            // sidebar: full-height right column, padded like opencode (1 top/bottom, 2 left/right)
            if (side_w > 0) {
                const int si = r - 2;
                const int lic_top = H - 2 - (int)lic.size();  // first row of the license block
                std::string content;
                if (!lic.empty() && lic_top >= 3 && r >= lic_top && r < H - 2)
                    content = lic[(size_t)(r - lic_top)];
                else if (si >= 1 && si - 1 < (int)side.size())
                    content = side[si - 1];
                else if (r == H - 1)
                    content = st.cwd + (st.branch.empty() ? "" : ":" + st.branch);
                int pad = side_w - 2 - (int)disp_width(content);
                if (pad < 0) pad = 0;
                o += "\033[" + std::to_string(W - side_w + 1) + "G" + std::string(C::sidebar) + "  " +
                     content + std::string(C::sidebar) + std::string((size_t)pad, ' ') + C::reset;
            }
        }
        draw_slash_menu(o, composer_top - 1, 1, main_w);
        draw_mention_menu(o, composer_top - 1, 1, main_w);
        if (palette) {
            const int bw = 34;
            const int bx = (W - bw) / 2;
            const int by = (H - (int)pal_cmds.size() - 2) / 2;
            for (int i = 0; i <= (int)pal_cmds.size() + 1; ++i) {
                o += "\033[" + std::to_string(by + i) + ";" + std::to_string(bx + 1) + "H";
                if (i == 0 || i == (int)pal_cmds.size() + 1)
                    o += std::string(C::panel) + std::string((size_t)bw, ' ') + C::reset;
                else {
                    const size_t ci = (size_t)(i - 1);
                    const bool sel = (int)(i - 1) == pal_sel;
                    o += std::string(C::panel) + (sel ? std::string(C::red) + "▸ " : "   ") +
                         (sel ? std::string(C::text) : std::string(C::dim)) + pal_cmds[ci].first +
                         C::reset + std::string((size_t)(bw - 4), ' ') + C::reset;
                }
            }
        }
        if (model_picker_open) {
            int bw = W - 4;
            if (bw > 64) bw = 64;
            if (bw < 20) bw = W > 0 ? W : 20;
            const int bx = W > bw ? (W - bw) / 2 : 0;
            std::vector<std::string> srow_text;  // plain text per row
            std::vector<char> srow_kind;         // 0 = chrome, 1 = section header, 2 = model
            srow_text.push_back("Search: " +
                                (mp_query.empty() ? std::string("type to filter…") : mp_query) + " █");
            srow_kind.push_back(0);
            int sel_srow = -1;
            for (std::size_t i = 0; i < mp_rows.size(); ++i) {
                if (mp_rows[i].rfind("H:", 0) == 0) {
                    srow_text.push_back(mp_rows[i].substr(2));
                    srow_kind.push_back(1);
                } else {
                    const std::string id = mp_rows[i].substr(2);
                    if (mp_row_idx[i] == mp_sel) sel_srow = (int)srow_text.size();
                    srow_text.push_back(id);
                    srow_kind.push_back(2);
                }
            }
            srow_text.push_back("up/down move · enter switch · esc close");
            srow_kind.push_back(0);
            const int sh = (int)srow_text.size() + 2;
            const int by = H > sh + 4 ? (H - sh) / 2 : 2;
            for (int e = 0; e < 2; ++e) {
                const int rr = (e == 0) ? by : by + (int)srow_text.size() + 1;
                o += "\033[" + std::to_string(rr) + ";" + std::to_string(bx + 1) + "H" +
                     std::string(C::panel) + std::string((size_t)bw, ' ') + C::reset;
            }
            for (std::size_t i = 0; i < srow_text.size(); ++i) {
                std::string prefix, open, col;
                if (i == 0) {
                    open = "\033[1m";
                    col = C::text;
                } else if (srow_kind[i] == 1) {
                    col = C::dim;
                } else if (srow_kind[i] == 2 && (int)i == sel_srow) {
                    prefix = "▸ ";
                    open = "\033[1m";
                    col = C::text;
                } else {
                    prefix = "  ";
                    col = C::text;
                }
                std::string content = " " + prefix + srow_text[i];  // 1-col inner padding
                const int avail = bw - 2;                           // padding both sides
                if ((int)disp_width(content) > avail)
                    content = clip_cols(content, (std::size_t)(avail - 1)) + "…";
                const int cw = (int)disp_width(content);
                const int pad = bw - cw > 0 ? bw - cw : 0;
                o += "\033[" + std::to_string(by + 1 + (int)i) + ";" + std::to_string(bx + 1) +
                     "H" + std::string(C::panel) + open + col + content + C::reset +
                     std::string(C::panel) + std::string((size_t)pad, ' ') + C::reset;
            }
        }
        if (settings_open) {
            const int bw = 60;
            const int bx = W > bw ? (W - bw) / 2 : 0;
            auto fmt_k = [](long v) {
                if (v >= 1048576 && v % 1048576 == 0) return std::to_string(v / 1048576) + "M";
                if (v >= 1024) return std::to_string(v / 1024) + "k";
                return std::to_string(v);
            };
            std::vector<std::string> srows;
            srows.push_back("Sophia settings");
            srows.push_back("Verbosity        " +
                            (st.cfg.verbosity.empty() ? std::string("off") : st.cfg.verbosity) +
                            "   (left/right)");
            srows.push_back("Compact input    " +
                            (st.cfg.compact_in > 0 ? fmt_k(st.cfg.compact_in) + " tokens"
                                                   : std::string("off")) +
                            "   (left/right)");
            srows.push_back("Compact output   " + fmt_k(st.cfg.compact_out) + " chars   (left/right)");
            srows.push_back("Contexts (" + std::to_string(st.contexts.size()) + "):");
            for (const auto& c : st.contexts) {
                std::string label = c;
                const std::size_t nl = c.find('\n');
                if (nl != std::string::npos) label = c.substr(0, nl);
                srows.push_back("  " + clip_cols(label, 42) + "  (" +
                                std::to_string((c.size() + 1023) / 1024) + " KB)");
            }
            if (settings_add)
                srows.push_back("  add context: " + settings_add_buf + "█");
            else
                srows.push_back("  + add context   (Enter)");
            srows.push_back("  Esc close · x deletes a context");
            const int sh = (int)srows.size() + 2;
            const int by = H > sh + 4 ? (H - sh) / 2 : 2;
            for (int i = 0; i < 2; ++i) {
                const int r = (i == 0) ? by : by + (int)srows.size() + 1;
                o += "\033[" + std::to_string(r) + ";" + std::to_string(bx + 1) + "H" +
                     std::string(C::panel) + std::string((size_t)bw, ' ') + C::reset;
            }
            for (std::size_t i = 0; i < srows.size(); ++i) {
                std::string text = srows[i];
                const int avail = bw - 4;
                if ((int)disp_width(text) > bw - 4)
                    text = clip_cols(text, (std::size_t)(avail - 1)) + "…";
                const bool is_sel = i >= 1 && (int)i - 1 == settings_sel &&
                                    (int)i - 1 < (int)st.contexts.size() + 5;
                std::string row;
                if (i == 0)
                    text = std::string("\033[1m") + C::text + text + C::reset;
                else if (is_sel)
                    text = std::string(C::red) + "▸ " + C::text + text + C::reset;
                else
                    text = std::string("  ") + C::dim + text + C::reset;
                const int tw = (int)disp_width(srows[i]);
                const int pad = bw - 2 - tw > 0 ? bw - 2 - tw : 0;
                o += "\033[" + std::to_string(by + 1 + (int)i) + ";" + std::to_string(bx + 1) + "H" +
                     std::string(C::panel) + text + std::string(C::panel) +
                     std::string((size_t)pad, ' ') + C::reset;
            }
        }
        if (msg_menu_open) {
            static const char* k_msg_items[] = {
                "Copy message text",
                "Revert message and changes after it",
                "Fork a new session from here",
            };
            const int mw = 38;
            for (int i = 0; i < 6; ++i) {
                o += "\033[" + std::to_string(msg_menu_y + i) + ";" + std::to_string(msg_menu_x) +
                     "H";
                if (i == 0 || i == 5) {
                    o += std::string(C::panel) + std::string((size_t)38, ' ') + C::reset;
                } else if (i == 1) {
                    const std::string t = clip_cols("Message actions", 34);
                    o += std::string(C::panel) + std::string("\033[1m") + C::text + t + C::reset +
                         std::string(C::panel) + std::string((size_t)(36 - (int)disp_width(t)), ' ') +
                         C::reset;
                } else {
                    const int item = i - 2;
                    const bool sel = item == msg_menu_sel;
                    const std::string t = clip_cols(k_msg_items[item], 34);
                    const int tw = (int)disp_width(t);
                    o += std::string(C::panel) +
                         (sel ? std::string(C::red) + "▸ " + C::text
                              : std::string("  ") + C::dim) +
                         t + C::reset + std::string(C::panel) +
                         std::string((size_t)(tw < 36 ? 36 - tw : 0), ' ') + C::reset;
                }
            }
        }
        draw_ctx_menu();
        // cursor sits on the caret's line within the visible (scrolled) window
        int cl = caret_line - first_line;
        if (cl < 0) cl = 0;
        if (cl >= vis) cl = vis - 1;
        o += "\033[" + std::to_string(composer_top + 1 + cl) + ";" +
             std::to_string(4 + caret_col) + "H";
        write(STDOUT_FILENO, o.data(), o.size());
    }

// --- streaming pipeline (stream worker thread -> UI thread) ----------------
// The worker pushes normalized events onto strm::queue; the UI thread drains
// them each tick via stream_drain(). Esc/shutdown call stream_cancel().

// Interrupt the in-flight stream: set the cancel flag AND kill curl so the
// blocking fgets inside stream_sse unblocks (the flag alone cannot wake it).
void stream_cancel() {
    strm::cancel.store(true);
    const long pid = strm::pid.load();
    if (pid > 0) kill(pid, SIGTERM);
}

// Apply one normalized stream event to the assistant message being streamed.
// Runs only on the UI thread (drained from the worker's queue), so st.log is
// never touched concurrently with draw().
void stream_apply_event(TuiRef& r, const std::string& ev, const json& obj) {
    auto& st = r.st;
    if (st.log.empty()) st.log.push_back(Msg{"assistant", "", ""});  // log cleared mid-stream
    if (ev == "turn") {
        // One agent step = one model call. Start a fresh assistant message so each
        // step renders as its own block (opencode-style); the very first turn reuses
        // the empty placeholder created when the prompt was sent.
        Msg& back = st.log.back();
        if (!back.reasoning.empty() || !back.text.empty() || !back.tools.empty())
            st.log.push_back(Msg{"assistant", "", ""});
    } else if (ev == "delta") {
        const std::string rc = obj.value("reasoning", std::string());
        if (!rc.empty()) {
            Msg& m = st.log.back();
            const double now = std::chrono::duration<double>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            if (m.think_t0 <= 0) m.think_t0 = now;
            m.think_secs = now - m.think_t0;
            m.reasoning += rc;
            r.busy_status = "Thinking…";
        }
        const std::string content = obj.value("content", std::string());
        if (!content.empty()) {
            r.busy_status = "Writing…";
            st.log.back().text += content;
        }
    } else if (ev == "tool_call") {
        r.busy_status = "Processing…";
        const std::string tname = obj.value("name", std::string("?"));
        const std::string targs = obj.value("arguments", std::string());
        const int start_line = obj.value("start_line", 0);
        const json parsed = json::parse(targs, nullptr, false);
        if ((tname == "edit" || tname == "edit_file") && parsed.is_object() &&
            parsed.contains("old_string") && parsed.contains("new_string")) {
            st.log.back().text +=
                "\n" + format_edit_diff(parsed.value("path", std::string("?")),
                                        parsed.value("old_string", std::string()),
                                        parsed.value("new_string", std::string()),
                                        start_line);
        }
        st.log.back().tools.push_back(ToolUse{tname, tool_note(parsed, targs),
                                              tool_stats(tname, parsed), targs, std::string(),
                                              false, false, false});
    } else if (ev == "tool_result") {
        if (!st.log.back().tools.empty()) {
            auto& t = st.log.back().tools.back();
            t.ok = obj.value("ok", false);
            t.done = true;
            t.has_result = true;
            std::string out = obj.value("output", std::string());
            if (out.size() > 8192) out = out.substr(0, 8192) + "\n…(truncated)";
            t.result = std::move(out);
        }
    } else if (ev == "error") {
        st.log.back().text += "\nerror: " + obj.value("message", std::string("?")) + "\n";
    } else if (ev == "usage") {
        st.ctx_tokens = obj.value("total_tokens", st.ctx_tokens);
    } else if (ev == "workspace_changed") {
        // the agent called set_workspace: reflect the new root in the sidebar
        // and welcome screen (both read st.cwd) and in later requests
        std::string ws = obj.value("workspace", std::string());
        if (!ws.empty()) {
            const std::string h = home_dir();
            if (!h.empty() && ws.rfind(h, 0) == 0) ws = "~" + ws.substr(h.size());
            st.cwd = ws;
        }
    }
}

// Finalize the streamed message once the worker signals completion.
void stream_finalize(TuiRef& r, bool ok) {
    auto& st = r.st;
    if (st.log.empty()) { r.redraw(); return; }  // nothing to finalize (log cleared mid-stream)
    const std::chrono::duration<double> el = std::chrono::steady_clock::now() - r.stream_t0;
    // Aggregate the trailing run of assistant step messages (one per agent turn) so
    // tokens/history reflect the whole response, not just the final step.
    std::size_t first_step = st.log.size();
    while (first_step > 0 && st.log[first_step - 1].role == "assistant") --first_step;
    std::string full;
    for (std::size_t i = first_step; i < st.log.size(); ++i)
        if (!st.log[i].text.empty()) {
            if (!full.empty()) full += "\n";
            full += st.log[i].text;
        }
    const long gen = (long)full.size() / 4;
    const std::string model_disp =
        "Sophia " + (st.cfg.model.empty() ? "qwen4-dflash" : st.cfg.model);
    char tail[96];
    snprintf(tail, sizeof(tail), " · %s · %.0fs · %.1f tok/s",
             model_disp.c_str(), el.count(),
             el.count() > 0 ? (double)gen / el.count() : 0.0);
    if (r.stream_agent) {
        st.log.back().meta = std::string(C::orange) + (st.plan_mode ? "Plan" : "Build") +
                                 C::reset + std::string(C::muted) + tail + C::reset;
        if (!full.empty()) {
            st.ctx_tokens += (long)(r.stream_expanded.size() / 4) + gen;
            st.history.push_back({{"role", "assistant"}, {"content", full}});
        }
        if (full.empty())
            st.log.back().text =
                ok ? "(no response - is the server running with --agent ?)" : "(interrupted)";
    } else {
        st.log.back().meta = std::string(C::orange) + (st.plan_mode ? "Plan" : "Build") +
                             C::reset + std::string(C::muted) + tail + C::reset;
        if (gen > 0) {
            st.ctx_tokens += (long)(r.stream_expanded.size() / 4) + gen;
            st.history.push_back({{"role", "assistant"}, {"content", st.log.back().text}});
        }
        if (!ok) {
            if (st.log.back().text.empty())
                st.log.back().text = "could not reach server (is the sophia server running?)";
            else
                st.log.push_back(Msg{"error", "(interrupted)", ""});
        }
    }
    r.redraw();
}

// Drain events queued by the stream worker into the conversation. Called
// every main-loop tick so the UI stays live while the agent is busy.
void stream_drain(TuiRef& r) {
    // if the tab that owns the stream was closed, stop the orphaned request
    if (!r.stream_tab_id.empty()) {
        bool owns = false;
        for (const auto& t : r.tabs)
            if (t.id == r.stream_tab_id) { owns = true; break; }
        if (!owns) {
            strm::cancel.store(true);
            const long pid = strm::pid.load();
            if (pid > 0) kill(pid, SIGTERM);
            if (r.stream_worker.joinable()) r.stream_worker.join();
            strm::running.store(false);
            r.stream_tab_id.clear();
            r.busy_status.clear();
            return;
        }
    }
    // only apply events while the user is viewing the tab that owns the stream;
    // otherwise they queue up and apply on return, so switching tabs is safe
    if (r.stream_tab_id.empty() || r.active_tab < 0 || r.active_tab >= (int)r.tabs.size() ||
        r.tabs[(size_t)r.active_tab].id != r.stream_tab_id)
        return;
    std::deque<strm::StreamEv> local;
    {
        std::lock_guard<std::mutex> lk(strm::mtx);
        local.swap(strm::queue);
    }
    bool done = false;
    bool ok = false;
    for (const auto& e : local) {
        if (e.ev == "__done__") {
            done = true;
            ok = e.obj.value("ok", false);
            continue;
        }
        stream_apply_event(r, e.ev, e.obj);
    }
    if (done) {
        r.busy_status.clear();
        r.stream_tab_id.clear();
        stream_finalize(r, ok);
        if (r.stream_worker.joinable()) r.stream_worker.join();
    }
}

// --- tab + command actions (operate on TuiRef state; called from the event loop) ---

void composer_reset(TuiRef& r) {
    r.cundo.clear();
    r.credoo.clear();
}

void tab_stash(TuiRef& r) {
    Tab& t = r.tabs[r.active_tab];
    t.title = r.title;
    t.history = r.st.history;
    t.log = r.st.log;
    t.contexts = r.st.contexts;
    t.input = r.st.input;
    t.caret = r.st.caret;
    t.pastes = r.st.pastes;
    t.scroll = r.scroll;
    t.plan_mode = r.st.plan_mode;
    t.ctx_tokens = r.st.ctx_tokens;
    t.cwd = r.st.cwd;
}

void tab_load(TuiRef& r) {
    auto& st = r.st;
    const Tab& t = r.tabs[r.active_tab];
    r.title = t.title;
    st.history = t.history;
    st.log = t.log;
    st.contexts = t.contexts;
    st.input = t.input;
    st.caret = t.caret;
    st.pastes = t.pastes;
    r.scroll = t.scroll;
    r.rendered_lines = -1;  // re-baseline the draw delta for the newly-loaded tab
    st.plan_mode = t.plan_mode;
    st.ctx_tokens = t.ctx_tokens;
    st.cwd = t.cwd.empty() ? r.launch_cwd : t.cwd;
    composer_reset(r);  // fresh composer undo history for the newly-loaded tab
}

void tab_switch(TuiRef& r, int i) {
    if (i == r.active_tab || i < 0 || i >= (int)r.tabs.size()) return;
    tab_stash(r);
    r.active_tab = i;
    tab_load(r);
    r.undo_stack.clear();
    r.redo_stack.clear();
}

void tab_new(TuiRef& r) {
    tab_stash(r);
    Tab t;
    t.session_num = r.session_seq++;
    t.session_tag = rand_tag();
    r.tabs.push_back(t);
    r.active_tab = (int)r.tabs.size() - 1;
    tab_load(r);
    r.undo_stack.clear();
    r.redo_stack.clear();
    g_session_epoch.fetch_add(1);
}

void tab_close(TuiRef& r, int i) {
    if (i < 0 || i >= (int)r.tabs.size()) return;
    r.tabs.erase(r.tabs.begin() + i);
    if (r.tabs.empty()) {
        Tab t;
        t.session_num = r.session_seq++;
        t.session_tag = rand_tag();
        r.tabs.push_back(t);
        r.active_tab = 0;
    } else if (i == r.active_tab) {
        if (r.active_tab >= (int)r.tabs.size()) r.active_tab = (int)r.tabs.size() - 1;
    } else if (i < r.active_tab) {
        --r.active_tab;
    }
    tab_load(r);
    g_session_epoch.fetch_add(1);
}

// Rebuild the model-picker rows from recents + server models, filtered by mp_query.
void rebuild_model_rows(TuiRef& r) {
    auto& st = r.st;
    std::string q = r.mp_query;
    for (char& c : q) c = (char)std::tolower((unsigned char)c);
    auto match = [&q](const std::string& s) {
        if (q.empty()) return true;
        std::string h = s;
        for (char& c : h) c = (char)std::tolower((unsigned char)c);
        return h.find(q) != std::string::npos;
    };
    r.mp_ids.clear();
    r.mp_ids_recent.clear();
    std::vector<std::string> seen;
    auto add = [&](const std::string& id, bool recent) {
        if (id.empty()) return;
        for (const auto& s : seen)
            if (s == id) return;
        if (!match(id)) return;
        seen.push_back(id);
        r.mp_ids.push_back(id);
        r.mp_ids_recent.push_back(recent);
    };
    for (const auto& id : r.st.cfg.recent_models) add(id, true);
    for (const auto& id : r.mp_available) add(id, false);
    r.mp_rows.clear();
    r.mp_row_idx.clear();
    bool hdr_recent = false, hdr_avail = false;
    for (std::size_t i = 0; i < r.mp_ids.size(); ++i) {
        if (r.mp_ids_recent[i] && !hdr_recent) {
            r.mp_rows.push_back("H:Recent");
            r.mp_row_idx.push_back(-1);
            hdr_recent = true;
        }
        if (!r.mp_ids_recent[i] && !hdr_avail) {
            r.mp_rows.push_back("H:Models");
            r.mp_row_idx.push_back(-1);
            hdr_avail = true;
        }
        r.mp_rows.push_back("M:" + r.mp_ids[i]);
        r.mp_row_idx.push_back((int)i);
    }
    if (r.mp_sel >= (int)r.mp_ids.size()) r.mp_sel = r.mp_ids.empty() ? 0 : (int)r.mp_ids.size() - 1;
    if (r.mp_sel < 0) r.mp_sel = 0;
}

// Summarize the history into one system recap; returns a status string for logging.
std::string do_compact(TuiRef& r, const std::string& why = "") {
    auto& st = r.st;
    if (st.history.empty()) return "nothing to compact";
    std::string transcript;
    for (const json& m : st.history)
        transcript += m.value("role", "?") + ": " + m.value("content", std::string()) + "\n";
    std::string ask = "Summarize this conversation for continuation. "
                      "Keep goals, decisions, file paths, and open questions. "
                      "Write only the summary content itself — do not announce "
                      "or describe the compaction, and do not add a title or "
                      "heading such as 'Conversation Summary'.\n";
    if (st.cfg.compact_out > 0)
        ask += "Keep the recap under " + std::to_string(st.cfg.compact_out) + " characters.\n";
    const json cbody = {{"messages", {json{{"role", "user"}, {"content", ask + transcript}}}},
                        {"stream", false}};
    std::string recap;
    const std::size_t before = st.history.size();
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = chat_oneshot(st.cfg, cbody, recap);
    const double el = std::chrono::duration<double>(
                          std::chrono::steady_clock::now() - t0).count();
    if (ok && !recap.empty()) {
        // The divider already says "Compacted"; drop a leading title heading or
        // a "Compacted ..." restatement so the recap starts with real content,
        // not a heading that just repeats what the divider already conveyed.
        {
            std::istringstream is(recap);
            std::vector<std::string> kept;
            std::string ln;
            bool leading = true;  // still before the first content line
            while (std::getline(is, ln)) {
                if (leading) {
                    const std::size_t start = ln.find_first_not_of(" \t");
                    if (start == std::string::npos) continue;  // skip leading blanks
                    leading = false;
                    std::string core = ln.substr(start, 7);
                    for (char& c : core) c = (char)std::tolower((unsigned char)c);
                    if (ln[start] == '#' || core.rfind("compact", 0) == 0) continue;
                }
                kept.push_back(ln);
            }
            std::size_t b = 0;
            while (b < kept.size() && kept[b].find_first_not_of(" \t") == std::string::npos) ++b;
            kept.erase(kept.begin(), kept.begin() + (std::ptrdiff_t)b);
            std::string out;
            for (std::size_t i = 0; i < kept.size(); ++i) {
                if (i) out += '\n';
                out += kept[i];
            }
            recap.swap(out);
        }
        if (st.cfg.compact_out > 0 && (long)recap.size() > st.cfg.compact_out)
            recap.resize((std::size_t)st.cfg.compact_out);
        // The recap must ride back to the server as conversation history, but
        // the agent endpoint only accepts user|assistant history entries (it
        // 400-rejects "system"), and the send path filters to those too. Store
        // it as a user message tagged as a recap: it becomes the compressed
        // context for every following turn.
        st.history = {json{{"role", "user"}, {"content", "[compact recap]\n" + recap}}};
        st.ctx_tokens = (long)recap.size() / 4;  // rough estimate; corrected next round-trip
        // Inference meta for the compact message, same shape as a streamed reply
        // (mode · model · seconds · tok/s) so the compaction block carries the
        // same inference footer a normal response does.
        const std::string model_disp =
            "Sophia " + (st.cfg.model.empty() ? "qwen4-dflash" : st.cfg.model);
        const long gen = (long)recap.size() / 4;
        char tail[96];
        snprintf(tail, sizeof(tail), " · %s · %.0fs · %.1f tok/s",
                 model_disp.c_str(), el, el > 0 ? (double)gen / el : 0.0);
        const std::string meta = std::string(C::orange) + (st.plan_mode ? "Plan" : "Build") +
                                 C::reset + std::string(C::muted) + tail + C::reset;
        st.log.push_back(Msg{"compact", recap, meta});
        return "compacted";
    }
    // Recap LLM unavailable: still compact by keeping only the most recent
    // history so the context actually shrinks (compaction really happens).
    const std::size_t keep = std::min<std::size_t>(st.history.size(), 6);
    st.history.erase(st.history.begin(), st.history.end() - keep);
    st.ctx_tokens = 0;
    st.log.push_back(Msg{"compact",
                         "compacted history locally (recap unavailable); kept the last " +
                             std::to_string(keep) + " messages",
                             ""});
    return "compacted";
}

// Execute a context-menu item for ctx_tab.
void ctx_run_item(TuiRef& r, int idx) {
    if (idx == 0) {
        tab_new(r);
    } else if (idx == 1) {
        if (r.ctx_tab >= 0 && r.ctx_tab < (int)r.tabs.size()) {
            r.renaming = true;
            r.rename_idx = r.ctx_tab;
            r.rename_buf = r.tabs[(size_t)r.ctx_tab].title;
        }
    } else if (idx == 2) {
        if (r.ctx_tab >= 0 && r.ctx_tab < (int)r.tabs.size())
            copy_to_clipboard(r.tabs[(size_t)r.ctx_tab].id);
    } else if (idx == 3) {
        if (r.ctx_tab >= 0) tab_close(r, r.ctx_tab);
    }
}

// Run a slash/command by name; returns true when the command opened an overlay
// (and the caller should skip appending a system line), false otherwise.
bool run_command(TuiRef& r, const std::string& name, const std::string& arg) {
    auto& st = r.st;
    if (name == "exit" || name == "quit" || name == "q") { r.quit = true; return true; }
    std::string out;
    if (name == "help")
        out = "commands: /help /clear /model /models /connect /webui /settings /status /mode "
              "/compact /undo /redo /rename /share /editor /history /sidebar /skills /save "
              "/add /exit  (type / for the menu)";
    else if (name == "clear") { st.history.clear(); st.log.clear(); st.contexts.clear(); r.undo_stack.clear(); r.redo_stack.clear(); out = "history cleared"; }
    else if (name == "model") { st.cfg.model = arg; save_config(st.cfg); out = "model: " + (arg.empty() ? "(server default)" : arg); }
    else if (name == "models") {
        r.mp_available.clear();
        const json j = json::parse(fetch_text(st.cfg.url + "/v1/models"), nullptr, false);
        if (j.is_discarded()) {
            out = "could not reach server";
        } else {
            for (const json& m : j.value("data", json::array())) {
                const std::string id = m.value("id", std::string());
                if (!id.empty()) r.mp_available.push_back(id);
            }
            // offer the current selection too, in case the server didn't echo it
            if (!st.cfg.model.empty()) r.mp_available.push_back(st.cfg.model);
            r.mp_query.clear();
            r.mp_sel = 0;
            rebuild_model_rows(r);
            r.model_picker_open = true;
        }
    } else if (name == "connect") {
        if (!arg.empty()) {
            st.cfg.url = arg;
            save_config(st.cfg);
        }
        const json cj = json::parse(fetch_text(st.cfg.url + "/v1/models"), nullptr, false);
        out = cj.is_discarded() ? "not reachable: " + st.cfg.url
                                : "connected to " + st.cfg.url;
    } else if (name == "webui") {
        // the server embeds web/index.html and serves it at GET /; 0.0.0.0 is
        // the bind address, so point the browser at localhost instead
        std::string url = st.cfg.url;
        if (url.rfind("http://0.0.0.0", 0) == 0) url = "http://localhost" + url.substr(15);
        bool safe = !url.empty();
        for (char c : url)
            if (!isalnum((unsigned char)c) && c != '.' && c != ':' && c != '/' && c != '-')
                safe = false;
        if (!safe) {
            out = "server URL has unsupported characters: " + st.cfg.url;
        } else if (json::parse(fetch_text(url + "/health"), nullptr, false).is_discarded()) {
            out = "server not reachable at " + url + " — start it with ./run.sh";
        } else {
            const std::string cmd =
                "xdg-open '" + url + "' >/dev/null 2>&1 || open '" + url + "' >/dev/null 2>&1";
            const int rc = std::system(cmd.c_str());
            out = "opening " + url +
                  (rc == 0 ? "" : " — no browser launcher found, open it manually");
        }
    } else if (name == "rename") {
        if (arg.empty()) {
            r.renaming = true;
            r.rename_idx = r.active_tab;
            r.rename_buf = r.title;
            out = "type a new title, Enter to confirm";
        } else {
            r.title = arg;
            if (r.active_tab >= 0 && r.active_tab < (int)r.tabs.size())
                r.tabs[(size_t)r.active_tab].title = arg;
            out = "session renamed: " + arg;
        }
    } else if (name == "undo" || name == "redo") {
        if (strm::running.load()) {
            out = "wait for the current response (esc interrupts)";
        } else if (name == "undo" && r.undo_stack.empty()) {
            out = "nothing to undo";
        } else if (name == "redo" && r.redo_stack.empty()) {
            out = "nothing to redo";
        } else {
            auto& from = (name == "undo") ? r.undo_stack : r.redo_stack;
            auto& to = (name == "undo") ? r.redo_stack : r.undo_stack;
            if (from.empty()) out = "nothing to " + name;
            else {
                to.push_back(Snap{st.log, st.history});
                st.log = from.back().log;
                st.history = from.back().history;
                from.pop_back();
                out = (name == "undo") ? "undid the last exchange" : "redone";
            }
        }
    } else if (name == "share") {
        if (st.log.empty()) {
            out = "nothing to share";
        } else {
            std::string tr;
            for (const auto& m : st.log)
                if (m.role == "user" || m.role == "assistant")
                    tr += m.role + ": " + m.text + "\n\n";
            copy_to_clipboard(tr);
            out = "transcript copied to clipboard";
        }
    } else if (name == "editor") {
        const char* ed = std::getenv("EDITOR");
        const std::string path = (std::filesystem::temp_directory_path() /
                                  ("sophia-input-" + std::to_string((long)getpid()) + ".txt"))
                                     .string();
        {
            std::ofstream f(path);
            f << expand_pastes(st.input, st.pastes);
        }
        const int rc =
            std::system(((ed && *ed ? std::string(ed) : std::string("vi")) + " '" + path + "'").c_str());
        std::string edited;
        {
            std::ifstream f(path);
            edited.assign(std::istreambuf_iterator<char>(f),
                         std::istreambuf_iterator<char>());
        }
        std::remove(path.c_str());
        if (rc != 0) {
            out = "editor exited with " + std::to_string(rc);
        } else {
            if (!edited.empty() && edited.back() == '\n') edited.pop_back();
            st.input = edited;
            st.caret = st.input.size();
            st.pastes.clear();
            out = "input updated from the editor";
        }
    } else if (name == "history") {
        std::vector<std::pair<std::filesystem::file_time_type, std::string>> files;
        std::error_code ec;
        for (const auto& e : std::filesystem::directory_iterator(sessions_dir(), ec)) {
            if (e.path().extension() == ".json")
                files.push_back({e.last_write_time(ec), e.path().filename().string()});
        }
        if (files.empty()) {
            out = "no saved sessions yet";
        } else {
            std::sort(files.begin(), files.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
            int n = 0;
            for (const auto& f : files) {
                if (n++ >= 10) break;
                out += "  " + f.second + "\n";
            }
            out += "resume one with: sophia --resume <file>";
        }
    } else if (name == "sidebar") {
        r.sidebar_on = !r.sidebar_on;
        out = r.sidebar_on ? "sidebar shown" : "sidebar hidden";
    } else if (name == "status") {
        const json j = json::parse(fetch_text(st.cfg.url + "/v1/stats"), nullptr, false);
        if (j.is_discarded()) out = "could not reach server";
        else out = "  model: " + j.value("model", "?") + "\n  ctx: " +
                   std::to_string(j.value("kv", json::object()).value("used_tokens", 0)) + " / " +
                   std::to_string(j.value("kv", json::object()).value("max_tokens", 0));
    } else if (name == "mode") {
        st.plan_mode = (arg == "plan") ? true : (arg == "build" ? false : !st.plan_mode);
        out = std::string("mode: ") + (st.plan_mode ? "plan" : "build");
    } else if (name == "skills") {
        const auto found = seppia::skills::load_skills(
            seppia::skills::default_dirs(std::filesystem::current_path(), home_dir()));
        if (found.empty()) out = "no skills found";
        else for (const auto& s : found) out += "  " + s.name + "  " + s.description + "\n";
    } else if (name == "save") {
        const std::string dir = sessions_dir();
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        const std::string path = arg.empty()
            ? dir + "/" + std::to_string(std::chrono::system_clock::now().time_since_epoch().count()) + ".json"
            : arg;
        std::ofstream f(path);
        if (f) f << json{{"url", st.cfg.url}, {"messages", st.history}}.dump(2);
        out = f ? "saved " + path : "could not write " + path;
    } else if (name == "add") {
        std::string block;
        std::size_t total = 0;
        add_path(arg, block, total, 0);
        if (total > 0) { st.contexts.push_back(block); out = "added " + arg + " (" + std::to_string(total) + " bytes)"; }
        else out = "nothing added for " + arg;
    } else if (name == "compact") {
        do_compact(r, "");
        return false;  // do_compact already logged the recap/details; skip the bare line
    } else if (name == "settings") {
        r.settings_open = true;
        r.settings_sel = 0;
        return true;
    } else out = "unknown command: /" + name;
    st.log.push_back(Msg{"system", out, ""});
    return false;
}

// Actions for the per-message menu (click a sent user message).
void run_msg_menu(TuiRef& r) {
    auto& st = r.st;
    if (r.msg_menu_msg < 0 || r.msg_menu_msg >= (int)st.log.size()) return;
    if (r.msg_menu_sel == 0) {
        copy_to_clipboard(st.log[(size_t)r.msg_menu_msg].text);
    } else if (r.msg_menu_sel == 1) {
        // revert: restore the snapshot taken right before this message
        int k = -1;
        for (int j = 0; k < 0 && j < (int)r.undo_stack.size(); ++j)
            if (r.undo_stack[(size_t)j].before == r.msg_menu_msg) k = j;
        if (k < 0) {
            st.log.push_back(
                Msg{"system", "cannot revert: no snapshot for this message", ""});
        } else {
            r.redo_stack.push_back(Snap{st.log, st.history, (int)st.log.size()});
            st.log = r.undo_stack[(size_t)k].log;
            st.history = r.undo_stack[(size_t)k].history;
            r.undo_stack.erase(r.undo_stack.begin() + k, r.undo_stack.end());
            st.log.push_back(Msg{"system", "reverted to before this message", ""});
        }
    } else {
        // fork: new session seeded with the conversation up to this message
        std::vector<Msg> keep_log(st.log.begin(),
                                  st.log.begin() + (std::size_t)(r.msg_menu_msg + 1));
        std::size_t nuser = 0;
        for (const auto& m : keep_log)
            if (m.role == "user") ++nuser;
        std::vector<json> keep_hist(
            st.history.begin(),
            st.history.begin() + std::min(2 * nuser, st.history.size()));
        tab_new(r);
        st.log = keep_log;
        st.history = keep_hist;
    }
}

int run(const Config& cfg, const std::string& resume_path) {
    struct sigaction sa_winch;
    sigemptyset(&sa_winch.sa_mask);
    sa_winch.sa_handler = on_winch;
    sa_winch.sa_flags = 0;  // no SA_RESTART: a resize must interrupt read() so the loop repaints
    sigaction(SIGWINCH, &sa_winch, nullptr);
    sophon::style::set_color(true);
    Tty tty;
    if (!tty.ok) return repl(cfg, resume_path);  // fall back if raw mode fails
    State st;
    st.cfg = cfg;
    std::error_code ec;
    st.cwd = std::filesystem::current_path(ec).string();
    const std::string home = home_dir();
    if (st.cwd.rfind(home, 0) == 0) st.cwd = "~" + st.cwd.substr(home.size());
    const std::string launch_cwd = st.cwd;  // fallback for tabs with no saved workspace
    {
        FILE* p = popen("git rev-parse --abbrev-ref HEAD 2>/dev/null", "r");
        if (p) {
            char b[128];
            if (fgets(b, sizeof(b), p)) {
                st.branch = trim(b);
            }
            pclose(p);
        }
    }
    // --- sessions (tabs): load tabs.json, or a single --resume FILE, or start fresh ---
    std::vector<Tab> tabs;
    if (!resume_path.empty()) {
        Tab t;  // legacy: one session file becomes one tab
        std::ifstream f(resume_path);
        json j;
        if (f && (f >> j) && j.is_object() && j.contains("messages") && j["messages"].is_array()) {
            t.history = j["messages"].get<std::vector<json>>();
            for (const json& m : t.history) {
                const std::string role = m.value("role", "?");
                t.log.push_back(Msg{role == "user" ? "user" : "assistant",
                                     m.value("content", std::string()), ""});
            }
            if (!t.log.empty()) t.title = t.log.front().text.substr(0, 40);
        }
        tabs.push_back(t);
    } else {
        tabs = load_tabs_json();
    }
    if (tabs.empty()) tabs.push_back(Tab{});
    // Session numbering: a persisted monotonic counter drives the "Sophia Agent-<dir>-s<N>"
    // identity. Backfill any tab lacking a number/tag (older tabs.json files).
    int session_seq = load_tabs_seq();
    if (session_seq <= 0) {
        session_seq = 1;
        for (const auto& t : tabs) session_seq = std::max(session_seq, t.session_num + 1);
    }
    for (auto& t : tabs) {
        if (t.session_num <= 0) t.session_num = session_seq++;
        if (t.session_tag.empty()) t.session_tag = rand_tag();
    }
    int active_tab = load_tabs_active();  // restore the previously-active tab
    if (active_tab < 0 || active_tab >= (int)tabs.size()) active_tab = (int)tabs.size() - 1;
    std::string title;
    int scroll = 0;
    // undo/redo snapshots of (log, history) taken before each prompt is sent
    std::vector<Snap> undo_stack, redo_stack;
    // Composer undo/redo (Ctrl+Z / Ctrl+Shift+Z): snapshots of the draft text,
    // caret, and paste chips. Independent of the message-level undo_stack above.
    std::vector<ComposerSnap> cundo, credoo;
    auto composer_push_undo = [&]() {
        cundo.push_back(ComposerSnap{st.input, st.caret, st.pastes});
        if (cundo.size() > 200) cundo.erase(cundo.begin());
        credoo.clear();
    };
    auto composer_undo = [&]() {
        if (cundo.empty()) return;
        credoo.push_back(ComposerSnap{st.input, st.caret, st.pastes});
        const ComposerSnap s = cundo.back();
        cundo.pop_back();
        st.input = s.input;
        st.caret = s.caret;
        st.pastes = s.pastes;
    };
    auto composer_redo = [&]() {
        if (credoo.empty()) return;
        cundo.push_back(ComposerSnap{st.input, st.caret, st.pastes});
        const ComposerSnap s = credoo.back();
        credoo.pop_back();
        st.input = s.input;
        st.caret = s.caret;
        st.pastes = s.pastes;
    };
    // --- voice input (STT): mic toggle records, whisper transcribes, result lands at the caret ---
    MicMode mic_mode = MicMode::Idle;
    long mic_pid = 0;
    std::string mic_wav;
    std::chrono::steady_clock::time_point mic_start;
    int mic_hit_row = -1, mic_col0 = -1, mic_hit_col1 = -1;  // clickable region (set by draw)

    auto mic_stop_capture = [&]() {
        if (mic_pid <= 0) return;
        kill((pid_t)mic_pid, SIGINT);  // arecord finalizes the WAV on SIGINT
        int status = 0;
        for (int i = 0; i < 40; i++) {
            if (waitpid((pid_t)mic_pid, &status, WNOHANG) == mic_pid) break;
            usleep(25000);
        }
        kill((pid_t)mic_pid, SIGKILL);
        waitpid((pid_t)mic_pid, &status, WNOHANG);
        mic_pid = 0;
    };
    auto mic_toggle = [&]() {
        if (mic_mode == MicMode::Idle) {
            char tpl[] = "/tmp/sophia-mic-XXXXXX";
            const int fd = mkstemp(tpl);
            if (fd < 0) return;
            close(fd);
            mic_wav = std::string(tpl) + ".wav";
            std::rename(tpl, mic_wav.c_str());
            const pid_t pid = fork();
            if (pid == 0) {
                std::freopen("/dev/null", "w", stdout);
                std::freopen("/dev/null", "w", stderr);
                execlp("arecord", "arecord", "-q", "-f", "cd", "-t", "wav", mic_wav.c_str(),
                        (char*)nullptr);
                _exit(127);
            }
            if (pid < 0) {
                unlink(mic_wav.c_str());
                mic_wav.clear();
                return;
            }
            mic_pid = pid;
            mic_start = std::chrono::steady_clock::now();
            mic_mode = MicMode::Recording;
        } else if (mic_mode == MicMode::Recording) {
            mic_stop_capture();
            mic_mode = MicMode::Transcribing;
            const std::string wav = mic_wav;
            mic_wav.clear();
            std::thread([wav]() {
                const std::string text = whisper_transcribe(wav);
                unlink(wav.c_str());
                std::lock_guard<std::mutex> lk(g_mic_mtx);
                g_mic_result = text;
                g_mic_ready = true;
            }).detach();
        }
        // Transcribing: ignore further clicks until the result lands
    };
    {
        const Tab& t = tabs[active_tab];
        title = t.title;
        st.history = t.history;
        st.log = t.log;
        st.contexts = t.contexts;
        st.input = t.input;
        st.caret = t.caret;
        st.pastes = t.pastes;
        scroll = t.scroll;
        st.plan_mode = t.plan_mode;
        st.ctx_tokens = t.ctx_tokens;
        st.cwd = t.cwd.empty() ? launch_cwd : t.cwd;
    }
    std::vector<std::array<int, 3>> tab_hits;   // (start col, end col, tab idx) on the tab bar
    std::vector<std::array<int, 3>> close_hits; // (start col, end col, tab idx) for × close buttons
    int plus_col = 0;                           // visible column of the "+" new-tab button
    bool ctx_open = false;                    // tab context menu open
    int ctx_tab = -1;                         // tab the context menu targets
    int ctx_sel = 0;                          // selected context menu item
    bool renaming = false;                    // tab rename mode active
    std::string rename_buf;                   // in-progress rename text
    int rename_idx = -1;                      // tab being renamed
    int ctx_menu_x = 1;                       // left column of the context menu
    int ctx_menu_w = 17;                      // width of the context menu
    std::vector<std::pair<int, int>> thought_rows;  // (screen row, msg idx) of visible "Thought" headers
    std::vector<std::pair<int, int>> slash_rows;    // (screen row, slash-match idx) clickable '/' menu rows
    std::vector<std::pair<int, int>> activity_rows; // (screen row, msg idx) of visible activity summaries
    std::vector<std::array<int, 3>> tool_rows;      // (screen row, msg idx, tool idx) of visible tool rows
    std::vector<std::pair<int, int>> user_rows;     // (screen row, msg idx) of sent user messages
    std::vector<std::pair<int, std::string>> code_rows;  // (screen row, block key) of code-view toggles
    // copy-button hit regions: {screen row, col start, col end, msg idx} of the "[ copy ]" pill
    std::vector<std::array<int, 4>> copy_rows;
    int copied_msg = -1;  // msg idx whose pill shows the "✓ copied" tick
    std::chrono::steady_clock::time_point copied_tp{};
    bool copied_attach = false;  // attachment pill shows the "✓ copied" tick
    std::chrono::steady_clock::time_point copied_attach_tp{};
    std::vector<std::array<int, 5>> attach_rows;  // {row, col0, col1, msg idx, kind}
    std::vector<ClickLink> link_rows;  // clickable links (URLs / file paths) mapped to screen
    int jump_row = -1;                             // row of the "Jump to latest" button (-1 = hidden)
    bool palette = false;
    int pal_sel = 0;
    bool slash_open = false;       // '/' command menu floating above the composer
    int slash_sel = 0;             // highlighted menu row
    std::vector<std::pair<std::string, std::string>> slash_matches;  // filtered commands
    bool slash_dismissed = false;  // Esc closes the menu until the input changes again
    std::string slash_dismissed_on;  // input text at dismissal
    bool sidebar_on = true;          // /sidebar toggles the right sidebar
    bool settings_open = false;      // /settings overlay
    int settings_sel = 0;            // highlighted settings row
    bool settings_add = false;       // inline "add context path" input
    std::string settings_add_buf;
    // interactive model picker (/models): search + recents + server models
    bool model_picker_open = false;
    std::string mp_query;                 // live search text
    std::vector<std::string> mp_available;  // ids fetched from /v1/models
    std::vector<std::string> mp_ids;      // filtered, ordered ids to show
    std::vector<bool> mp_ids_recent;      // parallel: id came from recents
    std::vector<std::string> mp_rows;     // "H:label" header or "M:<id>" row
    std::vector<int> mp_row_idx;          // parallel: index into mp_ids, or -1 for headers
    int mp_sel = 0;                       // highlighted index into mp_ids
    bool msg_menu_open = false;      // per-message action menu
    int msg_menu_msg = -1;           // log index of the target message
    int msg_menu_sel = 0;            // highlighted menu item
    int msg_menu_x = 0, msg_menu_y = 0;
    bool mention_open = false;       // '@' file picker floating above the composer
    int mention_sel = 0;             // highlighted picker row
    std::vector<std::string> mention_cands;  // filtered candidate paths
    bool mention_dismissed = false;  // Esc closes the picker until the token changes
    std::string mention_dismissed_on;  // token text at dismissal
    bool quit = false;
    std::string busy_status;  // live agent activity for the footer: "Thinking…", "Processing…", "Writing…"
    bool stream_agent = false;    // true while the in-flight stream is the /v1/agent loop
    std::string stream_expanded;  // submitted prompt (for ctx accounting on finalize)
    std::chrono::steady_clock::time_point stream_t0;
    std::thread stream_worker;    // blocking curl/SSE reader; joined on done / exit
    std::string stream_tab_id;    // id of the tab that owns the in-flight stream ("" = none)
    std::vector<std::string> prompt_hist;  // previously submitted prompts (up/down recall)
    int hist_idx = -1;                     // -1 = not navigating history
    std::string hist_draft;                // unsent draft saved while navigating
    auto last_draw = std::chrono::steady_clock::now();
    Size sz = term_size();
    std::function<void()> redraw_fn;  // repaint hook; assigned just after ref so it can capture it
    TuiRef ref{.st = st, .tabs = tabs, .session_seq = session_seq, .active_tab = active_tab, .title = title, .scroll = scroll, .undo_stack = undo_stack, .redo_stack = redo_stack, .cundo = cundo, .credoo = credoo, .mic_mode = mic_mode, .mic_pid = mic_pid, .mic_wav = mic_wav, .mic_start = mic_start, .mic_hit_row = mic_hit_row, .mic_col0 = mic_col0, .mic_hit_col1 = mic_hit_col1, .tab_hits = tab_hits, .close_hits = close_hits, .plus_col = plus_col, .ctx_open = ctx_open, .ctx_tab = ctx_tab, .ctx_sel = ctx_sel, .renaming = renaming, .rename_buf = rename_buf, .rename_idx = rename_idx, .ctx_menu_x = ctx_menu_x, .ctx_menu_w = ctx_menu_w, .thought_rows = thought_rows, .slash_rows = slash_rows, .activity_rows = activity_rows, .tool_rows = tool_rows, .user_rows = user_rows, .code_rows = code_rows, .copy_rows = copy_rows, .attach_rows = attach_rows, .link_rows = link_rows, .copied_msg = copied_msg, .copied_tp = copied_tp, .copied_attach = copied_attach, .copied_attach_tp = copied_attach_tp, .jump_row = jump_row, .palette = palette, .pal_sel = pal_sel, .slash_open = slash_open, .slash_sel = slash_sel, .slash_matches = slash_matches, .slash_dismissed = slash_dismissed, .slash_dismissed_on = slash_dismissed_on, .sidebar_on = sidebar_on, .settings_open = settings_open, .settings_sel = settings_sel, .settings_add = settings_add, .settings_add_buf = settings_add_buf, .model_picker_open = model_picker_open, .mp_query = mp_query, .mp_available = mp_available, .mp_ids = mp_ids, .mp_ids_recent = mp_ids_recent, .mp_rows = mp_rows, .mp_row_idx = mp_row_idx, .mp_sel = mp_sel, .msg_menu_open = msg_menu_open, .msg_menu_msg = msg_menu_msg, .msg_menu_sel = msg_menu_sel, .msg_menu_x = msg_menu_x, .msg_menu_y = msg_menu_y, .mention_open = mention_open, .mention_sel = mention_sel, .mention_cands = mention_cands, .mention_dismissed = mention_dismissed, .mention_dismissed_on = mention_dismissed_on, .quit = quit, .busy_status = busy_status, .stream_agent = stream_agent, .stream_expanded = stream_expanded, .stream_t0 = stream_t0, .stream_worker = stream_worker, .stream_tab_id = stream_tab_id, .prompt_hist = prompt_hist, .hist_idx = hist_idx, .hist_draft = hist_draft, .sz = sz, .launch_cwd = launch_cwd, .redraw = redraw_fn};
    redraw_fn = [&last_draw, &ref]() {
        last_draw = std::chrono::steady_clock::now();
        draw_screen(ref);
    };



    // '/' menu entries: {command, description}. The menu opens whenever the
    // composer starts with '/' and narrows as you type (opencode style).
    const std::vector<std::pair<std::string, std::string>> slash_cmds = {
        {"compact", "summarize the conversation into a recap"},
        {"models", "list models the server offers"},
        {"model", "switch the active model"},
        {"connect", "check or change the server connection"},
        {"webui", "open the web UI in a browser"},
        {"status", "server and KV cache status"},
        {"clear", "clear this conversation"},
        {"mode", "toggle plan / build mode"},
        {"undo", "undo the last exchange"},
        {"redo", "redo an undone exchange"},
        {"rename", "rename this session"},
        {"share", "copy the transcript to the clipboard"},
        {"editor", "edit the prompt in $EDITOR"},
        {"history", "list saved sessions"},
        {"sidebar", "show or hide the sidebar"},
        {"skills", "list loaded skills"},
        {"add", "add a file or directory to context"},
        {"save", "save the session to a file"},
        {"settings", "open the settings overlay"},
        {"new", "open a new session tab"},
        {"help", "show all commands"},
        {"exit", "quit sophia"},
    };

    auto to_lower = [](std::string s) {
        for (char& c : s) if (c >= 'A' && c <= 'Z') c += 32;
        return s;
    };
    // prefix matches first, then substring matches; empty query keeps master order
    auto slash_filter = [&](const std::string& query) {
        std::vector<std::pair<std::string, std::string>> out;
        const std::string q = to_lower(query);
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& e : slash_cmds) {
                const std::string name = to_lower(e.first);
                const bool hit = q.empty()
                                    ? pass == 0
                                    : pass == 0 ? name.rfind(q, 0) == 0
                                                          : name.find(q) != std::string::npos && name.rfind(q, 0) != 0;
                if (hit) out.push_back(e);
            }
        }
        return out;
    };
    // recompute the menu from the composer contents; runs every tick before draw
    auto sync_slash = [&]() {
        if (slash_dismissed && st.input != slash_dismissed_on) slash_dismissed = false;
        slash_open = !slash_dismissed && st.caret >= 1 && !st.input.empty() &&
                     st.input[0] == '/' && st.input.find(' ') == std::string::npos;
        if (slash_open) {
            slash_matches = slash_filter(st.input.substr(1, st.caret - 1));
            if (slash_sel >= (int)slash_matches.size()) slash_sel = 0;
        }
    };
    // floating box anchored above the composer: full composer width with the
    // same left ┃ bar as the composer, so it reads as an extension of the input
    // panel; `bottom` is the row of the menu's bottom border (just above the composer)


    // '@' file picker: the token under the caret, when it starts with '@'
    auto mention_token = [&]() -> std::string {
        std::size_t start = st.input.find_last_of(" \n", st.caret > 0 ? st.caret - 1 : 0);
        start = (start == std::string::npos) ? 0 : start + 1;
        if (st.caret < start) return "";
        const std::string tok = st.input.substr(start, st.caret - start);
        return (!tok.empty() && tok[0] == '@') ? tok : std::string();
    };
    // candidates for the query typed after '@': shallow listing when the query
    // contains '/', otherwise a capped recursive walk of the cwd
    auto mention_filter = [&](const std::string& query) {
        std::vector<std::pair<std::string, std::string>> cands;  // {display path, basename}
        std::error_code ec;
        const std::size_t sl = query.rfind('/');
        if (sl != std::string::npos) {
            const std::string dir = query.substr(0, sl + 1);
            for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
                if (ec) break;
                const std::string nm = e.path().filename().string();
                cands.push_back({dir + nm + (e.is_directory() ? "/" : ""), nm});
            }
        } else {
            static const char* k_skip[] = {".git",    "node_modules", "build",      "dist",
                                           "target",  "__pycache__",  ".venv",      "venv",
                                           ".tox",    ".mypy_cache",  ".pytest_cache", "coverage",
                                           ".next",   "vendor",       "third_party"};
            std::filesystem::recursive_directory_iterator rit(".", ec), end;
            int visited = 0;
            for (; rit != end; rit.increment(ec)) {
                if (++visited > 6000) break;
                bool skip = false;
                for (const auto& part : rit->path()) {
                    const std::string pn = part.string();
                    for (const char* s : k_skip)
                        if (pn == s) {
                            skip = true;
                            break;
                        }
                    if (skip) break;
                }
                if (skip) {
                    if (rit->is_directory(ec)) rit.pop();  // don't descend into junk
                    continue;
                }
                const bool isdir = rit->is_directory(ec);
                if (!isdir && !rit->is_regular_file(ec)) continue;
                std::string rel = rit->path().string();  // "./x/y"
                if (rel.size() > 2) rel = rel.substr(2);
                cands.push_back({rel + (isdir ? "/" : ""), rit->path().filename().string()});
                if (cands.size() > 6000) break;
            }
        }
        // rank: basename prefix > basename substring > path substring > fuzzy
        const std::string q = to_lower(query);
        const auto fuzzy = [&q](const std::string& s) {
            if (q.size() < 2) return false;  // single chars: substring rank suffices
            std::size_t i = 0;
            for (char c : s)
                if (i < q.size() && c == q[i]) ++i;
            return i == q.size();
        };
        std::vector<std::pair<int, std::string>> ranked;
        for (const auto& c : cands) {
            const std::string bn = to_lower(c.second);
            int r;
            if (q.empty()) r = 2;
            else if (bn.rfind(q, 0) == 0) r = 0;
            else if (bn.find(q) != std::string::npos) r = 1;
            else if (to_lower(c.first).find(q) != std::string::npos) r = 1;
            else if (fuzzy(bn)) r = 2;
            else continue;
            ranked.push_back({r, c.first});
        }
        std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first < b.first;
            return a.second.size() < b.second.size();
        });
        std::vector<std::string> out;
        for (std::size_t i = 0; i < ranked.size() && i < 12; ++i) out.push_back(ranked[i].second);
        return out;
    };
    // recompute the picker from the composer contents; runs every tick before draw
    auto sync_mention = [&]() {
        const std::string tok = mention_token();
        if (tok.empty()) {
            mention_open = false;
            mention_cands.clear();
            return;
        }
        if (mention_dismissed && tok == mention_dismissed_on) {
            mention_open = false;
            return;
        }
        mention_dismissed = false;
        mention_open = true;
        mention_cands = mention_filter(tok.substr(1));
        if (mention_sel >= (int)mention_cands.size()) mention_sel = 0;
    };
    // replace the '@token' with the chosen path; directories stay open for more
    auto mention_insert = [&](const std::string& path) {
        const std::string tok = mention_token();
        const std::size_t start = st.caret - tok.size();
        const bool is_dir = !path.empty() && path.back() == '/';
        const std::string ins = is_dir ? "@" + path : "@" + path + " ";
        composer_push_undo();
        st.input.replace(start, tok.size(), ins);
        st.caret = start + ins.size();
        if (!is_dir) {
            mention_dismissed = true;
            mention_dismissed_on = "@" + path;
            mention_open = false;
            mention_cands.clear();
        }
    };
    // floating '@' picker box, same style as the slash menu


    auto draw = [&]() { draw_screen(ref); };
    auto& redraw = redraw_fn;  // timestamp + repaint, shared with the extracted stream helpers

    // write the current conversation to the sessions dir so it is not lost
    auto persist_session = [&]() {
        if (st.history.empty()) return;
        const std::string dir = sessions_dir();
        std::error_code pec;
        std::filesystem::create_directories(dir, pec);
        const std::string path =
            dir + "/" +
            std::to_string(std::chrono::system_clock::now().time_since_epoch().count()) + ".json";
        std::ofstream f(path);
        if (f) f << json{{"url", st.cfg.url}, {"messages", st.history}}.dump(2);
    };

    auto submit = [&]() {
        if (strm::running.load()) return;  // one stream at a time; Esc/Ctrl-C cancels it
        std::string raw = expand_pastes(st.input, st.pastes);  // chips → full payload
        // collect attachments before the chips expand away: image data URIs,
        // clipboard payloads, on-disk copies of images, and @file mentions
        std::vector<std::string> imgs;
        std::vector<std::string> attachments;
        std::error_code pec;
        const std::string pdir = home_dir() + "/.config/sophia-code/pastes";
        std::filesystem::create_directories(pdir, pec);
        int img_n = 0;
        const long img_ts = (long)std::chrono::system_clock::now().time_since_epoch().count();
        for (std::size_t i = 0; i < st.input.size(); ++i) {
            const unsigned char u = (unsigned char)st.input[i];
            if (!is_paste_marker(u)) continue;
            const int slot = paste_slot(u);
            if (slot < 0 || slot >= (int)st.pastes.size()) continue;
            const std::string& p = st.pastes[slot];
            const std::size_t c = p.find(':', 4);
            if (p.rfind("IMG:", 0) == 0 && c != std::string::npos) {
                imgs.push_back("data:" + p.substr(4, c - 4) + ";base64," + p.substr(c + 1));
                // keep an on-disk copy so the sent message can reference it later
                const std::string mime = p.substr(4, c - 4);
                const std::string path =
                    pdir + "/img-" + std::to_string(img_ts) + "-" + std::to_string(img_n++) +
                    (mime == "image/jpeg" ? ".jpg" : ".png");
                std::ofstream f(path, std::ios::binary);
                if (f) f << b64_decode(p.substr(c + 1));
                attachments.push_back("imagefile:" + path);
            } else {
                attachments.push_back("clip:" + p);
            }
        }
        {  // @file mentions (deduplicated, in order of appearance)
            std::istringstream is(raw);
            std::string tok;
            while (is >> tok) {
                if (tok.size() < 2 || tok[0] != '@') continue;
                const std::string path = tok.substr(1);
                bool seen = false;
                for (const auto& a : attachments)
                    if (a == "file:" + path) { seen = true; break; }
                if (!seen) attachments.push_back("file:" + path);
            }
        }
        st.input.clear();
        st.pastes.clear();
        st.caret = 0;
        composer_reset(ref);  // message sent — start the composer undo history fresh
        scroll = 0;
        if (raw.empty()) return;
        prompt_hist.push_back(raw);
        hist_idx = -1;
        if (raw[0] == '/') {
            const std::string cmd = trim(raw.substr(1));
            const std::size_t sp = cmd.find(' ');
            const std::string name = sp == std::string::npos ? cmd : cmd.substr(0, sp);
            const std::string arg = sp == std::string::npos ? "" : trim(cmd.substr(sp + 1));
            if (name == "new") { tab_new(ref); }
            else run_command(ref, name, arg);
            redraw();
            return;
        }
        if (title == "New session" && g_title_req_epoch.load() != g_session_epoch.load()) {
            g_title_req_epoch.store(g_session_epoch.load());
            request_ai_title(st.cfg, raw, g_session_epoch.load());
        }
        // Auto-compact near the context ceiling: use the explicit compact_in
        // threshold when set, otherwise default to 90% of the model's context
        // window so long sessions compact on their own (opencode-style).
        const long auto_limit =
            st.cfg.compact_in > 0 ? st.cfg.compact_in : (long)(st.ctx_max * 9 / 10);
        if (st.ctx_tokens > auto_limit)
            do_compact(ref, "auto: over the " + std::to_string(auto_limit) + " token limit");
        undo_stack.push_back(Snap{st.log, st.history, (int)st.log.size()});
        if (undo_stack.size() > 25) undo_stack.erase(undo_stack.begin());
        redo_stack.clear();
        st.log.push_back(Msg{.role = "user", .text = raw, .attachments = attachments});
        std::vector<std::string> missing_mentions;
        std::string expanded = expand_mentions(raw, &missing_mentions);
        if (!imgs.empty()) {
            // multimodal content array — the server parses image_url parts
            json content = json::array();
            content.push_back({{"type", "text"}, {"text", expanded}});
            for (const auto& uri : imgs)
                content.push_back({{"type", "image_url"}, {"image_url", {{"url", uri}}}});
            st.history.push_back({{"role", "user"}, {"content", content}});
        } else {
            st.history.push_back({{"role", "user"}, {"content", expanded}});
        }
        for (const auto& mm : missing_mentions)
            st.log.push_back(Msg{"system", "@mention not found: " + mm, ""});
        stream_expanded = expanded;
        stream_t0 = std::chrono::steady_clock::now();
        stream_agent = !st.plan_mode;
        st.log.push_back(Msg{"assistant", "", ""});
        if (active_tab >= 0 && active_tab < (int)tabs.size()) stream_tab_id = tabs[(size_t)active_tab].id;
        if (stream_worker.joinable()) stream_worker.join();  // reap any prior worker before reassigning
        {
            std::lock_guard<std::mutex> lk(strm::mtx);
            strm::queue.clear();  // drop undrained events from a previous stream
        }
        strm::running.store(true);
        redraw();
        // Run the blocking stream on a worker thread; it pushes normalized
        // events to the queue and the main loop drains them, so the UI keeps
        // rendering and reading keys while the agent is busy.
        {  // both modes run the server-side agent loop; plan mode is read-only
            std::vector<json> hist;
            for (std::size_t i = 0; i + 1 < st.history.size(); ++i) {
                const std::string role = st.history[i].value("role", std::string());
                if (role != "user" && role != "assistant") continue;
                // content may be a string or a multimodal array; the agent loop
                // takes text only (images ride along in plan mode)
                std::string content;
                const json& mc = st.history[i].at("content");
                if (mc.is_string()) content = mc.get<std::string>();
                else if (mc.is_array())
                    for (const auto& part : mc)
                        if (part.is_object() && part.value("type", std::string()) == "text")
                            content += part.value("text", std::string());
                hist.push_back({{"role", role}, {"content", content}});
            }
            // workspace the agent operates in: st.cwd (launch dir, or whatever
            // set_workspace last moved it to), expanded back to an absolute path
            std::string ws = st.cwd;
            if (ws.empty()) {
                ws = std::filesystem::current_path().string();
            } else if (ws == "~") {
                ws = home_dir();
            } else if (ws.rfind("~/", 0) == 0) {
                ws = home_dir() + ws.substr(1);
            }
            const int sess = (active_tab >= 0 && active_tab < (int)tabs.size())
                                 ? tabs[(size_t)active_tab].session_num : 0;
            const std::string sess_tag = (active_tab >= 0 && active_tab < (int)tabs.size())
                                             ? tabs[(size_t)active_tab].session_tag : std::string();
            // /add contexts ride along as a task preamble (the agent endpoint has
            // no system-context parameter)
            std::string task = expanded;
            if (!st.contexts.empty()) {
                std::string ctx;
                for (const std::string& b : st.contexts) {
                    if (!ctx.empty()) ctx += "\n\n";
                    ctx += b;
                }
                task = ctx + "\n\n" + task;
            }
            stream_agent = true;
            stream_worker = std::thread(
                [cfg = st.cfg, task, hist, ws, sess, sess_tag, ro = st.plan_mode, imgs]() {
                    const bool ok = agent_stream(cfg, task, ws,
                        [](const std::string& ev, const json& obj) { strm::push(ev, obj); },
                        hist, sess, sess_tag, ro, imgs);
                    strm::running.store(false);
                std::lock_guard<std::mutex> lk(strm::mtx);
                strm::queue.push_back(strm::StreamEv{"__done__", json{{"ok", ok}}});
            });
        }
    };

    while (!quit) {
        sz = term_size();  // refresh every tick; SIGWINCH's EINTR wakes us immediately on resize
        {
            // apply an AI-generated session title once it arrives (drop stale epochs)
            std::lock_guard<std::mutex> lk(g_title_mtx);
            if (g_title_ready) {
                g_title_ready = false;
                if (g_title_epoch == g_session_epoch.load() && !g_title_result.empty())
                    title = g_title_result;
            }
        }
        bool mic_done = false;
        std::string mic_text;
        {
            std::lock_guard<std::mutex> lk(g_mic_mtx);
            if (g_mic_ready) {
                g_mic_ready = false;
                mic_done = true;
                mic_text = std::move(g_mic_result);
                g_mic_result.clear();
            }
        }
        if (mic_done) {
            mic_mode = MicMode::Idle;
            if (!mic_text.empty()) {
                composer_push_undo();
                if (st.caret > st.input.size()) st.caret = st.input.size();
                st.input.insert(st.caret, mic_text);
                st.caret += mic_text.size();
            }
        }
        sync_slash();    // refresh the '/' menu from the current composer contents
        sync_mention();  // refresh the '@' file picker from the current composer contents
        stream_drain(ref);  // apply queued stream events; finalize when the worker is done
        draw();
        Key k;
        if (!read_key(k)) break;
        if (palette) {
            if (k.code == Key::Esc) palette = false;
            else if (k.code == Key::Up) pal_sel = (pal_sel + (int)pal_cmds.size() - 1) % (int)pal_cmds.size();
            else if (k.code == Key::Down) pal_sel = (pal_sel + 1) % (int)pal_cmds.size();
            else if (k.code == Key::Enter) {
                const std::string cmd = pal_cmds[pal_sel].second;
                palette = false;
                if (cmd == "new") { tab_new(ref); }
                else if (cmd == "exit") quit = true;
                else run_command(ref, cmd, "");
            }
            continue;
        }
        if (slash_open) {
            if (k.code == Key::Esc) {
                slash_dismissed = true;
                slash_dismissed_on = st.input;
                redraw();
                continue;
            }
            if (!slash_matches.empty()) {
                if (k.code == Key::Up) {
                    slash_sel = (slash_sel + (int)slash_matches.size() - 1) % (int)slash_matches.size();
                    redraw();
                    continue;
                }
                if (k.code == Key::Down) {
                    slash_sel = (slash_sel + 1) % (int)slash_matches.size();
                    redraw();
                    continue;
                }
                if (k.code == Key::Enter) {  // run the highlighted command
                    const std::string cmd = slash_matches[(size_t)slash_sel].first;
                    st.input.clear();
                    st.caret = 0;
                    if (cmd == "new") tab_new(ref);
                    else run_command(ref, cmd, "");
                    redraw();
                    continue;
                }
                if (k.code == Key::Char && k.ch == 9) {  // Tab completes the highlighted command
                    composer_push_undo();
                    st.input = "/" + slash_matches[(size_t)slash_sel].first + " ";
                    st.caret = (int)st.input.size();
                    redraw();
                    continue;
                }
            }
            // anything else (text, backspace, caret moves) falls through to the composer
        }
        if (mention_open) {
            if (k.code == Key::Esc) {
                mention_dismissed = true;
                mention_dismissed_on = mention_token();
                redraw();
                continue;
            }
            if (!mention_cands.empty()) {
                const int n = (int)mention_cands.size();
                if (k.code == Key::Up) {
                    mention_sel = (mention_sel + n - 1) % n;
                    redraw();
                    continue;
                }
                if (k.code == Key::Down) {
                    mention_sel = (mention_sel + 1) % n;
                    redraw();
                    continue;
                }
                if (k.code == Key::Enter || (k.code == Key::Char && k.ch == 9)) {
                    mention_insert(mention_cands[(size_t)mention_sel]);
                    redraw();
                    continue;
                }
            }
            // typing keeps filtering: characters fall through to the composer
        }
        if (model_picker_open) {
            if (k.code == Key::Esc) {
                model_picker_open = false;
                redraw();
                continue;
            }
            if (k.code == Key::Up) {
                if (!mp_ids.empty()) mp_sel = (mp_sel + (int)mp_ids.size() - 1) % (int)mp_ids.size();
                redraw();
                continue;
            }
            if (k.code == Key::Down) {
                if (!mp_ids.empty()) mp_sel = (mp_sel + 1) % (int)mp_ids.size();
                redraw();
                continue;
            }
            if (k.code == Key::Enter) {
                if (mp_sel >= 0 && mp_sel < (int)mp_ids.size()) {
                    const std::string m = mp_ids[(size_t)mp_sel];
                    st.cfg.model = m;
                    auto& rc = st.cfg.recent_models;  // move-to-front, cap at 12
                    rc.erase(std::remove(rc.begin(), rc.end(), m), rc.end());
                    rc.insert(rc.begin(), m);
                    if (rc.size() > 12) rc.resize(12);
                    save_config(st.cfg);
                    st.log.push_back(Msg{"system", "model: " + m, ""});
                }
                model_picker_open = false;
                redraw();
                continue;
            }
            if (k.code == Key::Backspace) {
                if (!mp_query.empty()) mp_query.pop_back();
                rebuild_model_rows(ref);
                redraw();
                continue;
            }
            if (k.code == Key::Char && (unsigned char)k.ch >= 32) {
                mp_query += k.ch;
                rebuild_model_rows(ref);
                redraw();
                continue;
            }
            continue;  // swallow everything else while the picker owns the keyboard
        }
        if (settings_open) {
            if (settings_add) {
                if (k.code == Key::Esc) {
                    settings_add = false;
                    settings_add_buf.clear();
                } else if (k.code == Key::Enter) {
                    std::string block;
                    std::size_t total = 0;
                    add_path(settings_add_buf, block, total, 0);
                    if (total > 0) {
                        st.contexts.push_back(block);
                        st.log.push_back(Msg{"system",
                                             "added " + settings_add_buf + " (" +
                                                 std::to_string(total) + " bytes)",
                                             ""});
                    } else {
                        st.log.push_back(
                            Msg{"system", "nothing added for " + settings_add_buf, ""});
                    }
                    settings_add = false;
                    settings_add_buf.clear();
                } else if (k.code == Key::Backspace) {
                    if (!settings_add_buf.empty()) settings_add_buf.pop_back();
                } else if (k.code == Key::Char && (unsigned char)k.ch >= 32) {
                    settings_add_buf += k.ch;
                }
                redraw();
                continue;
            }
            const int rows = (int)st.contexts.size() + 5;
            if (k.code == Key::Esc) {
                settings_open = false;
            } else if (k.code == Key::Up) {
                settings_sel = (settings_sel + rows - 1) % rows;
            } else if (k.code == Key::Down) {
                settings_sel = (settings_sel + 1) % rows;
            } else if (k.code == Key::Left || k.code == Key::Right) {
                const int dir = (k.code == Key::Right) ? 1 : -1;
                if (settings_sel == 0) {
                    static const char* lv[] = {"low", "medium", "high", "max"};
                    int cur = -1;
                    for (int i = 0; i < 4; ++i)
                        if (st.cfg.verbosity == lv[i]) cur = i;
                    cur = (cur + dir + 4) % 4;
                    st.cfg.verbosity = lv[cur];
                    save_config(st.cfg);
                } else if (settings_sel == 1) {
                    static const long vals[] = {0, 16384, 32768, 65536, 131072, 262144, 524288, 2097152};
                    int cur = 0;
                    for (int i = 0; i < 8; ++i)
                        if (st.cfg.compact_in == vals[i]) cur = i;
                    cur = (cur + dir + 8) % 8;
                    st.cfg.compact_in = vals[cur];
                    save_config(st.cfg);
                } else if (settings_sel == 2) {
                    static const long vals[] = {1024, 2048, 4096, 8192, 16384, 32768, 65536};
                    int cur = 2;
                    for (int i = 0; i < 7; ++i)
                        if (st.cfg.compact_out == vals[i]) cur = i;
                    cur = (cur + dir + 7) % 7;
                    st.cfg.compact_out = vals[cur];
                    save_config(st.cfg);
                }
            } else if (k.code == Key::Enter) {
                if (settings_sel == (int)st.contexts.size() + 4) {
                    settings_add = true;
                    settings_add_buf.clear();
                }
            } else if (k.code == Key::Char && k.ch == 'x' &&
                       settings_sel >= 4 && settings_sel < (int)st.contexts.size() + 4) {
                st.contexts.erase(st.contexts.begin() + (settings_sel - 4));
                if (settings_sel > 4) --settings_sel;
            } else if (k.code == Key::Char && k.ch == '+') {
                settings_add = true;
                settings_add_buf.clear();
            }
            redraw();
            continue;
        }
        if (msg_menu_open) {
            if (k.code == Key::Esc) {
                msg_menu_open = false;
            } else if (k.code == Key::Up) {
                msg_menu_sel = (msg_menu_sel + 2) % 3;
            } else if (k.code == Key::Down) {
                msg_menu_sel = (msg_menu_sel + 1) % 3;
            } else if (k.code == Key::Enter) {
                run_msg_menu(ref);
                msg_menu_open = false;
            }
            redraw();
            continue;
        }
        if (renaming) {
            if (k.code == Key::Esc) {
                renaming = false;
            } else if (k.code == Key::Enter) {
                if (rename_idx >= 0 && rename_idx < (int)tabs.size()) {
                    tabs[(size_t)rename_idx].title =
                        rename_buf.empty() ? std::string("New session") : rename_buf;
                    if (rename_idx == active_tab) title = tabs[(size_t)rename_idx].title;
                }
                renaming = false;
            } else if (k.code == Key::Backspace) {
                if (!rename_buf.empty()) rename_buf.pop_back();
            } else if (k.code == Key::Char && (unsigned char)k.ch >= 32) {
                rename_buf += k.ch;
            }
            continue;
        }
        if (ctx_open) {
            if (k.code == Key::Esc) {
                ctx_open = false;
            } else if (k.code == Key::Up) {
                ctx_sel = (ctx_sel + 3) % 4;
            } else if (k.code == Key::Down) {
                ctx_sel = (ctx_sel + 1) % 4;
            } else if (k.code == Key::Enter) {
                ctx_run_item(ref, ctx_sel);
                ctx_open = false;
            } else if (k.code == Key::MouseDown) {
                if (k.my >= 2 && k.my < 6 && k.mx >= ctx_menu_x && k.mx < ctx_menu_x + ctx_menu_w)
                    ctx_run_item(ref, k.my - 2);
                ctx_open = false;
            }
            continue;
        }
        if (k.code == Key::Char && k.ch == 3) {  // ctrl+c: clear the composer; quit if empty
            if (!st.input.empty()) { composer_push_undo(); st.input.clear(); st.caret = 0; }
            else quit = true;
            continue;
        }
        if (k.code == Key::Esc && strm::running.load()) {  // esc interrupts generation, like opencode
            stream_cancel();
            continue;
        }
        if (k.code == Key::Char && k.ch == 4) {  // ctrl+d
            if (st.input.empty()) quit = true;
            continue;
        }
        if (k.code == Key::Char && k.ch == 16) {  // ctrl+p
            palette = true;
            pal_sel = 0;
            slash_dismissed = true;
            slash_dismissed_on = st.input;
            continue;
        }
        if (k.code == Key::ShiftTab) { st.plan_mode = !st.plan_mode; redraw(); continue; }
        if (k.code == Key::Char && k.ch == 12) { st.log.clear(); continue; }  // ctrl+l
        if (k.code == Key::Char && k.ch == 26 && !k.shift) { composer_undo(); redraw(); continue; }  // ctrl+z
        if (k.code == Key::Char && k.ch == 26 && k.shift) { composer_redo(); redraw(); continue; }  // ctrl+shift+z
        if (k.code == Key::Enter) { submit(); continue; }
        if (k.code == Key::Backspace && st.caret > 0) {
            composer_push_undo();
            st.input.erase(st.caret - 1, 1);
            --st.caret;
            continue;
        }
        if (k.code == Key::Delete && st.caret < st.input.size()) {
            composer_push_undo();
            st.input.erase(st.caret, 1);
            continue;
        }
        if (k.code == Key::Left && st.caret > 0) { --st.caret; continue; }
        if (k.code == Key::Right && st.caret < st.input.size()) { ++st.caret; continue; }
        if (k.code == Key::Home) { st.caret = 0; continue; }
        if (k.code == Key::End) { st.caret = st.input.size(); continue; }
        if (k.code == Key::Up) {
            if (!prompt_hist.empty()) {
                if (hist_idx == -1) { hist_draft = st.input; hist_idx = (int)prompt_hist.size() - 1; }
                else if (hist_idx > 0) --hist_idx;
                st.input = prompt_hist[hist_idx];
                st.caret = st.input.size();
            }
            continue;
        }
        if (k.code == Key::Down) {
            if (hist_idx != -1) {
                ++hist_idx;
                if (hist_idx >= (int)prompt_hist.size()) { hist_idx = -1; st.input = hist_draft; }
                else st.input = prompt_hist[hist_idx];
                st.caret = st.input.size();
            }
            continue;
        }
        if (k.code == Key::WheelUp) { scroll = std::min(scroll + 3, 1000); continue; }
        if (k.code == Key::WheelDown) { scroll = std::max(scroll - 3, 0); continue; }
        if (k.code == Key::MouseDown) {
            // clicking a '/' menu row runs that command
            if (slash_open) {
                int hit = -1;
                for (const auto& sr : slash_rows)
                    if (sr.first == k.my) { hit = sr.second; break; }
                if (hit >= 0 && hit < (int)slash_matches.size()) {
                    const std::string cmd = slash_matches[(size_t)hit].first;
                    st.input.clear();
                    st.caret = 0;
                    if (cmd == "new") tab_new(ref);
                    else run_command(ref, cmd, "");
                    redraw();
                    continue;
                }
            }
            // mic toggle (composer meta row, right side)
            if (mic_hit_row >= 0 && k.my == mic_hit_row && k.mx >= mic_col0 && k.mx < mic_hit_col1) {
                mic_toggle();
                redraw();
                continue;
            }
            if (msg_menu_open) {
                // a click inside the menu picks an action; anywhere else closes it
                if (k.mx >= msg_menu_x && k.mx < msg_menu_x + 38 && k.my >= msg_menu_y &&
                    k.my < msg_menu_y + 6) {
                    const int item = k.my - msg_menu_y - 2;  // row 0 border, 1 title, 2-4 items
                    if (item >= 0 && item < 3) {
                        msg_menu_sel = item;
                        run_msg_menu(ref);
                    }
                }
                msg_menu_open = false;
                redraw();
                continue;
            }
            // click a sent user message → action menu (copy / revert / fork)
            for (const auto& ur : user_rows) {
                if (ur.first == k.my) {
                    msg_menu_open = true;
                    msg_menu_msg = ur.second;
                    msg_menu_sel = 0;
                    msg_menu_x = std::max(1, std::min(k.mx - 2, sz.w - 39));
                    msg_menu_y = std::max(1, std::min(k.my, sz.h - 7));
                    break;
                }
            }
            // click a "Thought" header to collapse/expand its reasoning
            for (const auto& row : thought_rows) {
                if (row.first == k.my && row.second >= 0 && row.second < (int)st.log.size()) {
                    st.log[(size_t)row.second].think_open = !st.log[(size_t)row.second].think_open;
                    break;
                }
            }
            // click a code-view toggle to collapse/expand that code block
            for (const auto& row : code_rows) {
                if (row.first == k.my) {
                    auto it = g_code_expanded.find(row.second);
                    if (it != g_code_expanded.end()) g_code_expanded.erase(it);
                    else g_code_expanded.insert(row.second);
                    break;
                }
            }
            // click an individual tool row to expand/collapse its full args/result detail
            for (const auto& tr : tool_rows) {
                if (tr[0] == k.my && tr[1] >= 0 && tr[1] < (int)st.log.size() &&
                    tr[2] >= 0 && tr[2] < (int)st.log[(size_t)tr[1]].tools.size()) {
                    auto& t = st.log[(size_t)tr[1]].tools[(size_t)tr[2]];
                    t.expanded = !t.expanded;
                    break;
                }
            }
            // click an activity summary to collapse/expand its tool list
            for (const auto& row : activity_rows) {
                if (row.first == k.my && row.second >= 0 && row.second < (int)st.log.size()) {
                    st.log[(size_t)row.second].tools_open = !st.log[(size_t)row.second].tools_open;
                    break;
                }
            }
            // click the "[ copy ]" pill to copy that response to the clipboard
            for (const auto& row : copy_rows) {
                if (row[0] == k.my && k.mx >= row[1] && k.mx < row[2] &&
                    row[3] >= 0 && row[3] < (int)st.log.size()) {
                    copy_to_clipboard(st.log[(size_t)row[3]].text);
                    copied_msg = row[3];
                    copied_tp = std::chrono::steady_clock::now();
                    break;
                }
            }
            // click an attachment pill: "file" opens the file in the default
            // program; "clipboard" copies the pasted text
            for (const auto& ar : attach_rows) {
                if (ar[0] == k.my && k.mx >= ar[1] && k.mx < ar[2] &&
                    ar[3] >= 0 && ar[3] < (int)st.log.size()) {
                    if (ar[4] == 0) {
                        for (const auto& a : st.log[(size_t)ar[3]].attachments) {
                            std::string path;
                            if (a.rfind("file:", 0) == 0) path = a.substr(5);
                            else if (a.rfind("imagefile:", 0) == 0) path = a.substr(10);
                            if (path.empty()) continue;
                            // shell-escape single quotes so odd paths still work
                            std::string esc;
                            for (char ch : path) {
                                if (ch == '\'') esc += "'\\''";
                                esc += ch;
                            }
                            const std::string cmd =
                                "xdg-open '" + esc + "' >/dev/null 2>&1 || open '" + esc +
                                "' >/dev/null 2>&1";
                            (void)std::system(cmd.c_str());
                        }
                    } else {
                        // clipboard chip: copy the pasted text; if there is none
                        // (e.g. an image was pasted), open that image instead
                        std::string payload;
                        for (const auto& a : st.log[(size_t)ar[3]].attachments) {
                            if (a.rfind("clip:", 0) == 0) {
                                if (!payload.empty()) payload += "\n\n";
                                payload += a.substr(5);
                            }
                        }
                        if (!payload.empty()) {
                            copy_to_clipboard(payload);
                        } else {
                            for (const auto& a : st.log[(size_t)ar[3]].attachments) {
                                if (a.rfind("imagefile:", 0) != 0) continue;
                                std::string path = a.substr(10);
                                std::string esc;
                                for (char ch : path) {
                                    if (ch == '\'') esc += "'\\''";
                                    esc += ch;
                                }
                                const std::string cmd =
                                    "xdg-open '" + esc + "' >/dev/null 2>&1 || open '" + esc +
                                    "' >/dev/null 2>&1";
                                (void)std::system(cmd.c_str());
                            }
                        }
                        copied_attach = true;
                        copied_attach_tp = std::chrono::steady_clock::now();
                    }
                    break;
                }
            }
            // click a link (URL or file path) → hand it to the default program /
            // browser (xdg-open handles http(s)/file URLs and local paths alike)
            for (const auto& lr : link_rows) {
                if (lr.row == k.my && k.mx >= lr.col0 && k.mx < lr.col1) {
                    std::string target = lr.url;
                    if (target.rfind("~/", 0) == 0) target = home_dir() + target.substr(1);
                    std::string esc;
                    for (char ch : target) {
                        if (ch == '\'') esc += "'\\''";
                        esc += ch;
                    }
                    const std::string cmd =
                        "xdg-open '" + esc + "' >/dev/null 2>&1 || open '" + esc +
                        "' >/dev/null 2>&1";
                    (void)std::system(cmd.c_str());
                    break;
                }
            }
            // click the "Jump to latest" row to scroll to the newest message
            if (jump_row >= 0 && k.my == jump_row) scroll = 0;
            // tab bar (row 1): × closes, label switches, "+" opens a new session
            if (k.my == 1) {
                if (k.mx >= plus_col - 1 && k.mx <= plus_col + 1) {
                    tab_new(ref);
                } else {
                    bool closed = false;
                    for (const auto& ch : close_hits) {
                        if (k.mx >= ch[0] && k.mx < ch[1]) { tab_close(ref, ch[2]); closed = true; break; }
                    }
                    if (!closed) {
                        for (const auto& th : tab_hits) {
                            if (k.mx >= th[0] && k.mx < th[1]) {
                                tab_switch(ref, th[2]);
                                break;
                            }
                        }
                    }
                }
            }
            continue;
        }
        if (k.code == Key::MouseRightDown) {
            // right-click a tab → context menu (New Session / Rename / Copy ID / Close)
            if (k.my == 1) {
                for (const auto& th : tab_hits) {
                    if (k.mx >= th[0] && k.mx < th[1]) {
                        ctx_open = true;
                        ctx_tab = th[2];
                        ctx_sel = 0;
                        ctx_menu_x = std::max(1, std::min(k.mx - 2, sz.w - ctx_menu_w));
                        break;
                    }
                }
            }
            continue;
        }
        if (k.code == Key::PageUp) { scroll = std::min(scroll + 20, 1000); continue; }
        if (k.code == Key::PageDown) { scroll = std::max(scroll - 20, 0); continue; }
        if (k.code == Key::Paste) {
            // Bracketed paste carries text; Ctrl+V / Shift+V fetch the clipboard.
            // Keyboard-initiated pastes prefer a clipboard image (screenshots get
            // a red [Image · N KB] chip); text becomes a blue [Text · N lines]
            // chip. Both expand on submit — images as multimodal parts.
            // After a chip, guarantee a separating space so typing right after the
            // paste doesn't butt up against it (e.g. "[Image · 83 KB]text").
            auto space_after_chip = [&]() {
                const bool next_is_space =
                    st.caret < st.input.size() &&
                    (st.input[st.caret] == ' ' || st.input[st.caret] == '\n');
                if (!next_is_space) {
                    st.input.insert(st.caret, 1, ' ');
                    ++st.caret;
                }
            };
            composer_push_undo();
            std::string img;
            if (k.paste.empty() && st.pastes.size() < 30) img = clipboard_image();
            if (!img.empty() && st.pastes.size() < 30) {
                st.pastes.push_back(img);
                st.input.insert(st.caret, 1, (char)paste_marker((int)st.pastes.size() - 1));
                ++st.caret;
                space_after_chip();
            } else {
                std::string text = k.paste.empty() ? clipboard_paste() : k.paste;
                for (char& chr : text) if (chr == '\r') chr = '\n';
                if (!text.empty() && text.back() == '\n') text.pop_back();
                if (!text.empty()) {
                    if (st.pastes.size() < 30) {
                        st.pastes.push_back(text);
                        st.input.insert(st.caret, 1, (char)paste_marker((int)st.pastes.size() - 1));
                        ++st.caret;
                        space_after_chip();
                    } else {  // chip store full: fall back to inline text
                        st.input.insert(st.caret, text);
                        st.caret += text.size();
                    }
                }
            }
            continue;
        }
        if (k.code == Key::NewLine) {
            composer_push_undo();
            st.input.insert(st.caret, 1, '\n');
            ++st.caret;
            continue;
        }
        if (k.code == Key::Char && (unsigned char)k.ch >= 32) {
            composer_push_undo();
            st.input.insert(st.caret, 1, k.ch);
            ++st.caret;
        }
    }
    // if we quit mid-stream, cancel the in-flight request and reap the worker
    if (stream_worker.joinable()) {
        stream_cancel();
        stream_worker.join();
    }
    // save all tabs; also keep a timestamped backup so --resume still works
    tab_stash(ref);
    // only non-empty sessions persist across restarts; empty ones are dropped
    std::vector<Tab> keep;
    int keep_active = -1;
    for (int i = 0; i < (int)tabs.size(); ++i) {
        if (tabs[i].log.empty()) continue;  // drop empty sessions
        if (i == active_tab) keep_active = (int)keep.size();
        keep.push_back(tabs[i]);
    }
    if (keep.empty()) { keep.push_back(Tab{}); keep_active = 0; }  // always leave one fresh tab
    else if (keep_active < 0) keep_active = (int)keep.size() - 1;  // active was empty → last kept
    save_tabs_json(keep, keep_active, session_seq);
    persist_session();
    mic_stop_capture();  // halt any in-flight recording before teardown
    if (g_title_thread.joinable()) g_title_thread.join();  // reap title worker (dtor would terminate)
    write(STDOUT_FILENO, "\033[2J\033[H", 7);
    return 0;
}

}  // namespace tui

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, on_sigint);
    sophon::style::set_color(isatty(STDOUT_FILENO) != 0);
    Config cfg = load_config();
    std::string prompt;
    std::string resume;
    bool headless_mode = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-p" || a == "--print") headless_mode = true;
        else if (a == "--url" && i + 1 < argc) cfg.url = argv[++i];
        else if (a == "--model" && i + 1 < argc) cfg.model = argv[++i];
        else if (a == "--print-completions") {
            const std::string shell =
                (i + 1 < argc && argv[i + 1][0] != '-') ? argv[++i] : "bash";
            if (shell == "zsh") {
                puts(R"ZSH(#compdef sophia
_arguments \
  '(-p --print)'{-p,--print}'[print mode]:prompt:' \
  '--url[server url]:url:' \
  '--model[model]:model:' \
  '--resume[resume session]:file:_files' \
  '(-h --help)'{-h,--help}'[show help]'
return 0)ZSH");
            } else {
                puts(R"BASH(# sophia code (sophiacode) bash completions
_sophia_complete() {
    local cur=""
    COMPREPLY=()
    cur="${COMP_WORDS[COMP_CWORD]}"
    COMPREPLY=( $(compgen -W "--print --print --url --model --resume --print-completions -h --help" -- "$cur") )
    return 0
}
complete -F _sophia_complete sophia)BASH");
            }
            return 0;
        }
        else if (a == "--resume") {
            resume = (i + 1 < argc && argv[i + 1][0] != '-') ? argv[++i] : latest_session();
        }
        else if (a == "-h" || a == "--help") {
            puts("usage: sophia [-p PROMPT] [--url URL] [--model NAME] [--resume [FILE]]\n"
                 "       sophia            interactive REPL (sophia code / sophiacode)");
            return 0;
        } else if (!a.empty() && a[0] == '-') {
            fprintf(stderr, "sophia: unknown option %s\n", a.c_str());
            return 2;
        } else {
            prompt += (prompt.empty() ? "" : " ") + a;
        }
    }
    if (headless_mode) {
        if (prompt.empty()) {
            fprintf(stderr, "sophia: -p requires a prompt\n");
            return 2;
        }
        return headless(cfg, prompt);
    }
    const bool use_tui = !headless_mode && isatty(STDIN_FILENO) && isatty(STDOUT_FILENO) &&
                         std::getenv("SOPHIA_NO_TUI") == nullptr;
    if (use_tui) return tui::run(cfg, resume);
    return repl(cfg, resume);
}