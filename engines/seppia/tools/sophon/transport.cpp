#include "sophon/transport.h"

#include <filesystem>
#include <fstream>
#include <system_error>

#include <fcntl.h>
#include <unistd.h>
#include <signal.h>
#include <sys/wait.h>

#include "sophon/session.h"
#include "sophon/stream.h"
#include "sophon/text.h"

namespace sophon::transport {

namespace stream = sophon::stream;
namespace session = sophon::session;

Config load_config() {
    Config c;
    const std::string path = session::home_dir() + "/.config/sophia-code/config.json";
    std::ifstream f(path);
    if (!f) return c;
    json j;
    try {
        f >> j;
    } catch (...) {
        return c;
    }
    if (!j.is_object()) return c;
    if (j.contains("url") && j["url"].is_string()) c.url = j["url"].get<std::string>();
    if (j.contains("model") && j["model"].is_string()) c.model = j["model"].get<std::string>();
    if (j.contains("verbosity") && j["verbosity"].is_string())
        c.verbosity = j["verbosity"].get<std::string>();
    if (j.contains("compact_in") && j["compact_in"].is_number_integer())
        c.compact_in = j["compact_in"].get<long>();
    if (j.contains("compact_out") && j["compact_out"].is_number_integer())
        c.compact_out = j["compact_out"].get<long>();
    if (j.contains("recent_models") && j["recent_models"].is_array())
        c.recent_models = j["recent_models"].get<std::vector<std::string>>();
    if (const char* env = std::getenv("SOPHIA_URL"); env && *env) c.url = env;
    return c;
}

void save_config(const Config& c) {
    const std::string path = session::home_dir() + "/.config/sophia-code/config.json";
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
    std::ofstream f(path);
    if (f)
        f << json{{"url", c.url},
                  {"model", c.model},
                  {"verbosity", c.verbosity},
                  {"compact_in", c.compact_in},
                  {"compact_out", c.compact_out},
                  {"recent_models", c.recent_models}}
                 .dump(2);
}

Proc spawn_curl(const std::string& url, const std::string& body, bool stream, int max_time) {
    Proc p;
    char tpl[] = "/tmp/sophia-code-XXXXXX";
    const int fd = mkstemp(tpl);
    if (fd < 0) return p;
    p.body_path = tpl;
    if (write(fd, body.data(), body.size()) < 0) {
        close(fd);
        unlink(tpl);
        return p;
    }
    close(fd);
    int pfd[2];
    if (pipe(pfd) != 0) {
        unlink(tpl);
        return p;
    }
    p.pid = fork();
    if (p.pid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        unlink(tpl);
        return p;
    }
    if (p.pid == 0) {
        close(pfd[0]);
        dup2(pfd[1], STDOUT_FILENO);
        dup2(pfd[1], STDERR_FILENO);
        close(pfd[1]);
        const std::string at = "@" + p.body_path;
        const std::string mt = max_time > 0 ? std::to_string(max_time) : (stream ? std::string("600") : "120");
        execlp("curl", "curl", "-sN", "--connect-timeout", "5", "-m",
               mt.c_str(), "-H", "Content-Type: application/json",
               "--data-binary", at.c_str(), url.c_str(), (char*)nullptr);
        _exit(127);
    }
    close(pfd[1]);
    p.fp = fdopen(pfd[0], "r");
    return p;
}

void reap(Proc& p) {
    if (p.fp) fclose(p.fp);
    if (p.pid > 0) {
        kill(p.pid, 15);
        int st = 0;
        for (int i = 0; i < 20 && waitpid(p.pid, &st, WNOHANG) == 0; ++i) usleep(50000);
        kill(p.pid, 9);
        waitpid(p.pid, &st, WNOHANG);
    }
    if (!p.body_path.empty()) unlink(p.body_path.c_str());
    p = Proc{};
}

void stream_sse(Proc& p, const std::function<void(const std::string&, const json&)>& on) {
    char buf[65536];
    std::string event = "message";
    std::string data;
    const bool dbg = std::getenv("SOPHIA_CODE_DEBUG") != nullptr;
    long lines = 0;
    auto flush = [&]() {
        if (data.empty()) {
            event = "message";
            return;
        }
        json j;
        try {
            j = json::parse(data);
        } catch (...) {
            data.clear();
            event = "message";
            return;
        }
        on(event, j);
        data.clear();
        event = "message";
    };
    while (!stream::cancel.load() && fgets(buf, sizeof(buf), p.fp)) {
        ++lines;
        if (dbg) fputs(buf, stderr);
        std::string line(buf);
        while (!line.empty() && (line.back() == '\n' || line.empty() || line.back() == '\r'))
            line.pop_back();
        if (line.empty()) {
            flush();
            continue;
        }
        if (line.rfind("event:", 0) == 0) {
            event = trim(line.substr(6));
        } else if (line.rfind("data:", 0) == 0) {
            std::string d = trim(line.substr(5));
            if (!data.empty()) data += '\n';
            data += d;
        }
    }
    flush();
    if (dbg) fprintf(stderr, "[sophia-code] stream_sse: %ld lines\n", lines);
}

std::string fetch_text(const std::string& url) {
    std::string out;
    const std::string cmd = "curl -s -m 10 '" + url + "'";
    FILE* p = popen(cmd.c_str(), "r");
    if (!p) return {};
    char buf[16384];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), p)) > 0) out.append(buf, n);
    pclose(p);
    return out;
}

bool chat_stream(const Config& cfg, const json& body,
                 const std::function<void(const std::string&, const json&)>& on) {
    Proc p = spawn_curl(cfg.url + "/v1/chat/completions", body.dump(), true);
    if (!p.fp) return false;
    stream::pid.store(p.pid);
    stream_sse(p, on);
    const bool cancelled = stream::cancel.load();
    reap(p);
    stream::pid.store(0);
    stream::cancel.store(false);
    return !cancelled;
}

bool agent_stream(const Config& cfg, const std::string& task, const std::string& workspace,
                   const std::function<void(const std::string&, const json&)>& on,
                   const std::vector<json>& history,
                   int session, const std::string& session_tag,
                   bool read_only, const std::vector<std::string>& images) {
    json body = {{"task", task}, {"workspace", workspace}, {"max_turns", 16}};
    if (read_only) body["read_only"] = true;
    if (!images.empty()) body["images"] = images;
    if (!cfg.verbosity.empty()) body["effort"] = cfg.verbosity;
    if (!history.empty()) body["history"] = history;
    if (session > 0) {
        body["session"] = session;
        if (!session_tag.empty()) body["session_tag"] = session_tag;
    }
    Proc p = spawn_curl(cfg.url + "/v1/agent", body.dump(), true);
    if (!p.fp) return false;
    stream::pid.store(p.pid);
    stream_sse(p, on);
    const bool cancelled = stream::cancel.load();
    reap(p);
    stream::pid.store(0);
    stream::cancel.store(false);
    return !cancelled;
}

bool chat_oneshot(const Config& cfg, const json& body, std::string& answer, int max_time) {
    Proc p = spawn_curl(cfg.url + "/v1/chat/completions", body.dump(), false, max_time);
    if (!p.fp) return false;
    std::string raw;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), p.fp)) > 0) raw.append(buf, n);
    fclose(p.fp);
    p.fp = nullptr;
    reap(p);
    json j;
    try {
        j = json::parse(raw);
    } catch (...) {
        return false;
    }
    const json choices = j.value("choices", json::array());
    if (!choices.is_array() || choices.empty()) return false;
    answer = choices[0].value("message", json::object()).value("content", std::string());
    return !answer.empty();
}

}  // namespace sophon::transport
