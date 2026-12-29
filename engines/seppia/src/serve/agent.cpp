#include "serve/agent.h"

#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "serve/chat.h"

#include <httplib.h>

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#ifndef _WIN32
#include <poll.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace seppia::serve {
namespace {

constexpr std::size_t k_max_path_bytes = 4096;
constexpr std::size_t k_max_read_file_bytes = 8u * 1024u * 1024u;
constexpr std::size_t k_read_output_bytes = 256u * 1024u;
constexpr std::size_t k_max_write_bytes = 1024u * 1024u;
constexpr std::size_t k_max_edit_string_bytes = 512u * 1024u;
constexpr std::size_t k_max_list_entries = 1000;
constexpr std::size_t k_bash_output_bytes = 64u * 1024u;
constexpr int k_read_line_default = 2000;
constexpr int k_read_line_max = 5000;
constexpr std::size_t k_tool_result_bytes = 48u * 1024u;
constexpr std::size_t k_event_output_bytes = 4u * 1024u;
constexpr int k_turn_token_cap = 16384;
constexpr std::size_t k_total_tool_result_bytes = 256u * 1024u;
constexpr std::size_t k_verbatim_tool_results = 4;
constexpr std::size_t k_agent_history_max_chars = 131072;  // ~32k tokens of prior turns carried into an agent run
constexpr std::string_view k_tool_stub_prefix = "[elided tool output: ";
constexpr long long k_agent_timeout_default_s = 1800;
constexpr long long k_agent_timeout_max_s = 7200;

ToolOutcome fail(std::string message) { return ToolOutcome{false, std::move(message)}; }

const std::string* arg_string(const Json& arguments, const char* key) {
    const auto it = arguments.find(key);
    if (it == arguments.end() || !it->is_string()) return nullptr;
    return &it->get_ref<const std::string&>();
}

std::optional<int> arg_int(const Json& arguments, const char* key, int low, int high, int fallback) {
    const auto it = arguments.find(key);
    if (it == arguments.end() || it->is_null()) return fallback;
    if (!it->is_number_integer()) return std::nullopt;
    const long long value = it->get<long long>();
    if (value < low || value > high) return std::nullopt;
    return static_cast<int>(value);
}

std::string human_bytes(std::size_t bytes) {
    if (bytes < 1024) return std::to_string(bytes) + " B";
    if (bytes < 1024u * 1024u) return std::to_string(bytes / 1024) + " KiB";
    if (bytes < 1024u * 1024u * 1024u) return std::to_string(bytes / (1024u * 1024u)) + " MiB";
    return std::to_string(bytes / (1024u * 1024u * 1024u)) + " GiB";
}

struct ToolPaths {
    std::vector<std::filesystem::path> write_roots;
    std::vector<std::filesystem::path> read_roots;
};

ToolPaths make_tool_paths(const AgentOptions& options) {
    ToolPaths paths;
    std::error_code ec;
    const auto root = std::filesystem::canonical(options.workspace, ec);
    if (!ec && std::filesystem::is_directory(root, ec)) {
        paths.write_roots.push_back(root);
    }
    for (const auto& dir : options.extra_roots) {
        auto extra = std::filesystem::canonical(dir, ec);
        if (ec || !std::filesystem::is_directory(extra, ec)) continue;
        if (std::find(paths.write_roots.begin(), paths.write_roots.end(), extra) ==
            paths.write_roots.end()) {
            paths.write_roots.push_back(extra);
        }
    }
    paths.read_roots = paths.write_roots;
    for (const auto& dir : options.skill_dirs) {
        auto skill_root = std::filesystem::canonical(dir, ec);
        if (!ec && std::filesystem::is_directory(skill_root, ec)) {
            paths.read_roots.push_back(skill_root);
        }
    }
    return paths;
}

bool path_inside(const std::filesystem::path& candidate, const std::filesystem::path& root) {
    const std::string candidate_s = candidate.string();
    const std::string root_s = root.string();
    if (candidate_s == root_s) return true;
    if (candidate_s.size() <= root_s.size() || candidate_s.compare(0, root_s.size(), root_s) != 0) {
        return false;
    }
    const char separator = candidate_s[root_s.size()];
    return separator == '/' || separator == '\\';
}

std::optional<std::filesystem::path> resolve_agent_workspace(const std::string& requested) {
    if (requested.empty() || requested.size() > k_max_path_bytes) return std::nullopt;
    std::filesystem::path candidate{requested};
    if (requested == "~" || requested.starts_with("~/")) {
#ifdef _WIN32
        const std::string home = env::str("USERPROFILE");
#else
        const std::string home = env::str("HOME");
#endif
        if (home.empty()) return std::nullopt;
        const std::string rest = requested.size() > 1 ? requested.substr(2) : std::string();
        candidate = rest.empty() ? std::filesystem::path(home)
                                : std::filesystem::path(home) / rest;
    }
    std::error_code ec;
    const std::filesystem::path resolved = std::filesystem::canonical(candidate, ec);
    if (ec || !std::filesystem::is_directory(resolved, ec)) return std::nullopt;
    return resolved;
}

std::optional<std::filesystem::path> resolve_tool_path(const ToolPaths& paths,
                                                       const std::string& requested, bool write) {
    if (requested.empty() || requested.size() > k_max_path_bytes) return std::nullopt;
    for (const char c : requested) {
        if (static_cast<unsigned char>(c) < 0x20u) return std::nullopt;
    }
    std::filesystem::path candidate{requested};
    if (!candidate.is_absolute()) {
        if (paths.write_roots.empty()) return std::nullopt;
        candidate = paths.write_roots.front() / candidate;
    }
    std::error_code ec;
    const std::filesystem::path resolved = std::filesystem::weakly_canonical(candidate, ec);
    if (ec) return std::nullopt;
    if (write) {
        if (paths.write_roots.empty()) return std::nullopt;
        for (const auto& root : paths.write_roots) {
            if (path_inside(resolved, root)) return resolved;
        }
        return std::nullopt;
    }
    for (const auto& root : paths.read_roots) {
        if (path_inside(resolved, root)) return resolved;
    }
    return std::nullopt;
}

struct FileRead {
    bool ok = false;
    std::string text;
    std::string error;
};

FileRead read_text_file(const std::filesystem::path& path, std::size_t max_bytes) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    if (ec || !std::filesystem::is_regular_file(path, ec)) {
        return {false, {}, "not a readable file: " + path.string()};
    }
    if (size > max_bytes) {
        return {false, {},
                "file is " + std::to_string(size) + " bytes; limit is " + std::to_string(max_bytes)};
    }
    std::vector<std::byte> bytes;
    try {
        bytes = os::read_file(path);
    } catch (const std::exception&) {
        return {false, {}, "cannot read " + path.string()};
    }
    const std::size_t scan = std::min(bytes.size(), std::size_t{8192});
    for (std::size_t i = 0; i < scan; ++i) {
        if (bytes[i] == std::byte{0}) return {false, {}, "binary file: " + path.string()};
    }
    return {true, std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size()), {}};
}

bool write_text_file(const std::filesystem::path& path, std::string_view text, std::string& error) {
    std::error_code ec;
    const std::filesystem::path parent = path.parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);
    if (!std::filesystem::is_directory(parent, ec)) {
        error = "cannot create directory for " + path.string();
        return false;
    }
    std::FILE* fp = os::open_file_write(path);
    if (fp == nullptr) {
        error = "cannot open " + path.string() + " for writing";
        return false;
    }
    const bool wrote = std::fwrite(text.data(), 1, text.size(), fp) == text.size();
    if (wrote) {
        try {
            os::sync_file(fp, path);
        } catch (const std::exception&) {
            std::fclose(fp);
            error = "fsync failed for " + path.string();
            return false;
        }
    }
    std::fclose(fp);
    if (!wrote) {
        error = "write failed for " + path.string();
        return false;
    }
    return true;
}

ToolOutcome tool_list_dir(const ToolPaths& paths, const Json& args) {
    const std::string* path_arg = arg_string(args, "path");
    const std::string requested = path_arg != nullptr ? *path_arg : std::string{"."};
    const auto dir = resolve_tool_path(paths, requested, false);
    if (!dir) return fail("path is outside the workspace or invalid: " + requested);
    std::error_code ec;
    if (!std::filesystem::is_directory(*dir, ec)) return fail("not a directory: " + requested);

    std::vector<std::string> lines;
    bool overflowed = false;
    try {
        for (const auto& entry : std::filesystem::directory_iterator(*dir)) {
            if (lines.size() >= k_max_list_entries) {
                overflowed = true;
                break;
            }
            std::error_code entry_ec;
            const bool is_dir = entry.is_directory(entry_ec);
            if (is_dir) {
                lines.push_back(entry.path().filename().string() + "/");
            } else {
                const auto size = entry.is_regular_file(entry_ec) ? entry.file_size(entry_ec) : 0;
                lines.push_back(entry.path().filename().string() + "  " + human_bytes(size));
            }
        }
    } catch (const std::filesystem::filesystem_error&) {
        return fail("cannot list directory: " + requested);
    }
    std::sort(lines.begin(), lines.end());
    if (overflowed) lines.push_back("[showing first " + std::to_string(k_max_list_entries) + " entries]");
    if (lines.empty()) return {true, "(empty directory)"};
    std::string out;
    for (const std::string& line : lines) {
        if (!out.empty()) out += "\n";
        out += line;
    }
    return {true, out};
}

ToolOutcome tool_read_file(const ToolPaths& paths, const Json& args) {
    const std::string* path_arg = arg_string(args, "path");
    if (path_arg == nullptr) return fail("missing required argument 'path'");
    const auto file = resolve_tool_path(paths, *path_arg, false);
    if (!file) return fail("path is outside the workspace or invalid: " + *path_arg);
    const auto offset = arg_int(args, "offset", 1, 100000000, 1);
    if (!offset) return fail("'offset' must be an integer >= 1");
    const auto limit = arg_int(args, "limit", 1, k_read_line_max, k_read_line_default);
    if (!limit) return fail("'limit' must be an integer in [1, 5000]");

    const FileRead read = read_text_file(*file, k_max_read_file_bytes);
    if (!read.ok) return fail(read.error);

    std::vector<std::string_view> lines;
    std::string_view text{read.text};
    std::size_t begin = 0;
    while (true) {
        const std::size_t nl = text.find('\n', begin);
        if (nl == std::string_view::npos) {
            lines.push_back(text.substr(begin));
            break;
        }
        lines.push_back(text.substr(begin, nl - begin));
        begin = nl + 1;
        if (begin >= text.size()) break;
    }

    const std::size_t start = static_cast<std::size_t>(*offset - 1);
    if (start >= lines.size()) {
        return fail("offset " + std::to_string(*offset) + " is past the end of the file (" +
                    std::to_string(lines.size()) + " lines)");
    }
    const std::size_t end = std::min(lines.size(), start + static_cast<std::size_t>(*limit));

    std::string window;
    for (std::size_t i = start; i < end; ++i) {
        if (!window.empty()) window += '\n';
        window += lines[i];
    }
    if (window.size() > k_read_output_bytes) {
        window = window.substr(0, k_read_output_bytes) + "\n[line window truncated]";
    }
    if (start > 0 || end < lines.size()) {
        window += "\n[showing lines " + std::to_string(*offset) + "-" + std::to_string(end) +
                  " of " + std::to_string(lines.size()) + "]";
    }
    return {true, window};
}

ToolOutcome tool_write_file(const ToolPaths& paths, const Json& args) {
    const std::string* path_arg = arg_string(args, "path");
    const std::string* content = arg_string(args, "content");
    if (path_arg == nullptr) return fail("missing required argument 'path'");
    if (content == nullptr) return fail("missing required argument 'content'");
    if (content->size() > k_max_write_bytes) {
        return fail("content is " + std::to_string(content->size()) + " bytes; limit is " +
                    std::to_string(k_max_write_bytes));
    }
    const auto file = resolve_tool_path(paths, *path_arg, true);
    if (!file) return fail("path is outside the workspace or invalid: " + *path_arg);
    std::string error;
    if (!write_text_file(*file, *content, error)) return fail(error);
    return {true, "wrote " + std::to_string(content->size()) + " bytes to " + *path_arg};
}

ToolOutcome tool_edit_file(const ToolPaths& paths, const Json& args) {
    const std::string* path_arg = arg_string(args, "path");
    const std::string* old_string = arg_string(args, "old_string");
    const std::string* new_string = arg_string(args, "new_string");
    if (path_arg == nullptr) return fail("missing required argument 'path'");
    if (old_string == nullptr || old_string->empty()) return fail("missing required argument 'old_string'");
    if (new_string == nullptr) return fail("missing required argument 'new_string'");
    if (old_string->size() > k_max_edit_string_bytes || new_string->size() > k_max_edit_string_bytes) {
        return fail("old_string/new_string exceed the " + std::to_string(k_max_edit_string_bytes) +
                    " byte limit");
    }
    const auto file = resolve_tool_path(paths, *path_arg, true);
    if (!file) return fail("path is outside the workspace or invalid: " + *path_arg);
    const FileRead read = read_text_file(*file, k_max_read_file_bytes);
    if (!read.ok) return fail(read.error);

    std::size_t matches = 0;
    std::size_t pos = 0;
    while ((pos = read.text.find(*old_string, pos)) != std::string::npos) {
        ++matches;
        pos += old_string->size();
    }
    if (matches == 0) return fail("old_string not found in " + *path_arg);
    if (matches > 1) {
        return fail("old_string matches " + std::to_string(matches) +
                    " times in " + *path_arg + "; include surrounding context to disambiguate");
    }
    std::string edited = read.text;
    const std::size_t at = edited.find(*old_string);
    edited.replace(at, old_string->size(), *new_string);
    std::string error;
    if (!write_text_file(*file, edited, error)) return fail(error);
    return {true, "edited " + *path_arg + " (1 replacement)"};
}

// 1-based file line where an edit's old_string begins, so the client can number
// diff hunks with real file line numbers. Returns 0 when it can't be determined.
int edit_old_start_line(const AgentOptions& options, const Json& arguments) {
    const std::string* path_arg = arg_string(arguments, "path");
    const std::string* old_string = arg_string(arguments, "old_string");
    if (path_arg == nullptr || old_string == nullptr || old_string->empty()) return 0;
    const ToolPaths paths = make_tool_paths(options);
    if (paths.write_roots.empty()) return 0;
    const auto file = resolve_tool_path(paths, *path_arg, true);
    if (!file) return 0;
    const FileRead read = read_text_file(*file, k_max_read_file_bytes);
    if (!read.ok) return 0;
    const std::size_t at = read.text.find(*old_string);
    if (at == std::string::npos) return 0;
    int line = 1;
    for (std::size_t i = 0; i < at; ++i)
        if (read.text[i] == '\n') ++line;
    return line;
}

#ifndef _WIN32
namespace {
std::string shell_single_quote(std::string_view s) {
    std::string out;
    out += '\'';
    for (const char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += '\'';
    return out;
}
}  // namespace

ToolOutcome run_bash(const std::string& command, const std::filesystem::path& cwd, int timeout_s) {
    int pipe_fd[2] = {-1, -1};
    if (::pipe(pipe_fd) != 0) return fail("pipe() failed");

    // posix_spawn starts the child vfork-style: no fork() page-table copy and no
    // CUDA fork-handler cost (fork() took seconds in this process), and the child
    // never runs user code in the shared address space — it execs immediately.
    // POSIX_SPAWN_SETSID makes the child its own process-group leader, so the
    // timeout path below can kill the whole tree with kill(-pid).
    const std::string script = "cd " + shell_single_quote(cwd.string()) +
                               " 2>/dev/null || exit 127\n" + command;
    char* const argv[] = {const_cast<char*>("sh"), const_cast<char*>("-c"),
                          const_cast<char*>(script.c_str()), nullptr};
    posix_spawn_file_actions_t file_actions;
    posix_spawnattr_t attrs;
    ::posix_spawn_file_actions_init(&file_actions);
    ::posix_spawn_file_actions_adddup2(&file_actions, pipe_fd[1], STDOUT_FILENO);
    ::posix_spawn_file_actions_adddup2(&file_actions, pipe_fd[1], STDERR_FILENO);
    ::posix_spawn_file_actions_addclose(&file_actions, pipe_fd[0]);
    ::posix_spawn_file_actions_addclose(&file_actions, pipe_fd[1]);
    sigset_t unblock_all;
    ::sigemptyset(&unblock_all);
    ::posix_spawnattr_init(&attrs);
    ::posix_spawnattr_setflags(&attrs, POSIX_SPAWN_SETSID | POSIX_SPAWN_SETSIGMASK);
    ::posix_spawnattr_setsigmask(&attrs, &unblock_all);
    pid_t pid = -1;
    const int spawn_err = ::posix_spawn(&pid, "/bin/sh", &file_actions, &attrs, argv, nullptr);
    ::posix_spawnattr_destroy(&attrs);
    ::posix_spawn_file_actions_destroy(&file_actions);
    ::close(pipe_fd[1]);
    if (spawn_err != 0) {
        ::close(pipe_fd[0]);
        return fail("spawn failed");
    }

    std::string out;
    bool truncated = false;
    bool timed_out = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_s);
    char buf[4096];
    for (;;) {
        const auto remaining_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now())
                .count();
        if (remaining_ms <= 0) {
            timed_out = true;
            ::kill(pid, SIGKILL);
            (void)::kill(-pid, SIGKILL);  // process group (pgid == pid after setsid)
            break;
        }
        pollfd pfd{pipe_fd[0], POLLIN, 0};
        const int ready = ::poll(&pfd, 1, static_cast<int>(std::min<long long>(remaining_ms, 250)));
        if (ready > 0 && (pfd.revents & (POLLIN | POLLERR | POLLHUP))) {
            const ssize_t n = ::read(pipe_fd[0], buf, sizeof(buf));
            if (n > 0) {
                const std::size_t take = std::min<std::size_t>(
                    static_cast<std::size_t>(n), k_bash_output_bytes - out.size());
                out.append(buf, take);
                if (take < static_cast<std::size_t>(n)) truncated = true;
            } else if (n == 0) {
                break;
            } else if (errno != EINTR) {
                break;
            }
        }
    }
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    ::close(pipe_fd[0]);

    if (timed_out) return fail("timed out after " + std::to_string(timeout_s) + "s");
    if (truncated) out += "\n[output truncated]";
    if (WIFEXITED(status)) {
        const int code = WEXITSTATUS(status);
        if (code != 0) {
            return fail("exit code " + std::to_string(code) + (out.empty() ? "" : "\n" + out));
        }
        return ToolOutcome{true, out.empty() ? "(no output)" : out};
    }
    return fail("killed by signal " + std::to_string(WIFSIGNALED(status) ? WTERMSIG(status) : 0));
}
#else
ToolOutcome run_bash(const std::string&, const std::filesystem::path&, int) {
    return fail("the bash tool requires a POSIX shell and is unavailable on this build");
}
#endif

ToolOutcome tool_bash(const ToolPaths& paths, const Json& args, int timeout_s) {
    const std::string* command = arg_string(args, "command");
    if (command == nullptr || command->empty()) return fail("missing required argument 'command'");
    if (command->size() > k_max_edit_string_bytes) return fail("command exceeds the length limit");
    return run_bash(*command,
                    paths.write_roots.empty() ? std::filesystem::path{} : paths.write_roots.front(),
                    timeout_s);
}

Json function_schema(std::string_view name, std::string_view description, Json parameters) {
    return Json{{"type", "function"},
                {"function",
                 Json{{"name", name}, {"description", description}, {"parameters", std::move(parameters)}}}};
}

Json string_property(std::string_view description) {
    return Json{{"type", "string"}, {"description", description}};
}

// ── Web tools: fetch a page or search the web ──────────────────────────────
// This build's httplib has no TLS, so both tools shell out to curl (which
// does) through run_bash's spawn/timeout/capture path. URLs are passed through
// shell_single_quote so a crafted URL cannot inject shell commands.

constexpr const char* k_web_agent =
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36";
constexpr int k_web_timeout_s = 25;
constexpr std::size_t k_web_max_chars = 40u * 1024u;

std::string url_encode(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        const bool safe = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                          (c >= '0' && c <= '9') || c == '-' || c == '_' ||
                          c == '.' || c == '-' || c == '~';
        if (safe) {
            out += static_cast<char>(c);
        } else {
            static const char* hex = "0123456789ABCDEF";
            out += '%';
            out += hex[c >> 4];
            out += hex[c & 15];
        }
    }
    return out;
}

// Percent-decode; used to recover real URLs from DuckDuckGo /l/?uddg= links.
std::string url_decode(std::string_view sv) {
    auto hv = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    std::string out;
    out.reserve(sv.size());
    for (std::size_t i = 0; i < sv.size(); ++i) {
        if (sv[i] == '%' && i + 2 < sv.size()) {
            const int hi = hv(sv[i + 1]), lo = hv(sv[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out += static_cast<char>(hi * 16 + lo);
                i += 2;
                continue;
            }
        }
        out += (sv[i] == '+') ? ' ' : sv[i];
    }
    return out;
}

std::size_t ci_find(const std::string& h, const std::string& needle, std::size_t from) {
    if (needle.empty() || from > h.size()) return std::string::npos;
    for (std::size_t i = from; i + needle.size() <= h.size(); ++i) {
        bool ok = true;
        for (std::size_t k = 0; ok && k < needle.size(); ++k) {
            char a = h[i + k], b = needle[k];
            if (a >= 'A' && a <= 'Z') a = static_cast<char>(a + 32);
            if (b >= 'A' && b <= 'Z') b = static_cast<char>(b + 32);
            if (a != b) ok = false;
        }
        if (ok) return i;
    }
    return std::string::npos;
}

// Reduce HTML to readable text: drop script/style/comment blocks, newline at
// block boundaries, strip remaining tags, decode common entities, collapse runs.
std::string html_to_text(const std::string& html) {
    std::string s = html;
    for (const char* tag : {"script", "style", "noscript", "head", "svg"}) {
        const std::string open = std::string("<") + tag;
        const std::string close = std::string("</") + tag + ">";
        for (;;) {
            const std::size_t o = ci_find(s, open, 0);
            if (o == std::string::npos) break;
            const std::size_t c = ci_find(s, close, o);
            if (c == std::string::npos) {
                s.erase(o);
                break;
            }
            s.erase(o, c + close.size() - o);
        }
    }
    for (;;) {
        const std::size_t o = s.find("<!--");
        if (o == std::string::npos) break;
        const std::size_t c = s.find("-->", o + 4);
        if (c == std::string::npos) {
            s.erase(o);
            break;
        }
        s.erase(o, c + 3 - o);
    }
    for (const char* brk : {"<br>", "<br/>", "<br />", "</p>", "</p>", "</div>", "<li>", "</li>",
                            "<tr>", "</tr>", "<h1>", "</h1>", "<h2>", "</h2>", "<h3>", "</h3>",
                            "<h3>", "</h3>", "<h4>", "</h4>", "<h5>", "</h5>", "<h6>", "</h6>"}) {
        std::size_t pos = 0;
        while ((pos = ci_find(s, brk, pos)) != std::string::npos) {
            s.replace(pos, std::string(brk).size(), "\n");
            pos += 1;
        }
    }
    {  // strip remaining tags
        std::string out;
        out.reserve(s.size());
        for (std::size_t i = 0; i < s.size();) {
            if (s[i] == '<') {
                const std::size_t e = s.find('>', i);
                i = (e == std::string::npos) ? s.size() : e + 1;
                continue;
            }
            out += s[i++];
        }
        s = std::move(out);
    }
    {  // decode common entities
        std::string out;
        out.reserve(s.size());
        for (std::size_t i = 0; i < s.size();) {
            if (s[i] == '&') {
                const std::size_t e = s.find(';', i);
                if (e != std::string::npos && e - i <= 10) {
                    const std::string ent = s.substr(i + 1, e - i - 1);
                    const char* repl = nullptr;
                    if (ent == "amp") repl = "&";
                    else if (ent == "lt") repl = "<";
                    else if (ent == "gt") repl = ">";
                    else if (ent == "quot") repl = "\"";
                    else if (ent == "apos" || ent == "#39") repl = "'";
                    else if (ent == "nbsp") repl = " ";
                    if (repl) {
                        out += repl;
                        i = e + 1;
                        continue;
                    }
                }
            }
            out += s[i++];
        }
        s = std::move(out);
    }
    {  // collapse whitespace
        std::string out;
        out.reserve(s.size());
        int nl = 0;
        for (char c : s) {
            if (c == '\n') {
                if (++nl <= 2) out += '\n';
            } else if (c == ' ' || c == '\t' || c == '\r' || c == '\f') {
                if (!out.empty() && out.back() != ' ' && out.back() != '\n') out += ' ';
            } else {
                out += c;
                nl = 0;
            }
        }
        while (!out.empty() && (out.front() == ' ' || out.front() == '\n')) out.erase(out.begin());
        s = std::move(out);
    }
    return s;
}

ToolOutcome tool_web_fetch(const Json& args) {
    const std::string* url = arg_string(args, "url");
    if (!url || url->empty()) return fail("web_fetch requires a 'url'");
    if (url->rfind("http://", 0) != 0 && url->rfind("https://", 0) != 0)
        return fail("web_fetch url must start with http:// or https://");
    const std::string cmd = std::string("curl -sSL --max-time ") + std::to_string(k_web_timeout_s) +
                            " -A " + shell_single_quote(k_web_agent) + " " + shell_single_quote(*url);
    ToolOutcome r = run_bash(cmd, std::filesystem::path("/"), k_web_timeout_s + 2);
    if (!r.ok) return r;
    std::string text = html_to_text(r.output);
    if (text.size() > k_web_max_chars) text = text.substr(0, k_web_max_chars) + "\n[truncated]";
    if (text.empty()) text = "(empty response)";
    return ToolOutcome{true, std::move(text)};
}

// Extract the real target URL from a DuckDuckGo redirect (/l/?uddg=<enc>&...).
std::string ddg_target(const std::string& href) {
    const std::size_t u = href.find("uddg=");
    if (u == std::string::npos) return href;
    std::size_t s = u + 5;
    std::size_t e = href.find('&', s);
    if (e == std::string::npos) e = href.size();
    std::string enc = href.substr(s, e - s);
    std::string dec = url_decode(enc);
    return dec.empty() ? href : dec;
}

ToolOutcome tool_web_search(const Json& args) {
    const std::string* q = arg_string(args, "query");
    if (!q || q->empty()) return fail("web_search requires a 'query'");
    const std::string url = "https://html.duckduckgo.com/html/?q=" + url_encode(*q);
    const std::string cmd = std::string("curl -sSL --max-time ") + std::to_string(k_web_timeout_s) +
                            " -A " + shell_single_quote(k_web_agent) + " " + shell_single_quote(url);
    ToolOutcome r = run_bash(cmd, std::filesystem::path("/"), k_web_timeout_s + 2);
    if (!r.ok) return fail("web search failed: " + r.output);
    // Parse result blocks: <a ... class="result__a" href="...">title</a> and a
    // nearby snippet. Best-effort; fall back to page text if nothing matches.
    std::string out = "Web search results for: " + *q + "\n\n";
    std::size_t pos = 0;
    int n = 0;
    const std::string marker = "result__a";
    while (n < 8 && (pos = ci_find(r.output, marker, pos)) != std::string::npos) {
        // enclosing <a ...> tag
        const std::size_t tag_open = r.output.rfind("<a", pos);
        const std::size_t tag_close = r.output.find('>', pos);
        if (tag_open == std::string::npos || tag_close == std::string::npos) break;
        const std::string tag = r.output.substr(tag_open, tag_close - tag_open + 1);
        const std::size_t href_pos = tag.find("href=\"");
        std::string href, title;
        if (href_pos != std::string::npos) {
            const std::size_t h0 = href_pos + 6;
            const std::size_t h1 = tag.find('"', h0);
            if (h1 != std::string::npos) href = ddg_target(tag.substr(h0, h1 - h0));
        }
        const std::size_t t0 = tag_close + 1;
        const std::size_t t1 = r.output.find("</a>", t0);
        if (t1 != std::string::npos) title = html_to_text(r.output.substr(t0, t1 - t0));
        if (!href.empty() || !title.empty()) {
            ++n;
            out += std::to_string(n) + ". " + title + "\n   " + href + "\n";
        }
        pos = tag_close + 1;
    }
    if (n == 0) {
        std::string text = html_to_text(r.output);
        if (text.size() > k_web_max_chars) text = text.substr(0, k_web_max_chars);
        return ToolOutcome{true, "No parsed results; raw page text:\n" + text};
    }
    out += "\nUse web_fetch on a result URL to read the full page.";
    return ToolOutcome{true, out};
}

}  // namespace

Json agent_tool_schemas(bool include_bash, bool read_only, bool allow_task) {
    Json tools = Json::array();
    tools.push_back(function_schema(
        "read_file", "Read a UTF-8 text file from the workspace. Returns a line window of the file.",
        Json{{"type", "object"},
             {"properties",
              Json{{"path", string_property("File path relative to the workspace, or absolute inside it.")},
                   {"offset", Json{{"type", "integer"},
                                   {"description", "First line to read (1-based, default 1)."}}},
                   {"limit", Json{{"type", "integer"},
                                  {"description", "Maximum lines to return (default 2000, max 5000)."}}}}},
             {"required", Json::array({"path"})},
             {"additionalProperties", false}}));
    if (!read_only) {
    tools.push_back(function_schema(
        "write_file", "Create or overwrite a file in the workspace with the given content.",
        Json{{"type", "object"},
             {"properties",
              Json{{"path", string_property("File path relative to the workspace, or absolute inside it.")},
                   {"content", string_property("Full file content.")}}},
             {"required", Json::array({"path", "content"})},
             {"additionalProperties", false}}));
    tools.push_back(function_schema(
        "edit_file",
        "Replace an exact string in a workspace file. old_string must match exactly once.",
        Json{{"type", "object"},
             {"properties",
              Json{{"path", string_property("File path relative to the workspace, or absolute inside it.")},
                   {"old_string", string_property("Exact text to replace; include surrounding context.")},
                   {"new_string", string_property("Replacement text.")}}},
             {"required", Json::array({"path", "old_string", "new_string"})},
             {"additionalProperties", false}}));
    }
    tools.push_back(function_schema(
        "list_dir", "List directory entries. Omit path for the workspace root.",
        Json{{"type", "object"},
             {"properties",
              Json{{"path", string_property("Directory relative to the workspace, or absolute inside it.")}}},
             {"additionalProperties", false}}));
    tools.push_back(function_schema(
        "set_workspace",
        "Change the active workspace root to another directory. Call this when the user asks to "
        "switch workspaces; it takes effect immediately and persists for the rest of the run.",
        Json{{"type", "object"},
             {"properties",
              Json{{"path", string_property("Directory to switch to; '~' expands to the home directory.")}}},
             {"required", Json::array({"path"})},
             {"additionalProperties", false}}));
    tools.push_back(function_schema(
        "web_fetch",
        "Fetch a URL over HTTP(S) and return its readable text content. Use for research: "
        "read an article, doc, or page the user names or that you found via web_search.",
        Json{{"type", "object"},
             {"properties",
              Json{{"url", string_property("Absolute http(s) URL to fetch.")}}},
              {"required", Json::array({"url"})},
              {"additionalProperties", false}}));
    tools.push_back(function_schema(
        "web_search",
        "Search the web and return a ranked list of result titles, URLs, and snippets. "
        "Use it to find sources for a research question, then web_fetch the promising ones.",
        Json{{"type", "object"},
             {"properties",
              Json{{"query", string_property("Search query.")}}},
              {"required", Json::array({"query"})},
              {"additionalProperties", false}}));
    if (include_bash && !read_only) {
        tools.push_back(function_schema(
            "bash",
            "Run a shell command with the workspace as the working directory; stdout and stderr are merged.",
            Json{{"type", "object"},
                 {"properties",
                  Json{{"command", string_property("Shell command to run.")}}},
                 {"required", Json::array({"command"})},
                 {"additionalProperties", false}}));
    }
    if (allow_task) {
        tools.push_back(function_schema(
            "task",
            "Spawn a subagent to work on one self-contained task. The subagent runs with a fresh "
            "context and its own tool budget; it cannot see this conversation and cannot talk to "
            "the user. Include everything it needs (paths, constraints, expected output) in the "
            "prompt; its final report comes back as this tool's result.",
            Json{{"type", "object"},
                 {"properties",
                  Json{{"description", string_property("Short label for the subagent (3-5 words).")},
                       {"prompt",
                        string_property("The complete task for the subagent; it must be self-contained.")}}},
                 {"required", Json::array({"description", "prompt"})},
                 {"additionalProperties", false}}));
    }
    return tools;
}

ToolOutcome agent_execute_tool(std::string_view name, const Json& arguments,
                               const AgentOptions& options) {
    if (options.read_only && (name == "write_file" || name == "edit_file" || name == "bash"))
        return fail("read-only (plan) mode: this tool is disabled");
    const ToolPaths paths = make_tool_paths(options);
    if (paths.write_roots.empty()) return fail("agent workspace is unavailable");
    if (name == "list_dir") return tool_list_dir(paths, arguments);
    if (name == "read_file") return tool_read_file(paths, arguments);
    if (name == "write_file") return tool_write_file(paths, arguments);
    if (name == "edit_file") return tool_edit_file(paths, arguments);
    if (name == "bash") {
        if (!options.bash) return fail("the bash tool is disabled on this server");
        return tool_bash(paths, arguments, options.bash_timeout_s);
    }
    if (name == "web_fetch") return tool_web_fetch(arguments);
    if (name == "web_search") return tool_web_search(arguments);
    return fail("unknown tool '" + std::string(name) + "'");
}

namespace {

AgentSkill parse_skill_file(const std::filesystem::path& file) {
    AgentSkill skill;
    skill.file = file;
    skill.name = file.parent_path().filename().string();
    std::string text;
    try {
        text = os::read_text(file);
    } catch (const std::exception&) {
        return skill;
    }
    std::istringstream in(text);
    std::string line;
    if (!std::getline(in, line) || parse::trim_ascii(line) != "---") return skill;
    while (std::getline(in, line)) {
        const std::string_view trimmed = parse::trim_ascii(line);
        if (trimmed == "---") break;
        const auto colon = trimmed.find(':');
        if (colon == std::string::npos) continue;
        const std::string key(parse::trim_ascii(trimmed.substr(0, colon)));
        const std::string value(parse::trim_ascii(trimmed.substr(colon + 1)));
        if (key == "name") skill.name = value;
        else if (key == "description") skill.description = value;
    }
    return skill;
}

}  // namespace

std::vector<AgentSkill> load_agent_skills(const AgentOptions& options) {
    std::vector<AgentSkill> skills;
    for (const auto& dir : options.skill_dirs) {
        std::error_code ec;
        std::filesystem::directory_iterator it(dir, ec), end;
        for (; it != end; it.increment(ec)) {
            if (ec) break;
            std::error_code entry_ec;
            if (!it->is_directory(entry_ec)) continue;
            const auto skill_file = it->path() / "SKILL.md";
            if (!std::filesystem::is_regular_file(skill_file, entry_ec)) continue;
            skills.push_back(parse_skill_file(skill_file));
        }
    }
    return skills;
}

std::string_view agent_platform() {
#if defined(_WIN32)
#  if defined(_M_ARM64)
    return "Windows ARM64";
#else
    return "Windows x64";
#endif
#elif defined(__APPLE__)
    return "macOS";
#elif defined(__linux__)
#  if defined(__aarch64__)
    return "Linux ARM64";
#else
    return "Linux x64";
#endif
#else
    return "unknown platform";
#endif
}

std::string make_agent_session_name() {
    static thread_local std::mt19937_64 rng{std::random_device{}() ^
                                            (static_cast<std::uint64_t>(std::random_device{}()) << 32)};
    char buf[24];
    std::snprintf(buf, sizeof(buf), "sophia-%06llx",
                  static_cast<unsigned long long>(rng() & 0xFFFFFFu));
    return buf;
}

std::string agent_system_prompt(const AgentOptions& options, std::string_view model_id,
                                const std::vector<AgentSkill>& skills) {
    std::string prompt =
        "You are Sophia agent, the coding agent built into seppia serve, a local LLM inference engine.\n";
    {
        // Preferred identity: "Sophia Agent-<workspace-dir>-s<N>" (client-supplied session
        // ordinal). Falls back to the legacy random session name when no ordinal is given.
        std::string identity;
        if (options.session_num > 0 && !options.workspace.empty())
            identity = "Sophia Agent-" + options.workspace.filename().string() + "-s" +
                       std::to_string(options.session_num) + options.session_tag;
        else if (!options.session_name.empty())
            identity = "Sophia agent " + options.session_name;
        if (!identity.empty())
            prompt += "Identify yourself as \"" + identity +
                      "\" when communicating with other agents.\n";
    }
    prompt += "You run inside a native agent harness: the tool calls you emit are executed server-side, and\n"
              "their results are fed back to you automatically, turn after turn, until you answer without tools.\n"
              "\n" +
        std::string(options.read_only
                        ? "Mode: PLAN (read-only). Investigate the codebase, answer questions, and propose "
                          "a plan; the write and shell tools are disabled, so you cannot modify anything.\n"
                        : "Mode: BUILD (read-write). You may inspect, create, and modify files and run "
                          "shell commands.\n") +
            "\n"
            "Environment:\n" +
              "- Workspace (your current working directory): " +
        options.workspace.string() +
        "\n  Relative paths resolve here, and `pwd` in bash reports this directory.\n";
    for (const auto& root : options.extra_roots) {
        prompt += "- Additional workspace root (file tools may read and write it): " + root.string() + "\n";
    }
    prompt += "- Platform: ";
    prompt += agent_platform();
    prompt += "\n- Model: ";
    prompt += model_id;
    prompt += options.read_only
                  ? "\n- Tools: list_dir, read_file, set_workspace, web_search, web_fetch "
                    "(PLAN mode: read-only — write_file, edit_file, and bash are unavailable)"
                  : "\n- Tools: list_dir, read_file, write_file, edit_file, set_workspace, web_search, "
                    "web_fetch";
    if (options.bash && !options.read_only) prompt += ", bash";
    if (options.subagent_depth > 0) prompt += ", task";
    prompt += "\n- File tools are confined to the workspace roots listed above; skill files listed below are also readable.\n"
              "- Turn budget for this task: at most ";
    prompt += std::to_string(options.max_turns);
    prompt += " model calls.\n"
              "\n"
              "Rules:\n"
              "- Answer questions about your environment from the block above; verify with tools when it matters.\n"
              "- If the user asks to change your workspace, call set_workspace with the requested directory; it takes effect immediately and later file tools use it.\n";
    if (options.subagent_depth > 0) {
        prompt += "- For self-contained work, call task to spawn a subagent: it runs in a fresh context with its own tool budget and reports back as the tool result. Its prompt must carry everything it needs — it cannot see this conversation or ask the user anything.\n";
    }
    if (options.read_only) {
        prompt += "- PLAN mode is read-only: gather context and answer; when the user wants changes, "
                  "describe them as a plan instead of attempting them.\n";
    } else {
        prompt += "- Inspect before editing: list_dir and read_file first, then make the smallest safe change.\n"
                  "- Prefer edit_file for targeted changes; use write_file only for new files or full rewrites.\n";
    }
    prompt += "- You have internet access: for research or anything about current/live events, use web_search to find sources and web_fetch to read pages. Never claim you cannot access the internet.\n";
    if (options.bash && !options.read_only) {
        prompt += "- Use bash for builds, tests, and other shell work; it runs inside the workspace.\n";
    }
    prompt += "- As you work, narrate meaningful progress in your visible text: state assumptions, "
              "surface discoveries, tradeoffs, or blockers as they happen, in one or two "
              "sentences. Do not narrate routine reads, searches, or edits.\n"
              "- Keep changes consistent with the existing code style.\n"
              "- When the task is done, reply with a short summary of what you did. "
              "Do not call tools in the final reply.\n";
    if (!skills.empty()) {
        prompt += "\nSkills — read the listed file before applying the skill:\n";
        for (const AgentSkill& skill : skills) {
            prompt += "- " + skill.name + ": " + skill.description + " (" + skill.file.string() + ")\n";
        }
    }
    return prompt;
}

namespace {

std::string head_text(std::string_view text, std::size_t cap) {
    if (text.size() <= cap) return std::string(text);
    std::string out{text.substr(0, cap)};
    out += "\n[truncated]";
    return out;
}

// Tags one agent run's SSE events. A top-level run (depth 0) speaks the plain
// protocol (turn/delta/tool_call/tool_result/workspace_changed); a subagent
// run (depth > 0) speaks the same protocol as sub_* events keyed by the
// parent's task tool-call id, and run-scoped events (start/done/
// workspace_changed) stay with the parent's stream only.
class AgentEvents {
  public:
    AgentEvents(SseTransport& transport, int depth, std::string call_id)
        : transport_(transport), depth_(depth), call_id_(std::move(call_id)) {}

    SseTransport& transport() { return transport_; }

    void turn(int turn) {
        if (depth_ == 0) {
            transport_.event("turn", Json{{"turn", turn}});
        } else {
            transport_.event("sub_turn", Json{{"id", call_id_}, {"turn", turn}});
        }
    }

    void delta(const std::string& reasoning, const std::string& content) {
        if (depth_ == 0) {
            Json payload;
            if (!reasoning.empty()) payload["reasoning"] = reasoning;
            if (!content.empty()) payload["content"] = content;
            if (!payload.empty()) transport_.event("delta", payload);
            return;
        }
        if (!reasoning.empty()) {
            transport_.event("sub_delta",
                              Json{{"id", call_id_}, {"kind", "reasoning"}, {"text", reasoning}});
        }
        if (!content.empty()) {
            transport_.event("sub_delta",
                              Json{{"id", call_id_}, {"kind", "content"}, {"text", content}});
        }
    }

    void tool_call(const Json& payload) { emit_tagged("tool_call", "sub_tool_call", payload); }

    void tool_result(const Json& payload) { emit_tagged("tool_result", "sub_tool_result", payload); }

    void workspace_changed(const std::string& workspace) {
        // A child's workspace moves stay private: the parent's stream (and the
        // client's workspace banner) must not follow a subagent's set_workspace.
        if (depth_ == 0) transport_.event("workspace_changed", Json{{"workspace", workspace}});
    }

  private:
    void emit_tagged(const char* top_level, const char* sub, const Json& payload) {
        if (depth_ == 0) {
            transport_.event(top_level, payload);
            return;
        }
        Json tagged = payload;
        tagged["id"] = call_id_;
        transport_.event(sub, tagged);
    }

    SseTransport& transport_;
    int depth_;
    std::string call_id_;
};

struct TurnEngines {
    const text::ChatFormat& fmt;
    Scheduler& scheduler;
    int max_model_len;
    const Sampling& sampling_defaults;
    const ImageOptions& image_options;
    bool structured_outputs;
};

struct TurnOutcome {
    text::Completion completion;
    std::optional<std::string> failure;
    bool timed_out = false;
};

TurnOutcome run_turn(TurnEngines& engines, const Json& chat_body, AgentEvents& events,
                     int& call_counter, std::shared_ptr<Job>& out_job, Clock::time_point deadline) {
    ChatRequest parsed;
    try {
        const ParseOptions opts{.structured_outputs = engines.structured_outputs, .check_room = true};
        parsed = parse_request(chat_body, engines.fmt, engines.max_model_len, engines.sampling_defaults,
                               engines.image_options, opts);
    } catch (const BadRequest& e) {
        return TurnOutcome{.failure = e.what()};
    } catch (const text::ChatError& e) {
        return TurnOutcome{.failure = e.what()};
    }

    text::StreamOptions stream_opts;
    stream_opts.accumulate = true;
    stream_opts.tools = std::move(parsed.tools);
    stream_opts.id_factory = [&call_counter] { return "call_" + std::to_string(call_counter++); };
    text::StreamParser parser = engines.fmt.parser(parsed.prefill_ids, std::move(stream_opts));

    auto job = std::make_shared<Job>(std::move(parsed.prompt_ids), parsed.max_new_tokens,
                                     parsed.sampling, std::move(parsed.images),
                                     parsed.checkpoint_split);
    out_job = job;
    if (!engines.scheduler.submit(job)) {
        return TurnOutcome{.failure = "server busy: request queue is full"};
    }

    const PumpResult pumped = pump_job(
        job, parser, [&events] { return events.transport().poll(); },
        [&events](std::vector<text::Delta>& deltas) {
            for (const text::Delta& delta : text::merge_deltas(deltas))
                events.delta(delta.reasoning_content, delta.content);
        },
        deadline);
    if (pumped.timed_out) return TurnOutcome{.failure = pumped.failure, .timed_out = true};
    if (pumped.failure.has_value()) return TurnOutcome{.failure = *pumped.failure};
    return TurnOutcome{.completion = parser.result()};
}

Json assistant_tool_call_message(const text::Completion& result) {
    Json calls = Json::array();
    for (const text::ToolCall& call : result.tool_calls) {
        Json arguments = Json::parse(call.arguments, nullptr, false);
        if (!arguments.is_object()) arguments = Json::object();
        calls.push_back(Json{{"id", call.id},
                             {"type", "function"},
                             {"function", {{"name", call.name}, {"arguments", std::move(arguments)}}}});
    }
    Json message{{"role", "assistant"}};
    if (!result.content.empty()) message["content"] = result.content;
    message["tool_calls"] = std::move(calls);
    return message;
}

void compact_tool_results(Json& messages) {
    std::unordered_map<std::string, std::string> call_names;
    std::size_t tool_count = 0;
    for (const Json& message : messages) {
        if (message.contains("tool_calls")) {
            for (const Json& call : message["tool_calls"]) {
                call_names[call["id"].get<std::string>()] =
                    call["function"]["name"].get<std::string>();
            }
        }
        if (message["role"] == "tool") ++tool_count;
    }
    if (tool_count <= k_verbatim_tool_results) return;
    const std::size_t collapse_through = tool_count - k_verbatim_tool_results;
    std::size_t seen = 0;
    for (Json& message : messages) {
        if (message["role"] != "tool") continue;
        if (++seen > collapse_through) return;
        const std::string content = message.value("content", std::string());
        if (content.starts_with(k_tool_stub_prefix)) continue;
        const auto named = call_names.find(message.value("tool_call_id", std::string()));
        message["content"] = std::string(k_tool_stub_prefix) +
                             (named == call_names.end() ? std::string("?") : named->second) +
                             ", " + std::to_string(content.size()) + " bytes]";
    }
}

struct AgentLoopOutcome {
    std::string status;  // complete | max_turns | timeout | error
    int turns = 0;
    std::string content;  // final answer (complete|max_turns) or error message
};

struct AgentLoopContext {
    TurnEngines* engines;
    Scheduler* scheduler;
    AgentEvents* events;
    std::shared_ptr<Json> messages;
    const Json* tools;
    AgentOptions options;  // per-run copy; set_workspace mutates it
    std::string_view model_id;
    int max_turns = 0;
    std::string effort;
    Clock::time_point deadline{};
    std::shared_ptr<Job>& current_job;  // cancellation slot shared across nesting levels
    int depth = 0;
    int& call_counter;
};

AgentLoopOutcome run_agent_turn_loop(AgentLoopContext& ctx);

std::string subagent_system_prompt(const AgentOptions& options, std::string_view model_id,
                                   std::string_view description, int turn_budget) {
    std::string prompt = "You are a subagent spawned by the Sophia agent to complete one task";
    if (!description.empty()) {
        prompt += " (";
        prompt += description;
        prompt += ")";
    }
    prompt +=
        ".\nYou run in a fresh context: you cannot see the parent conversation, and the user "
        "cannot see you. Your final message is a report back to the parent agent, not to a "
        "human, so make it self-contained.\n"
        "\nEnvironment:\n"
        "- Workspace: " +
        options.workspace.string() + "\n- Mode: " +
        std::string(options.read_only ? "PLAN (read-only)" : "BUILD (read-write)") +
        "\n- Model: ";
    prompt += model_id;
    prompt += "\n- Turn budget for this task: at most " + std::to_string(turn_budget) +
              " model calls.\n"
              "\nWork autonomously: you cannot ask the user questions; when something is "
              "ambiguous, make a reasonable assumption and state it in your report. Use the "
              "tools you are given, then finish with a concise report of what you did and found.\n";
    return prompt;
}

ToolOutcome run_task_tool(AgentLoopContext& ctx, const std::string& call_id, const Json& arguments,
                          int turns_used) {
    const std::string* prompt = arg_string(arguments, "prompt");
    if (prompt == nullptr || prompt->empty()) return fail("missing required argument 'prompt'");
    if (ctx.depth + 1 > ctx.options.subagent_depth) return fail("subagent depth limit reached");
    std::string description;
    if (const std::string* d = arg_string(arguments, "description")) description = *d;

    const int child_turns =
        std::max(1, std::min(ctx.options.subagent_turns, ctx.max_turns - turns_used));
    AgentEvents child_events(ctx.events->transport(), ctx.depth + 1, call_id);
    ctx.events->transport().event(
        "sub_start", Json{{"id", call_id}, {"description", description}, {"prompt", *prompt}});

    Json messages = Json::array();
    messages.push_back(Json{{"role", "system"},
                            {"content", subagent_system_prompt(ctx.options, ctx.model_id,
                                                               description, child_turns)}});
    messages.push_back(Json{{"role", "user"}, {"content", *prompt}});
    auto child_messages = std::make_shared<Json>(std::move(messages));
    const Json child_tools =
        agent_tool_schemas(ctx.options.bash, ctx.options.read_only,
                           ctx.depth + 1 < ctx.options.subagent_depth);

    AgentLoopContext child{.engines = ctx.engines,
                           .scheduler = ctx.scheduler,
                           .events = &child_events,
                           .messages = std::move(child_messages),
                           .tools = &child_tools,
                           .options = ctx.options,
                           .model_id = ctx.model_id,
                           .max_turns = child_turns,
                           .effort = ctx.effort,
                           .deadline = ctx.deadline,
                           .current_job = ctx.current_job,
                           .depth = ctx.depth + 1,
                           .call_counter = ctx.call_counter};
    const AgentLoopOutcome outcome = run_agent_turn_loop(child);
    const bool ok = outcome.status == "complete";
    child_events.transport().event(
        "sub_done", Json{{"id", call_id}, {"ok", ok}, {"status", outcome.status}, {"turns", outcome.turns}});
    if (ok && !outcome.content.empty()) return ToolOutcome{true, outcome.content};
    if (ok) return ToolOutcome{false, "subagent completed without a report"};
    return fail("subagent " + outcome.status +
                (outcome.content.empty() ? std::string() : ": " + outcome.content));
}

AgentLoopOutcome run_agent_turn_loop(AgentLoopContext& ctx) {
    std::size_t tool_result_bytes = 0;
    int turns_used = 0;
    for (int turn = 1; turn <= ctx.max_turns; ++turn) {
        if (Clock::now() >= ctx.deadline) {
            ctx.scheduler->withdraw(ctx.current_job);
            log::emit("agent", "turns=" + std::to_string(turns_used) + " status=timeout");
            return AgentLoopOutcome{"timeout", turns_used, ""};
        }
        turns_used = turn;
        compact_tool_results(*ctx.messages);
        ctx.events->turn(turn);
        Json chat_body = Json{{"messages", *ctx.messages},
                              {"tools", *ctx.tools},
                              {"stream", false},
                              {"max_completion_tokens", k_turn_token_cap}};
        if (!ctx.effort.empty()) chat_body["reasoning_effort"] = ctx.effort;
        const TurnOutcome outcome =
            run_turn(*ctx.engines, chat_body, *ctx.events, ctx.call_counter, ctx.current_job,
                     ctx.deadline);
        if (outcome.timed_out) {
            log::emit("agent", "turns=" + std::to_string(turn) + " status=timeout");
            return AgentLoopOutcome{"timeout", turn, ""};
        }
        if (outcome.failure.has_value()) return AgentLoopOutcome{"error", turn - 1, *outcome.failure};
        const text::Completion& result = outcome.completion;
        if (result.tool_calls.empty()) {
            log::emit("agent", "turns=" + std::to_string(turn) + " status=complete");
            return AgentLoopOutcome{"complete", turn, result.content};
        }
        ctx.messages->push_back(assistant_tool_call_message(result));
        for (std::size_t i = 0; i < result.tool_calls.size(); ++i) {
            const text::ToolCall& call = result.tool_calls[i];
            Json arguments = Json::parse(call.arguments, nullptr, false);
            // For edit_file, include the edit's starting line so the client
            // can render the diff with real file line numbers.
            Json tool_call_event = Json{{"name", call.name}, {"arguments", call.arguments}};
            if (call.name == "edit_file") {
                const int start_line = edit_old_start_line(ctx.options, arguments);
                if (start_line > 0) tool_call_event["start_line"] = start_line;
            }
            ctx.events->tool_call(tool_call_event);
            ToolOutcome tool;
            if (!arguments.is_object()) {
                tool = fail("tool arguments are not a JSON object");
            } else if (call.name == "set_workspace") {
                const std::string* ws_path = arg_string(arguments, "path");
                std::optional<std::filesystem::path> target =
                    ws_path ? resolve_agent_workspace(*ws_path) : std::nullopt;
                if (!target) {
                    tool = fail(ws_path ? "workspace is not a readable directory: " + *ws_path
                                        : "missing required argument 'path'");
                } else {
                    ctx.options.workspace = *target;
                    tool = ToolOutcome{true, "workspace set to " + target->string()};
                    ctx.events->workspace_changed(target->string());
                }
            } else if (call.name == "task") {
                tool = run_task_tool(ctx, call.id, arguments, turns_used);
            } else {
                tool = agent_execute_tool(call.name, arguments, ctx.options);
            }
            log::emit("agent",
                      "tool=" + call.name + " ok=" + (tool.ok ? "1" : "0") +
                          " out_bytes=" + std::to_string(tool.output.size()));
            ctx.events->tool_result(
                Json{{"name", call.name},
                     {"ok", tool.ok},
                     {"output", head_text(tool.output, k_event_output_bytes)}});
            std::string tool_content;
            if (tool_result_bytes >= k_total_tool_result_bytes) {
                tool_content = "[omitted: cumulative tool-output budget exhausted]";
            } else {
                tool_content = head_text(tool.output,
                                         std::min(k_tool_result_bytes,
                                                  k_total_tool_result_bytes - tool_result_bytes));
                tool_result_bytes += tool_content.size();
            }
            ctx.messages->push_back(Json{{"role", "tool"},
                                         {"tool_call_id", call.id},
                                         {"content", tool_content}});
        }
    }
    // Turn budget exhausted with no final answer: run one more tool-less turn
    // so the user gets a written response instead of an empty stream (the
    // client renders that as "(no response)").
    std::string final_content;
    {
        Json summary = Json{{"messages", *ctx.messages},
                            {"tools", Json::array()},
                            {"stream", false},
                            {"max_completion_tokens", k_turn_token_cap}};
        summary["messages"].push_back(
            Json{{"role", "user"},
                 {"content",
                  "You have reached the tool-call limit. Do not call any more tools; "
                  "give your final answer to the user now from what you have found."}});
        if (!ctx.effort.empty()) summary["reasoning_effort"] = ctx.effort;
        const TurnOutcome so = run_turn(*ctx.engines, summary, *ctx.events, ctx.call_counter,
                                         ctx.current_job, ctx.deadline);
        if (!so.timed_out && !so.failure.has_value()) final_content = so.completion.content;
    }
    log::emit("agent", "turns=" + std::to_string(turns_used) + " status=max_turns");
    return AgentLoopOutcome{"max_turns", ctx.max_turns, final_content};
}

}  // namespace

void ChatService::handle_agent(const httplib::Request& req, httplib::Response& res) {
    if (!agent_.enabled) {
        send_json(res, 503, error_body(503, "agent mode is disabled; start seppia serve with --agent DIR"));
        return;
    }
    Json body;
    if (!parse_json_body(req, res, ApiProtocol::chat_completions, body)) return;

    const std::string* task = str_at(body, "task");
    if (task == nullptr || task->empty()) {
        send_json(res, 400, error_body(400, "'task' must be a non-empty string"));
        return;
    }
    int max_turns = agent_.max_turns;
    const auto turns_it = body.find("max_turns");
    if (turns_it != body.end() && !turns_it->is_null()) {
        if (!turns_it->is_number_integer()) {
            send_json(res, 400, error_body(400, "'max_turns' must be an integer"));
            return;
        }
        max_turns = static_cast<int>(std::clamp(turns_it->get<long long>(), 1LL, 256LL));
    }
    long long timeout_s = k_agent_timeout_default_s;
    const auto timeout_it = body.find("timeout_s");
    if (timeout_it != body.end() && !timeout_it->is_null()) {
        if (!timeout_it->is_number_integer()) {
            send_json(res, 400, error_body(400, "'timeout_s' must be an integer"));
            return;
        }
        timeout_s = std::clamp(timeout_it->get<long long>(), 1LL, k_agent_timeout_max_s);
    }
    std::string effort;
    if (const std::string* e = str_at(body, "effort")) effort = *e;

    std::vector<Json> history;
    if (const auto hist_it = body.find("history"); hist_it != body.end() && !hist_it->is_null()) {
        if (!hist_it->is_array()) {
            send_json(res, 400, error_body(400, "'history' must be a list"));
            return;
        }
        std::size_t history_chars = 0;
        for (const Json& message : *hist_it) {
            const std::string* role = str_at(message, "role");
            const std::string* content = str_at(message, "content");
            if (role == nullptr || content == nullptr || (*role != "user" && *role != "assistant")) {
                send_json(res, 400,
                          error_body(400, "'history' entries must be {role: user|assistant, content: string}"));
                return;
            }
            history.push_back(Json{{"role", *role}, {"content", *content}});
            history_chars += content->size();
        }
        while (history_chars > k_agent_history_max_chars && history.size() > 1) {
            history_chars -= history.front()["content"].get_ref<const std::string&>().size();
            history.erase(history.begin());
        }
    }

    // optional image attachments: base64 data URIs riding with the task
    std::vector<std::string> images;
    if (const auto im = body.find("images"); im != body.end() && im->is_array())
        for (const Json& v : *im)
            if (v.is_string()) images.push_back(v.get<std::string>());

    AgentOptions run_options = agent_;
    if (const std::string* ws = str_at(body, "workspace")) {
        const auto resolved = resolve_agent_workspace(*ws);
        if (!resolved) {
            send_json(res, 400, error_body(400, "'workspace' is not a readable directory: " + *ws));
            return;
        }
        run_options.workspace = *resolved;
    }
    const auto session_it = body.find("session");
    if (session_it != body.end() && !session_it->is_null() && session_it->is_number_integer())
        run_options.session_num = static_cast<int>(std::max(0LL, session_it->get<long long>()));
    if (const std::string* tag = str_at(body, "session_tag")) run_options.session_tag = *tag;
    if (const auto ro = body.find("read_only"); ro != body.end() && ro->is_boolean())
        run_options.read_only = ro->get<bool>();

    Json messages = Json::array();
    const std::vector<AgentSkill> skills = load_agent_skills(run_options);
    messages.push_back(
        Json{{"role", "system"}, {"content", agent_system_prompt(run_options, model_id_, skills)}});
    for (const Json& message : history) messages.push_back(message);
    if (images.empty()) {
        messages.push_back(Json{{"role", "user"}, {"content", *task}});
    } else {
        Json content = Json::array();
        content.push_back(Json{{"type", "text"}, {"text", *task}});
        for (const auto& uri : images)
            content.push_back(Json{{"type", "image_url"}, {"image_url", Json{{"url", uri}}}});
        messages.push_back(Json{{"role", "user"}, {"content", content}});
    }
    const Json tools =
        agent_tool_schemas(agent_.bash, run_options.read_only, run_options.subagent_depth > 0);
    auto run_messages = std::make_shared<Json>(std::move(messages));

    res.set_header("Cache-Control", "no-cache");
    auto started = std::make_shared<std::atomic<bool>>(false);
    res.set_chunked_content_provider(
        "text/event-stream",
        [this, run_messages, tools, max_turns, effort, timeout_s, run_options,
         started](std::size_t, httplib::DataSink& sink) mutable -> bool {
            if (started->exchange(true, std::memory_order_acq_rel)) {
                sink.done();
                return true;
            }
            std::atomic<bool> cancelled{false};
            SseTransport transport(sink, cancelled);
            std::shared_ptr<Job> current_job;
            try {
                Json tool_names = Json::array();
                for (const Json& tool : tools) tool_names.push_back(tool["function"]["name"]);
                Json roots = Json::array();
                roots.push_back(run_options.workspace.string());
                for (const auto& root : run_options.extra_roots) roots.push_back(root.string());
                transport.event("start",
                                Json{{"workspace", run_options.workspace.string()},
                                     {"roots", roots},
                                     {"max_turns", max_turns},
                                     {"bash", agent_.bash},
                                     {"read_only", run_options.read_only},
                                     {"tools", tool_names}});
                TurnEngines engines{fmt_, scheduler_, max_model_len_, sampling_defaults_,
                                    image_options_, structured_outputs_};
                AgentEvents events(transport, 0, std::string());
                int call_counter = 0;
                AgentLoopContext ctx{&engines,
                                     &scheduler_,
                                     &events,
                                     run_messages,
                                     &tools,
                                     run_options,
                                     model_id_,
                                     max_turns,
                                     effort,
                                     Clock::now() + std::chrono::seconds(timeout_s),
                                     current_job,
                                     0,
                                     call_counter};
                const AgentLoopOutcome outcome = run_agent_turn_loop(ctx);
                if (outcome.status == "error") {
                    transport.event("error", Json{{"message", outcome.content}});
                    transport.event("done", Json{{"status", "error"}, {"turns", outcome.turns}});
                } else if (outcome.status == "timeout") {
                    transport.event("done", Json{{"status", "timeout"}, {"turns", outcome.turns}});
                } else {
                    transport.event("done", Json{{"status", outcome.status},
                                                 {"turns", outcome.turns},
                                                 {"content", outcome.content}});
                }
                return true;
            } catch (const ClientDisconnected&) {
                scheduler_.withdraw(current_job);
                return false;
            } catch (const std::exception& e) {
                scheduler_.withdraw(current_job);
                log::error(std::string("agent run error: ") + e.what());
                try {
                    transport.event("error", Json{{"message", e.what()}});
                    transport.event("done", Json{{"status", "error"}, {"turns", 0}});
                } catch (const ClientDisconnected&) {
                }
                return true;
            }
        });
}

}  // namespace seppia::serve