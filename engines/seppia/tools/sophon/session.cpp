#include "sophon/session.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <system_error>

namespace sophon::session {

std::string session_title(const std::string& raw) {
    std::string t;
    for (char ch : raw) {
        const unsigned char b = static_cast<unsigned char>(ch);
        const bool sp = b == ' ' || b == '\t' || b == '\n' || b == '\r' || b == '\v' || b == '\f';
        if (sp) {
            if (!t.empty() && t.back() != ' ') t += ' ';
        } else {
            t += ch;
        }
    }
    while (!t.empty() && t.back() == ' ') t.pop_back();
    std::size_t chars = 0;
    for (char c : t)
        if ((static_cast<unsigned char>(c) & 0xC0) != 0x80) ++chars;
    if (chars > 40) {
        std::size_t cut = t.rfind(' ', 38);
        if (cut != std::string::npos && cut >= 16) {
            t = t.substr(0, cut);
        } else {
            std::size_t n = 38;
            while (n > 0 && ((static_cast<unsigned char>(t[n]) & 0xC0) == 0x80)) --n;
            t = t.substr(0, n);
        }
        t += "…";
    }
    return t;
}

std::string home_dir() {
    const char* h = std::getenv("HOME");
    return h ? h : ".";
}

// Session storage dir; SOPHIA_SESSIONS_DIR overrides it (used by tests to isolate).
std::string sessions_dir() {
    const char* d = std::getenv("SOPHIA_SESSIONS_DIR");
    if (d && *d) return d;
    return home_dir() + "/.local/share/sophia-code/sessions";
}

constexpr std::size_t k_mention_cap = 64 * 1024;
constexpr std::size_t k_add_file_cap = 8 * 1024;
constexpr std::size_t k_add_total_cap = 256 * 1024;
constexpr std::size_t k_add_entries_cap = 400;

std::string read_capped(const std::string& path, std::size_t cap) {
    std::ifstream f(path, std::ios::binary);
    std::string out;
    char buf[8192];
    std::size_t n = 0;
    while (out.size() < cap && (n = f.readsome(buf, sizeof(buf))) > 0) out.append(buf, n);
    return out;
}

std::string expand_mentions(const std::string& input,
                            std::vector<std::string>* missing) {
    std::string out = input;
    std::istringstream is(input);
    std::string tok;
    while (is >> tok) {
        if (tok.size() < 2 || tok[0] != '@') continue;
        std::string p = tok.substr(1);
        if (p == "~" || p.rfind("~/", 0) == 0) {
            const char* h = std::getenv("HOME");
            if (h) p = std::string(h) + p.substr(1);
        }
        std::error_code ec;
        // retry with trailing sentence punctuation stripped so "see @a.cpp." still
        // resolves to "@a.cpp"
        if (!std::filesystem::exists(p, ec)) {
            std::string q = p;
            const std::string k_punct = ".,:;!?)]}\"'";
            while (!q.empty() && k_punct.find(q.back()) != std::string::npos) q.pop_back();
            if (!q.empty() && std::filesystem::exists(q, ec)) p = q;
        }
        if (std::filesystem::is_directory(p, ec)) {
            std::string block = "\n\n<" + p + ">\n```\n";
            int entries = 0;
            try {
                for (const auto& e : std::filesystem::directory_iterator(p, ec)) {
                    if (++entries > 200) {
                        block += "...[truncated]\n";
                        break;
                    }
                    block += e.path().filename().string() + (e.is_directory() ? "/" : "") + "\n";
                }
            } catch (...) {
            }
            out += block + "```\n";
            continue;
        }
        if (!std::filesystem::exists(p, ec)) {
            if (missing) missing->push_back(tok);
            else fprintf(stderr, "sophia: @mention not found: %s\n", p.c_str());
            continue;
        }
        out += "\n\n<" + p + ">\n```\n" + read_capped(p, k_mention_cap) + "```\n";
    }
    return out;
}

void add_path(const std::string& path, std::string& block, std::size_t& total, int depth) {
    if (total >= k_add_total_cap || depth > 6) return;
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) {
        block += "## " + path + "\n";
        int entries = 0;
        try {
            for (const auto& e : std::filesystem::directory_iterator(path, ec)) {
                if (++entries > (int)k_add_entries_cap) {
                    block += "...[truncated]\n";
                    break;
                }
                add_path(e.path().string(), block, total, depth + 1);
            }
        } catch (...) {
        }
        return;
    }
    if (!std::filesystem::exists(path, ec)) return;
    const std::string content = read_capped(path, k_add_file_cap);
    block += "<" + path + ">\n```\n" + content + "```\n";
    total += content.size();
}

std::string latest_session() {
    std::string picked;
    std::filesystem::file_time_type best{};
    bool have = false;
    std::error_code ec;
    for (const auto& e :
         std::filesystem::directory_iterator(sessions_dir(), ec)) {
        if (e.path().extension() != ".json") continue;
        const auto t = e.last_write_time(ec);
        if (ec) continue;
        if (!have || t > best) {
            have = true;
            best = t;
            picked = e.path().string();
        }
    }
    return picked;
}

}  // namespace sophon::session
