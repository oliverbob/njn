#pragma once
// Markdown rendering: inline styling, LaTeX→Unicode math, and the incremental
// streaming renderer. All color depends on sophon::style.

#include <cstddef>
#include <string>

namespace sophon {
namespace md {

// Inline style helpers (opencode markdown theme). Each is a no-op when colors
// are disabled.
std::string md_dim(const std::string& s);
std::string md_bold(const std::string& s);
std::string md_ital(const std::string& s);
std::string md_yellow(const std::string& s);
std::string md_emph(const std::string& s);
std::string md_heading(const std::string& s);
std::string md_strong(const std::string& s);
std::string md_code(const std::string& s);
std::string md_bullet(const std::string& s);
std::string md_enum(const std::string& s);
std::string md_link(const std::string& s);
std::string md_diff_add(const std::string& s);
std::string md_diff_del(const std::string& s);
std::string md_diff_add_bg();
std::string md_diff_del_bg();
std::string md_diff_box_bg();

// LaTeX → Unicode (terminal math).
namespace ltx {
std::string to_unicode(const std::string& s);
}  // namespace ltx
std::string md_math(const std::string& latex);

// Render one line of inline markdown (emphasis, code, links, math, images).
std::string md_inline(const std::string& s);

// Incremental line-oriented markdown renderer for streaming output: buffers the
// current line, applies block styling (headings, quotes, fences) on flush.
struct MdStream {
    bool fence = false;
    std::string buf;
    void feed(const std::string& piece, std::string& out) {
        for (const char c : piece) {
            if (c == '\n') flush(out);
            else buf += c;
        }
    }
    void flush(std::string& out) {
        if (buf.empty()) return;
        if (buf.rfind("```", 0) == 0) {
            fence = !fence;
            out += md_dim(buf) + "\n";
        } else if (fence) {
            out += md_dim(buf) + "\n";
        } else if (buf[0] == '#') {
            std::size_t h = 0;
            while (h < buf.size() && buf[h] == '#' && h < 6) ++h;
            while (h < buf.size() && buf[h] == ' ') ++h;
            out += md_heading(buf.substr(h)) + "\n";
        } else if (buf.rfind("> ", 0) == 0) {
            out += md_yellow(buf) + "\n";
        } else {
            out += md_inline(buf) + "\n";
        }
        buf.clear();
    }
    void finish(std::string& out) {
        if (!buf.empty()) {
            out += md_inline(buf) + "\n";
            buf.clear();
        }
    }
};

}  // namespace md
}  // namespace sophon