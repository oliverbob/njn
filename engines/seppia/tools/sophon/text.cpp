#include "sophon/text.h"

#include "sophon/text.h"

#include <sstream>

namespace sophon {

std::string trim(std::string s) {
    const auto b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return {};
    const auto e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}


std::string fmt_commas(long v) {
    std::string s = std::to_string(v);
    for (int i = (int)s.size() - 3; i > 0; i -= 3) s.insert(s.begin() + i, ',');
    return s;
}

std::string fmt_short(long v) {
    if (v >= 1000000) {
        char b[32];
        snprintf(b, sizeof(b), "%.1fM", v / 1000000.0);
        return b;
    }
    if (v >= 1000) {
        char b[32];
        snprintf(b, sizeof(b), "%.1fK", v / 1000.0);
        return b;
    }
    return std::to_string(v);
}


std::size_t cells(const std::string& s, std::size_t upto) {
    std::size_t n = 0;
    for (std::size_t i = 0; i < upto && i < s.size(); ++i)
        if ((static_cast<unsigned char>(s[i]) & 0xC0) != 0x80) ++n;
    return n;
}

// visible width of a string that may contain ANSI escape sequences
std::size_t disp_width(const std::string& s) {
    std::size_t n = 0;
    for (std::size_t i = 0; i < s.size();) {
        if (s[i] == '\033' && i + 1 < s.size() && s[i + 1] == '[') {
            i += 2;
            while (i < s.size() && !(s[i] >= 0x40 && s[i] <= 0x7E)) ++i;
            if (i < s.size()) ++i;
            continue;
        }
        if ((static_cast<unsigned char>(s[i]) & 0xC0) != 0x80) ++n;
        ++i;
    }
    return n;
}

// truncate plain text to w display columns (1 col per UTF-8 lead byte, matching disp_width);
// ANSI escape sequences are copied through at zero column cost
std::string clip_cols(const std::string& s, std::size_t w) {
    std::string out;
    std::size_t cols = 0;
    for (std::size_t i = 0; i < s.size();) {
        if (s[i] == '\033' && i + 1 < s.size() && s[i + 1] == '[') {
            std::size_t j = i + 2;
            while (j < s.size() && !(s[j] >= 0x40 && s[j] <= 0x7E)) ++j;
            if (j < s.size()) ++j;
            out.append(s, i, j - i);
            i = j;
            continue;
        }
        const bool lead = ((static_cast<unsigned char>(s[i]) & 0xC0) != 0x80);
        if (lead && cols >= w) break;
        out += s[i];
        if (lead) ++cols;
        ++i;
    }
    return out;
}

// Composer paste chips: a pasted payload never lands in the input as raw text.
// Instead one control byte (1..31, skipping '\n'/'\r' — bytes the composer can
// never receive from the keyboard or a UTF-8 string) indexes the tab's paste
// store. The chip renders as a blue highlight ([Text · N lines]) and expands to
// the full payload on submit.
bool is_paste_marker(unsigned char u) { return u >= 1 && u <= 31 && u != 10 && u != 13; }
int paste_slot(unsigned char u) { return (int)u - (u > 9 ? 2 : 1); }
unsigned char paste_marker(int slot) { return (unsigned char)(slot < 9 ? slot + 1 : slot + 2); }


std::string paste_label(const std::string& text) {
    if (text.rfind("IMG:", 0) == 0) {  // clipboard image: IMG:<mime>:<base64>
        const std::size_t c = text.find(':', 4);
        if (c == std::string::npos) return "[Image]";
        const std::size_t bytes = (text.size() - c - 1) * 3 / 4;  // approx decoded size
        if (bytes >= 1024 * 1024)
            return "[Image · " + std::to_string(bytes / (1024 * 1024)) + " MB]";
        return "[Image · " + std::to_string((bytes + 1023) / 1024) + " KB]";
    }
    std::size_t lines = 1;
    for (char c : text) if (c == '\n') ++lines;
    return "[Text · " + std::to_string(lines) + (lines == 1 ? " line]" : " lines]");
}

std::string paste_chip(int slot, const std::vector<std::string>& pastes) {
    const std::string label =
        slot >= 0 && slot < (int)pastes.size() ? paste_label(pastes[slot]) : std::string("[Text]");
    // Highlight; the trailing reset is followed by re-applying the composer's
    // panel bg + text fg, else text after the chip falls back to the terminal's
    // default background (a different black than the panel). Images get red,
    // text gets blue.
    return std::string(slot >= 0 && slot < (int)pastes.size() &&
                               pastes[slot].rfind("IMG:", 0) == 0
                           ? C::green_bg
                           : C::blue_bg) +
           C::ink + label + C::reset + C::panel + C::text;
}

// Render literal "[image]" placeholders in green. Each match is consumed from
// the source string and the scan advances past it, so the inserted escape
// sequences are never rescanned (rescanning would loop forever).
std::string green_image_tags(const std::string& in) {
    std::string res;
    res.reserve(in.size());
    std::size_t pos = 0;
    while (true) {
        const std::size_t p = in.find("[image]", pos);
        if (p == std::string::npos) break;
        res += in.substr(pos, p - pos);
        // foreground-only restore (C::text) — a full reset would also clear the
        // row's panel background, leaving the following text on the terminal's
        // darker default background
        res += std::string(C::green) + "[image]" + C::text;
        pos = p + 7;
    }
    res += in.substr(pos);
    return res;
}

std::string chips_display(const std::string& s, const std::vector<std::string>& pastes) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        const unsigned char u = (unsigned char)c;
        if (is_paste_marker(u)) out += paste_chip(paste_slot(u), pastes);
        else out += c;
    }
    // literal "[image]" placeholders (e.g. after an editor round-trip or history
    // recall) render green, same as in sent messages
    return green_image_tags(out);
}

std::string expand_pastes(const std::string& s, const std::vector<std::string>& pastes) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        const unsigned char u = (unsigned char)c;
        if (is_paste_marker(u)) {
            const int slot = paste_slot(u);
            if (slot >= 0 && slot < (int)pastes.size()) {
                const std::string& p = pastes[slot];
                // image payloads expand to a placeholder; the data rides along
                // separately (see submit) as a multimodal content part
                out += p.rfind("IMG:", 0) == 0 ? std::string("[image]") : p;
            }
        } else out += c;
    }
    return out;
}

// horizontal rule of n U+2500 box-drawing characters

std::string hline(int n) {
    std::string s;
    if (n <= 0) return s;
    s.reserve((size_t)n * 3);
    for (int i = 0; i < n; ++i) s += "─";
    return s;
}


std::string strip_md(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    std::size_t i = 0;
    while (i < in.size()) {
        if (in[i] == '*' && i + 1 < in.size() && in[i + 1] == '*') { i += 2; continue; }
        if (in[i] == '`') { ++i; continue; }
        if (out.empty() && in[i] == '#') {
            while (i < in.size() && in[i] == '#') ++i;
            while (i < in.size() && in[i] == ' ') ++i;
            continue;
        }
        out += in[i++];
    }
    return out;
}


std::vector<std::string> wrap_ansi(const std::string& s, int width) {
    std::vector<std::string> out;
    if (width < 1) width = 1;
    std::string line;
    int col = 0;
    std::size_t i = 0;
    while (i < s.size()) {
        if (s[i] == ' ') {
            if (!line.empty() && line.back() != ' ') {
                line += ' ';
                ++col;
            }
            while (i < s.size() && s[i] == ' ') ++i;
            continue;
        }
        std::size_t start = i;
        int word_w = 0;
        while (i < s.size() && s[i] != ' ') {
            if (s[i] == '\033') {
                std::size_t j = i;
                if (j + 1 < s.size() && s[j + 1] == '[') {
                    j += 2;
                    while (j < s.size() && !(s[j] >= 0x40 && s[j] <= 0x7E)) ++j;
                    if (j < s.size()) ++j;
                } else {
                    ++j;
                }
                i = j;
            } else {
                word_w += ((static_cast<unsigned char>(s[i]) & 0xC0) != 0x80) ? 1 : 0;
                ++i;
            }
        }
        std::string word = s.substr(start, i - start);
        if (col > 0 && col + word_w > width) {
            while (!line.empty() && line.back() == ' ') {
                line.pop_back();
                --col;
            }
            out.push_back(line);
            line.clear();
            col = 0;
        }
        line += word;
        col += word_w;
    }
    if (!line.empty()) out.push_back(line);
    if (out.empty()) out.push_back(std::string());
    return out;
}

// Markdown horizontal rule: 3+ of the same -, *, or _ character (spaces allowed).

std::vector<std::string> wrap(const std::string& s, int width) {
    std::vector<std::string> lines;
    std::istringstream is(s);
    std::string word;
    std::string cur;
    auto flush = [&]() {
        if (!cur.empty()) lines.push_back(cur);
        cur.clear();
    };
    while (is >> word) {
        if ((int)(cur.size() + (cur.empty() ? 0 : 1) + word.size()) > width && !cur.empty()) flush();
        if (!cur.empty()) cur += " ";
        cur += word;
        while ((int)cur.size() > width) {
            lines.push_back(cur.substr(0, width));
            cur = cur.substr(width);
        }
    }
    flush();
    if (lines.empty()) lines.push_back("");
    return lines;
}

ComposerWrap wrap_composer(const std::string& input, std::size_t caret,
                           const std::vector<std::string>& pastes, int width) {
    ComposerWrap w;
    std::vector<std::string> segs;
    std::string cur;
    int cur_w = 0, cl = -1, cc = 0;
    std::size_t i = 0;
    while (i < input.size()) {
        const unsigned char u = (unsigned char)input[i];
        if (u == '\n') {
            if ((int)i == (int)caret) { cl = (int)segs.size(); cc = cur_w; }
            segs.push_back(cur); cur.clear(); cur_w = 0; ++i; continue;
        }
        int uw = 1;
        std::size_t ulen = 1;
        if (is_paste_marker(u)) {
            uw = (int)disp_width(paste_chip(paste_slot(u), pastes));
        } else if ((u & 0xC0) == 0x80) {
            ++i; continue;  // stray UTF-8 continuation byte
        } else if (u >= 0xF0) ulen = 4;
        else if (u >= 0xE0) ulen = 3;
        else if (u >= 0xC0) ulen = 2;
        if (cur_w + uw > width && !cur.empty()) { segs.push_back(cur); cur.clear(); cur_w = 0; }
        if ((int)i == (int)caret) { cl = (int)segs.size(); cc = cur_w; }
        cur.append(input, i, ulen);
        cur_w += uw;
        i += ulen;
    }
    segs.push_back(cur);
    if (cl < 0) { cl = (int)segs.size() - 1; cc = cur_w; }  // caret at end of input
    w.caret_line = cl;
    w.caret_col = cc;
    for (const auto& s : segs) w.lines.push_back(chips_display(s, pastes));
    return w;
}


}  // namespace sophon
