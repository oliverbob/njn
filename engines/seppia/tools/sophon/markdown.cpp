#include "sophon/markdown.h"

#include "sophon/markdown.h"

#include <map>

#include "sophon/style.h"

namespace sophon {
namespace md {

std::string md_dim(const std::string& s) { return style::enabled() ? "\033[2m" + s + "\033[0m" : s; }
std::string md_bold(const std::string& s) { return style::enabled() ? "\033[1m" + s + "\033[0m" : s; }
std::string md_ital(const std::string& s) { return style::enabled() ? "\033[3m" + s + "\033[0m" : s; }
// opencode markdown theme: blockQuote + emphasis are yellow (#e5c07b)
std::string md_yellow(const std::string& s) { return style::enabled() ? "\033[38;2;229;192;123m" + s + "\033[0m" : s; }
std::string md_emph(const std::string& s) { return style::enabled() ? "\033[3;38;2;229;192;123m" + s + "\033[0m" : s; }
// opencode markdown theme (theme/assets/v2/opencode.json "markdown")
std::string md_heading(const std::string& s) { return style::enabled() ? "\033[1;38;2;157;124;216m" + s + "\033[0m" : s; }
std::string md_strong(const std::string& s) { return style::enabled() ? "\033[1;38;2;245;167;66m" + s + "\033[0m" : s; }
std::string md_code(const std::string& s) { return style::enabled() ? "\033[38;2;127;216;143m" + s + "\033[0m" : s; }
std::string md_bullet(const std::string& s) { return style::enabled() ? "\033[38;2;250;178;131m" + s + "\033[0m" : s; }
std::string md_enum(const std::string& s) { return style::enabled() ? "\033[38;2;86;182;194m" + s + "\033[0m" : s; }
std::string md_link(const std::string& s) { return style::enabled() ? "\033[38;2;86;182;194m" + s + "\033[0m" : s; }
// diff view: added lines green, removed red (opencode diff palette, sophia hues)
std::string md_diff_add(const std::string& s) { return style::enabled() ? "\033[38;2;127;216;143m" + s + "\033[0m" : s; }
std::string md_diff_del(const std::string& s) { return style::enabled() ? "\033[38;2;224;108;117m" + s + "\033[0m" : s; }
// full-width bands for diff-fence lines (opencode style): muted dark green for
// additions, dark maroon for removals — readable code on top, instant skimmability
std::string md_diff_add_bg() { return style::enabled() ? "\033[48;2;30;52;34m" : std::string(); }
std::string md_diff_del_bg() { return style::enabled() ? "\033[48;2;58;30;32m" : std::string(); }
// dark card the diff code view sits on (slightly lifted from the message bg so the
// block reads as a contained panel); add/del bands paint on top of it
std::string md_diff_box_bg() { return style::enabled() ? "\033[48;2;24;25;30m" : std::string(); }

namespace ltx {

inline const char* sup_ch(char c) {
    switch (c) {
        case '0': return "⁰"; case '1': return "¹"; case '2': return "²";
        case '3': return "³"; case '4': return "⁴"; case '5': return "⁵";
        case '6': return "⁶"; case '7': return "⁷"; case '8': return "⁸";
        case '9': return "⁹";
        case '+': return "⁺"; case '-': return "⁻"; case '=': return "⁼";
        case '(': return "⁽"; case ')': return "⁾";
        case 'n': return "ⁿ"; case 'i': return "ⁱ"; case 'x': return "ˣ";
        case 't': return "ᵗ"; case 'a': return "ᵃ"; case 'k': return "ᵏ";
        case 'm': return "ᵐ"; case 's': return "ˢ"; case 'p': return "ᵖ";
        default: return nullptr;
    }
}

inline const char* sub_ch(char c) {
    switch (c) {
        case '0': return "₀"; case '1': return "₁"; case '2': return "₂";
        case '3': return "₃"; case '4': return "₄"; case '5': return "₅";
        case '6': return "₆"; case '7': return "₇"; case '8': return "₈";
        case '9': return "₉";
        case '+': return "₊"; case '-': return "₋"; case '=': return "₌";
        case '(': return "₍"; case ')': return "₎";
        case 'a': return "ₐ"; case 'e': return "ₑ"; case 'o': return "ₒ";
        case 'x': return "ₓ"; case 'h': return "ₕ"; case 'k': return "ₖ";
        case 'l': return "ₗ"; case 'm': return "ₘ"; case 'n': return "ₙ";
        case 'p': return "ₚ"; case 's': return "ₛ"; case 't': return "ₜ";
        case 'i': return "ᵢ"; case 'j': return "ⱼ";
        default: return nullptr;
    }
}

inline const std::map<std::string, std::string>& symbols() {
    static const std::map<std::string, std::string> m = {
        // Greek (lowercase)
        {"alpha", "α"}, {"beta", "β"}, {"gamma", "γ"}, {"delta", "δ"},
        {"epsilon", "ε"}, {"varepsilon", "ε"}, {"varepsilon", "ε"}, {"zeta", "ζ"},
        {"eta", "η"}, {"theta", "θ"}, {"vartheta", "θ"}, {"vartheta", "ϑ"},
        {"iota", "ι"}, {"kappa", "κ"}, {"lambda", "λ"}, {"lamda", "λ"},
        {"mu", "μ"}, {"nu", "ν"}, {"xi", "ξ"}, {"xi", "ξ"}, {"rho", "ρ"},
        {"varrho", "ρ"}, {"sigma", "σ"}, {"sigma", "σ"}, {"varsigma", "ς"},
        {"tau", "τ"}, {"upsilon", "υ"}, {"phi", "φ"}, {"phi", "ϕ"},
        {"varphi", "φ"}, {"chi", "χ"}, {"chi", "χ"}, {"psi", "ψ"},
        {"omega", "ω"}, {"omega", "ω"},
        // Greek (uppercase)
        {"Gamma", "Γ"}, {"Delta", "Δ"}, {"Theta", "Θ"}, {"Theta", "Θ"},
        {"Lambda", "Λ"}, {"Lambda", "Λ"}, {"Xi", "Ξ"}, {"Pi", "Π"},
        {"Sigma", "Σ"}, {"Upsilon", "Υ"}, {"Upsilon", "Υ"}, {"Phi", "Φ"},
        {"Phi", "Φ"}, {"Psi", "Ψ"}, {"Omega", "Ω"},
        // Calculus / analysis operators
        {"int", "∫"}, {"int", "∫"}, {"iint", "∬"}, {"iint", "∬"},
        {"iiint", "∭"}, {"oint", "∮"}, {"sum", "∑"}, {"prod", "∏"},
        {"partial", "∂"}, {"nabla", "∇"}, {"infty", "∞"},
        // Relations & binary operators
        {"cdot", "⋅"}, {"times", "×"}, {"div", "÷"}, {"pm", "±"},
        {"mp", "∓"}, {"le", "≤"}, {"leq", "≤"}, {"ge", "≥"}, {"geq", "≥"},
        {"ne", "≠"}, {"neq", "≠"}, {"approx", "≈"}, {"equiv", "≡"},
        {"sim", "∼"}, {"simeq", "≃"}, {"propto", "∝"}, {"subset", "⊂"},
        {"subseteq", "⊆"}, {"supset", "⊃"}, {"supseteq", "⊇"},
        {"in", "∈"}, {"notin", "∉"}, {"cup", "∪"}, {"cap", "∩"},
        {"emptyset", "∅"}, {"varnothing", "∅"}, {"varnothing", "∅"},
        {"forall", "∀"}, {"exists", "∃"}, {"angle", "∠"}, {"perp", "⊥"},
        {"parallel", "∥"}, {"mid", "∣"}, {"vdash", "⊢"},
        // Arrows
        {"to", "→"}, {"rightarrow", "→"}, {"to", "→"}, {"leftarrow", "←"},
        {"gets", "←"}, {"Rightarrow", "⇒"}, {"Rightarrow", "⇒"},
        {"implies", "⇒"}, {"Leftarrow", "⇐"}, {"iff", "⇔"},
        {"Leftrightarrow", "⇔"}, {"leftrightarrow", "↔"},
        {"mapsto", "↦"}, {"uparrow", "↑"}, {"downarrow", "↓"},
        // Misc
        {"ldots", "…"}, {"dots", "…"}, {"dots", "…"}, {"cdots", "⋯"},
        {"vdots", "⋮"}, {"ddots", "⋱"}, {"prime", "′"}, {"deg", "°"},
        {"aleph", "ℵ"}, {"ell", "ℓ"}, {"hbar", "ℏ"}, {"Re", "ℜ"}, {"Im", "ℑ"},
    };
    return m;
}

inline bool simple_term(const std::string& x) {
    if (x.empty()) return false;
    for (char ch : x)
        if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z')))
            return false;
    return true;
}

std::string to_unicode(const std::string& s);

// Read a {…} group (or a single token) starting at p; advance p past it.
inline std::string read_group(const std::string& s, std::size_t& p) {
    const std::size_t n = s.size();
    if (p >= n) return "";
    if (s[p] != '{') { std::string g(1, s[p]); ++p; return g; }
    ++p;
    std::string g;
    int depth = 1;
    while (p < n) {
        const char c = s[p];
        if (c == '{') { ++depth; g += c; }
        else if (c == '}') { if (--depth == 0) { ++p; break; } g += c; }
        else g += c;
        ++p;
    }
    return g;
}

inline std::string sup_string(const std::string& g) {
    std::string out;
    for (char c : g) {
        const char* u = sup_ch(c);
        if (u) out += u;
        else out += c;
    }
    return out;
}

inline std::string to_unicode(const std::string& s) {
    std::string out;
    const std::size_t n = s.size();
    std::size_t i = 0;
    while (i < n) {
        const char c = s[i];
        if (c == '\\') {
            std::size_t j = i + 1;
            if (j < n && (s[j] == '\\' || s[j] == '{' || s[j] == '}' || s[j] == '%' ||
                          s[j] == '$' || s[j] == '#' || s[j] == '&')) {
                out += s[j];
                i = j + 1;
                continue;
            }
            std::string cmd;
            while (j < n && ((s[j] >= 'a' && s[j] <= 'z') || (s[j] >= 'A' && s[j] <= 'Z') ||
                             (s[j] >= '0' && s[j] <= '9')))
                cmd += s[j], ++j;
            if (cmd.empty()) {  // \, \; \, \  \! … spacing / punctuation
                if (j < n && (s[j] == ',' || s[j] == ';' || s[j] == ':' || s[j] == ' '))
                    out += ' ';
                i = (j < n) ? j + 1 : j;
                continue;
            }
            while (j < n && s[j] == ' ') ++j;
            if (cmd == "frac" || cmd == "frac" || cmd == "dfrac" || cmd == "tfrac") {
                const std::string num = to_unicode(read_group(s, j));
                const std::string den = to_unicode(read_group(s, j));
                if (simple_term(num) && simple_term(den)) out += num + "/" + den;
                else out += "(" + num + ")/(" + den + ")";
            } else if (cmd == "sqrt") {
                std::string root;
                if (j < n && s[j] == '[') {
                    ++j;
                    while (j < n && s[j] != ']') root += s[j++];
                    if (j < n) ++j;
                    out += sup_string(root);  // ⁿ√ …
                }
                const std::string rad = to_unicode(read_group(s, j));
                if (rad.size() == 1) out += "√" + rad;
                else out += "√(" + rad + ")";
            } else if (cmd == "text" || cmd == "text" || cmd == "mathrm" ||
                       cmd == "mathit" || cmd == "operatorname") {
                out += read_group(s, j);
            } else if (cmd == "left" || cmd == "right") {
                if (j < n && s[j] == '.') ++j;  // \left. / \right. → nothing
            } else if (cmd == "begin" || cmd == "end") {
                read_group(s, j);  // drop \begin{env} / \end{…}
            } else {
                const auto& tbl = symbols();
                auto it = tbl.find(cmd);
                out += (it != tbl.end()) ? it->second : cmd;  // unknown: drop backslash
            }
            i = j;
            continue;
        }
        if (c == '^' || c == '_') {
            const bool up = (c == '^');
            ++i;
            const std::string g = read_group(s, i);
            std::string conv;
            for (char ch : g) {
                const char* u = up ? sup_ch(ch) : sub_ch(ch);
                if (u) conv += u;
                else conv += ch;
            }
            out += conv;
            continue;
        }
        out += c;
        ++i;
    }
    return out;
}

}  // namespace ltx

// Render a LaTeX math span as Unicode, tinted so it reads as math.
std::string md_math(const std::string& latex) {
    const std::string u = ltx::to_unicode(latex);
    if (u.empty()) return u;
    return style::enabled() ? "\033[38;2;97;175;239m" + u + "\033[0m" : u;
}

std::string md_inline(const std::string& s) {
    std::string out;
    std::size_t i = 0;
    while (i < s.size()) {
        const char c = s[i];
        if (c == '`') {
            const std::size_t j = s.find('`', i + 1);
            if (j != std::string::npos) {
                out += md_code(s.substr(i + 1, j - i - 1));
                i = j + 1;
                continue;
            }
        } else if (c == '*' && i + 1 < s.size() && s[i + 1] == '*') {
            const std::size_t j = s.find("**", i + 2);
            if (j != std::string::npos) {
                out += md_strong(s.substr(i + 2, j - i - 2));
                i = j + 2;
                continue;
            }
        } else if (c == '*') {
            const std::size_t j = s.find('*', i + 1);
            if (j != std::string::npos) {
                out += md_emph(s.substr(i + 1, j - i - 1));
                i = j + 1;
                continue;
            }
        } else if (c == '[') {
            const std::size_t rb = s.find(']', i + 1);
            if (rb != std::string::npos && rb + 1 < s.size() && s[rb + 1] == '(') {
                const std::size_t lp = s.find(')', rb + 2);
                if (lp != std::string::npos) {
                    out += md_link(s.substr(i + 1, rb - i - 1));
                    i = lp + 1;
                    continue;
                }
            }
        } else if (c == '$') {
            // math: $$…$$ (display) or $…$ (inline) → Unicode
            if (i + 1 < s.size() && s[i + 1] == '$') {
                const std::size_t j = s.find("$$", i + 2);
                if (j != std::string::npos) {
                    out += md_math(s.substr(i + 2, j - i - 2));
                    i = j + 2;
                    continue;
                }
            } else {
                const std::size_t j = s.find('$', i + 1);
                if (j != std::string::npos) {
                    out += md_math(s.substr(i + 1, j - i - 1));
                    i = j + 1;
                    continue;
                }
            }
        } else if (c == '\\' && i + 1 < s.size() &&
                   (s[i + 1] == '(' || s[i + 1] == '[')) {
            // \(…\) or \[…\] math
            const char cl = (s[i + 1] == '(') ? ')' : ']';
            const std::size_t j = s.find(cl, i + 2);
            if (j != std::string::npos) {
                out += md_math(s.substr(i + 2, j - i - 2));
                i = j + 1;
                continue;
            }
        }
        out += c;
        ++i;
    }
    return out;
}

}  // namespace md
}  // namespace sophon
