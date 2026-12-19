#include "sophon/codehl.h"

#include "sophon/style.h"

namespace sophon {

namespace codehl {

inline bool lang_hashes_comments(const std::string& lang) {
    static const char* const kHash[] = {"python", "python", "py",  "python3", "py3", "ruby",
                                        "rb",     "sh",      "shell", "bash",  "zsh", "fish",
                                        "yaml",   "yml",     "toml", "perl",   "R",   "r",
                                        "makefile", "make", "dockerfile", "dockerfile", "elixir",
                                        "ex",     "exs",     "julia", "nim",   "npm", "npm"};
    for (const char* l : kHash)
        if (lang == l) return true;
    return false;
}

inline bool is_keyword(const std::string& w) {
    static const char* const kKw[] = {
        "if",   "else",   "elif",   "then",   "return", "for",    "while",  "do",
        "break", "continue", "switch", "case", "default", "goto",  "class",  "struct",
        "enum", "typedef", "union", "const",  "static", "void",   "bool",   "boolean",
        "int",  "float",  "double", "char",   "long",   "short",  "unsigned", "signed",
        "sizeof", "new",  "delete", "this",   "super",  "public", "private", "protected",
        "virtual", "override", "final", "abstract", "template", "namespace", "using",
        "import", "export", "def",  "lambda", "None",   "True",   "False",  "true",
        "false", "nil",   "null",   "optional", "function", "fn",  "func",   "var",
        "let",  "mut",    "ref",    "async",  "await",  "yield",  "try",    "catch",
        "except", "throw", "throws", "finally", "raise", "match", "impl",   "trait",
        "pub",  "crate",  "mod",    "defer",  "go",     "chan",   "interface", "package",
        "require", "module", "typeof", "instanceof", "operator", "friend", "explicit",
        "mutable", "auto", "inline", "extern", "register", "volatile", "sealed"};
    for (const char* k : kKw)
        if (w == k) return true;
    return false;
}

}  // namespace codehl

inline bool hl_id_start(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}
inline bool hl_id_body(char c) { return hl_id_start(c) || (c >= '0' && c <= '9'); }


std::string highlight_code_line(const std::string& ln, CodeHlState& st, const std::string& lang) {
    if (!style::enabled()) return ln;
    const std::string DIM = "\033[38;2;110;114;118m";   // comments
    const std::string STR = "\033[38;2;127;216;143m";  // strings
    const std::string NUM = "\033[38;2;245;167;66m";  // numbers
    const std::string KW  = "\033[38;2;157;124;216m";  // keywords
    const std::string R   = "\033[0m";
    std::string out;
    out.reserve(ln.size() + 16);
    auto seg = [&](const char* col, const std::string& s) { out += col; out += s; out += "\033[39m"; };
    std::size_t i = 0, n = ln.size();
    while (i < n) {
        if (st.in_block) {
            const std::size_t e = ln.find("*/", i);
            if (e == std::string::npos) { seg(DIM.c_str(), ln.substr(i)); i = n; }
            else { seg(DIM.c_str(), ln.substr(i, e + 2 - i)); i = e + 2; st.in_block = false; }
            continue;
        }
        const char c = ln[i];
        if (c == '/' && i + 1 < n && ln[i + 1] == '/') { seg(DIM.c_str(), ln.substr(i)); break; }
        if (c == '/' && i + 1 < n && ln[i + 1] == '*') {
            const std::size_t e = ln.find("*/", i + 2);
            if (e == std::string::npos) { seg(DIM.c_str(), ln.substr(i)); st.in_block = true; break; }
            seg(DIM.c_str(), ln.substr(i, e + 2 - i)); i = e + 2; continue;
        }
        if (c == '-' && i + 1 < n && ln[i + 1] == '-') { seg(DIM.c_str(), ln.substr(i)); break; }
        if (c == '#' && codehl::lang_hashes_comments(lang)) { seg(DIM.c_str(), ln.substr(i)); break; }
        if (c == '"' || c == '\'' || c == '`') {
            const char q = c;
            std::size_t j = i + 1;
            while (j < n) {
                if (ln[j] == '\\') { j += 2; continue; }
                if (ln[j] == q) { ++j; break; }
                ++j;
            }
            seg(STR.c_str(), ln.substr(i, j - i));
            i = j;
            continue;
        }
        if (c >= '0' && c <= '9') {
            std::size_t j = i;
            while (j < n && ((ln[j] >= '0' && ln[j] <= '9') || ln[j] == '.' || ln[j] == '_' ||
                   ln[j] == 'x' || ln[j] == 'X' || (ln[j] >= 'a' && ln[j] <= 'f') ||
                   (ln[j] >= 'A' && ln[j] <= 'F'))) ++j;
            seg(NUM.c_str(), ln.substr(i, j - i));
            i = j;
            continue;
        }
        if (hl_id_start(c)) {
            std::size_t j = i;
            while (j < n && hl_id_body(ln[j])) ++j;
            const std::string w = ln.substr(i, j - i);
            if (codehl::is_keyword(w)) seg(KW.c_str(), w);
            else out += w;
            i = j;
            continue;
        }
        out += c;
        ++i;
    }
    return out;
}

}  // namespace sophon
