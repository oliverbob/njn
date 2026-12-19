#pragma once
// Lightweight conservative syntax highlighter for code blocks: strings,
// comments, numbers, and keywords, with a dimmed line-number gutter applied by
// the caller. Worst case is a slightly off colour, never mangled code.

#include <string>

namespace sophon {

namespace codehl {
bool lang_hashes_comments(const std::string& lang);
bool is_keyword(const std::string& w);
}  // namespace codehl

bool hl_id_start(char c);
bool hl_id_body(char c);

// Carries /* */ block-comment state across lines within one code block.
struct CodeHlState {
    bool in_block = false;
};

// Colour one source line. `st` carries block-comment state across lines and is
// updated in place. No-op (returns `ln` unchanged) when colors are disabled.
std::string highlight_code_line(const std::string& ln, CodeHlState& st,
                                const std::string& lang);

}  // namespace sophon