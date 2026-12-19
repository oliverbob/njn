#pragma once
// Display-width-aware string utilities: ANSI-aware measurement, truncation,
// wrapping, paste-chip encoding, and small formatting helpers.

#include <cstddef>
#include <string>
#include <vector>

#include "sophon/palette.h"

namespace sophon {

std::string trim(std::string s);

std::string fmt_commas(long v);
std::string fmt_short(long v);

std::size_t cells(const std::string& s, std::size_t upto);
std::size_t disp_width(const std::string& s);
std::string clip_cols(const std::string& s, std::size_t w);

// Composer paste chips: the input holds one control byte per pasted payload,
// indexing the tab's paste store; these encode/decode/expand them.
bool is_paste_marker(unsigned char u);
int paste_slot(unsigned char u);
unsigned char paste_marker(int slot);
std::string paste_label(const std::string& text);
std::string paste_chip(int slot, const std::vector<std::string>& pastes);
std::string chips_display(const std::string& s, const std::vector<std::string>& pastes);
std::string expand_pastes(const std::string& s, const std::vector<std::string>& pastes);
std::string green_image_tags(const std::string& in);

std::string hline(int n);
std::string strip_md(const std::string& in);

std::vector<std::string> wrap_ansi(const std::string& s, int width);
std::vector<std::string> wrap(const std::string& s, int width);

// Result of soft-wrapping composer input: the display lines plus the caret's
// position (line, col) in that wrapped display space.
struct ComposerWrap {
    std::vector<std::string> lines;
    int caret_line = 0;
    int caret_col = 0;
};

// Soft-wrap composer input into display lines of at most `width` display
// columns, tracking the caret's (line, col). Paste chips count at their rendered
// width and are never split. `caret` is a byte offset into `input`.
ComposerWrap wrap_composer(const std::string& input, std::size_t caret,
                           const std::vector<std::string>& pastes, int width);

}  // namespace sophon