#pragma once
// opencode brand palette (sst/opencode internal/tui/theme/opencode.go, dark mode),
// shared by every renderer and string-decoration helper.

namespace sophon {
namespace C {
constexpr const char* text = "\033[38;2;224;224;224m";    // #e0e0e0 foreground
constexpr const char* dim = "\033[38;2;106;106;106m";     // #6a6a6a comment/muted
constexpr const char* muted = "\033[38;2;154;160;166m";   // #9aa0a6 readable meta (stats)
constexpr const char* label = "\033[38;2;165;165;160m";   // #a5a5a0 meta headers (Thought / activity)
constexpr const char* primary = "\033[38;2;250;178;131m"; // #fab283 primary orange
constexpr const char* secondary = "\033[38;2;92;156;245m"; // #5c9cf5 secondary blue
constexpr const char* accent = "\033[38;2;157;124;216m";  // #9d7cd8 accent purple
constexpr const char* red = "\033[38;2;224;108;117m";     // #e06c75 error red
constexpr const char* orange = "\033[38;2;250;178;131m";  // meta = primary
constexpr const char* green = "\033[38;2;127;216;143m";   // #7fd88f success
constexpr const char* blue = "\033[38;2;92;156;245m";     // link/info
constexpr const char* blue_bg = "\033[48;2;92;156;245m";  // #5c9cf5 text-chip highlight
constexpr const char* red_bg = "\033[48;2;224;108;117m";   // #e06c75 image-chip highlight
constexpr const char* green_bg = "\033[48;2;127;216;143m";  // #7fd88f image-chip highlight (matches sent [image])
constexpr const char* ink = "\033[38;2;18;18;18m";        // #121212 fg on light highlights
constexpr const char* panel = "\033[48;2;37;37;37m";      // #252525 secondary bg
constexpr const char* sidebar = "\033[48;2;30;30;30m";    // #1e1e1e sidebar bg (a step darker than panel)
constexpr const char* darker = "\033[48;2;18;18;18m";     // #121212 darker bg
constexpr const char* shadow = "\033[48;2;58;58;56m";     // logo shadow tint (bg)
constexpr const char* shadow_fg = "\033[38;2;58;58;56m";  // logo shadow tint (fg)
constexpr const char* pix_light = "\033[38;2;224;224;224m";
constexpr const char* pix_dark = "\033[38;2;106;106;106m";
constexpr const char* reset = "\033[0m";
}  // namespace C
}  // namespace sophon