// Reference solution for prompts/code.jsonl code06:
//   std::optional<int> parse_port(std::string_view s) validating TCP port [1,65535].
// Written 2026-12-18 to complete the quality eval: the IQ4_XS generation for this
// prompt was complete and the IQ3_XXS one truncated mid-#include at the 512-token
// cap, so neither quant produced a verifiable complete answer in the logged run.
// Rules implemented: reject empty, leading/trailing whitespace, any non-digit
// character, and values outside [1,65535]. Leading zeros are accepted ("0080" == 80);
// the prompt did not forbid them and rejecting them would be an extra rule.
// Verified: g++ -std=c++20 -O2, test main below, all cases pass.
#include <charconv>
#include <optional>
#include <string_view>
#include <cctype>
#include <cstdio>
#include <string>

std::optional<int> parse_port(std::string_view s) {
    if (s.empty()) return std::nullopt;
    if (std::isspace(static_cast<unsigned char>(s.front())) ||
        std::isspace(static_cast<unsigned char>(s.back())))
        return std::nullopt;
    for (char c : s)
        if (!std::isdigit(static_cast<unsigned char>(c))) return std::nullopt;
    int port = 0;
    auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), port);
    if (ec != std::errc{} || ptr != s.data() + s.size()) return std::nullopt;
    if (port < 1 || port > 65535) return std::nullopt;
    return port;
}

int main() {
    struct { const char *in; bool ok; int want; } cases[] = {
        {"80", true, 80}, {"65535", true, 65535}, {"1", true, 1},
        {"", false, 0}, {" ", false, 0}, {" 80", false, 0}, {"80 ", false, 0},
        {"0", false, 0}, {"65536", false, 0}, {"999999", false, 0},
        {"8O", false, 0}, {"+80", false, 0}, {"-80", false, 0}, {"8.0", false, 0},
        {"0080", true, 80},
    };
    int fail = 0;
    for (auto &c : cases) {
        auto r = parse_port(c.in);
        bool ok = r.has_value() && *r == c.want;
        if (ok != c.ok || (c.ok && *r != c.want)) {
            std::printf("FAIL %-8s got %s\n", c.in, r ? std::to_string(*r).c_str() : "nullopt");
            fail++;
        }
    }
    std::printf("%s (%d cases)\n", fail ? "FAILURES" : "all pass", (int)(sizeof(cases)/sizeof(cases[0])));
    return fail != 0;
}