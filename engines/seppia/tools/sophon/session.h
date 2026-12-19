#pragma once
// Session storage and prompt-context helpers: filesystem paths, capped file
// reads, @mention expansion, recursive directory capture, and session-title
// derivation.

#include <cstddef>
#include <string>
#include <vector>

namespace sophon::session {

std::string home_dir();
std::string sessions_dir();

std::string session_title(const std::string& raw);

std::string read_capped(const std::string& path, std::size_t cap);

// Expand @path tokens in `input` into fenced file/directory blocks. Missing
// tokens are reported via `missing` when provided, else warned on stderr.
std::string expand_mentions(const std::string& input,
                            std::vector<std::string>* missing = nullptr);

// Recursively append `path`'s contents into `block`, bounded by the add caps.
void add_path(const std::string& path, std::string& block, std::size_t& total, int depth);

// Most recently modified session file in sessions_dir(), or empty.
std::string latest_session();

}  // namespace sophon::session