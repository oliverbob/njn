#pragma once
// Global render-style state. Single owner of the color-enabled flag every
// markdown/highlight helper consults, so the TUI sets it once at startup and
// headless mode leaves it off.

namespace sophon::style {

bool enabled();
void set_color(bool on);

}  // namespace sophon::style