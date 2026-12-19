#include "sophon/style.h"

namespace sophon::style {
namespace {
bool g_color = false;
}  // namespace

bool enabled() { return g_color; }
void set_color(bool on) { g_color = on; }

}  // namespace sophon::style