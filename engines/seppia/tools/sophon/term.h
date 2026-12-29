#pragma once
// Terminal I/O: raw-mode TTY, size probe, key decoding, clipboard.

#include <string>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

#include "sophon/palette.h"

namespace sophon {

struct Size {
    int w = 80;
    int h = 24;
};

Size term_size();

// Raw-mode TTY guard: cfmakeraw + 100ms VTIME tick, alt screen, mouse tracking,
// kitty keyboard protocol, bracketed paste. Restores on destruction.
struct Tty {
    termios old{};
    bool ok = false;
    Tty();
    ~Tty();
};

struct Key {
    enum Code { None, Up, Down, Left, Right, Home, End, PageUp, PageDown, ShiftTab,
                Enter, NewLine, Backspace, Delete, Esc, Char, WheelUp, WheelDown, MouseDown,
                MouseRightDown, Paste } code = None;
    char ch = 0;
    bool shift = false;  // Shift held with a Ctrl+letter (kitty protocol); distinguishes Ctrl+Shift+Z
    int mx = 0;
    int my = 0;
    std::string paste;  // bracketed-paste payload; empty for keyboard-initiated paste
};

// Decode one key event. Returns false on EOF/error; true with Key::None on a
// poll tick or resize (repaint). Handles ESC pushback, kitty sequences, SGR/X10
// mouse, and bracketed paste.
bool read_key(Key& k);

// Clipboard + base64 helpers (Wayland-first, OSC 52 / X11 fallbacks).
void copy_to_clipboard(const std::string& text);
std::string clipboard_paste();
std::string clipboard_image();  // "IMG:<mime>:<b64>" or empty
std::string b64_encode(const std::string& in);
std::string b64_decode(const std::string& in);

}  // namespace sophon