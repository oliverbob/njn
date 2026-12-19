#include "sophon/term.h"

#include <cerrno>
#include <cstdio>
#include <string>
#include <unistd.h>

namespace sophon {

Tty::Tty() {
        if (tcgetattr(STDIN_FILENO, &old) != 0) return;
        termios t = old;
        cfmakeraw(&t);
        t.c_cc[VMIN] = 0;   // poll: return on input or after VTIME
        t.c_cc[VTIME] = 1;  // 100ms tick — keeps the busy spinner animating & Esc standalone
        ok = (tcsetattr(STDIN_FILENO, TCSANOW, &t) == 0);
        if (ok) {
            // alt screen + mouse + kitty keyboard protocol (so Shift+Enter is
            // distinguishable from Enter; decoded in read_key) + bracketed paste
            const char on[] = "\033[?1049h\033[?1000h\033[?1006h\033[?2004h\033[>4u";
            if (write(STDOUT_FILENO, on, sizeof(on) - 1) < 0) {
            }
        }
    }

Tty::~Tty() {
        if (ok) {
            const char off[] = "\033[?2004l\033[?1000l\033[?1006l\033[?1049l\033[<u";
            if (write(STDOUT_FILENO, off, sizeof(off) - 1) < 0) {
            }
            tcsetattr(STDIN_FILENO, TCSANOW, &old);
        }
    }

Size term_size() {
    struct winsize ws {};
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0 && ws.ws_row > 0)
        return {(int)ws.ws_col, (int)ws.ws_row};
    return {80, 24};
}

// Copy text to the system clipboard. Prefer wl-copy (Wayland-native; works in
// foot and other terminals that don't accept OSC 52), falling back to OSC 52.
void copy_to_clipboard(const std::string& text) {
    if (FILE* p = popen("wl-copy", "w")) {
        if (!text.empty()) fwrite(text.data(), 1, text.size(), p);
        fflush(p);
        if (pclose(p) == 0) return;  // wl-copy handled it; else fall through to OSC 52
    }
    // OSC 52 fallback (terminal-native, no external tools)
    static const char* b64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string enc;
    for (std::size_t i = 0; i < text.size(); i += 3) {
        const unsigned char a = (unsigned char)text[i];
        const unsigned char b = (i + 1 < text.size()) ? (unsigned char)text[i + 1] : 0;
        const unsigned char c = (i + 2 < text.size()) ? (unsigned char)text[i + 2] : 0;
        enc += b64[a >> 2];
        enc += b64[((a & 3) << 4) | (b >> 4)];
        enc += (i + 1 < text.size()) ? b64[((b & 15) << 2) | (c >> 6)] : '=';
        enc += (i + 2 < text.size()) ? b64[c & 63] : '=';
    }
    const std::string seq = "\033]52;c;" + enc + "\a";
    write(STDOUT_FILENO, seq.data(), seq.size());
}

// Paste from the system clipboard: Wayland first, then X11/other fallbacks.
// Returns the first tool that exits 0; empty string when nothing is available.
std::string clipboard_paste() {
    for (const char* tool : {"wl-paste", "xclip -selection clipboard -o",
                             "xsel --clipboard --output", "pbpaste"}) {
        FILE* p = popen(tool, "r");
        if (!p) continue;
        std::string out;
        char buf[4096];
        std::size_t n = 0;
        while ((n = fread(buf, 1, sizeof(buf), p)) > 0) out.append(buf, n);
        const int rc = pclose(p);
        if (rc == 0) return out;
    }
    return std::string();
}

// Base64-encode binary data (pasted clipboard images).
std::string b64_encode(const std::string& in) {
    static const char* t = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((in.size() + 2) / 3 * 4);
    std::size_t i = 0;
    while (i + 2 < in.size()) {
        const unsigned char a = in[i], b = in[i + 1], c = in[i + 2];
        out += {t[a >> 2], t[((a << 4) | (b >> 4)) & 63], t[((b << 2) | (c >> 6)) & 63],
                t[c & 63]};
        i += 3;
    }
    const std::size_t rem = in.size() - i;
    if (rem == 1) {
        const unsigned char a = in[i];
        out += {t[a >> 2], t[(a << 4) & 63], '=', '='};
    } else if (rem == 2) {
        const unsigned char a = in[i], b = in[i + 1];
        out += {t[a >> 2], t[((a << 4) | (b >> 4)) & 63], t[(b << 2) & 63], '='};
    }
    return out;
}

// Decode base64 (inverse of b64_encode); skips padding and invalid characters.
std::string b64_decode(const std::string& in) {
    static int tbl[256];
    static bool init = false;
    if (!init) {
        for (int i = 0; i < 256; ++i) tbl[i] = -1;
        static const char* t = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; t[i]; ++i) tbl[(unsigned char)t[i]] = i;
        init = true;
    }
    std::string out;
    int val = 0, bits = 0;
    for (char c : in) {
        const int v = tbl[(unsigned char)c];
        if (v < 0) continue;
        val = (val << 6) | v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out += (char)((val >> bits) & 0xFF);
        }
    }
    return out;
}
// Keyboard-initiated pastes only — bracketed paste carries text, never images.
std::string clipboard_image() {
    struct Tool {
        const char* cmd;
        const char* mime;
    };
    static const Tool tools[] = {
        {"wl-paste --type image/png", "image/png"},
        {"wl-paste --type image/jpeg", "image/jpeg"},
        {"xclip -selection clipboard -t image/png -o", "image/png"},
        {"xclip -selection clipboard -t image/jpeg -o", "image/jpeg"},
    };
    for (const Tool& t : tools) {
        FILE* p = popen(t.cmd, "r");
        if (!p) continue;
        std::string out;
        char buf[16384];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), p)) > 0) {
            out.append(buf, n);
            if (out.size() > 16u * 1024 * 1024) break;  // 16 MiB raw cap
        }
        const int rc = pclose(p);
        if (out.size() <= 16u * 1024 * 1024 && rc == 0 && !out.empty())
            return std::string("IMG:") + t.mime + ":" + b64_encode(out);
    }
    return std::string();
}

bool read_key(Key& k) {
    // One-byte pushback: when an ESC turns out not to start a sequence (e.g. the
    // user pressed Esc then an arrow quickly), the byte after the ESC is pushed
    // back so the next read_key() decodes it instead of leaking "[B" into input.
    static int g_kb_pushback = -1;
    unsigned char c = 0;
    if (g_kb_pushback >= 0) {
        c = (unsigned char)g_kb_pushback;
        g_kb_pushback = -1;
    } else {
        const ssize_t r = read(STDIN_FILENO, &c, 1);
        if (r != 1) {
            if (r == 0 || (r < 0 && errno == EINTR)) { k.code = Key::None; return true; }  // tick/resize: repaint
            return false;  // EOF/error
        }
    }
    if (c == 27) {
        unsigned char c2 = 0, c3 = 0;
        const ssize_t r2 = read(STDIN_FILENO, &c2, 1);
        if (r2 != 1) {
            // No second byte within the VTIME window: this was a standalone Esc.
            k.code = Key::Esc;
            return true;
        }
        if (c2 == '\r') { k.code = Key::NewLine; return true; }  // Alt+Enter
        if (c2 != '[' && c2 != 'O') {
            k.code = Key::Esc;
            g_kb_pushback = c2;  // not a sequence: let the next read_key() see it
            return true;
        }
        if (read(STDIN_FILENO, &c3, 1) != 1) { k.code = Key::None; return true; }
        if (c2 == '[' && c3 == 'Z') { k.code = Key::ShiftTab; return true; }
        if (c2 == '[' && c3 == 'M') {  // X10 mouse (legacy): ESC [ M <btn> <col> <row>
            unsigned char mb[3] = {0, 0, 0};
            if (read(STDIN_FILENO, mb, 3) != 3) { k.code = Key::None; return true; }
            const int btn = mb[0] - 32;
            k.mx = mb[1] - 32;
            k.my = mb[2] - 32;
            if (btn == 0) k.code = Key::MouseDown;
            else if (btn == 64) k.code = Key::WheelUp;
            else if (btn == 65) k.code = Key::WheelDown;
            else k.code = Key::None;
            return true;
        }
        if (c2 == '[' && c3 == '<') {  // SGR mouse report: ESC[<btn;col;row M|m
            unsigned char seq[32];
            int n = 1;
            seq[0] = '<';
            unsigned char b = 0;
            while (n < 31 && read(STDIN_FILENO, &b, 1) == 1) {
                seq[n] = b;
                ++n;
                if (b == 'M' || b == 'm') break;
            }
            int nums[3] = {0, 0, 0};
            int ni = 0;
            for (int i = 1; i < n && ni < 3; ++i) {
                if (seq[i] >= '0' && seq[i] <= '9') nums[ni] = nums[ni] * 10 + (seq[i] - '0');
                else if (seq[i] == ';' && ni < 2) ++ni;
            }
            k.mx = nums[1];
            k.my = nums[2];
            const bool pressed = (n >= 2 && seq[n - 1] == 'M');  // 'M' = press, 'm' = release
            if (nums[0] == 64) k.code = Key::WheelUp;
            else if (nums[0] == 65) k.code = Key::WheelDown;
            else if (nums[0] == 0 && pressed) k.code = Key::MouseDown;
            else if (nums[0] == 2 && pressed) k.code = Key::MouseRightDown;
            else k.code = Key::None;  // release / other buttons: consume, ignore
            return true;
        }
        if (c2 == '[' && c3 >= '0' && c3 <= '9') {
            // Parameterized CSI: consume params until the final byte (0x40-0x7E).
            unsigned char params[32];
            int pn = 0;
            params[pn++] = c3;
            unsigned char b = 0, fin = 0;
            while (pn < 30 && read(STDIN_FILENO, &b, 1) == 1) {
                if (b >= 0x40 && b <= 0x7E) { fin = b; break; }
                params[pn++] = b;
            }
            params[pn] = 0;
            if (fin == 'u') {
                // kitty keyboard protocol: CSI <code>;<mods> u
                int field[2] = {0, 0};
                int nfields = 0, cur = -1;
                for (int i = 0; i < pn; ++i) {
                    const unsigned char ch = params[i];
                    if (ch >= '0' && ch <= '9') {
                        if (cur < 0) cur = 0;
                        cur = cur * 10 + (ch - '0');
                    } else if (ch == ';') {
                        if (cur >= 0 && nfields < 2) field[nfields++] = cur;
                        cur = -1;
                    }
                }
                if (cur >= 0 && nfields < 2) field[nfields++] = cur;
                const int code = nfields > 0 ? field[0] : 0;
                const int mods = nfields > 1 ? field[1] : 1;
                const int mb = mods - 1;
                const bool shift = (mb & 1) != 0, alt = (mb & 2) != 0, ctrl = (mb & 4) != 0;
                if (code == 13) { k.code = (shift || alt) ? Key::NewLine : Key::Enter; return true; }
                if (code == 127) { k.code = Key::Backspace; return true; }
                if (code == 27) { k.code = Key::Esc; return true; }
                if (code == 9) { k.code = Key::Char; k.ch = 9; return true; }  // Tab: slash-menu completion
                if (ctrl && ((code >= 'a' && code <= 'z') || (code >= 'A' && code <= 'Z'))) {
                    const int lower = (code >= 'A' && code <= 'Z') ? code + 32 : code;
                    const int ctl = lower - 96;
                    k.shift = shift;  // lets the app tell Ctrl+Shift+X from Ctrl+X (redo, etc.)
                    if (ctl == 10) k.code = Key::NewLine;  // Ctrl+J
                    else if (ctl == 22) k.code = Key::Paste;  // Ctrl+V
                    else { k.code = Key::Char; k.ch = (char)ctl; }
                    return true;
                }
                // Shift+V pastes (kitty-protocol terminals report CSI 118;2u / 86;2u)
                if (shift && !ctrl && !alt && (code == 'v' || code == 'V')) {
                    k.code = Key::Paste;
                    return true;
                }
                if (!ctrl && !alt) {
                    int ch = code;
                    if (shift && ch >= 'a' && ch <= 'z') ch -= 32;
                    if ((ch >= 32 && ch < 127) || ch >= 160) {
                        k.code = Key::Char;
                        k.ch = (char)ch;
                        return true;
                    }
                }
                k.code = Key::None;
                return true;
            }
            if (fin == '~') {
                int code = 0;
                for (int i = 0; i < pn && params[i] != ';'; ++i)
                    if (params[i] >= '0' && params[i] <= '9') code = code * 10 + (params[i] - '0');
                if (code == 200) {  // bracketed paste: consume until ESC [ 201 ~
                    static const char k_term[] = "\033[201~";
                    constexpr std::size_t k_term_len = sizeof(k_term) - 1;
                    std::string payload;
                    std::size_t matched = 0;
                    unsigned char b = 0;
                    while (read(STDIN_FILENO, &b, 1) == 1) {
                        if (b == (unsigned char)k_term[matched]) {
                            // full match: terminator consumed, nothing to append
                            if (++matched == k_term_len) { matched = 0; break; }
                        } else {
                            if (matched) { payload.append(k_term, matched); matched = 0; }
                            if (b == (unsigned char)k_term[0]) matched = 1;  // restart match
                            else payload.push_back((char)b);
                        }
                    }
                    if (matched) payload.append(k_term, matched);  // partial match at EOF only
                    k.code = Key::Paste;
                    k.paste = std::move(payload);
                    return true;
                }
                switch (code) {
                    case 1: case 7: k.code = Key::Home; break;
                    case 3: k.code = Key::Delete; break;
                    case 4: case 8: k.code = Key::End; break;
                    case 5: k.code = Key::PageUp; break;
                    case 6: k.code = Key::PageDown; break;
                    default: k.code = Key::None; break;
                }
                return true;
            }
            switch (fin) {  // letter final byte, e.g. 1;2A = Shift+Up
                case 'A': k.code = Key::Up; break;
                case 'B': k.code = Key::Down; break;
                case 'C': k.code = Key::Right; break;
                case 'D': k.code = Key::Left; break;
                case 'H': k.code = Key::Home; break;
                case 'F': k.code = Key::End; break;
                default: k.code = Key::None; break;
            }
            return true;
        }
        switch (c3) {
            case 'A': k.code = Key::Up; return true;
            case 'B': k.code = Key::Down; return true;
            case 'C': k.code = Key::Right; return true;
            case 'D': k.code = Key::Left; return true;
            case 'H': case '1': k.code = Key::Home; return true;
            case 'F': case '4': k.code = Key::End; return true;
            case '5': k.code = Key::PageUp; return true;
            case '6': k.code = Key::PageDown; return true;
            case '3': k.code = Key::Delete; return true;
            default: k.code = Key::None; return true;
        }
    }
    if (c == '\r') { k.code = Key::Enter; return true; }
    if (c == '\n') { k.code = Key::NewLine; return true; }  // Ctrl+J
    if (c == 127 || c == 8) { k.code = Key::Backspace; return true; }
    if (c == 22) { k.code = Key::Paste; return true; }  // Ctrl+V (legacy byte form)
    k.code = Key::Char;
    k.ch = (char)c;
    return true;
}

}  // namespace sophon
