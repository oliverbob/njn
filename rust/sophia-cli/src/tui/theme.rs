// opencode brand theme + welcome screen, ported from the legacy C++ TUI
// (sophia tools/sophon/palette.h + tools/sophia_code.cpp welcome view) so the
// Rust client matches the reference look.
//
// The palette is a faithful port of the full opencode theme; a few swatches are
// not drawn yet, hence the module-level allow.
#![allow(dead_code)]

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

// ── palette (opencode dark, from sophon/palette.h) ─────────────────────────
pub const TEXT: Color = Color::Rgb(224, 224, 224); // #e0e0e0 foreground
pub const DIM: Color = Color::Rgb(106, 106, 106); // #6a6a6a muted
pub const MUTED: Color = Color::Rgb(154, 160, 166); // #9aa0a6 readable meta
pub const LABEL: Color = Color::Rgb(165, 165, 160); // #a5a5a0 headers
pub const PRIMARY: Color = Color::Rgb(250, 178, 131); // #fab283 orange
pub const SECONDARY: Color = Color::Rgb(92, 156, 245); // #5c9cf5 blue
pub const ACCENT: Color = Color::Rgb(157, 124, 216); // #9d7cd8 purple
pub const RED: Color = Color::Rgb(224, 108, 117); // #e06c75 error
pub const GREEN: Color = Color::Rgb(127, 216, 143); // #7fd88f success
pub const PANEL_BG: Color = Color::Rgb(37, 37, 37); // #252525 panel
pub const SHADOW_BG: Color = Color::Rgb(58, 58, 56); // #3a3a38 logo shadow

// ── SOPHIA wordmark (4 rows, two-tone; left dim / right bold) ───────────────
// Shadow markers: '_' shadowed space, '^' block-over-shadow, '~' shadow-fg
// upper block, ',' shadow-fg lower block. Each marker occupies one cell.
const LOGO_LEFT: [&str; 4] = [
    "               █    ▀",
    "█▀▀▀ █▀▀█ █▀▀█ █▀▀█ █  ▀▀█",
    "▀▀▀▄ █__█ █__█ █  █ █ █^^█",
    "▀▀▀▀ ▀▀▀▀ █▀▀▀ ▀  ▀ ▀ ▀▀▀▀",
];
const LOGO_RIGHT: [&str; 4] = [
    "             █     ",
    "█▀▀▀ █▀▀█ █▀▀█ █▀▀█",
    "█___ █__█ █__█ █^^^",
    "▀▀▀▀ ▀▀▀▀ ▀▀▀▀ ▀▀▀▀",
];
const LEFT_PAD: usize = 26; // left half is padded to this display width

/// Render one logo row into styled spans, honoring the shadow markers.
fn logo_spans(row: &str, fg: Color, bold: bool) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    for c in row.chars() {
        let t: String;
        match c {
            '_' => {
                t = String::from(" ");
                // shadowed gap: shadow background only
                let mut s = Style::default().bg(SHADOW_BG);
                if bold {
                    s = s.add_modifier(Modifier::BOLD);
                }
                spans.push(Span::styled(t, s));
                continue;
            }
            '^' => {
                t = String::from("▀");
            } // block over shadow
            '~' => {
                t = String::from("▀");
            } // shadow-fg upper block
            ',' => {
                t = String::from("▄");
            } // shadow-fg lower block
            _ => {
                t = c.to_string();
            }
        }
        let mut s = if c == '~' || c == ',' {
            Style::default().fg(SHADOW_BG)
        } else {
            Style::default().fg(fg)
        };
        if c == '^' {
            s = s.bg(SHADOW_BG);
        }
        if bold {
            s = s.add_modifier(Modifier::BOLD);
        }
        spans.push(Span::styled(t, s));
    }
    spans
}

fn centered(text: &str, width: usize, style: Style) -> Line<'static> {
    let pad = width.saturating_sub(text.chars().count()) / 2;
    Line::from(vec![
        Span::raw(" ".repeat(pad)),
        Span::styled(text.to_string(), style),
    ])
}

/// The opencode-style welcome: centered wordmark, tagline, and key hints.
/// Rendered in the transcript area while the session has no entries yet.
pub fn welcome(width: usize) -> Vec<Line<'static>> {
    let mut block_w = 0usize;
    for r in 0..4 {
        let lw = LOGO_LEFT[r].chars().count().max(LEFT_PAD);
        let rw = LOGO_RIGHT[r].chars().count();
        block_w = block_w.max(lw + 1 + rw);
    }

    let mut lines: Vec<Line<'static>> = Vec::new();
    for r in 0..4 {
        let pad = width.saturating_sub(block_w) / 2;
        let mut spans: Vec<Span<'static>> = vec![Span::raw(" ".repeat(pad))];
        spans.extend(logo_spans(LOGO_LEFT[r], DIM, false));
        let lw = LOGO_LEFT[r].chars().count();
        if lw < LEFT_PAD {
            spans.push(Span::raw(" ".repeat(LEFT_PAD - lw)));
        }
        spans.push(Span::raw(" "));
        spans.extend(logo_spans(LOGO_RIGHT[r], TEXT, true));
        lines.push(Line::from(spans));
    }

    lines.push(Line::from(Span::raw("")));
    lines.push(centered("sophia code", width, Style::default().fg(MUTED)));
    lines.push(Line::from(Span::raw("")));
    lines.push(centered(
        "type to chat   ·   / commands   ·   @ mentions   ·   Ctrl-T new tab",
        width,
        Style::default().fg(DIM),
    ));
    lines
}