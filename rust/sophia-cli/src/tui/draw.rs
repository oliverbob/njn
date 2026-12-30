use ratatui::{
    layout::{Constraint, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Paragraph, Wrap},
    Frame,
};

use super::{md, state, theme, App, MicMode};

#[derive(Clone, Copy, PartialEq)]
pub enum SelId {
    Tool(usize, usize),
    Thought(usize),
    Group(usize),
}

pub struct Render {
    pub lines: Vec<Line<'static>>,
    pub tool_hits: Vec<(usize, usize, usize)>,
    pub thought_hits: Vec<(usize, usize)>,
    pub group_hits: Vec<(usize, usize)>,
    pub link_hits: Vec<(usize, String)>,
    pub copy_hits: Vec<(usize, usize)>,
    pub jump_line: Option<usize>,
    pub code_hits: Vec<(usize, u64)>,
    pub attach_hits: Vec<(usize, usize, usize, usize, usize)>,
    pub selectables: Vec<SelId>,
}

fn fnv64(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x00000100000001b3);
    }
    h
}

/// Word-wrap owned text; one returned string per screen row.
pub fn wrap_owned(text: &str, width: usize) -> Vec<String> {
    let width = width.max(4);
    let mut out: Vec<String> = Vec::new();
    for para in text.split('\n') {
        if para.is_empty() {
            out.push(String::new());
            continue;
        }
        let mut line = String::new();
        for word in para.split(' ') {
            let add = word.chars().count();
            if !line.is_empty() && line.chars().count() + 1 + add > width {
                out.push(std::mem::take(&mut line));
            }
            if !line.is_empty() {
                line.push(' ');
            }
            line.push_str(word);
        }
        out.push(line);
    }
    out
}

pub fn render_lines(app: &App, width: usize) -> Render {
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut tool_hits = Vec::new();
    let mut thought_hits = Vec::new();
    let mut group_hits = Vec::new();
    let mut link_hits = Vec::new();
    let mut copy_hits = Vec::new();
    let mut code_hits = Vec::new();
    let mut attach_hits = Vec::new();
    let mut selectables: Vec<SelId> = Vec::new();

    // Highlight the selectable row focused via Tab so keyboard toggling
    // (Enter) has a visible focus marker; `sel` is otherwise invisible.
    let focus_bg = Color::Rgb(45, 55, 75);
    let hilite = |s: Style, on: bool| if on { s.bg(focus_bg) } else { s };

    // A little breathing room between the tab bar and the first message.
    lines.push(Line::from(""));

    for (ei, entry) in app.entries.iter().enumerate() {
        match entry.role {
            state::Role::User => {
                // C++ style: a sent message renders as a full-width composer-like
                // box — blue ┃ bar + panel bg with padding rows top/bottom — so it
                // reads as a distinct block rather than inline "you>" text.
                let panel = theme::PANEL_BG;
                let bar = || Span::styled("┃", Style::default().fg(theme::SECONDARY));
                let text_w = width.saturating_sub(4);
                lines.push(Line::from(vec![
                    bar(),
                    Span::styled(
                        " ".repeat(width.saturating_sub(1)),
                        Style::default().bg(panel),
                    ),
                ]));
                // [image] placeholders map to the imagefile: attachments in
                // order; render each green (C++-style) and clickable so clicking
                // it opens the image in the default viewer.
                let img_atts: Vec<usize> = entry
                    .attachments
                    .iter()
                    .enumerate()
                    .filter(|(_, a)| a.starts_with("imagefile:"))
                    .map(|(i, _)| i)
                    .collect();
                let mut img_n = 0usize;
                let text_style = Style::default().fg(theme::TEXT).bg(panel);
                let img_style = Style::default()
                    .fg(theme::GREEN)
                    .bg(panel)
                    .add_modifier(Modifier::UNDERLINED);
                for w in wrap_owned(&entry.text, text_w) {
                    let row = lines.len();
                    let mut spans =
                        vec![bar(), Span::styled("  ", Style::default().bg(panel))];
                    let mut col = 3usize; // text begins at screen column 3
                    let mut rest: &str = &w;
                    loop {
                        match rest.find("[image]") {
                            Some(p) => {
                                if p > 0 {
                                    spans.push(Span::styled(rest[..p].to_string(), text_style));
                                    col += rest[..p].chars().count();
                                }
                                let att = img_atts.get(img_n).copied();
                                img_n += 1;
                                spans.push(Span::styled("[image]", img_style));
                                if let Some(ai) = att {
                                    attach_hits.push((row, ei, ai, col, "[image]".chars().count()));
                                }
                                col += "[image]".chars().count();
                                rest = &rest[p + "[image]".len()..];
                            }
                            None => {
                                if !rest.is_empty() {
                                    spans.push(Span::styled(rest.to_string(), text_style));
                                    col += rest.chars().count();
                                }
                                break;
                            }
                        }
                    }
                    let pad = width.saturating_sub(col);
                    spans.push(Span::styled(
                        " ".repeat(pad),
                        Style::default().bg(panel),
                    ));
                    lines.push(Line::from(spans));
                }
                if !entry.attachments.is_empty() {
                    let row = lines.len();
                    let mut spans: Vec<Span> = vec![
                        bar(),
                        Span::styled("  📎 ", Style::default().fg(theme::DIM).bg(panel)),
                    ];
                    let mut col = 5usize;
                    // display columns used so far: ┃(1) + "  📎 "(5, emoji=2)
                    let mut used = 6usize;
                    for (ci, a) in entry.attachments.iter().enumerate() {
                        // (label, fg, bg) per attachment kind. Clipboard text
                        // matches the composer's blue [Text · N lines] chip;
                        // files/images stay cyan.
                        let (label, fg, bg) =
                            if let Some(p) = a.strip_prefix("imagefile:") {
                                (
                                    format!(
                                        "img:{}",
                                        std::path::Path::new(p)
                                            .file_name()
                                            .map(|f| f.to_string_lossy().to_string())
                                            .unwrap_or_else(|| p.to_string())
                                    ),
                                    theme::ON_COLOR,
                                    theme::SECONDARY,
                                )
                            } else if let Some(p) = a.strip_prefix("file:") {
                                (
                                    std::path::Path::new(p)
                                        .file_name()
                                        .map(|f| f.to_string_lossy().to_string())
                                        .unwrap_or_else(|| p.to_string()),
                                    theme::ON_COLOR,
                                    theme::SECONDARY,
                                )
                            } else if let Some(c) = a.strip_prefix("clip:") {
                                let lines = c.matches('\n').count() + 1;
                                (
                                    format!(
                                        "[Text · {} {}]",
                                        lines,
                                        if lines == 1 { "line" } else { "lines" }
                                    ),
                                    Color::Rgb(18, 18, 18),
                                    Color::Rgb(92, 156, 245),
                                )
                            } else {
                                (a.clone(), theme::ON_COLOR, theme::SECONDARY)
                            };
                        let start = col;
                        spans.push(Span::styled(
                            format!(" {label} "),
                            Style::default().fg(fg).bg(bg),
                        ));
                        col += label.chars().count() + 2;
                        used += 2 + label.chars().count();
                        attach_hits.push((row, ei, ci, start, label.chars().count() + 2));
                    }
                    // Extend the panel bg across the full row so the attachment
                    // line matches the text rows above/below (no bg gap at right).
                    let pad = width.saturating_sub(used);
                    if pad > 0 {
                        spans.push(Span::styled(
                            " ".repeat(pad),
                            Style::default().bg(panel),
                        ));
                    }
                    lines.push(Line::from(spans));
                }
                lines.push(Line::from(vec![
                    bar(),
                    Span::styled(
                        " ".repeat(width.saturating_sub(1)),
                        Style::default().bg(panel),
                    ),
                ]));
                lines.push(Line::from(Span::raw("")));
            }
            state::Role::Assistant => {
                if !entry.reasoning.is_empty() {
                    let row = lines.len();
                    let mark = if entry.think_open { "▾" } else { "▸" };
                    lines.push(Line::from(Span::styled(
                        format!("{mark} Thought"),
                        hilite(
                            Style::default().fg(theme::LABEL),
                            app.sel == Some(SelId::Thought(ei)),
                        ),
                    )));
                    thought_hits.push((row, ei));
                    selectables.push(SelId::Thought(ei));
                    if entry.think_open {
                        // C++ parity: each wrapped reasoning line gets a dim ▎
                        // left border with muted text; blank lines stay blank so
                        // no stray border fragments appear between paragraphs.
                        for w in wrap_owned(entry.reasoning.trim_end(), width.saturating_sub(5)) {
                            if w.is_empty() {
                                lines.push(Line::from(""));
                            } else {
                                lines.push(Line::from(vec![
                                    Span::styled("  ▎ ", Style::default().fg(theme::MUTED)),
                                    Span::styled(w, Style::default().fg(theme::MUTED)),
                                ]));
                            }
                        }
                    }
                }
                // Separate the thought block from whatever follows (reply text or
                // tool cards) with a blank line, unless the reasoning already ends
                // on one — so thoughts never butt up against the next segment.
                if !entry.reasoning.is_empty()
                    && (!entry.text.trim().is_empty() || !entry.tools.is_empty())
                {
                    let trailing_blank = lines
                        .last()
                        .map(|l| l.spans.iter().all(|s| s.content.trim().is_empty()))
                        .unwrap_or(true);
                    if !trailing_blank {
                        lines.push(Line::from(""));
                    }
                }
                for block in md::blocks(entry.text.trim()) {
                    match block {
                        md::Block::Text(t) => {
                            // A whitespace-only text section must not emit a blank
                            // line: an agent turn that goes straight from thought to
                            // tool calls would otherwise get a double gap.
                            if t.trim().is_empty() {
                                continue;
                            }
                            for raw in t.split('\n') {
                                for w in wrap_owned(raw, width) {
                                    let (line, urls) = text_line(&w);
                                    for u in urls {
                                        link_hits.push((lines.len(), u));
                                    }
                                    lines.push(line);
                                }
                            }
                        }
                        md::Block::Code { lang, lines: code } => {
                            let mut hash = fnv64(&lang);
                            for l in &code {
                                hash = fnv64(l) ^ hash.wrapping_mul(31);
                            }
                            let collapsed = app.collapsed_code.contains(&hash);
                            let row = lines.len();
                            lines.push(Line::from(Span::styled(
                                format!(
                                    "  ⌘ {lang}{}",
                                    if collapsed { "  (collapsed — click)" } else { "" }
                                ),
                                Style::default().fg(theme::DIM),
                            )));
                            code_hits.push((row, hash));
                            if !collapsed {
                                for c in code {
                                    for w in wrap_owned(&c, width.saturating_sub(2)) {
                                        lines.push(Line::from(md::code_line(&w)));
                                    }
                                }
                            }
                        }
                        md::Block::Heading { level, text } => {
                            let style = match level {
                                1..=2 => Style::default()
                                    .fg(theme::PRIMARY)
                                    .add_modifier(Modifier::BOLD),
                                3 => Style::default()
                                    .fg(theme::ACCENT)
                                    .add_modifier(Modifier::BOLD),
                                _ => Style::default()
                                    .fg(theme::TEXT)
                                    .add_modifier(Modifier::BOLD),
                            };
                            for w in wrap_owned(&text, width) {
                                lines.push(Line::from(Span::styled(w, style)));
                            }
                        }
                        md::Block::HRule => {
                            let rule = "─".repeat(width.min(100));
                            lines.push(Line::from(Span::styled(
                                rule,
                                Style::default().fg(theme::DIM),
                            )));
                        }
                        md::Block::Quote(qlines) => {
                            for q in qlines {
                                for w in wrap_owned(&q, width.saturating_sub(2)) {
                                    lines.push(Line::from(vec![
                                        Span::styled(
                                            "▎ ",
                                            Style::default().fg(theme::ACCENT),
                                        ),
                                        Span::styled(
                                            w,
                                            Style::default().fg(theme::MUTED),
                                        ),
                                    ]));
                                }
                            }
                        }
                        md::Block::List { items } => {
                            for (marker, indent, content) in &items {
                                let ind = (*indent).min(width.saturating_sub(4));
                                let pad = " ".repeat(ind);
                                let avail = width
                                    .saturating_sub(ind + marker.chars().count() + 1)
                                    .max(4);
                                for (k, w) in wrap_owned(content, avail).iter().enumerate() {
                                    let mut spans = vec![Span::styled(
                                        if k == 0 {
                                            format!("{pad}{marker} ")
                                        } else {
                                            format!("{pad}  ")
                                        },
                                        Style::default().fg(theme::SECONDARY),
                                    )];
                                    spans.extend(md::md_line(w, Style::default()));
                                    lines.push(Line::from(spans));
                                }
                            }
                        }
                        md::Block::Table { rows } => {
                            lines.extend(render_table(&rows, width));
                        }
                        md::Block::Diff { lines: dl } => {
                            lines.extend(render_diff_block(&dl, width));
                        }
                    }
                }
                if !entry.tools.is_empty() {
                    let row = lines.len();
                    let mark = if entry.tools_open { "−" } else { "+" };
                    lines.push(Line::from(Span::styled(
                        format!("  {mark} {} tool call(s)", entry.tools.len()),
                        hilite(
                            Style::default().fg(theme::MUTED),
                            app.sel == Some(SelId::Group(ei)),
                        ),
                    )));
                    group_hits.push((row, ei));
                    selectables.push(SelId::Group(ei));
                    if entry.tools_open {
                        for (ti, tool) in entry.tools.iter().enumerate() {
                            let row = lines.len();
                            let mark = if !tool.done {
                                "…"
                            } else if tool.ok {
                                "✓"
                            } else {
                                "✗"
                            };
                            if tool.is_sub {
                                let desc = if tool.sub_desc.is_empty() { "task" } else { tool.sub_desc.as_str() };
                                lines.push(Line::from(Span::styled(
                                    format!("    {mark} subagent · {desc}"),
                                    hilite(
                                        Style::default().fg(theme::ACCENT),
                                        app.sel == Some(SelId::Tool(ei, ti)),
                                    ),
                                )));
                                tool_hits.push((row, ei, ti));
                                selectables.push(SelId::Tool(ei, ti));
                                if tool.expanded {
                                    for st in &tool.sub_tools {
                                        let smark = match st.ok {
                                            None => "…",
                                            Some(true) => "✓",
                                            Some(false) => "✗",
                                        };
                                        lines.push(Line::from(Span::styled(
                                            format!("      {smark} {}", st.name),
                                            Style::default().fg(theme::MUTED),
                                        )));
                                    }
                                    if !tool.sub_text.is_empty() {
                                        let tail: String = tool.sub_text.chars().rev().take(400)
                                            .collect::<Vec<_>>().into_iter().rev().collect();
                                        for w in wrap_owned(&tail, width.saturating_sub(8)) {
                                            lines.push(Line::from(Span::styled(
                                                format!("      {w}"),
                                                Style::default().fg(theme::MUTED),
                                            )));
                                        }
                                    }
                                    let body = tool.result.as_deref().unwrap_or("(pending)");
                                    for w in wrap_owned(body, width.saturating_sub(8)) {
                                        lines.push(Line::from(Span::styled(
                                            format!("      {w}"),
                                            Style::default().fg(theme::MUTED),
                                        )));
                                    }
                                }
                                continue;
                            }
                            let first_line = tool.args.lines().next().unwrap_or("");
                            let head: String = first_line.chars().take(80).collect();
                            lines.push(Line::from(vec![
                                Span::styled(
                                    format!("    {mark} {} ", tool.name),
                                    hilite(
                                        Style::default().fg(theme::SECONDARY),
                                        app.sel == Some(SelId::Tool(ei, ti)),
                                    ),
                                ),
                                Span::styled(head, Style::default().fg(theme::MUTED)),
                            ]));
                            tool_hits.push((row, ei, ti));
                            selectables.push(SelId::Tool(ei, ti));
                            if tool.expanded {
                                let body = tool.result.as_deref().unwrap_or("(pending)");
                                for w in wrap_owned(body, width.saturating_sub(8)) {
                                    lines.push(Line::from(Span::styled(
                                        format!("      {w}"),
                                        Style::default().fg(theme::MUTED),
                                    )));
                                }
                            }
                        }
                    }
                }
                if !entry.text.is_empty() {
                    lines.push(Line::from("")); // breathe between the response and its actions
                    let row = lines.len();
                    lines.push(Line::from(Span::styled(
                        " Copy ",
                        Style::default()
                            .fg(theme::SECONDARY)
                            .bg(theme::PANEL_BG),
                    )));
                    copy_hits.push((row, ei));
                }
                // Inference footer (mode · model · elapsed · tok/s), C++ parity:
                // a gap line, then the mode in the accent color and the rest muted.
                if !entry.meta.is_empty() {
                    lines.push(Line::from(""));
                    let mut spans = Vec::new();
                    match entry.meta.find(" · ") {
                        Some(i) => {
                            spans.push(Span::styled(
                                entry.meta[..i].to_string(),
                                Style::default().fg(theme::PRIMARY),
                            ));
                            spans.push(Span::styled(
                                entry.meta[i..].to_string(),
                                Style::default().fg(theme::MUTED),
                            ));
                        }
                        None => spans.push(Span::styled(
                            entry.meta.clone(),
                            Style::default().fg(theme::MUTED),
                        )),
                    }
                    lines.push(Line::from(spans));
                }
            }
            state::Role::Info => {
                for w in wrap_owned(&entry.text, width) {
                    lines.push(Line::from(Span::styled(
                        w,
                        Style::default().fg(theme::PRIMARY),
                    )));
                }
            }
        }

        // Trailing gap after each message; never stack two blank lines
        // (C++ parity: `if (lines.empty() || !lines.back().empty())`).
        let last_blank = lines
            .last()
            .map_or(false, |l| l.spans.iter().all(|s| s.content.is_empty()));
        if lines.is_empty() || !last_blank {
            lines.push(Line::from(""));
        }
    }

    let mut jump_line = None;
    if app.scroll > 0 {
        jump_line = Some(lines.len());
        lines.push(Line::from(Span::styled(
            "  ↓ jump to latest",
            // C++ md_link: #56b6c2 teal, foreground only.
            Style::default().fg(Color::Rgb(86, 182, 194)),
        )));
    }

    Render {
        lines,
        tool_hits,
        thought_hits,
        group_hits,
        link_hits,
        copy_hits,
        jump_line,
        code_hits,
        attach_hits,
        selectables,
    }
}

/// Render a markdown table as a bordered grid that fits `width` columns.
/// Body cells are inline-rendered (math / code / bold / links — C++ `md_inline`);
/// the header row is bold raw text (C++ `md_bold`).
fn render_table(rows: &[Vec<String>], width: usize) -> Vec<Line<'static>> {
    if rows.is_empty() {
        return Vec::new();
    }
    let ncols = rows.iter().map(|r| r.len()).max().unwrap_or(0);
    if ncols == 0 {
        return Vec::new();
    }
    let body_base = Style::default().fg(theme::TEXT);
    let head_base = Style::default()
        .fg(theme::TEXT)
        .add_modifier(Modifier::BOLD);
    let rendered: Vec<Vec<Vec<Span<'static>>>> = rows
        .iter()
        .enumerate()
        .map(|(ri, row)| {
            row.iter()
                .map(|cell| {
                    if ri == 0 {
                        vec![Span::styled(cell.clone(), head_base)]
                    } else {
                        md::md_line(cell, body_base)
                    }
                })
                .collect()
        })
        .collect();
    // Natural column widths (rendered content + 2 padding), min 3.
    let mut colw: Vec<usize> = vec![3; ncols];
    for row_spans in rendered.iter() {
        for (c, spans) in row_spans.iter().enumerate() {
            if c < ncols {
                colw[c] = colw[c].max(span_width(spans) + 2);
            }
        }
    }
    // Shrink the widest column until the table fits.
    while width > ncols + 1 {
        let total: usize = colw.iter().sum::<usize>() + ncols + 1;
        if total <= width {
            break;
        }
        let widest = colw
            .iter()
            .enumerate()
            .max_by_key(|&(_, w)| w)
            .map(|(i, _)| i);
        match widest {
            Some(wi) if colw[wi] > 3 => colw[wi] -= 1,
            _ => break,
        }
    }
    let mut out: Vec<Line<'static>> = Vec::new();
    let hline = |l: &str, m: &str, r: &str| -> Line<'static> {
        let mut s = String::from(l);
        for (i, w) in colw.iter().enumerate() {
            s.push_str(&"─".repeat(*w));
            s.push_str(if i + 1 == colw.len() { r } else { m });
        }
        Line::from(Span::styled(s, Style::default().fg(theme::DIM)))
    };
    out.push(hline("┌", "┬", "┐"));
    for (ri, row) in rendered.iter().enumerate() {
        let mut spans: Vec<Span> =
            vec![Span::styled("│", Style::default().fg(theme::DIM))];
        for (c, w) in colw.iter().enumerate() {
            let avail = w.saturating_sub(2);
            let cell_spans = row.get(c).cloned().unwrap_or_default();
            let cell_out: Vec<Span<'static>> = if span_width(&cell_spans) <= avail {
                cell_spans
            } else {
                // Too wide after shrinking: truncate the rendered text.
                let flat: String =
                    cell_spans.iter().flat_map(|s| s.content.chars()).collect();
                let mut t: String = flat.chars().take(avail.saturating_sub(1)).collect();
                if avail >= 1 {
                    t.push('…');
                }
                vec![Span::styled(t, Style::default().fg(theme::TEXT))]
            };
            let pad = avail.saturating_sub(span_width(&cell_out));
            spans.push(Span::styled(" ", Style::default().fg(theme::TEXT)));
            spans.extend(cell_out);
            spans.push(Span::styled(
                " ".repeat(pad + 1),
                Style::default().fg(theme::TEXT),
            ));
            spans.push(Span::styled("│", Style::default().fg(theme::DIM)));
        }
        out.push(Line::from(spans));
        if ri == 0 {
            out.push(hline("├", "┼", "┤"));
        }
    }
    out.push(hline("└", "┴", "┘"));
    out
}

/// Total display width (in chars) of a run of spans.
fn span_width(spans: &[Span]) -> usize {
    spans.iter().map(|s| s.content.chars().count()).sum()
}

/// Right-align a diff line number in `numw` columns (blanks when absent).
fn clipnum(n: i64, numw: usize) -> String {
    if n < 0 {
        " ".repeat(numw)
    } else {
        let s = n.to_string();
        " ".repeat(numw.saturating_sub(s.chars().count())) + &s
    }
}

/// Truncate to `w` columns, appending `…` when clipped.
fn clip_cols(s: &str, w: usize) -> String {
    if w == 0 {
        return String::new();
    }
    if s.chars().count() <= w {
        s.to_string()
    } else {
        let mut t: String = s.chars().take(w - 1).collect();
        t.push('…');
        t
    }
}

/// One diff pane cell: dimmed `<num>` gutter + content, padded to `pane_w`, on `bg`.
fn diff_cell(
    num: i64,
    content: &str,
    numw: usize,
    pane_w: usize,
    code_w: usize,
    bg: Color,
) -> Vec<Span<'static>> {
    let c = clip_cols(content, code_w);
    let gutter = format!(" {} ", clipnum(num, numw));
    let pad = pane_w.saturating_sub(1 + numw + 1 + c.chars().count());
    vec![
        Span::styled(gutter, Style::default().bg(bg).add_modifier(Modifier::DIM)),
        Span::styled(
            format!("{c}{}", " ".repeat(pad)),
            Style::default().bg(bg),
        ),
    ]
}

/// Render a ```diff block as a contained card (port of C++ `render_diff_block`).
/// Width >= 100 → side-by-side old|new panes with line-number gutters; narrower →
/// a single banded column. Removed lines get a maroon band, added lines an olive
/// band, sitting on a dark card with top/bottom margins.
fn render_diff_block(lines: &[String], width: usize) -> Vec<Line<'static>> {
    struct Entry {
        kind: char,
        oldn: i64,
        newnum: i64,
        content: String,
    }
    let mut es: Vec<Entry> = Vec::new();
    for ln in lines {
        let ch: Vec<char> = ln.chars().collect();
        let mut e = Entry {
            kind: 'C',
            oldn: -1,
            newnum: -1,
            content: String::new(),
        };
        let tagged = ch.len() > 1 && matches!(ch[0], 'C' | 'D' | 'A') && ch[1] == ' ';
        if tagged {
            let bar = ch.iter().position(|&c| c == '|');
            let (head, content) = match bar {
                Some(b) => (
                    ch[1..b].iter().collect::<String>(),
                    ch[b + 1..].iter().collect::<String>(),
                ),
                None => (ch[1..].iter().collect::<String>(), String::new()),
            };
            let mut nums: Vec<i64> = Vec::new();
            let mut cur: i64 = 0;
            let mut in_num = false;
            for c in head.chars() {
                if c.is_ascii_digit() {
                    cur = cur * 10 + (c as i64 - 48);
                    in_num = true;
                } else if in_num {
                    nums.push(cur);
                    cur = 0;
                    in_num = false;
                }
            }
            if in_num {
                nums.push(cur);
            }
            e.kind = ch[0];
            if e.kind == 'C' && nums.len() >= 2 {
                e.oldn = nums[0];
                e.newnum = nums[1];
            } else if e.kind == 'D' && !nums.is_empty() {
                e.oldn = nums[0];
                e.newnum = nums[0];
            } else if e.kind == 'A' && !nums.is_empty() {
                e.newnum = nums[0];
                e.oldn = nums[0];
            }
            e.content = content;
        } else {
            // plain unified line (model-authored): sign + content, no numbering
            e.kind = if ln.is_empty() || ln.starts_with(' ') {
                'C'
            } else if ln.starts_with('-') {
                'D'
            } else if ln.starts_with('+') {
                'A'
            } else {
                'C'
            };
            e.content = if ln.is_empty() {
                String::new()
            } else {
                ln.chars().skip(1).collect()
            };
        }
        es.push(e);
    }
    if es.is_empty() || width < 12 {
        return Vec::new();
    }

    let numw = es
        .iter()
        .map(|e| {
            let a = if e.oldn >= 0 {
                e.oldn.to_string().chars().count()
            } else {
                0
            };
            let b = if e.newnum >= 0 {
                e.newnum.to_string().chars().count()
            } else {
                0
            };
            a.max(b)
        })
        .max()
        .unwrap_or(1)
        .max(1);

    let box_bg = Color::Rgb(24, 25, 30); // #18191e dark card
    let add_bg = Color::Rgb(30, 52, 34); // #1e3422 olive (added)
    let del_bg = Color::Rgb(58, 30, 32); // #3a1e20 maroon (removed)

    let mut out: Vec<Line<'static>> = Vec::new();
    out.push(Line::from(Span::styled(
        " ".repeat(width),
        Style::default().bg(box_bg),
    )));

    if width >= 100 {
        // Side-by-side: old file left, new file right.
        let pad = 1usize;
        let gap = 3usize;
        let pane_w = (width - 2 * pad - gap) / 2;
        let right_pad = width - pad - gap - 2 * pane_w;
        let code_w = pane_w.saturating_sub(numw + 2);
        let mut i = 0;
        while i < es.len() {
            if es[i].kind == 'C' {
                let mut spans = vec![Span::styled(
                    " ".repeat(pad),
                    Style::default().bg(box_bg),
                )];
                spans.extend(diff_cell(
                    es[i].oldn,
                    &es[i].content,
                    numw,
                    pane_w,
                    code_w,
                    box_bg,
                ));
                spans.push(Span::styled(
                    " ".repeat(gap),
                    Style::default().bg(box_bg),
                ));
                spans.extend(diff_cell(
                    es[i].newnum,
                    &es[i].content,
                    numw,
                    pane_w,
                    code_w,
                    box_bg,
                ));
                spans.push(Span::styled(
                    " ".repeat(right_pad),
                    Style::default().bg(box_bg),
                ));
                out.push(Line::from(spans));
                i += 1;
            } else {
                // A run of removes/adds: pair them row by row.
                let mut dels: Vec<&Entry> = Vec::new();
                let mut adds: Vec<&Entry> = Vec::new();
                while i < es.len() && es[i].kind != 'C' {
                    if es[i].kind == 'D' {
                        dels.push(&es[i]);
                    } else {
                        adds.push(&es[i]);
                    }
                    i += 1;
                }
                let rows = dels.len().max(adds.len());
                for r in 0..rows {
                    let mut spans = vec![Span::styled(
                        " ".repeat(pad),
                        Style::default().bg(box_bg),
                    )];
                    match dels.get(r) {
                        Some(d) => spans.extend(diff_cell(
                            d.oldn,
                            &d.content,
                            numw,
                            pane_w,
                            code_w,
                            del_bg,
                        )),
                        None => spans.push(Span::styled(
                            " ".repeat(pane_w),
                            Style::default().bg(box_bg),
                        )),
                    }
                    spans.push(Span::styled(
                        " ".repeat(gap),
                        Style::default().bg(box_bg),
                    ));
                    match adds.get(r) {
                        Some(a) => spans.extend(diff_cell(
                            a.newnum,
                            &a.content,
                            numw,
                            pane_w,
                            code_w,
                            add_bg,
                        )),
                        None => spans.push(Span::styled(
                            " ".repeat(pane_w),
                            Style::default().bg(box_bg),
                        )),
                    }
                    spans.push(Span::styled(
                        " ".repeat(right_pad),
                        Style::default().bg(box_bg),
                    ));
                    out.push(Line::from(spans));
                }
            }
        }
    } else {
        // Single-column fallback: banded lines on the card.
        for e in &es {
            let bgc = if e.kind == 'D' {
                del_bg
            } else if e.kind == 'A' {
                add_bg
            } else {
                box_bg
            };
            let marker = if e.kind == 'D' {
                '-'
            } else if e.kind == 'A' {
                '+'
            } else {
                ' '
            };
            let n = if e.kind == 'A' { e.newnum } else { e.oldn };
            let c = clip_cols(&e.content, width.saturating_sub(numw + 6));
            let vis = 1 + 1 + 1 + numw + 3 + c.chars().count();
            let pad = if vis < width { width - vis } else { 0 };
            out.push(Line::from(vec![
                Span::styled(format!(" {marker} "), Style::default().bg(bgc)),
                Span::styled(
                    clipnum(n, numw),
                    Style::default().bg(bgc).add_modifier(Modifier::DIM),
                ),
                Span::styled(
                    format!(" | {c}{}", " ".repeat(pad)),
                    Style::default().bg(bgc),
                ),
            ]));
        }
    }
    out.push(Line::from(Span::styled(
        " ".repeat(width),
        Style::default().bg(box_bg),
    )));
    out
}

fn text_line(text: &str) -> (Line<'static>, Vec<String>) {
    // URL segments get link styling; the rest goes through markdown-lite.
    let mut urls = Vec::new();
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut rest = text;
    let base = Style::default();
    loop {
        let pos = rest
            .find("http://")
            .or_else(|| rest.find("https://"));
        let Some(pos) = pos else {
            if !rest.is_empty() {
                spans.extend(md::md_line(rest, base));
            }
            break;
        };
        if pos > 0 {
            let l = md::md_line(&rest[..pos], base);
            spans.extend(l);
        }
        let after = &rest[pos..];
        let end = after
            .find(|c: char| c.is_whitespace())
            .map_or(after.len(), |i| i);
        let url = &after[..end];
        urls.push(url.to_string());
        spans.push(Span::styled(
            url.to_string(),
            // C++ md_link: #56b6c2 teal, foreground only.
            base.fg(Color::Rgb(86, 182, 194)),
        ));
        rest = &after[end..];
    }
    if spans.is_empty() {
        spans.push(Span::raw(String::new()));
    }
    (Line::from(spans), urls)
}

pub fn draw(f: &mut Frame, app: &mut App) {
    let area = f.area();

    // Own the whole screen: paint the brand base first so the terminal's own
    // palette (Ubuntu's aubergine default, etc.) never leaks through the
    // gaps — every machine gets the identical look.
    f.render_widget(
        ratatui::widgets::Block::new().style(Style::default().bg(theme::BASE_BG)),
        area,
    );

    // Tab bar (top row, always shown): one raised/recessed tile per tab with a
    // × close button, plus a trailing + to add one — matching the C++ client.
    let tabbar = Rect::new(area.x, area.y, area.width, 1);
    let (tab_spans, _tab_hits) = tab_bar(&app.tabs, app.active, app.busy);
    f.render_widget(Paragraph::new(Line::from(tab_spans)), tabbar);

    let body = Rect::new(
        area.x,
        area.y + 1,
        area.width,
        area.height.saturating_sub(1),
    );

    if app.entries.is_empty() {
        // Fresh session: the welcome view owns the whole screen (wordmark +
        // composer box + footer), mirroring the legacy C++ TUI.
        draw_welcome(f, app, body);
    } else {
        // Chat view: main pane + optional 30-col right sidebar (C++ parity —
        // the sidebar carries the session title, context-token usage, license,
        // and cwd:branch).
        let side_w = if body.width >= 100 { 30 } else { 0 };
        // One-column gutter between the main pane and the sidebar (C++ parity:
        // main_w = W - side_w - 1) so the composer doesn't butt against it.
        let gutter = if side_w > 0 { 1 } else { 0 };
        // Match that gutter on the left so the composer/message box has equal
        // breathing room on both sides. Kept even without the sidebar so the
        // left margin is identical whether or not the right column is shown.
        let left = 1;
        let main_w = body.width.saturating_sub(side_w + gutter + left);
        let main = Rect::new(body.x + left, body.y, main_w, body.height);
        app.content_x = main.x as usize;
        let [transcript, composer, footer] = Layout::vertical([
            Constraint::Fill(1),
            Constraint::Length(5),
            Constraint::Length(1),
        ])
        .areas(main);

        // Messages render at the full pane width so their box lines up with the
        // composer (both `main_w`, C++ parity) instead of sitting 2 cols narrow.
        let width = transcript.width as usize;
        let render = render_lines(app, width);
        let total = render.lines.len();
        let visible = transcript.height as usize;
        app.total_lines = total;
        app.visible_h = visible;
        app.transcript_w = width;
        app.selectable_ids = render.selectables;
        // A click toggle pins the clicked row so it stays put while the content
        // below it expands/collapses; without this the bottom-anchored view
        // jumps whenever the line count changes.
        let start = if let Some((anchor_idx, anchor_row)) = app.pending_anchor.take() {
            let s = anchor_idx
                .saturating_sub(anchor_row)
                .min(total.saturating_sub(visible));
            app.scroll = total.saturating_sub(visible + s) as u16;
            s
        } else {
            total.saturating_sub(visible + app.scroll as usize)
        };
        let end = (start + visible).min(total);
        let window: Vec<Line> = render.lines[start..end].to_vec();
        f.render_widget(Paragraph::new(window).wrap(Wrap { trim: false }), transcript);

        draw_composer(f, app, composer);
        draw_footer(f, app, footer);

        if side_w > 0 {
            draw_sidebar(
                f,
                app,
                Rect::new(body.x + left + main_w + gutter, body.y, side_w, body.height),
            );
        }
    }

    if app.mention_open {
        draw_mention_menu(f, app);
    }
    if app.settings_open {
        draw_settings(f, app);
    }
    if let Some(p) = &app.picker {
        let fw = f.area().width;
        let fh = f.area().height;
        let w = (fw * 60 / 100).max(20);
        let h = (fh * 50 / 100).max(8);
        let area = ratatui::layout::Rect::new((fw - w) / 2, (fh - h) / 2, w, h);
        f.render_widget(ratatui::widgets::Block::new().style(Style::default().bg(theme::BASE_BG)), area);
        let mut lines: Vec<Line> = Vec::new();
        lines.push(Line::from(Span::styled(
            " models — type to filter, Enter selects, Esc cancels",
            Style::default().fg(theme::PRIMARY),
        )));
        for (i, (_, id)) in p.filtered().iter().enumerate().take(14) {
            let style = if i == p.sel {
                Style::default().fg(theme::ON_COLOR).bg(theme::SECONDARY)
            } else {
                Style::default()
            };
            lines.push(Line::from(Span::styled(format!(" {id} "), style)));
        }
        f.render_widget(
            Paragraph::new(lines).block(Block::bordered().title(" models ")),
            area,
        );
    }
}

/// Which part of the tab bar a mouse click landed on.
#[derive(Clone, Copy, PartialEq)]
pub enum TabHit {
    Label(usize),
    Close(usize),
    Plus,
}

/// Milliseconds since the Unix epoch — the animation clock for the busy
/// indicators (matches the C++ `now_ms`).
fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Braille spinner frames (tab + thinking indicators).
const BRAILLE: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// Current braille spinner frame for `now`.
fn tab_spinner(now: u64) -> &'static str {
    BRAILLE[((now / 100) % 10) as usize]
}

/// The 12-cell "knight rider" busy bar: a bright head ping-pongs across the
/// row with a fading green trail behind it (C++ parity). One `■` span per
/// cell, colored by trail intensity.
fn busy_bar_spans(now: u64) -> Vec<Span<'static>> {
    const CELLS: i64 = 12;
    const TRAIL: i64 = 5;
    const CYCLE: i64 = 2 * (CELLS - 1); // 22
    let step = ((now / 70) % (CYCLE as u64)) as i64;
    let right = step < CELLS;
    let head = if right { step } else { CYCLE - step };
    let mut spans = Vec::with_capacity(CELLS as usize);
    for c in 0..CELLS {
        let dist = if right { head - c } else { c - head };
        let inten = if dist >= 0 && dist < TRAIL {
            1.0 - (dist as f64 / TRAIL as f64)
        } else {
            0.0
        };
        // Muted spring-green comet: deep-ember green rising to a softer head.
        let r = (14.0 + 44.0 * inten) as u8;
        let g = (46.0 + 126.0 * inten) as u8;
        let b = (32.0 + 52.0 * inten) as u8;
        spans.push(Span::styled("■", Style::default().fg(Color::Rgb(r, g, b))));
    }
    spans
}

/// FNV-1a hash (matches the C++ client) — a stable per-string seed so a tab's
/// gradient hue is stable across redraws.
fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Calm peak color for a tab's animated gradient, derived from its title: each
/// tab gets its own hue, stable across redraws. Hues are confined to one cool
/// azure→violet band (not the full wheel) so tabs read as one spectrum.
/// (C++ `tab_peak_rgb` parity: hue 205..274, saturation 0.42, peak 200.)
fn tab_peak_rgb(seed: &str) -> (u8, u8, u8) {
    let hue = 205 + (fnv1a(seed) % 70) as i32; // 205..274 — azure→violet
    let s = 420i32; // saturation ‰ (0.42) — calm, not neon
    let v = 200i32; // peak brightness on the 0..255 channel scale
    let hh = hue / 60; // HSV sector 0..5
    let f = (hue % 60) * 1000 / 60; // fraction within the sector, ‰
    let p = v * (1000 - s) / 1000;
    let q = v * (1000 - s * f / 1000) / 1000;
    let t = v * (1000 - s * (1000 - f) / 1000) / 1000;
    let (r, g, b) = match hh {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    (r as u8, g as u8, b as u8)
}

/// Background colors for a busy tab's animated gradient: one soft band of the
/// peak color drifts left→right→left (ping-pong, ~1 col / 256 ms) across a dark
/// slate base, so the tab always reads alive. Returns one color per displayed
/// character (C++ `gradient_bg` parity, integer-only).
fn gradient_bgs(text: &str, peak: (u8, u8, u8)) -> Vec<Color> {
    const DR: i32 = 38;
    const DG: i32 = 42;
    const DB: i32 = 56; // base — dark slate, matches the strip
    let n = text.chars().count().max(1) as i64;
    // Ping-pong sweep: the band travels left→right then back (triangle wave),
    // staying on-screen the whole time at ~1 col / 256 ms.
    let travel = n * 256; // one-way distance, in 1/256-col units
    let period = if travel > 0 { 2 * travel } else { 1 };
    let pos = (now_ms() as i64) % period;
    let center = if pos < travel { pos } else { period - pos };
    let (ar, ag, ab) = (peak.0 as i32, peak.1 as i32, peak.2 as i32);
    let mut out = Vec::with_capacity(n as usize);
    for col in 0..n {
        let d = (col * 256 - center).abs();
        let v = if d < 768 { 1000 - (d * 1000 / 768) as i32 } else { 0 }; // soft hump
        let r = (DR + (ar - DR) * v / 1000).clamp(0, 255) as u8;
        let g = (DG + (ag - DG) * v / 1000).clamp(0, 255) as u8;
        let b = (DB + (ab - DB) * v / 1000).clamp(0, 255) as u8;
        out.push(Color::Rgb(r, g, b));
    }
    out
}

/// Build the tab bar: one tile per tab (` label × `) — raised + bold when
/// active, recessed + dim when idle — separated by ` │ `, with a trailing `+`
/// to add a tab. When `busy`, the active tab gets a braille spinner on its left
/// edge and an animated color gradient across the tile. Returns the spans to
/// render plus the hit regions (start, end, what) so mouse clicks can switch /
/// close / add tabs.
pub fn tab_bar(
    tabs: &[state::TabState],
    active: usize,
    busy: bool,
) -> (Vec<Span<'static>>, Vec<(usize, usize, TabHit)>) {
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut hits: Vec<(usize, usize, TabHit)> = Vec::new();
    let mut col = 0usize;
    for (i, tab) in tabs.iter().enumerate() {
        let is_active = i == active;
        let bg = if is_active {
            Color::Rgb(44, 46, 58) // raised tile
        } else {
            Color::Rgb(28, 26, 32) // recessed tile
        };
        let title = if tab.title.is_empty() {
            format!("tab {}", i + 1)
        } else {
            tab.title.clone()
        };
        let label: String = title.chars().take(24).collect();
        let lw = label.chars().count();

        let now = now_ms();
        let is_busy = is_active && busy;

        // Braille spinner on the left edge of the busy (streaming) tab.
        if is_busy {
            spans.push(Span::styled(
                format!("{} ", tab_spinner(now)),
                Style::default().fg(theme::SECONDARY),
            ));
            col += 2;
        }

        let start = col;
        if is_busy {
            // Animated gradient across " label × " (C++ busy-tab parity): a soft
            // band of the tab's peak color sweeps left→right→left over a dark
            // slate base. The × is dimmed; the rest rides bold text.
            let body = format!(" {label} × ");
            let bgs = gradient_bgs(&body, tab_peak_rgb(&title));
            let x_idx = 1 + lw + 1; // index of × within body
            for (ci, ch) in body.chars().enumerate() {
                let style = if ci == x_idx {
                    Style::default().fg(theme::DIM).bg(bgs[ci])
                } else {
                    Style::default()
                        .fg(theme::TEXT)
                        .bg(bgs[ci])
                        .add_modifier(Modifier::BOLD)
                };
                spans.push(Span::styled(ch.to_string(), style));
            }
            col += body.chars().count();
            hits.push((start, start + x_idx, TabHit::Label(i)));
            hits.push((start + x_idx, col, TabHit::Close(i)));
        } else {
            // " label "
            let mut label_style =
                Style::default().fg(if is_active { theme::TEXT } else { theme::DIM }).bg(bg);
            if is_active {
                label_style = label_style.add_modifier(Modifier::BOLD);
            }
            spans.push(Span::styled(format!(" {label} "), label_style));
            col += 1 + lw + 1;
            hits.push((start, col, TabHit::Label(i)));

            // "× " close button, riding the same tile background.
            let cstart = col;
            spans.push(Span::styled("× ", Style::default().fg(theme::DIM).bg(bg)));
            col += 2;
            hits.push((cstart, col, TabHit::Close(i)));
        }

        if i + 1 < tabs.len() {
            spans.push(Span::styled(" │ ", Style::default().fg(theme::DIM)));
            col += 3;
        }
    }
    // trailing "+" new-tab button.
    spans.push(Span::raw("  "));
    col += 2;
    spans.push(Span::styled("+", Style::default().fg(theme::SECONDARY)));
    hits.push((col, col + 1, TabHit::Plus));
    (spans, hits)
}

/// Comma-grouped integer, e.g. 541729 -> "541,729" (matches the C++ sidebar).
fn fmt_commas(n: u64) -> String {
    let s = n.to_string();
    let bytes: Vec<u8> = s.into_bytes();
    let mut out = String::with_capacity(bytes.len() + bytes.len() / 3);
    for (i, b) in bytes.iter().enumerate().rev() {
        if i != 0 && (bytes.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(*b as char);
    }
    out.chars().rev().collect()
}

/// Replace control characters (newlines, tabs, …) with spaces so pasted
/// multi-line text can't break the single-line composer layout/background.
fn flat_ctrl(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect()
}

/// Render composer text, expanding `[paste N]` tokens into labelled chips
/// (C++ parity): clipboard images get a green `[Image · N KB]` chip, pasted
/// text a blue `[Text · N lines]` chip. Non-token text uses `base`.
fn composer_spans(text: &str, pastes: &[String], base: Style) -> Vec<Span<'static>> {
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut rest = text;
    loop {
        let Some(pos) = rest.find("[paste ") else {
            if !rest.is_empty() {
                spans.push(Span::styled(flat_ctrl(rest), base));
            }
            break;
        };
        if pos > 0 {
            spans.push(Span::styled(flat_ctrl(&rest[..pos]), base));
        }
        let after = &rest[pos + 7..];
        let close = after.find(']').unwrap_or(after.len());
        let idx: usize = after[..close].trim().parse().unwrap_or(usize::MAX);
        let (label, chip_bg) = match pastes.get(idx) {
            Some(p) if p.starts_with("IMG:") => {
                let c = p
                    .get(4..)
                    .and_then(|s| s.find(':'))
                    .map(|i| i + 4)
                    .unwrap_or(p.len());
                let bytes = p.len().saturating_sub(c + 1) * 3 / 4;
                let label = if bytes >= 1_048_576 {
                    format!("[Image · {} MB]", bytes / 1_048_576)
                } else {
                    format!("[Image · {} KB]", (bytes + 1023) / 1024)
                };
                (label, Color::Rgb(127, 216, 143))
            }
            Some(p) => {
                let lines = p.matches('\n').count() + 1;
                (
                    format!(
                        "[Text · {} {}]",
                        lines,
                        if lines == 1 { "line" } else { "lines" }
                    ),
                    Color::Rgb(92, 156, 245),
                )
            }
            None => ("[Text]".to_string(), Color::Rgb(92, 156, 245)),
        };
        spans.push(Span::styled(
            label,
            Style::default()
                .fg(Color::Rgb(18, 18, 18))
                .bg(chip_bg),
        ));
        let token_end = pos + 7 + close + 1;
        rest = if token_end <= rest.len() {
            &rest[token_end..]
        } else {
            ""
        };
    }
    spans
}

/// Composer: a ┃-accented panel box (C++ style) holding the input — or the
/// "Ask anything…" placeholder when empty — plus a `mode · model` + mic meta
/// row. Five rows: top pad, input, gap, meta, bottom pad.
fn draw_composer(f: &mut Frame, app: &App, area: Rect) {
    let w = area.width as usize;
    if w < 8 {
        return;
    }
    let inner = w - 1; // content width after the ┃ bar
    let bg = theme::PANEL_BG;
    let bar = || Span::styled("┃", Style::default().fg(theme::SECONDARY));
    let pad = || Span::styled(" ".repeat(inner), Style::default().bg(bg));
    let mut lines: Vec<Line> = Vec::new();

    lines.push(Line::from(vec![bar(), pad()])); // top padding

    // Input row.
    let mut input: Vec<Span> = vec![
        bar(),
        Span::styled("  ", Style::default().bg(bg)),
    ];
    if app.composer.is_empty() {
        let ph = "Ask anything…  \"Fix a TODO in the codebase\"";
        let avail = inner.saturating_sub(3);
        let text: String = ph.chars().take(avail).collect();
        let text_w = text.chars().count();
        // Blinking block caret at the caret column (start of input), then the hint.
        input.push(Span::styled(
            " ",
            if app.blink {
                Style::default().bg(theme::TEXT).fg(theme::BASE_BG)
            } else {
                Style::default().bg(bg)
            },
        ));
        input.push(Span::styled(
            text,
            Style::default().fg(theme::DIM).bg(bg),
        ));
        let used = 2 + 1 + text_w;
        input.push(Span::styled(
            " ".repeat(inner.saturating_sub(used)),
            Style::default().bg(bg),
        ));
    } else {
        let caret = app.caret.min(app.composer.chars().count());
        let before: String = app.composer.chars().take(caret).collect();
        let after: String = app.composer.chars().skip(caret).collect();
        let base = Style::default().fg(theme::TEXT).bg(bg);
        let before_spans = composer_spans(&before, &app.pastes, base);
        let after_spans = composer_spans(&after, &app.pastes, base);
        let bw: usize = before_spans.iter().map(|s| s.content.chars().count()).sum();
        let aw: usize = after_spans.iter().map(|s| s.content.chars().count()).sum();
        input.extend(before_spans);
        input.push(Span::styled(
            " ",
            if app.blink {
                Style::default().bg(theme::TEXT).fg(theme::BASE_BG)
            } else {
                Style::default().bg(bg)
            },
        ));
        input.extend(after_spans);
        let used = 2 + bw + 1 + aw;
        input.push(Span::styled(
            " ".repeat(inner.saturating_sub(used)),
            Style::default().bg(bg),
        ));
    }
    lines.push(Line::from(input));

    lines.push(Line::from(vec![bar(), pad()])); // gap

    // Meta row: mode · model on the left, mic on the right.
    let mode = if app.agent_mode { "Build" } else { "Plan" };
    let model = if app.cfg.model.is_empty() {
        "(server default)"
    } else {
        app.cfg.model.as_str()
    };
    let mic = match app.mic_mode {
        MicMode::Recording => "●",
        MicMode::Transcribing => "…",
        MicMode::Idle => "🎤",
    };
    let mic_w = if mic == "🎤" { 2 } else { mic.chars().count() };
    let gap = inner.saturating_sub(
        2 + mode.chars().count() + 3 + model.chars().count() + mic_w + 2,
    );
    lines.push(Line::from(vec![
        bar(),
        Span::styled("  ", Style::default().bg(bg)),
        Span::styled(
            mode.to_string(),
            Style::default().fg(theme::PRIMARY).bg(bg),
        ),
        Span::styled(" · ", Style::default().fg(theme::DIM).bg(bg)),
        Span::styled(
            model.to_string(),
            Style::default().fg(theme::MUTED).bg(bg),
        ),
        Span::styled(" ".repeat(gap), Style::default().bg(bg)),
        Span::styled(
            mic.to_string(),
            Style::default().fg(theme::MUTED).bg(bg),
        ),
        Span::styled("  ", Style::default().bg(bg)),
    ]));

    lines.push(Line::from(vec![bar(), pad()])); // bottom padding

    f.render_widget(Paragraph::new(lines), area);
}

/// Footer: token usage on the left, busy status when streaming, key hints on
/// the right (C++ parity).
fn draw_footer(f: &mut Frame, app: &App, area: Rect) {
    let w = area.width as usize;
    let usage = if app.ctx_tokens > 0 {
        format!(
            "{} ({}%)",
            fmt_commas(app.ctx_tokens),
            app.ctx_tokens * 100 / app.ctx_max.max(1)
        )
    } else {
        String::new()
    };
    let hints = "shift+tab agents   / commands   @ files   ctrl+p";
    let mut spans = vec![Span::styled(
        usage.clone(),
        Style::default().fg(theme::TEXT),
    )];
    let mut left_w = usage.chars().count();
    if app.busy {
        let status = if app.status.is_empty() {
            "Thinking…"
        } else {
            app.status.as_str()
        };
        // usage  [knight-rider bar]  status  (C++ footer parity)
        spans.push(Span::raw("  "));
        spans.extend(busy_bar_spans(now_ms()));
        spans.push(Span::styled(
            format!("  {status}"),
            Style::default().fg(theme::MUTED),
        ));
        left_w += 16 + status.chars().count();
    }
    let hints_w = hints.chars().count();
    if w >= left_w + hints_w + 2 {
        let gap = w - left_w - hints_w;
        spans.push(Span::raw(" ".repeat(gap)));
        spans.push(Span::styled(
            hints.to_string(),
            Style::default().fg(theme::DIM),
        ));
    }
    f.render_widget(Paragraph::new(Line::from(spans)), area);
}

/// Right-hand sidebar: session title, context-token usage, license notice, and
/// cwd:branch — on the darker sidebar background (C++ parity).
fn draw_sidebar(f: &mut Frame, app: &App, area: Rect) {
    let w = area.width as usize;
    if w < 8 {
        return;
    }
    let h = area.height as usize;
    let bg = theme::SIDEBAR_BG;
    let text_w = w.saturating_sub(4);
    let row = |content: String, fg: Color, bold: bool| -> Line<'static> {
        let mut style = Style::default().fg(fg).bg(bg);
        if bold {
            style = style.add_modifier(Modifier::BOLD);
        }
        let content_w = content.chars().count();
        let mut spans = vec![Span::styled("  ", Style::default().bg(bg))];
        spans.push(Span::styled(content, style));
        spans.push(Span::styled(
            " ".repeat(w.saturating_sub(2 + content_w)),
            Style::default().bg(bg),
        ));
        Line::from(spans)
    };

    let mut lines: Vec<Line> = Vec::new();
    let title = app
        .tabs
        .get(app.active)
        .map(|t| t.title.clone())
        .filter(|t| !t.is_empty())
        .unwrap_or_else(|| "New session".to_string());
    for l in wrap_owned(&title, text_w) {
        lines.push(row(l, theme::TEXT, true));
    }
    lines.push(row(String::new(), theme::TEXT, false));
    lines.push(row("Context".to_string(), theme::DIM, false));
    lines.push(row(
        format!("{} tokens", fmt_commas(app.ctx_tokens)),
        theme::TEXT,
        false,
    ));
    if app.ctx_max > 0 {
        lines.push(row(
            format!("{}% used", app.ctx_tokens * 100 / app.ctx_max),
            theme::TEXT,
            false,
        ));
    }

    let license = "Sophia Code is Sophia Business License 1.0 (SBL-1.0) by Bob Reyes @oliverbob on github. Non-commercial or small business use only for companies not exceeding $1M capital. For usage beyond $1M business, requires an enterprise license.";
    let lic_lines = wrap_owned(license, text_w);
    let cwd = welcome_cwd();
    let blanks = h.saturating_sub(lines.len() + lic_lines.len() + 1);
    for _ in 0..blanks {
        lines.push(row(String::new(), theme::DIM, false));
    }
    for l in lic_lines {
        lines.push(row(l, theme::DIM, false));
    }
    lines.push(row(cwd, theme::DIM, false));

    f.render_widget(Paragraph::new(lines), area);
}

/// The opencode-style welcome view: centered wordmark in the upper third, a
/// composer box (blue ┃ accent + panel bg) with the "Ask anything…" placeholder
/// or the live input, a `mode · model` meta line, a cwd+hints footer, and a
/// version badge bottom-right. Mirrors the legacy C++ TUI welcome.
#[allow(non_snake_case)] // W/H mirror the C++ reference's width/height locals
fn draw_welcome(f: &mut Frame, app: &mut App, area: Rect) {
    let W = area.width as usize;
    let H = area.height as usize;
    app.selectable_ids.clear();
    if W < 12 || H < 12 {
        return;
    }
    let accent = || Style::default().fg(theme::SECONDARY);
    let panel = || Style::default().bg(theme::PANEL_BG);

    // Wordmark, upper third (C++ ltop = (H - 8) / 3).
    let ltop = H.saturating_sub(8) / 3;
    for (r, line) in theme::logo_lines(W).into_iter().enumerate() {
        let y = area.y + ltop as u16 + r as u16;
        if y < area.y + area.height {
            f.render_widget(
                Paragraph::new(line),
                Rect::new(area.x, y, area.width, 1),
            );
        }
    }

    // Composer box (C++ ctop = ltop + 7).
    let cw = std::cmp::min(W.saturating_sub(8), 72);
    let cl = W.saturating_sub(cw) / 2;
    let ctop = ltop + 7;
    let inner = cw.saturating_sub(1); // panel content width after the ┃

    let mut box_lines: Vec<Line<'static>> = Vec::new();
    let row = |content: Vec<Span<'static>>| -> Line<'static> {
        let mut spans = vec![Span::raw(" ".repeat(cl)), Span::styled("┃", accent())];
        spans.extend(content);
        Line::from(spans)
    };
    let fill = || row(vec![Span::styled(" ".repeat(inner), panel())]);

    box_lines.push(fill()); // top accent
    if app.composer.is_empty() {
        let ph = "Ask anything…  \"What is the tech stack of this project?\"";
        let avail = inner.saturating_sub(3);
        let text: String = ph.chars().take(avail).collect();
        let used = 2 + 1 + text.chars().count();
        box_lines.push(row(vec![
            Span::styled("  ", panel()),
            // Blinking block caret at the caret column (start of input).
            Span::styled(
                " ",
                if app.blink {
                    Style::default().bg(theme::TEXT).fg(theme::BASE_BG)
                } else {
                    panel()
                },
            ),
            Span::styled(
                text,
                Style::default().fg(theme::DIM).bg(theme::PANEL_BG),
            ),
            Span::styled(" ".repeat(inner.saturating_sub(used)), panel()),
        ]));
    } else {
        let caret = app.caret.min(app.composer.chars().count());
        let before: String = app.composer.chars().take(caret).collect();
        let after: String = app.composer.chars().skip(caret).collect();
        let base = Style::default().fg(theme::TEXT).bg(theme::PANEL_BG);
        let before_spans = composer_spans(&before, &app.pastes, base);
        let after_spans = composer_spans(&after, &app.pastes, base);
        let bw: usize = before_spans.iter().map(|s| s.content.chars().count()).sum();
        let aw: usize = after_spans.iter().map(|s| s.content.chars().count()).sum();
        let used = 2 + bw + 1 + aw;
        let mut row_spans = vec![Span::styled("  ", panel())];
        row_spans.extend(before_spans);
        row_spans.push(Span::styled(
            " ",
            if app.blink {
                Style::default().bg(theme::TEXT).fg(theme::BASE_BG)
            } else {
                Style::default().bg(theme::PANEL_BG)
            },
        ));
        row_spans.extend(after_spans);
        row_spans.push(Span::styled(
            " ".repeat(inner.saturating_sub(used)),
            panel(),
        ));
        box_lines.push(row(row_spans));
    }
    box_lines.push(fill()); // mid accent
    let mode = if app.agent_mode { "Build" } else { "Plan" };
    let model = if app.cfg.model.is_empty() {
        "(server default)"
    } else {
        app.cfg.model.as_str()
    };
    let mic = match app.mic_mode {
        MicMode::Recording => "●",
        MicMode::Transcribing => "…",
        MicMode::Idle => "🎤",
    };
    // Right-align the mic near the composer's right edge (the C++ reference
    // does the same) and fill the panel bg across the full row, so there's no
    // default-bg gap trailing the icon.
    let mode_w = mode.chars().count();
    let model_w = model.chars().count();
    let mic_w = if mic == "🎤" { 2 } else { mic.chars().count() };
    // layout: 2 (lead) + mode + 3 (" · ") + model + gap + mic + 2 (trail) == inner
    let gap = inner.saturating_sub(2 + mode_w + 3 + model_w + mic_w + 2);
    let pbg = || Style::default().bg(theme::PANEL_BG);
    box_lines.push(row(vec![
        Span::styled("  ", pbg()),
        Span::styled(
            mode.to_string(),
            Style::default().fg(theme::RED).bg(theme::PANEL_BG),
        ),
        Span::styled(
            " · ",
            Style::default().fg(theme::DIM).bg(theme::PANEL_BG),
        ),
        Span::styled(
            model.to_string(),
            Style::default().fg(theme::TEXT).bg(theme::PANEL_BG),
        ),
        Span::styled(" ".repeat(gap), pbg()),
        Span::styled(
            mic.to_string(),
            Style::default().fg(theme::MUTED).bg(theme::PANEL_BG),
        ),
        Span::styled("  ", pbg()),
    ]));
    box_lines.push(fill()); // bottom accent

    let nbox = box_lines.len();
    for (i, line) in box_lines.into_iter().enumerate() {
        let y = area.y + ctop as u16 + i as u16;
        if y < area.y + area.height {
            f.render_widget(Paragraph::new(line), Rect::new(area.x, y, area.width, 1));
        }
    }

    // Footer: cwd(:branch) left, key hints right (within the composer width).
    let footer_y = area.y + (ctop + nbox) as u16;
    if footer_y < area.y + area.height {
        let loc = welcome_cwd();
        let loc_w = loc.chars().count();
        let hints = "shift+tab agents   / commands   @ files   ctrl+p";
        let mut fspans = vec![
            Span::raw(" ".repeat(cl)),
            Span::styled(loc, Style::default().fg(theme::DIM)),
        ];
        let hints_w = hints.chars().count();
        if cw >= loc_w + hints_w + 2 {
            fspans.push(Span::raw(" ".repeat(cw - loc_w - hints_w)));
            fspans.push(Span::styled(hints.to_string(), Style::default().fg(theme::DIM)));
        }
        f.render_widget(
            Paragraph::new(Line::from(fspans)),
            Rect::new(area.x, footer_y, area.width, 1),
        );
    }

    // Version badge, bottom-right.
    let ver = env!("CARGO_PKG_VERSION");
    if W >= 64 && H >= 1 {
        let vy = area.y + H as u16 - 1;
        let col = W.saturating_sub(2 + ver.chars().count());
        f.render_widget(
            Paragraph::new(Line::from(vec![
                Span::raw(" ".repeat(col)),
                Span::styled(ver.to_string(), Style::default().fg(theme::DIM)),
            ])),
            Rect::new(area.x, vy, area.width, 1),
        );
    }
}

/// Current directory (home-abbreviated) plus the git branch, if any — the
/// welcome footer's left-hand label.
fn welcome_cwd() -> String {
    let cwd = std::env::current_dir().unwrap_or_default();
    let mut out = cwd.to_string_lossy().to_string();
    if let Ok(home) = std::env::var("HOME") {
        if let Some(rest) = out.strip_prefix(home.as_str()) {
            out = format!("~{rest}");
        }
    }
    if let Some(branch) = git_branch(&cwd) {
        out = format!("{out}:{branch}");
    }
    out
}

/// Walk up from `start` to the nearest git repo and return its branch — the
/// same thing `git rev-parse --abbrev-ref HEAD` reports (which the C++ client
/// uses for this footer). Handles `.git/` directories and `.git` files
/// (worktrees/submodules). None outside a repo or on a detached HEAD.
fn git_branch(start: &std::path::Path) -> Option<String> {
    let mut current = Some(start);
    while let Some(d) = current {
        let git = d.join(".git");
        if let Some(b) = read_head(&git.join("HEAD")) {
            return Some(b);
        }
        if let Ok(content) = std::fs::read_to_string(&git) {
            if let Some(rel) = content.trim().strip_prefix("gitdir:") {
                let mut gd = std::path::PathBuf::from(rel.trim());
                if gd.is_relative() {
                    gd = d.join(gd);
                }
                if let Some(b) = read_head(&gd.join("HEAD")) {
                    return Some(b);
                }
            }
        }
        current = d.parent();
    }
    None
}

fn read_head(head: &std::path::Path) -> Option<String> {
    std::fs::read_to_string(head)
        .ok()?
        .trim()
        .strip_prefix("ref: refs/heads/")
        .map(|b| b.to_string())
}

fn fmt_k(v: u64) -> String {
    if v >= 1_048_576 {
        format!("{}M", v / 1_048_576)
    } else if v >= 1024 {
        format!("{}k", v / 1024)
    } else {
        v.to_string()
    }
}

pub fn draw_mention_menu(f: &mut Frame, app: &App) {
    let n = app.mention_cands.len().min(8);
    if n == 0 {
        return;
    }
    let h = (n + 2) as u16;
    let area = ratatui::layout::Rect::new(
        1,
        f.area().height.saturating_sub(4 + h),
        44.min(f.area().width.saturating_sub(2)),
        h,
    );
    f.render_widget(ratatui::widgets::Block::new().style(Style::default().bg(theme::BASE_BG)), area);
    let mut lines: Vec<Line> = Vec::new();
    lines.push(Line::from(Span::styled(
        " mentions (Enter inserts, Esc dismisses) ",
        Style::default().fg(theme::PRIMARY),
    )));
    for (i, c) in app.mention_cands.iter().take(n).enumerate() {
        let style = if i == app.mention_sel {
            Style::default().fg(theme::ON_COLOR).bg(theme::SECONDARY)
        } else {
            Style::default()
        };
        lines.push(Line::from(Span::styled(format!(" {c} "), style)));
    }
    f.render_widget(Paragraph::new(lines).block(Block::bordered()), area);
}

pub fn draw_settings(f: &mut Frame, app: &App) {
    let ctx_count = app.tabs.get(app.active).map(|t| t.contexts.len()).unwrap_or(0);
    let rows_total = 4 + ctx_count;
    let h = ((rows_total + 2) as u16).min(f.area().height.saturating_sub(2));
    let w = 58.min(f.area().width.saturating_sub(2));
    let area = ratatui::layout::Rect::new(
        (f.area().width.saturating_sub(w)) / 2,
        (f.area().height.saturating_sub(h)) / 2,
        w,
        h,
    );
    f.render_widget(ratatui::widgets::Block::new().style(Style::default().bg(theme::BASE_BG)), area);
    let mut lines: Vec<Line> = Vec::new();
    lines.push(Line::from(Span::styled(
        " Sophia settings ",
        Style::default().fg(theme::PRIMARY).add_modifier(Modifier::BOLD),
    )));
    let verbosity = if app.cfg.verbosity.is_empty() {
        "off".to_string()
    } else {
        app.cfg.verbosity.clone()
    };
    let rows = [
        format!("Verbosity        {verbosity}   (left/right)"),
        format!(
            "Compact input    {}   (left/right)",
            if app.cfg.compact_in > 0 { fmt_k(app.cfg.compact_in as u64) } else { "off".to_string() }
        ),
        format!("Compact output   {} chars   (left/right)", fmt_k(app.cfg.compact_out as u64)),
    ];
    for (i, r) in rows.iter().enumerate() {
        let style = if i == app.settings_sel {
            Style::default().fg(theme::ON_COLOR).bg(theme::SECONDARY)
        } else {
            Style::default()
        };
        lines.push(Line::from(Span::styled(format!(" {r} "), style)));
    }
    lines.push(Line::from(Span::styled(
        format!(" Contexts ({}):", ctx_count),
        Style::default().fg(theme::DIM),
    )));
    if let Some(t) = app.tabs.get(app.active) {
        for (i, c) in t.contexts.iter().enumerate() {
            let row_idx = 3 + i;
            let label: String = c.lines().next().unwrap_or("").chars().take(40).collect();
            let style = if row_idx == app.settings_sel {
                Style::default().fg(theme::ON_COLOR).bg(theme::SECONDARY)
            } else {
                Style::default()
            };
            lines.push(Line::from(Span::styled(
                format!("  {label}  (x deletes) "),
                style,
            )));
        }
    }
    let add_row = 3 + ctx_count;
    let add_label = if app.settings_add {
        format!("  add context: {}█ ", app.settings_add_buf)
    } else {
        "  + add context   (Enter) ".to_string()
    };
    let style = if add_row == app.settings_sel {
        Style::default().fg(theme::ON_COLOR).bg(theme::SECONDARY)
    } else {
        Style::default()
    };
    lines.push(Line::from(Span::styled(format!(" {add_label}"), style)));
    lines.push(Line::from(Span::styled(
        "  Esc close",
        Style::default().fg(theme::DIM),
    )));
    f.render_widget(
        Paragraph::new(lines).block(Block::bordered().title(" settings ")),
        area,
    );
}
