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

    for (ei, entry) in app.entries.iter().enumerate() {
        match entry.role {
            state::Role::User => {
                let mut first = true;
                for w in wrap_owned(&entry.text, width.saturating_sub(6)) {
                    let prefix = if first { "you> " } else { "      " };
                    first = false;
                    lines.push(Line::from(vec![
                        Span::styled(
                            prefix,
                            Style::default().fg(theme::SECONDARY).add_modifier(Modifier::BOLD),
                        ),
                        Span::raw(w),
                    ]));
                }
                if !entry.attachments.is_empty() {
                    let row = lines.len();
                    let mut spans: Vec<Span> = vec![Span::styled(
                        "  📎 ",
                        Style::default().fg(Color::DarkGray),
                    )];
                    let mut col = 5usize;
                    for (ci, a) in entry.attachments.iter().enumerate() {
                        let label = if let Some(p) = a.strip_prefix("imagefile:") {
                            format!(
                                "img:{}",
                                std::path::Path::new(p)
                                    .file_name()
                                    .map(|f| f.to_string_lossy().to_string())
                                    .unwrap_or_else(|| p.to_string())
                            )
                        } else if let Some(p) = a.strip_prefix("file:") {
                            std::path::Path::new(p)
                                .file_name()
                                .map(|f| f.to_string_lossy().to_string())
                                .unwrap_or_else(|| p.to_string())
                        } else if let Some(c) = a.strip_prefix("clip:") {
                            format!("clip:{}", c.chars().take(30).collect::<String>())
                        } else {
                            a.clone()
                        };
                        let start = col;
                        spans.push(Span::styled(
                            format!(" {label} "),
                            Style::default().fg(Color::Black).bg(Color::Cyan),
                        ));
                        col += label.chars().count() + 2;
                        attach_hits.push((row, ei, ci, start, label.chars().count() + 2));
                    }
                    lines.push(Line::from(spans));
                }
            }
            state::Role::Assistant => {
                if !entry.reasoning.is_empty() {
                    let row = lines.len();
                    let mark = if entry.think_open { "▾" } else { "▸" };
                    lines.push(Line::from(Span::styled(
                        format!("· Thought {mark} (click or Tab+Enter)"),
                        Style::default().fg(Color::DarkGray).add_modifier(Modifier::ITALIC),
                    )));
                    thought_hits.push((row, ei));
                    selectables.push(SelId::Thought(ei));
                    if entry.think_open {
                        for w in wrap_owned(&entry.reasoning, width.saturating_sub(4)) {
                            lines.push(Line::from(Span::styled(
                                w,
                                Style::default().fg(Color::DarkGray),
                            )));
                        }
                    }
                }
                for block in md::blocks(&entry.text) {
                    match block {
                        md::Block::Text(t) => {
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
                                Style::default().fg(Color::DarkGray),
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
                    }
                }
                if !entry.tools.is_empty() {
                    let row = lines.len();
                    let mark = if entry.tools_open { "−" } else { "+" };
                    lines.push(Line::from(Span::styled(
                        format!("  {mark} {} tool call(s)", entry.tools.len()),
                        Style::default().fg(Color::DarkGray),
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
                            let first_line = tool.args.lines().next().unwrap_or("");
                            let head: String = first_line.chars().take(80).collect();
                            lines.push(Line::from(vec![
                                Span::styled(
                                    format!("    {mark} {} ", tool.name),
                                    Style::default().fg(Color::Cyan),
                                ),
                                Span::styled(head, Style::default().fg(Color::DarkGray)),
                            ]));
                            tool_hits.push((row, ei, ti));
                            selectables.push(SelId::Tool(ei, ti));
                            if tool.expanded {
                                let body = tool.result.as_deref().unwrap_or("(pending)");
                                for w in wrap_owned(body, width.saturating_sub(8)) {
                                    lines.push(Line::from(Span::styled(
                                        w,
                                        Style::default().fg(Color::DarkGray),
                                    )));
                                }
                            }
                        }
                    }
                }
                if !entry.text.is_empty() {
                    let row = lines.len();
                    lines.push(Line::from(Span::styled(
                        "  [ copy ]",
                        Style::default().fg(Color::DarkGray).add_modifier(Modifier::UNDERLINED),
                    )));
                    copy_hits.push((row, ei));
                }
            }
            state::Role::Info => {
                for w in wrap_owned(&entry.text, width) {
                    lines.push(Line::from(Span::styled(
                        w,
                        Style::default().fg(Color::Yellow),
                    )));
                }
            }
        }
    }

    let mut jump_line = None;
    if app.scroll > 0 {
        jump_line = Some(lines.len());
        lines.push(Line::from(Span::styled(
            "  ↓ jump to latest",
            Style::default().fg(Color::Blue).add_modifier(Modifier::UNDERLINED),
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
            base.fg(Color::Blue).add_modifier(Modifier::UNDERLINED),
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

    // Tab bar (top row, always shown): one raised/recessed tile per tab with a
    // × close button, plus a trailing + to add one — matching the C++ client.
    let tabbar = Rect::new(area.x, area.y, area.width, 1);
    let (tab_spans, _tab_hits) = tab_bar(&app.tabs, app.active);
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
        let [transcript, composer, status] = Layout::vertical([
            Constraint::Fill(1),
            Constraint::Length(3),
            Constraint::Length(1),
        ])
        .areas(body);

        let width = transcript.width.saturating_sub(2) as usize;
        let render = render_lines(app, width);
        let total = render.lines.len();
        let visible = transcript.height as usize;
        app.total_lines = total;
        app.visible_h = visible;
        app.selectable_ids = render.selectables;
        let start = total.saturating_sub(visible + app.scroll as usize);
        let end = (start + visible).min(total);
        let window: Vec<Line> = render.lines[start..end].to_vec();
        f.render_widget(Paragraph::new(window).wrap(Wrap { trim: false }), transcript);

        f.render_widget(
            Paragraph::new(composer_line(app)).block(Block::bordered().title(" input ")),
            composer,
        );

        let mode = if app.agent_mode { "build" } else { "plan" };
        let mic = match app.mic_mode {
            MicMode::Recording => {
                let secs = app.mic_start.map(|s| s.elapsed().as_secs()).unwrap_or(0);
                format!(" · ● {}:{:02}", secs / 60, secs % 60)
            }
            MicMode::Transcribing => " · …".to_string(),
            MicMode::Idle => String::new(),
        };
        let ctx = if app.ctx_tokens > 0 {
            format!(" · {} ({}%)", fmt_k(app.ctx_tokens), app.ctx_tokens * 100 / app.ctx_max.max(1))
        } else {
            String::new()
        };
        let tail = if app.busy {
            format!(" · {}", app.status)
        } else {
            String::new()
        };
        let model = if app.cfg.model.is_empty() {
            "(server default)"
        } else {
            app.cfg.model.as_str()
        };
        f.render_widget(
            Paragraph::new(Line::from(Span::styled(
                format!(" {mode} · {model}{tail}{mic}{ctx}"),
                Style::default().fg(theme::DIM),
            ))),
            status,
        );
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
        f.render_widget(ratatui::widgets::Clear, area);
        let mut lines: Vec<Line> = Vec::new();
        lines.push(Line::from(Span::styled(
            " models — type to filter, Enter selects, Esc cancels",
            Style::default().fg(Color::Yellow),
        )));
        for (i, (_, id)) in p.filtered().iter().enumerate().take(14) {
            let style = if i == p.sel {
                Style::default().fg(Color::Black).bg(Color::Cyan)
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

/// Build the tab bar: one tile per tab (` label × `) — raised + bold when
/// active, recessed + dim when idle — separated by ` │ `, with a trailing `+`
/// to add a tab. Returns the spans to render plus the hit regions
/// (start, end, what) so mouse clicks can switch / close / add tabs.
pub fn tab_bar(
    tabs: &[state::TabState],
    active: usize,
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

        // " label "
        let start = col;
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
        let avail = inner.saturating_sub(2);
        let text: String = ph.chars().take(avail).collect();
        let used = 2 + text.chars().count();
        box_lines.push(row(vec![
            Span::styled("  ", panel()),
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
        let used = 2 + before.chars().count() + 1 + after.chars().count();
        box_lines.push(row(vec![
            Span::styled("  ", panel()),
            Span::styled(
                before,
                Style::default().fg(theme::TEXT).bg(theme::PANEL_BG),
            ),
            Span::styled(" ", Style::default().bg(Color::Gray).fg(Color::Black)),
            Span::styled(
                after,
                Style::default().fg(theme::TEXT).bg(theme::PANEL_BG),
            ),
            Span::styled(" ".repeat(inner.saturating_sub(used)), panel()),
        ]));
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

fn composer_line(app: &App) -> Line<'static> {
    let caret = app.caret.min(app.composer.chars().count());
    let before: String = app.composer.chars().take(caret).collect();
    let after: String = app.composer.chars().skip(caret).collect();
    Line::from(vec![
        Span::raw(before),
        Span::styled(" ", Style::default().bg(Color::Gray).fg(Color::Black)),
        Span::raw(after),
    ])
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
    f.render_widget(ratatui::widgets::Clear, area);
    let mut lines: Vec<Line> = Vec::new();
    lines.push(Line::from(Span::styled(
        " mentions (Enter inserts, Esc dismisses) ",
        Style::default().fg(Color::Yellow),
    )));
    for (i, c) in app.mention_cands.iter().take(n).enumerate() {
        let style = if i == app.mention_sel {
            Style::default().fg(Color::Black).bg(Color::Cyan)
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
    f.render_widget(ratatui::widgets::Clear, area);
    let mut lines: Vec<Line> = Vec::new();
    lines.push(Line::from(Span::styled(
        " Sophia settings ",
        Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD),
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
            Style::default().fg(Color::Black).bg(Color::Cyan)
        } else {
            Style::default()
        };
        lines.push(Line::from(Span::styled(format!(" {r} "), style)));
    }
    lines.push(Line::from(Span::styled(
        format!(" Contexts ({}):", ctx_count),
        Style::default().fg(Color::DarkGray),
    )));
    if let Some(t) = app.tabs.get(app.active) {
        for (i, c) in t.contexts.iter().enumerate() {
            let row_idx = 3 + i;
            let label: String = c.lines().next().unwrap_or("").chars().take(40).collect();
            let style = if row_idx == app.settings_sel {
                Style::default().fg(Color::Black).bg(Color::Cyan)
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
        Style::default().fg(Color::Black).bg(Color::Cyan)
    } else {
        Style::default()
    };
    lines.push(Line::from(Span::styled(format!(" {add_label}"), style)));
    lines.push(Line::from(Span::styled(
        "  Esc close",
        Style::default().fg(Color::DarkGray),
    )));
    f.render_widget(
        Paragraph::new(lines).block(Block::bordered().title(" settings ")),
        area,
    );
}
