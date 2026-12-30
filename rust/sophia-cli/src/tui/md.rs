// Markdown-lite rendering: inline bold/italic/code, fenced code blocks with
// basic syntax coloring. Deliberately small — full CommonMark is out of scope.

use super::theme;
use ratatui::{
    style::{Color, Modifier, Style},
    text::Span,
};

const KEYWORDS: &[&str] = &[
    "fn", "let", "mut", "pub", "use", "mod", "struct", "enum", "impl", "trait", "for", "while",
    "loop", "match", "if", "else", "return", "const", "static", "type", "as", "in", "ref",
    "move", "async", "await", "unsafe", "where", "dyn", "crate", "super", "self", "Self", "def",
    "class", "import", "from", "try", "except", "with", "lambda", "yield", "global", "pass",
    "raise", "elif", "None", "True", "False", "null", "true", "false", "func", "var", "go",
    "chan", "select", "switch", "case", "default", "break", "continue", "new", "delete", "this",
    "void", "int", "float", "double", "char", "bool", "string", "String", "vector", "map",
    "template", "typename", "namespace", "using", "include", "define", "ifdef", "endif",
    "pragma", "inline", "extern", "register", "volatile", "signed", "unsigned", "long", "short",
    "sizeof", "typedef", "union", "union", "goto", "constexpr", "nullptr", "override", "final",
    "virtual", "public", "private", "protected", "friend", "operator", "throw", "catch",
];

fn is_ident(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Color one line of code: keywords, strings, comments, numbers.
pub fn code_line(line: &str) -> Vec<Span<'static>> {
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut plain = String::new();
    let chars: Vec<char> = line.chars().collect();
    let mut i = 0;
    let flush = |plain: &mut String, spans: &mut Vec<Span<'static>>| {
        if !plain.is_empty() {
            spans.push(Span::raw(std::mem::take(plain)));
        }
    };
    while i < chars.len() {
        let c = chars[i];
        if c == '#' || (c == '/' && i + 1 < chars.len() && chars[i + 1] == '/') {
            flush(&mut plain, &mut spans);
            let rest: String = chars[i..].iter().collect();
            spans.push(Span::styled(rest, Style::default().fg(theme::MUTED)));
            break;
        }
        if c == '"' || c == '\'' {
            let quote = c;
            flush(&mut plain, &mut spans);
            let mut lit = String::new();
            lit.push(c);
            i += 1;
            while i < chars.len() {
                lit.push(chars[i]);
                if chars[i] == '\\' && i + 1 < chars.len() {
                    i += 1;
                    lit.push(chars[i]);
                } else if chars[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            spans.push(Span::styled(lit, Style::default().fg(theme::GREEN)));
            continue;
        }
        if c.is_ascii_digit() && (i == 0 || !is_ident(chars[i - 1])) {
            flush(&mut plain, &mut spans);
            let mut num = String::new();
            while i < chars.len()
                && (chars[i].is_ascii_digit()
                    || chars[i] == '.'
                    || chars[i] == 'x'
                    || chars[i].is_ascii_hexdigit())
            {
                num.push(chars[i]);
                i += 1;
            }
            spans.push(Span::styled(num, Style::default().fg(theme::ACCENT)));
            continue;
        }
        if is_ident(c) {
            let start = i;
            while i < chars.len() && is_ident(chars[i]) {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            if KEYWORDS.contains(&word.as_str()) {
                flush(&mut plain, &mut spans);
                spans.push(Span::styled(
                    word,
                    Style::default().fg(theme::SECONDARY).add_modifier(Modifier::BOLD),
                ));
            } else {
                plain.push_str(&word);
            }
            continue;
        }
        plain.push(c);
        i += 1;
    }
    flush(&mut plain, &mut spans);
    if spans.is_empty() {
        spans.push(Span::raw(String::new()));
    }
    spans
}

// ── LaTeX → Unicode math (port of sophon/markdown.cpp ltx::to_unicode) ──────

/// Unicode superscript for one char, if one exists.
fn sup_ch(c: char) -> Option<&'static str> {
    Some(match c {
        '0' => "⁰", '1' => "¹", '2' => "²", '3' => "³", '4' => "⁴",
        '5' => "⁵", '6' => "⁶", '7' => "⁷", '8' => "⁸", '9' => "⁹",
        '+' => "⁺", '-' => "⁻", '=' => "⁼", '(' => "⁽", ')' => "⁾",
        'n' => "ⁿ", 'i' => "ⁱ", 'x' => "ˣ", 't' => "ᵗ", 'a' => "ᵃ",
        'k' => "ᵏ", 'm' => "ᵐ", 's' => "ˢ", 'p' => "ᵖ",
        _ => return None,
    })
}

/// Unicode subscript for one char, if one exists.
fn sub_ch(c: char) -> Option<&'static str> {
    Some(match c {
        '0' => "₀", '1' => "₁", '2' => "₂", '3' => "₃", '4' => "₄",
        '5' => "₅", '6' => "₆", '7' => "₇", '8' => "₈", '9' => "₉",
        '+' => "₊", '-' => "₋", '=' => "₌", '(' => "₍", ')' => "₎",
        'a' => "ₐ", 'e' => "ₑ", 'o' => "ₒ", 'x' => "ₓ", 'h' => "ₕ",
        'k' => "ₖ", 'l' => "ₗ", 'm' => "ₘ", 'n' => "ₙ", 'p' => "ₚ",
        's' => "ₛ", 't' => "ₜ", 'i' => "ᵢ", 'j' => "ⱼ",
        _ => return None,
    })
}

/// LaTeX command name → Unicode symbol.
fn latex_symbol(cmd: &str) -> Option<&'static str> {
    Some(match cmd {
        // Greek (lowercase)
        "alpha" => "α", "beta" => "β", "gamma" => "γ", "delta" => "δ",
        "epsilon" => "ε", "varepsilon" => "ε", "zeta" => "ζ", "eta" => "η",
        "theta" => "θ", "vartheta" => "ϑ", "iota" => "ι", "kappa" => "κ",
        "lambda" => "λ", "lamda" => "λ", "mu" => "μ", "nu" => "ν", "xi" => "ξ",
        "rho" => "ρ", "varrho" => "ρ", "sigma" => "σ", "varsigma" => "ς",
        "tau" => "τ", "upsilon" => "υ", "phi" => "ϕ", "varphi" => "φ",
        "chi" => "χ", "psi" => "ψ", "omega" => "ω",
        // Greek (uppercase)
        "Gamma" => "Γ", "Delta" => "Δ", "Theta" => "Θ", "Lambda" => "Λ",
        "Xi" => "Ξ", "Pi" => "Π", "Sigma" => "Σ", "Upsilon" => "Υ",
        "Phi" => "Φ", "Psi" => "Ψ", "Omega" => "Ω",
        // Calculus / analysis
        "int" => "∫", "iint" => "∬", "iiint" => "∭", "oint" => "∮",
        "sum" => "∑", "prod" => "∏", "partial" => "∂", "nabla" => "∇",
        "infty" => "∞",
        // Relations & binary operators
        "cdot" => "⋅", "times" => "×", "div" => "÷", "pm" => "±", "mp" => "∓",
        "le" => "≤", "leq" => "≤", "ge" => "≥", "geq" => "≥", "ne" => "≠",
        "neq" => "≠", "approx" => "≈", "equiv" => "≡", "sim" => "∼",
        "simeq" => "≃", "propto" => "∝", "subset" => "⊂", "subseteq" => "⊆",
        "supset" => "⊃", "supseteq" => "⊇", "in" => "∈", "notin" => "∉",
        "cup" => "∪", "cap" => "∩", "emptyset" => "∅", "varnothing" => "∅",
        "forall" => "∀", "exists" => "∃", "angle" => "∠", "perp" => "⊥",
        "parallel" => "∥", "mid" => "∣", "vdash" => "⊢",
        // Arrows
        "to" => "→", "rightarrow" => "→", "leftarrow" => "←", "gets" => "←",
        "Rightarrow" => "⇒", "implies" => "⇒", "Leftarrow" => "⇐", "iff" => "⇔",
        "Leftrightarrow" => "⇔", "leftrightarrow" => "↔", "mapsto" => "↦",
        "uparrow" => "↑", "downarrow" => "↓",
        // Misc
        "ldots" => "…", "dots" => "…", "cdots" => "⋯", "vdots" => "⋮",
        "ddots" => "⋱", "prime" => "′", "deg" => "°", "aleph" => "ℵ",
        "ell" => "ℓ", "hbar" => "ℏ", "Re" => "ℜ", "Im" => "ℑ",
        _ => return None,
    })
}

/// A term of only digits/letters (rendered as `a/b` rather than `(a)/(b)`).
fn simple_term(x: &str) -> bool {
    !x.is_empty() && x.chars().all(|c| c.is_ascii_alphanumeric())
}

/// Read a `{…}` group (or a single token) starting at `*p`; advance `*p` past it.
fn read_group(s: &[char], p: &mut usize) -> String {
    let n = s.len();
    if *p >= s.len() {
        return String::new();
    }
    if s[*p] != '{' {
        let g = s[*p].to_string();
        *p += 1;
        return g;
    }
    *p += 1;
    let mut g = String::new();
    let mut depth = 1;
    while *p < n {
        let c = s[*p];
        if c == '{' {
            depth += 1;
            g.push(c);
        } else if c == '}' {
            depth -= 1;
            if depth == 0 {
                *p += 1;
                break;
            }
            g.push(c);
        } else {
            g.push(c);
        }
        *p += 1;
    }
    g
}

/// Map every char of `g` to its superscript (unmappable chars pass through).
fn sup_string(g: &str) -> String {
    g.chars()
        .map(|c| sup_ch(c).map(String::from).unwrap_or_else(|| c.to_string()))
        .collect()
}

/// Convert a LaTeX fragment to Unicode (terminal math). Port of
/// `sophon/markdown.cpp` `ltx::to_unicode`.
pub fn to_unicode(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let n = chars.len();
    let mut out = String::new();
    let mut i = 0;
    while i < n {
        let c = chars[i];
        if c == '\\' {
            let mut j = i + 1;
            if j < n && matches!(chars[j], '\\' | '{' | '}' | '%' | '$' | '#' | '&') {
                out.push(chars[j]);
                i = j + 1;
                continue;
            }
            let mut cmd = String::new();
            while j < n && chars[j].is_ascii_alphanumeric() {
                cmd.push(chars[j]);
                j += 1;
            }
            if cmd.is_empty() {
                // \, \; \: \  → spacing / punctuation
                if j < n && matches!(chars[j], ',' | ';' | ':' | ' ') {
                    out.push(' ');
                }
                i = if j < n { j + 1 } else { j };
                continue;
            }
            while j < n && chars[j] == ' ' {
                j += 1;
            }
            if matches!(cmd.as_str(), "frac" | "dfrac" | "tfrac") {
                let num = to_unicode(&read_group(&chars, &mut j));
                let den = to_unicode(&read_group(&chars, &mut j));
                if simple_term(&num) && simple_term(&den) {
                    out.push_str(&format!("{num}/{den}"));
                } else {
                    out.push_str(&format!("({num})/({den})"));
                }
            } else if cmd == "sqrt" {
                let mut root = String::new();
                if j < n && chars[j] == '[' {
                    j += 1;
                    while j < n && chars[j] != ']' {
                        root.push(chars[j]);
                        j += 1;
                    }
                    if j < n {
                        j += 1;
                    }
                    out.push_str(&sup_string(&root));
                }
                let rad = to_unicode(&read_group(&chars, &mut j));
                if rad.chars().count() == 1 {
                    out.push_str(&format!("√{rad}"));
                } else {
                    out.push_str(&format!("√({rad})"));
                }
            } else if matches!(cmd.as_str(), "text" | "mathrm" | "mathit" | "operatorname") {
                out.push_str(&read_group(&chars, &mut j));
            } else if matches!(cmd.as_str(), "left" | "right") {
                if j < n && chars[j] == '.' {
                    j += 1;
                }
            } else if matches!(cmd.as_str(), "begin" | "end") {
                let _ = read_group(&chars, &mut j);
            } else {
                out.push_str(latex_symbol(&cmd).unwrap_or(cmd.as_str()));
            }
            i = j;
            continue;
        }
        if c == '^' || c == '_' {
            let up = c == '^';
            i += 1;
            let g = read_group(&chars, &mut i);
            for ch in g.chars() {
                let conv = if up { sup_ch(ch) } else { sub_ch(ch) };
                match conv {
                    Some(u) => out.push_str(u),
                    None => out.push(ch),
                }
            }
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

/// Render one markdown line (outside code fences).
pub fn md_line(line: &str, base: Style) -> Vec<Span<'static>> {
    let mut spans: Vec<Span<'static>> = Vec::new();
    let chars: Vec<char> = line.chars().collect();
    let mut i = 0;
    let mut plain = String::new();
    let flush = |plain: &mut String, spans: &mut Vec<Span<'static>>| {
        if !plain.is_empty() {
            spans.push(Span::styled(std::mem::take(plain), base));
        }
    };
    let math = Color::Rgb(97, 175, 239); // #61afef — matches C++ md_math tint
    while i < chars.len() {
        if chars[i] == '`' {
            let start = i + 1;
            let mut j = i + 1;
            while j < chars.len() && chars[j] != '`' {
                j += 1;
            }
            if j < chars.len() {
                flush(&mut plain, &mut spans);
                let code: String = chars[start..j].iter().collect();
                spans.push(Span::styled(
                    code,
                    // C++ md_code: #7fd88f green, foreground only (readable;
                    // the old yellow-on-dark-gray was low contrast).
                    Style::default().fg(Color::Rgb(127, 216, 143)),
                ));
                i = j + 1;
                continue;
            }
        }
        // $$…$$ display math or $…$ inline math → Unicode, tinted (C++ md_math).
        if chars[i] == '$' {
            if i + 1 < chars.len() && chars[i + 1] == '$' {
                let mut j = i + 2;
                let mut end = None;
                while j + 1 < chars.len() {
                    if chars[j] == '$' && chars[j + 1] == '$' {
                        end = Some(j);
                        break;
                    }
                    j += 1;
                }
                if let Some(end) = end {
                    flush(&mut plain, &mut spans);
                    let inner: String = chars[i + 2..end].iter().collect();
                    spans.push(Span::styled(to_unicode(&inner), Style::default().fg(math)));
                    i = end + 2;
                    continue;
                }
            } else {
                let mut j = i + 1;
                let mut end = None;
                while j < chars.len() {
                    if chars[j] == '$' {
                        end = Some(j);
                        break;
                    }
                    j += 1;
                }
                if let Some(end) = end {
                    flush(&mut plain, &mut spans);
                    let inner: String = chars[i + 1..end].iter().collect();
                    spans.push(Span::styled(to_unicode(&inner), Style::default().fg(math)));
                    i = end + 1;
                    continue;
                }
            }
        }
        // \(…\) or \[…\] math
        if chars[i] == '\\' && i + 1 < chars.len() && (chars[i + 1] == '(' || chars[i + 1] == '[')
        {
            let cl = if chars[i + 1] == '(' { ')' } else { ']' };
            let mut j = i + 2;
            let mut end = None;
            while j < chars.len() {
                if chars[j] == cl {
                    end = Some(j);
                    break;
                }
                j += 1;
            }
            if let Some(end) = end {
                flush(&mut plain, &mut spans);
                let inner: String = chars[i + 2..end].iter().collect();
                spans.push(Span::styled(to_unicode(&inner), Style::default().fg(math)));
                i = end + 1;
                continue;
            }
        }
        if chars[i] == '*' && i + 1 < chars.len() && chars[i + 1] == '*' {
            let start = i + 2;
            let mut j = i + 2;
            while j + 1 < chars.len() && !(chars[j] == '*' && chars[j + 1] == '*') {
                j += 1;
            }
            if j + 1 < chars.len() {
                flush(&mut plain, &mut spans);
                let inner: String = chars[start..j].iter().collect();
                spans.push(Span::styled(
                    inner,
                    // C++ md_strong: #f5a742 orange + bold.
                    Style::default()
                        .fg(Color::Rgb(245, 167, 66))
                        .add_modifier(Modifier::BOLD),
                ));
                i = j + 2;
                continue;
            }
        }
        if chars[i] == '*' {
            let start = i + 1;
            let mut j = i + 1;
            while j < chars.len() && chars[j] != '*' {
                j += 1;
            }
            if j < chars.len() {
                flush(&mut plain, &mut spans);
                let inner: String = chars[start..j].iter().collect();
                spans.push(Span::styled(
                    inner,
                    // C++ md_emph: #e5c07b tan + italic.
                    Style::default()
                        .fg(Color::Rgb(229, 192, 123))
                        .add_modifier(Modifier::ITALIC),
                ));
                i = j + 1;
                continue;
            }
        }
        plain.push(chars[i]);
        i += 1;
    }
    flush(&mut plain, &mut spans);
    if spans.is_empty() {
        spans.push(Span::styled(String::new(), base));
    }
    spans
}

/// One rendered block of markdown.
pub enum Block {
    Code { lang: String, lines: Vec<String> },
    /// A ```diff fence — rendered as a green/red diff card (C++ render_diff_block).
    Diff { lines: Vec<String> },
    Text(String),
    Heading { level: usize, text: String },
    HRule,
    Quote(Vec<String>),
    /// (marker, indent, text) per item; marker is "•" or "1." etc.
    List { items: Vec<(String, usize, String)> },
    /// First row is the header row.
    Table { rows: Vec<Vec<String>> },
}

/// A table delimiter row: `| --- | :---: |` (dashes/colons/pipes/spaces, ≥1 dash).
fn is_table_sep(line: &str) -> bool {
    let t = line.trim();
    t.contains('-') && t.contains('|') && t.chars().all(|c| matches!(c, '|' | '-' | ':' | ' '))
}

/// Split a table row on `|` and trim each cell.
fn split_row(line: &str) -> Vec<String> {
    let mut t = line.trim();
    if let Some(s) = t.strip_prefix('|') {
        t = s;
    }
    if let Some(s) = t.strip_suffix('|') {
        t = s;
    }
    t.split('|').map(|c| c.trim().to_string()).collect()
}

/// `### foo` -> Some(3). Requires a space (or end) after the hashes.
fn heading_level(line: &str) -> Option<usize> {
    let t = line.trim_start();
    let hashes = line.chars().take_while(|&c| c == '#').count();
    if (1..=6).contains(&hashes) {
        let rest = &t[hashes..];
        if rest.is_empty() || rest.starts_with(' ') {
            return Some(hashes);
        }
    }
    None
}

/// `---`, `***`, `___` (spaces allowed) -> horizontal rule.
fn is_hrule(line: &str) -> bool {
    let t: String = line.chars().filter(|&c| c != ' ').collect();
    t.len() >= 3 && line.chars().all(|c| c == ' ' || c == '-' || c == '*' || c == '_')
        && t.chars().any(|c| c == '-' || c == '*' || c == '_')
}

/// Parse a list-item line (optional indent + `- `/`* `/`+ ` or `N. `).
fn parse_list_item(line: &str) -> Option<(String, usize, String)> {
    let indent = line.chars().take_while(|&c| c == ' ').count();
    let chars: Vec<char> = line.chars().skip(indent).collect();
    if chars.len() >= 2 && matches!(chars[0], '-' | '*' | '+') && chars[1] == ' ' {
        return Some(("•".to_string(), indent, chars[2..].iter().collect()));
    }
    let mut d = 0;
    while d < chars.len() && chars[d].is_ascii_digit() {
        d += 1;
    }
    if d > 0 && d + 1 < chars.len() && chars[d] == '.' && chars[d + 1] == ' ' {
        let marker: String = chars[..=d].iter().collect();
        return Some((marker, indent, chars[d + 2..].iter().collect()));
    }
    None
}

/// Split text into rendered blocks: code fences, tables, headings, lists,
/// blockquotes, horizontal rules, and plain text (owned, no leaks).
pub fn blocks(text: &str) -> Vec<Block> {
    let lines: Vec<&str> = text.split('\n').collect();
    let n = lines.len();
    let mut out: Vec<Block> = Vec::new();
    let mut text_buf: Vec<String> = Vec::new();
    let mut quote_buf: Vec<String> = Vec::new();
    let mut list_buf: Vec<(String, usize, String)> = Vec::new();

    macro_rules! flush_text {
        () => {
            if !text_buf.is_empty() {
                out.push(Block::Text(text_buf.join("\n")));
                text_buf.clear();
            }
        };
    }
    macro_rules! flush_quote {
        () => {
            if !quote_buf.is_empty() {
                out.push(Block::Quote(std::mem::take(&mut quote_buf)));
            }
        };
    }
    macro_rules! flush_list {
        () => {
            if !list_buf.is_empty() {
                out.push(Block::List {
                    items: std::mem::take(&mut list_buf),
                });
            }
        };
    }

    let mut i = 0;
    while i < n {
        let line = lines[i];
        let trimmed = line.trim_start();

        // fenced code block
        if trimmed.starts_with("```") {
            flush_text!();
            flush_quote!();
            flush_list!();
            let lang = trimmed.trim_start_matches('`').trim().to_string();
            let mut code_lines: Vec<String> = Vec::new();
            i += 1;
            while i < n && !lines[i].trim_start().starts_with("```") {
                code_lines.push(lines[i].to_string());
                i += 1;
            }
            if lang == "diff" {
                out.push(Block::Diff { lines: code_lines });
            } else {
                out.push(Block::Code {
                    lang,
                    lines: code_lines,
                });
            }
            if i < n {
                i += 1; // skip the closing fence
            }
            continue;
        }

        // table: header row followed by a | --- | delimiter row
        if line.contains('|') && i + 1 < n && is_table_sep(lines[i + 1]) {
            flush_text!();
            flush_quote!();
            flush_list!();
            let mut rows = vec![split_row(line)];
            i += 2;
            while i < n && !lines[i].trim().is_empty() {
                rows.push(split_row(lines[i]));
                i += 1;
            }
            out.push(Block::Table { rows });
            continue;
        }

        // heading
        if let Some(level) = heading_level(line) {
            flush_text!();
            flush_quote!();
            flush_list!();
            out.push(Block::Heading {
                level,
                text: line.trim_start_matches('#').trim().to_string(),
            });
            i += 1;
            continue;
        }

        // horizontal rule
        if is_hrule(line) {
            flush_text!();
            flush_quote!();
            flush_list!();
            out.push(Block::HRule);
            i += 1;
            continue;
        }

        // blockquote
        if trimmed.starts_with('>') {
            flush_text!();
            flush_list!();
            let content = trimmed.strip_prefix('>').unwrap_or("");
            let content = content.strip_prefix(' ').unwrap_or(content);
            quote_buf.push(content.to_string());
            i += 1;
            continue;
        }

        // list item
        if let Some((marker, indent, content)) = parse_list_item(line) {
            flush_text!();
            flush_quote!();
            list_buf.push((marker, indent, content));
            i += 1;
            continue;
        }

        // plain text (blank lines kept for spacing)
        flush_quote!();
        flush_list!();
        text_buf.push(line.to_string());
        i += 1;
    }
    flush_text!();
    flush_quote!();
    flush_list!();
    out
}