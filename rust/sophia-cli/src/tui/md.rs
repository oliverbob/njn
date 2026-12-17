// Markdown-lite rendering: inline bold/italic/code, fenced code blocks with
// basic syntax coloring. Deliberately small — full CommonMark is out of scope.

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
            spans.push(Span::styled(rest, Style::default().fg(Color::DarkGray)));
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
            spans.push(Span::styled(lit, Style::default().fg(Color::Green)));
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
            spans.push(Span::styled(num, Style::default().fg(Color::LightMagenta)));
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
                    Style::default().fg(Color::LightBlue).add_modifier(Modifier::BOLD),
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
                    Style::default().fg(Color::Yellow).bg(Color::DarkGray),
                ));
                i = j + 1;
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
                spans.push(Span::styled(inner, base.add_modifier(Modifier::BOLD)));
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
                spans.push(Span::styled(inner, base.add_modifier(Modifier::ITALIC)));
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

/// One rendered block: fenced code or plain text.
pub enum Block {
    Code { lang: String, lines: Vec<String> },
    Text(String),
}

/// Split text into code fences and plain-text blocks (owned, no leaks).
pub fn blocks(text: &str) -> Vec<Block> {
    let mut out: Vec<Block> = Vec::new();
    let mut cur: Vec<String> = Vec::new();
    let mut lang = String::new();
    let mut in_code = false;
    let flush_text = |cur: &mut Vec<String>, out: &mut Vec<Block>| {
        if !cur.is_empty() {
            out.push(Block::Text(cur.join("\n")));
            cur.clear();
        }
    };
    for line in text.split('\n') {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") {
            if in_code {
                out.push(Block::Code {
                    lang: std::mem::take(&mut lang),
                    lines: std::mem::take(&mut cur),
                });
                in_code = false;
            } else {
                flush_text(&mut cur, &mut out);
                lang = trimmed.trim_start_matches('`').trim().to_string();
                in_code = true;
            }
            continue;
        }
        cur.push(line.to_string());
    }
    if in_code {
        out.push(Block::Code { lang, lines: cur });
    } else {
        flush_text(&mut cur, &mut out);
    }
    out
}