mod client;
mod config;
mod repl;
mod sse;
mod tui;

use std::io::IsTerminal;
use std::io::Write;

use client::Client;
use config::Config;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();

    // `-p <prompt>`: headless one-shot (stdout stays pipe-clean; reasoning -> stderr)
    if args.len() >= 2 && args[0] == "-p" {
        let cfg = Config::load();
        let client = Client::new(&cfg.url)?;
        let mut body = serde_json::json!({
            "messages": [{ "role": "user", "content": args[1] }],
            "stream": true,
        });
        if !cfg.model.is_empty() {
            body["model"] = serde_json::json!(cfg.model);
        }
        if !cfg.verbosity.is_empty() {
            body["reasoning_effort"] = serde_json::json!(cfg.verbosity);
        }
        client
            .chat_stream(&body, |_name, value| {
                if let Some(text) = value
                    .pointer("/choices/0/delta/reasoning_content")
                    .and_then(serde_json::Value::as_str)
                {
                    eprint!("{text}");
                }
                if let Some(text) = value
                    .pointer("/choices/0/delta/content")
                    .and_then(serde_json::Value::as_str)
                {
                    print!("{text}");
                    std::io::stdout().flush()?;
                }
                Ok(())
            })
            .await?;
        println!();
        return Ok(());
    }

    // interactive TTY: full TUI; piped stdin: line REPL; -p: headless
    if std::io::stdin().is_terminal() {
        let cfg = Config::load();
        return tui::run(cfg).await;
    }
    let cfg = Config::load();
    let mut shell = repl::Repl::new(cfg)?;
    shell.run().await
}