use std::io::Write;
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};

use crate::client::Client;
use crate::config::Config;

const HELP: &str = "commands: /help /exit /clear /model <name> /models /status /agent on|off";

fn print_chat_delta(value: &Value) -> String {
    let mut content = String::new();
    if let Some(t) = value.pointer("/choices/0/delta/reasoning_content").and_then(Value::as_str) {
        eprint!("{t}");
    }
    if let Some(t) = value.pointer("/choices/0/delta/content").and_then(Value::as_str) {
        print!("{t}");
        content.push_str(t);
    }
    content
}

fn render_agent_event(name: &str, value: &Value) -> String {
    let mut content = String::new();
    match name {
        "delta" => {
            if let Some(t) = value.get("reasoning").and_then(Value::as_str) {
                eprint!("{t}");
            }
            if let Some(t) = value.get("content").and_then(Value::as_str) {
                print!("{t}");
                content.push_str(t);
            }
        }
        "turn" => {
            if let Some(n) = value.get("turn").and_then(Value::as_i64) {
                if n > 1 {
                    println!("\x1b[2m· turn {n}\x1b[0m");
                }
            }
        }
        "tool_call" => {
            let tool = value.get("name").and_then(Value::as_str).unwrap_or("?");
            let args = value.get("arguments").and_then(Value::as_str).unwrap_or("");
            let flat: String = args.chars().map(|c| if c == '\n' { ' ' } else { c }).collect();
            let head: String = flat.chars().take(100).collect();
            println!("\x1b[2m→ {tool} {head}\x1b[0m");
        }
        "tool_result" => {
            let tool = value.get("name").and_then(Value::as_str).unwrap_or("?");
            let ok = value.get("ok").and_then(Value::as_bool).unwrap_or(false);
            let out = value.get("output").and_then(Value::as_str).unwrap_or("");
            let head: String = out.chars().take(300).collect();
            let mark = if ok { "✓" } else { "✗" };
            println!("\x1b[2m  {mark} {tool}: {head}\x1b[0m");
        }
        "workspace_changed" => {
            if let Some(ws) = value.get("workspace").and_then(Value::as_str) {
                println!("\x1b[2m· workspace → {ws}\x1b[0m");
            }
        }
        "sub_start" => {
            let desc = value.get("description").and_then(Value::as_str).unwrap_or("task");
            println!("\x1b[35m⧉ subagent: {desc}\x1b[0m");
        }
        "sub_tool_call" => {
            let tool = value.get("name").and_then(Value::as_str).unwrap_or("?");
            println!("\x1b[2m  · {tool}\x1b[0m");
        }
        "sub_done" => {
            let ok = value.get("ok").and_then(Value::as_bool).unwrap_or(false);
            let turns = value.get("turns").and_then(Value::as_i64).unwrap_or(0);
            let mark = if ok { "✓" } else { "✗" };
            println!("\x1b[2m  {mark} subagent done ({turns} turns)\x1b[0m");
        }
        "error" => {
            let msg = value.get("message").and_then(Value::as_str).unwrap_or("unknown");
            eprintln!("error: {msg}");
        }
        "done" => {
            println!();
            let status = value.get("status").and_then(Value::as_str).unwrap_or("");
            if !status.is_empty() && status != "complete" {
                eprintln!("[agent status: {status}]");
            }
        }
        _ => {}
    }
    content
}

async fn read_line() -> Option<String> {
    tokio::select! {
        line = tokio::task::spawn_blocking(|| {
            let mut buf = String::new();
            match std::io::stdin().read_line(&mut buf) {
                Ok(0) | Err(_) => None,
                Ok(_) => Some(buf),
            }
        }) => line.ok().flatten(),
        _ = tokio::signal::ctrl_c() => {
            println!();
            std::process::exit(0);
        }
    }
}

pub struct Repl {
    cfg: Config,
    client: Client,
    history: Vec<Value>,
    agent_mode: bool,
}

impl Repl {
    pub fn new(cfg: Config) -> anyhow::Result<Self> {
        let client = Client::new(&cfg.url)?;
        Ok(Self { cfg, client, history: Vec::new(), agent_mode: false })
    }

    pub async fn run(&mut self) -> anyhow::Result<()> {
        println!("sophia-rs — {HELP}");
        println!("chat mode; /agent on for tool-using agent mode\n");
        loop {
            let prompt = if self.agent_mode { "agent> " } else { "sophia> " };
            print!("{prompt}");
            std::io::stdout().flush()?;
            let Some(line) = read_line().await else { break };
            let input = line.trim().to_string();
            if input.is_empty() {
                continue;
            }
            if input.starts_with('/') {
                if !self.command(&input).await? {
                    break;
                }
                continue;
            }
            if self.agent_mode {
                self.agent_turn(&input).await?;
            } else {
                self.chat_turn(&input).await?;
            }
        }
        Ok(())
    }

    /// Returns false when the user asked to exit.
    async fn command(&mut self, input: &str) -> anyhow::Result<bool> {
        let rest = &input[1..];
        let (name, arg) = match rest.split_once(' ') {
            Some((n, a)) => (n, a.trim().to_string()),
            None => (rest, String::new()),
        };
        match name {
            "help" => println!("{HELP}"),
            "exit" | "quit" => return Ok(false),
            "clear" => {
                self.history.clear();
                println!("(history cleared)");
            }
            "model" => {
                self.cfg.model = arg;
                self.cfg.save()?;
                println!(
                    "model: {}",
                    if self.cfg.model.is_empty() { "(server default)" } else { &self.cfg.model }
                );
            }
            "models" => match self.client.get_json("/v1/models").await {
                Ok(value) => {
                    if let Some(items) = value.get("data").and_then(Value::as_array) {
                        for item in items {
                            if let Some(id) = item.get("id").and_then(Value::as_str) {
                                println!("{id}");
                            }
                        }
                    }
                }
                Err(e) => eprintln!("models: {e:#}"),
            },
            "status" => match self.client.get_json("/v1/stats").await {
                Ok(value) => println!("{}", serde_json::to_string_pretty(&value)?),
                Err(e) => eprintln!("status: {e:#}"),
            },
            "agent" => match arg.as_str() {
                "on" => { self.agent_mode = true; println!("agent mode: on"); }
                "off" => {
                    self.agent_mode = false;
                    println!("agent mode: off");
                }
                _ => println!("agent mode: {}", if self.agent_mode { "on" } else { "off" }),
            },
            other => eprintln!("unknown command: /{other}"),
        }
        Ok(true)
    }

    async fn chat_turn(&mut self, input: &str) -> anyhow::Result<()> {
        self.history.push(json!({ "role": "user", "content": input }));
        let mut body = json!({ "stream": true });
        body["messages"] = serde_json::to_value(&self.history)?;
        if !self.cfg.model.is_empty() {
            body["model"] = json!(self.cfg.model);
        }
        if !self.cfg.verbosity.is_empty() {
            body["reasoning_effort"] = json!(self.cfg.verbosity);
        }

        let collected = Arc::new(Mutex::new(String::new()));
        let sink = Arc::clone(&collected);
        let stream = self.client.chat_stream(&body, move |_name, value| {
            sink.lock().unwrap().push_str(&print_chat_delta(value));
            Ok(())
        });
        let result = tokio::select! {
            r = stream => r,
            _ = tokio::signal::ctrl_c() => {
                println!("\n[cancelled]");
                Ok(())
            }
        };
        let text = collected.lock().unwrap().clone();
        if !text.is_empty() {
            self.history.push(json!({ "role": "assistant", "content": text }));
        }
        if let Err(e) = result {
            eprintln!("chat stream: {e:#}");
        }
        println!();
        Ok(())
    }

    async fn agent_turn(&mut self, input: &str) -> anyhow::Result<()> {
        // Remember this turn so later requests carry it. The engine appends
        // `task` as the final user message, so the wire history must stop
        // before the current input (otherwise it would appear twice).
        self.history.push(json!({ "role": "user", "content": input }));
        let mut body = json!({
            "task": input,
            "workspace": std::env::current_dir()?,
            "max_turns": 16,
        });
        if !self.cfg.verbosity.is_empty() {
            body["effort"] = json!(self.cfg.verbosity);
        }
        if self.history.len() > 1 {
            body["history"] = serde_json::to_value(&self.history[..self.history.len() - 1])?;
        }

        let collected = Arc::new(Mutex::new(String::new()));
        let sink = Arc::clone(&collected);
        let stream = self.client.agent_stream(&body, move |name, value| {
            sink.lock().unwrap().push_str(&render_agent_event(name, value));
            Ok(())
        });
        let result = tokio::select! {
            r = stream => r,
            _ = tokio::signal::ctrl_c() => {
                println!("\n[cancelled]");
                Ok(())
            }
        };
        if let Err(e) = result {
            eprintln!("agent stream: {e:#}");
        }
        let text = collected.lock().unwrap().clone();
        if !text.is_empty() {
            self.history.push(json!({ "role": "assistant", "content": text }));
        }
        Ok(())
    }
}
