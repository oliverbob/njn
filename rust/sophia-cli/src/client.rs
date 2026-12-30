use std::time::Duration;

use anyhow::{Context, Result};
use futures_util::StreamExt;

#[derive(Clone)]
pub struct Client {
    http: reqwest::Client,
    url: String,
}

impl Client {
    pub fn new(url: &str) -> Result<Self> {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .build()
            .context("building HTTP client")?;
        Ok(Self {
            http,
            url: url.trim_end_matches('/').to_string(),
        })
    }

    pub async fn get_json(&self, path: &str) -> anyhow::Result<serde_json::Value> {
        let value: serde_json::Value = self
            .http
            .get(format!("{}{path}", self.url))
            .send()
            .await
            .with_context(|| format!("GET {path}"))?
            .error_for_status()?
            .json()
            .await
            .context("parsing response")?;
        Ok(value)
    }

    /// SSE request/response shared by every streaming endpoint. Mirrors the
    /// legacy stream_sse() framing: event:/data: fields, blank-line frame
    /// termination, [DONE] sentinel, EOF flush.
    async fn stream_sse(
        &self,
        path: &str,
        body: &serde_json::Value,
        mut on_event: impl FnMut(&str, &serde_json::Value) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        let resp = self
            .http
            .post(format!("{}{path}", self.url))
            .json(body)
            .send()
            .await
            .with_context(|| format!("POST {path}"))?;

        // Surface the server's error body (it carries the precise reason, e.g.
        // "'workspace' is not a readable directory") instead of a bare status.
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            let detail = serde_json::from_str::<serde_json::Value>(&text)
                .ok()
                .and_then(|v| {
                    v.pointer("/error/message")
                        .and_then(serde_json::Value::as_str)
                        .map(str::to_string)
                })
                .unwrap_or_else(|| text.trim().to_string());
            anyhow::bail!("HTTP {} for {}: {}", status.as_u16(), path, detail);
        }

        let mut stream = resp.bytes_stream();
        let mut parser = crate::sse::SseParser::default();
        let mut buf: Vec<u8> = Vec::new();

        while let Some(chunk) = stream.next().await {
            let chunk = chunk.context("stream read")?;
            buf.extend_from_slice(&chunk);
            while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                let line_bytes: Vec<u8> = buf.drain(..=pos).collect();
                let line = String::from_utf8_lossy(&line_bytes);
                let line = line.trim_end_matches(['\n', '\r']);
                if let Some(ev) = parser.push_line(line) {
                    if ev.data == "[DONE]" {
                        return Ok(());
                    }
                    let value: serde_json::Value =
                        serde_json::from_str(&ev.data).context("parsing SSE data")?;
                    on_event(&ev.event, &value)?;
                }
            }
        }
        if let Some(ev) = parser.finish() {
            if ev.data != "[DONE]" {
                let value: serde_json::Value = serde_json::from_str(&ev.data)?;
                on_event(&ev.event, &value)?;
            }
        }
        Ok(())
    }

    /// Streaming chat completion (mirrors legacy chat_stream).
    pub async fn chat_stream(
        &self,
        body: &serde_json::Value,
        on_event: impl FnMut(&str, &serde_json::Value) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        self.stream_sse("/v1/chat/completions", body, on_event).await
    }

    /// Streaming agent loop (mirrors legacy agent_stream): emits turn/delta/
    /// tool_call/tool_result/error/done/workspace_changed events, plus
    /// sub_start/sub_delta/sub_turn/sub_tool_call/sub_tool_result/sub_done
    /// for `task` subagent runs.
    pub async fn agent_stream(
        &self,
        body: &serde_json::Value,
        on_event: impl FnMut(&str, &serde_json::Value) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        self.stream_sse("/v1/agent", body, on_event).await
    }

    /// Non-streaming completion (mirrors legacy chat_oneshot).
    #[allow(dead_code)] // wired up in a later migration phase
    pub async fn chat_oneshot(&self, body: &serde_json::Value) -> anyhow::Result<String> {
        let value = self
            .http
            .post(format!("{}/v1/chat/completions", self.url))
            .json(body)
            .send()
            .await
            .context("chat completions request")?
            .error_for_status()?
            .json::<serde_json::Value>()
            .await
            .context("parsing response")?;
        Ok(value
            .pointer("/choices/0/message/content")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_string())
    }
}