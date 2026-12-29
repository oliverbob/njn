/// Minimal SSE frame parser mirroring the legacy stream_sse() semantics
/// (tools/sophon/transport.cpp): `event:`/`data:` fields, frames terminated
/// by a blank line, all other fields ignored.
#[derive(Debug)]
pub struct SseParser {
    event: String,
    data: String,
}

#[derive(Debug)]
pub struct SseEvent {
    pub event: String,
    pub data: String,
}

impl Default for SseParser {
    fn default() -> Self {
        Self {
            event: String::new(),
            data: String::new(),
        }
    }
}

impl SseParser {
    /// Feed one line (without its newline). Returns Some(event) when a frame
    /// completes on a blank line.
    pub fn push_line(&mut self, line: &str) -> Option<SseEvent> {
        if line.is_empty() {
            return self.finish();
        }
        if let Some(rest) = line.strip_prefix("event:") {
            self.event = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("data:") {
            if !self.data.is_empty() {
                self.data.push('\n');
            }
            self.data.push_str(rest.trim());
        }
        None
    }

    /// Flush a pending frame at end-of-stream (legacy flush() on EOF).
    pub fn finish(&mut self) -> Option<SseEvent> {
        if self.data.is_empty() {
            self.event.clear();
            return None;
        }
        let event = if self.event.is_empty() {
            "message".to_string()
        } else {
            std::mem::take(&mut self.event)
        };
        let data = std::mem::take(&mut self.data);
        Some(SseEvent { event, data })
    }
}