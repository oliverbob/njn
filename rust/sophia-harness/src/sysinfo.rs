//! Host telemetry: /proc parsing, nvidia-smi, and upstream context-length lookup.
use std::collections::HashMap;
use std::process::Command;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use serde_json::{json, Value};

pub fn system_stats() -> Value {
    let mut out = json!({});
    if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
        let mut total = 0f64;
        let mut avail = 0f64;
        let mut swap_total = 0f64;
        let mut swap_free = 0f64;
        for line in text.lines() {
            let mut parts = line.split_whitespace();
            let (Some(key), Some(value)) = (parts.next(), parts.next()) else { continue };
            let kb: f64 = value.parse().unwrap_or(0.0);
            match key {
                "MemTotal:" => total = kb,
                "MemAvailable:" => avail = kb,
                "SwapTotal:" => swap_total = kb,
                "SwapFree:" => swap_free = kb,
                _ => {}
            }
        }
        if total > 0.0 {
            out["ram_total_bytes"] = json!((total * 1024.0) as i64);
            out["ram_used_bytes"] = json!(((total - avail) * 1024.0) as i64);
        }
        if swap_total > 0.0 {
            out["swap_total_bytes"] = json!((swap_total * 1024.0) as i64);
            out["swap_used_bytes"] = json!(((swap_total - swap_free) * 1024.0) as i64);
        }
    }
    if let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("model name") {
                out["cpu_name"] = json!(rest.trim().trim_start_matches(':').trim());
                break;
            }
        }
    }
    if let Ok(text) = std::fs::read_to_string("/proc/stat") {
        if let Some(first) = text.lines().next() {
            let nums: Vec<f64> = first.split_whitespace().skip(1).filter_map(|v| v.parse().ok()).collect();
            if nums.len() >= 8 {
                let total: f64 = nums.iter().sum();
                let idle_all = nums[3] + nums[4];
                static PREV: Mutex<Option<(f64, f64)>> = Mutex::new(None);
                let mut prev = PREV.lock().unwrap();
                if let Some((p_total, p_idle)) = *prev {
                    if total > p_total {
                        out["cpu_pct"] = json!(100.0 * (1.0 - (idle_all - p_idle) / (total - p_total)));
                    }
                }
                *prev = Some((total, idle_all));
            }
        }
    }
    out
}

pub fn gpu_stats() -> Value {
    let mut out = json!({});
    let Ok(output) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.used,memory.total,utilization.gpu,power.draw,power.limit,temperature.gpu",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return out;
    };
    if !output.status.success() {
        return out;
    }
    let line = String::from_utf8_lossy(&output.stdout);
    let parts: Vec<&str> = line.trim().split(',').collect();
    let num = |i: usize| -> f64 { parts.get(i).and_then(|s| s.trim().parse().ok()).unwrap_or(-1.0) };
    if let Some(name) = parts.first().map(|s| s.trim()) {
        if !name.is_empty() {
            out["name"] = json!(name);
        }
    }
    if num(1) >= 0.0 {
        out["vram_used_bytes"] = json!((num(1) * 1024.0 * 1024.0) as i64);
    }
    if num(2) > 0.0 {
        out["vram_total_bytes"] = json!((num(2) * 1024.0 * 1024.0) as i64);
    }
    if num(3) >= 0.0 {
        out["util_pct"] = json!(num(3));
    }
    if num(4) >= 0.0 {
        out["power_w"] = json!(num(4));
    }
    if num(5) > 0.0 {
        out["power_limit_w"] = json!(num(5));
    }
    if num(6) >= 0.0 {
        out["temp_c"] = json!(num(6));
    }
    out
}

fn kv_cache() -> &'static Mutex<HashMap<String, i64>> {
    static CACHE: OnceLock<Mutex<HashMap<String, i64>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Context length of `model` per the upstream's native API (ollama /api/show).
pub async fn kv_max_tokens(base: &str, model: &str) -> i64 {
    if model.is_empty() {
        return 0;
    }
    if let Some(hit) = kv_cache().lock().unwrap().get(model) {
        return *hit;
    }
    let native = base.strip_suffix("/v1").unwrap_or(base);
    let value = {
        let client = reqwest::Client::builder().timeout(Duration::from_secs(5)).build();
        match client {
            Ok(client) => match client
                .post(format!("{native}/api/show"))
                .json(&json!({"model": model}))
                .send()
                .await
            {
                Ok(res) => {
                    let mut found = 0i64;
                    if let Ok(info) = res.json::<Value>().await {
                        if let Some(map) = info.get("model_info").and_then(Value::as_object) {
                            for (key, val) in map {
                                if key.ends_with("context_length") {
                                    if let Some(n) = val.as_i64() {
                                        found = n;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    found
                }
                Err(_) => 0,
            },
            Err(_) => 0,
        }
    };
    kv_cache().lock().unwrap().insert(model.to_string(), value);
    value
}

