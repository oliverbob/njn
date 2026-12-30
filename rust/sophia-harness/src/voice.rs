//! Self-hosted realtime voice: the blue-button call, on our own hardware.
//!
//! The browser opens one WebSocket per call and streams 16 kHz PCM16 mono
//! microphone frames. This server does what ChatGPT's voice stack does at the
//! edges, with the pieces we own:
//!
//!   * energy VAD with an adaptive noise floor — `speech_started` /
//!     `speech_stopped` turn boundaries, no client-side guesswork;
//!   * whisper over the committed utterance (the same CLI the attachment
//!     transcriber uses) for the transcript;
//!   * the configured model, streamed, for the reply — text deltas to the
//!     client as they land;
//!   * NeuTTS Mini 1 (tools/voice) per sentence, so speech starts while the
//!     model is still writing;
//!   * barge-in: speech during a reply cancels the remainder, like the
//!     realtime APIs' interrupt-and-truncate.
//!
//! Wire protocol (mirrors the realtime-API event names the web UI already
//! speaks): text frames carry JSON control/events, binary frames carry WAV
//! chunks for playback.
//!
//!   client → server:  binary PCM16 mono 16k | {"type":"end"} | {"type":"barge"}
//!                     {"type":"image","data":dataURI}   (live-camera capture)
//!                     {"type":"image_drop"}             (member removes it)
//!   server → client:  {"type":"ready","sample_rate":16000}
//!                     {"type":"speech_started"} / {"type":"speech_stopped"}
//!                     {"type":"transcript","text"}   (what we heard)
//!                     {"type":"thinking"}
//!                     {"type":"reply_delta","text"} (streamed reply text)
//!                     <binary WAV chunk>             (spoken reply, in order)
//!                     {"type":"reply_done"} | {"type":"error","message"}
//!                     {"type":"image_stored"} | {"type":"image_dropped"}
//!
//! Camera shots are ephemeral by design: held in this session's memory only,
//! never written to disk, never part of the transcript history, and dropped
//! when the call ends or the room goes quiet (dormancy watchdog).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio_tungstenite::WebSocketStream;

/// Where the voice call server listens: explicit env, else one past the
/// terminal's port so the two never collide.
fn eprintln_enabled() -> bool { std::env::var("SOPHIA_VOICE_TRACE").is_ok() }

pub fn voice_port(main_port: u16) -> u16 {
    std::env::var("SOPHIA_VOICE_PORT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| crate::terminal::ws_port(main_port) + 1)
}

pub async fn serve(st: crate::state::Shared, port: u16) {
    let listener = match tokio::net::TcpListener::bind(("0.0.0.0", port)).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[voice] bind {port}: {e}");
            return;
        }
    };
    eprintln!("[voice] realtime voice call server listening on {port}");
    loop {
        let Ok((stream, _peer)) = listener.accept().await else { continue };
        let st2 = st.clone();
        tokio::spawn(async move {
            let Some((ws, member)) = handshake(stream, st2.clone(), false).await else { return };
            session(st2, ws, member).await;
        });
    }
}

/// Handshake for one call: in LIVE mode the caller must present a session
/// token; a dev box skips the gate. `None` means the handshake was rejected
/// and the connection simply ends.
pub async fn handshake<S>(
    stream: S,
    st: crate::state::Shared,
    allow_anon: bool,
) -> Option<(WebSocketStream<S>, Arc<Mutex<Option<String>>>)>
where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
{
    // Who the call belongs to, captured at the handshake so every turn can
    // greet the member by name without a lookup later.
    let member: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    // Dev boxes skip the gate entirely; on live boxes the main listener
    // vouches for loopback peers with allow_anon (a local admin session
    // carries no token — see the stats socket's gate in main.rs).
    if !crate::auth::current_env().live || allow_anon {
        return match tokio_tungstenite::accept_async(stream).await {
            Ok(ws) => Some((ws, member)),
            Err(e) => {
                eprintln!("[voice] handshake: {e}");
                None
            }
        };
    }
    use tokio_tungstenite::tungstenite::handshake::server::{Request, Response};
    let st3 = st.clone();
    let m2 = member.clone();
    match tokio_tungstenite::accept_hdr_async(
        stream,
        move |req: &Request, resp: Response| {
            let tok = req
                .uri()
                .query()
                .and_then(|q| q.split('&').find_map(|p| p.strip_prefix("token=")))
                .unwrap_or("");
            match st3.auth.verify(tok) {
                Some(s) => {
                    *m2.lock().unwrap_or_else(|e| e.into_inner()) = Some(s.user.clone());
                    Ok(resp)
                }
                None => Err(
                    tokio_tungstenite::tungstenite::http::Response::builder()
                        .status(401)
                        .body(None)
                        .expect("static 401"),
                )
            }
        },
    )
    .await
    {
        Ok(ws) => Some((ws, member)),
        Err(e) => {
            eprintln!("[voice] handshake rejected: {e}");
            None
        }
    }
}

/// One call. The read loop owns the read half of the socket and stays the
/// only one touching it; a writer task owns the write half, so a slow
/// transcription never stalls microphone frames.
pub async fn session<S>(
    st: crate::state::Shared,
    ws: WebSocketStream<S>,
    member: Arc<Mutex<Option<String>>>,
) where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    let (mut sink, mut stream) = ws.split();
    let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel::<Cmd>();

    // Warm the member-profile cache at call open, not inside the first turn:
    // a cold fetch from the stats service would otherwise sit on the turn's
    // critical path.
    if let Some(u) = member.lock().unwrap_or_else(|e| e.into_inner()).clone() {
        tokio::spawn(async move {
            let _ = crate::agent::member_context(&u).await;
        });
    }

    tokio::spawn(async move {
        let mut n = 0u64;
        let mut nb = 0u64;
        let mut ntext = 0u64;
        while let Some(cmd) = cmd_rx.recv().await {
            let msg = match cmd {
                Cmd::Text(t) => {
                    if ntext < 40 {
                        ntext += 1;
                        eprintln!("[voice] writer: text #{ntext} {}", &t.chars().take(70).collect::<String>());
                    }
                    tokio_tungstenite::tungstenite::Message::Text(t.into())
                }
                Cmd::Bin(b) => {
                    nb += 1;
                    if nb <= 3 {
                        eprintln!("[voice] writer: bin #{} {} B", nb, b.len());
                    }
                    tokio_tungstenite::tungstenite::Message::Binary(b.into())
                }
            };
            if sink.send(msg).await.is_err() {
                eprintln!("[voice] writer: sink closed after {n} msgs");
                break;
            }
            n += 1;
        }
        eprintln!("[voice] writer: done after {n} msgs ({nb} bin)");
    });

    let _ = cmd_tx
        .send(Cmd::Text(json!({"type": "ready", "sample_rate": 16000, "fmt": "pcm16"}).to_string()));

    // Talking-head sidecar: the probe decides whether the TTS pump also
    // feeds the face server; the rendered frames ride their own socket
    // (/v1/face), never the call socket.
    let face_base = std::env::var("SOPHIA_FACE_SERVER")
        .unwrap_or_else(|_| "http://127.0.0.1:8300".to_string());
    let face_on = Arc::new(AtomicBool::new(false));
    {
        let face_on = face_on.clone();
        let base = face_base.clone();
        tokio::spawn(async move {
            let client = reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(2))
                .build()
                .unwrap();
            match client.get(format!("{base}/still")).send().await {
                Ok(r) if r.status().is_success() => {
                    face_on.store(true, Ordering::Relaxed);
                    eprintln!("[voice] face: sidecar up, frames ride /v1/face");
                }
                _ => eprintln!("[voice] face: no sidecar at {base}, faceless call"),
            }
        });
    }

    let hist: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));
    let cancelled = Arc::new(AtomicBool::new(false));
    // True while Sophia's own reply is streaming: the VAD then demands a
    // clearly louder voice before treating speech as a barge-in, so her TTS
    // echoing back into the mic cannot cancel herself.
    let reply_active = Arc::new(AtomicBool::new(false));
    // Consecutive ignored turns (blips / fillers): at three, the client gets
    // a "this room is noisy" hint instead of silence pretending to work.
    let ignores = Arc::new(AtomicU32::new(0));

    // Ephemeral camera shot: the latest image the member threw into this
    // call, or the newest frame of the live feed while the camera is open —
    // one slot, overwritten by whatever is most recent. Memory-only — never
    // on disk, never in the transcript history. The watchdog below drops it
    // once the room goes quiet AND the feed has stopped, so a forgotten
    // photo never outlives the moment it was taken for.
    let shot: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    // The live feed: when the member's camera is open the page streams one
    // downscaled JPEG a second (the cadence Gemini Live and the realtime
    // APIs use). Each frame lands in the slot above and stamps this clock;
    // the watchdog reads it so a streaming feed is never mistaken for a
    // forgotten photo.
    let last_frame = Arc::new(Mutex::new(std::time::Instant::now()));
    let frames = Arc::new(AtomicU64::new(0));
    let last_voice = Arc::new(Mutex::new(std::time::Instant::now()));
    let closing = Arc::new(AtomicBool::new(false));
    // The sidecar may come up (or come back) mid-call: keep probing so the
    // lips engage the moment it answers, without reopening the call.
    {
        let face_on = face_on.clone();
        let base = face_base.clone();
        let closing2 = closing.clone();
        tokio::spawn(async move {
            let client = reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(2))
                .build()
                .unwrap();
            while !closing2.load(Ordering::Relaxed) {
                tokio::time::sleep(std::time::Duration::from_secs(10)).await;
                if face_on.load(Ordering::Relaxed) {
                    continue;
                }
                if let Ok(r) = client.get(format!("{base}/still")).send().await {
                    if r.status().is_success() {
                        face_on.store(true, Ordering::Relaxed);
                        eprintln!("[voice] face: sidecar answered mid-call");
                    }
                }
            }
        });
    }
    {
        let shot = shot.clone();
        let last_voice = last_voice.clone();
        let last_frame = last_frame.clone();
        let cmd_tx_w = cmd_tx.clone();
        let closing = closing.clone();
        tokio::spawn(async move {
            while !closing.load(Ordering::Relaxed) {
                tokio::time::sleep(std::time::Duration::from_secs(15)).await;
                let quiet = last_voice
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .elapsed();
                let fed = last_frame
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .elapsed();
                // A quiet room only drops the shot when nothing is feeding it:
                // while the camera streams, the feed itself is the freshness.
                if quiet >= std::time::Duration::from_secs(120)
                    && fed >= std::time::Duration::from_secs(120)
                {
                    let mut s = shot.lock().unwrap_or_else(|e| e.into_inner());
                    if s.take().is_some() {
                        let _ = cmd_tx_w.send(Cmd::Text(
                            json!({"type": "image_dropped"}).to_string(),
                        ));
                    }
                }
            }
        });
    }
    let (sentence_tx, sentence_rx) = tokio::sync::mpsc::channel::<String>(32);

    // TTS pump: sentences in, WAV frames out, in order, cancellable.
    {
        let tx = cmd_tx.clone();
        let cancelled = cancelled.clone();
        let face_on = face_on.clone();
        let face_base = face_base.clone();
        tokio::spawn(async move {
            let mut rx = sentence_rx;
            // Playback clock: the phone plays chunks in order, so sentence
            // i's video must start when sentence i's audio starts. `cum` is
            // the audio already committed to playback; each face POST waits
            // for it to catch up before the frames go out.
            let mut play_t0: Option<std::time::Instant> = None;
            let mut cum: f64 = 0.0;
            // Render lead: the sidecar needs ~0.3s (whisper encode + first
            // batch) before its first frame, so POST each sentence a touch
            // early and the mouth opens exactly when her voice does.
            let lead: f64 = std::env::var("SOPHIA_FACE_LEAD")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.9);
            while let Some(text) = rx.recv().await {
                if cancelled.load(Ordering::Relaxed) {
                    while rx.try_recv().is_ok() {}
                    cum = 0.0;
                    play_t0 = None;
                    continue;
                }
                let text = clean_spoken(&text);
                if text.is_empty() {
                    continue;
                }
                let client = reqwest::Client::new();
                let t0 = std::time::Instant::now();
                let ok = match client
                    .post("http://127.0.0.1:8199/synthesize")
                    .json(&json!({"text": text}))
                    .send()
                    .await
                {
                    Ok(r) if r.status().is_success() => {
                        match r.bytes().await {
                            Ok(b) => {
                                if cancelled.load(Ordering::Relaxed) {
                                    // barge-in landed mid-synthesis: drop it,
                                    // no audio and no mouth for a dead turn
                                    continue;
                                }
                                let t = tx.clone();
                                let _ = t.send(Cmd::Bin(b.to_vec()));
                                eprintln!("[voice] tts: {}ms", t0.elapsed().as_millis());
                                if face_on.load(Ordering::Relaxed) {
                                    if let Some(t0) = play_t0 {
                                        let target = std::time::Duration::from_secs_f64(
                                            (cum - lead).max(0.0),
                                        );
                                        while t0.elapsed() < target
                                            && !cancelled.load(Ordering::Relaxed)
                                        {
                                            tokio::time::sleep(
                                                std::time::Duration::from_millis(20),
                                            )
                                            .await;
                                        }
                                    } else {
                                        play_t0 = Some(std::time::Instant::now());
                                    }
                                    let fc = client.clone();
                                    let body = b.clone();
                                    let base = face_base.clone();
                                    eprintln!("[voice] face: POST speak {} B at {:.3}",
                                        b.len(),
                                        std::time::SystemTime::now()
                                            .duration_since(std::time::UNIX_EPOCH)
                                            .map(|d| d.as_secs_f64())
                                            .unwrap_or(0.0));
                                    tokio::spawn(async move {
                                        let _ = fc
                                            .post(format!("{base}/speak"))
                                            .body(body)
                                            .send()
                                            .await;
                                    });
                                }
                                cum += wav_secs(&b);
                                true
                            }
                            Err(_) => false,
                        }
                    }
                    _ => false,
                };
                if !ok && cancelled.load(Ordering::Relaxed) {
                    continue;
                }
            }
        });
    }

    // Sophia opens the call: greet first, through the same TTS+face path so
    // her lips move on her own hello.
    {
        let member = member.clone();
        let gtx = sentence_tx.clone();
        let gcmd = cmd_tx.clone();
        tokio::spawn(async move {
            let uname = member
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            // SilverQueen display name first; the harness username is the
            // fallback when the stats service is unreachable or silent.
            let name = match &uname {
                Some(u) => crate::agent::member_display_name(u)
                    .await
                    .unwrap_or_else(|| u.clone()),
                None => "there".to_string(),
            };
            let greet = format!("Hi there {name}");
            let _ = gtx.send(greet.clone()).await;
            let _ = gcmd.send(Cmd::Text(
                json!({"type": "reply_delta", "text": greet}).to_string(),
            ));
            let _ = gcmd.send(Cmd::Text(
                json!({"type": "reply_done"}).to_string(),
            ));
        });
    }

    // VAD state: adaptive noise floor, run lengths in 32 ms frames.
    let mut floor: f64 = 20.0;
    let mut above = 0u32;
    let mut below = 0u32;
    let mut speaking = false;
    let mut utt: Vec<u8> = Vec::new();
    const FRAME_BYTES: usize = 1024; // 512 samples * 2 bytes @ 16 kHz

    let mut pcm: Vec<u8> = Vec::new();
    let cmd_tx2 = cmd_tx.clone();
    let hist2 = hist.clone();
    let cancelled2 = cancelled.clone();
    let sentence_tx2 = sentence_tx.clone();

    while let Some(msg) = stream.next().await {
        let msg = match msg {
            Ok(m) => m,
            Err(_) => break,
        };
        match msg {
            tokio_tungstenite::tungstenite::Message::Binary(bytes) => {
                eprintln!("[voice] rx {} bytes", bytes.len());
                pcm.extend_from_slice(&bytes);
                while pcm.len() >= FRAME_BYTES {
                    let chunk: Vec<u8> = pcm.drain(..FRAME_BYTES).collect();
                    let mut sum = 0.0f64;
                    for pair in chunk.chunks_exact(2) {
                        let s = i16::from_le_bytes([pair[0], pair[1]]) as f64;
                        sum += s * s;
                    }
                    let rms = (sum / (FRAME_BYTES as f64 / 2.0)).sqrt();
                    if eprintln_enabled() { eprintln!("[voice] frame rms={rms:.0} speak={speaking} above={above} below={below}"); }
                    let thresh = (floor * 3.5).max(180.0);
                    // Echo guard: while the reply is streaming, only a clearly
                    // louder voice counts as speech (the client's explicit
                    // "barge" message still cancels at any level).
                    let eff = if reply_active.load(Ordering::Relaxed) { thresh * 2.5 } else { thresh };
                    if rms > eff {
                        above += 1;
                        below = 0;
                        if !speaking && above >= 4 {
                            speaking = true;
                            above = 0;
                            // Barge-in: the user talks over a running reply.
                            cancelled2.store(true, Ordering::Relaxed);
                            eprintln!("[voice] speech_started at {:.3}",
                                std::time::SystemTime::now()
                                    .duration_since(std::time::UNIX_EPOCH)
                                    .map(|d| d.as_secs_f64())
                                    .unwrap_or(0.0));
                            let _ = cmd_tx2.send(Cmd::Text(
                                json!({"type": "speech_started"}).to_string(),
                            ));
                            if face_on.load(Ordering::Relaxed) {
                                let fc = reqwest::Client::new();
                                let base = face_base.clone();
                                tokio::spawn(async move {
                                    let _ = fc
                                        .post(format!("{base}/stop"))
                                        .send()
                                        .await;
                                });
                            }
                        }
                        if speaking {
                            utt.extend_from_slice(&chunk);
                        }
                    } else {
                        below += 1;
                        above = 0;
                        // Track the noise floor while silent, so a noisy room
                        // doesn't pin the threshold.
                        if !speaking {
                            floor = floor * 0.97 + rms * 0.03;
                        }
                        if speaking && below >= 15 {
                            // ~480 ms of silence closes the turn: the tunnel
                            // already pays a round trip per direction, so the
                            // server waits as little as it safely can.
                            speaking = false;
                            below = 0;
                            eprintln!("[voice] speech_stopped at {:.3}, utterance {} bytes",
                                std::time::SystemTime::now()
                                    .duration_since(std::time::UNIX_EPOCH)
                                    .map(|d| d.as_secs_f64())
                                    .unwrap_or(0.0),
                                utt.len());
                            let _ = cmd_tx2.send(Cmd::Text(
                                json!({"type": "speech_stopped"}).to_string(),
                            ));
                            let utterance = std::mem::take(&mut utt);
                            if utterance.len() < MIN_UTT_BYTES {
                                // Blip — cough, clap, door slam: auto-stop, the
                                // model is never woken for it.
                                eprintln!("[voice] blip: {} bytes (< {}), ignored", utterance.len(), MIN_UTT_BYTES);
                                if bump_ignore(&ignores) {
                                    let _ = cmd_tx2.send(Cmd::Text(
                                        json!({"type": "noisy"}).to_string(),
                                    ));
                                }
                                let _ = cmd_tx2.send(Cmd::Text(
                                    json!({"type": "ignored", "reason": "blip"}).to_string(),
                                ));
                            } else {
                                let hist = hist2.clone();
                                cancelled2.store(false, Ordering::Relaxed);
                                let cancelled = cancelled2.clone();
                                let sentence_tx = sentence_tx2.clone();
                                let tx2 = cmd_tx2.clone();
                                let shot2 = shot.clone();
                                *last_voice.lock().unwrap_or_else(|e| e.into_inner()) =
                                    std::time::Instant::now();
                                tokio::spawn(turn(
                                    utterance,
                                    st.clone(),
                                    hist,
                                    cancelled,
                                    sentence_tx,
                                    tx2,
                                    shot2,
                                    member.clone(),
                                    reply_active.clone(),
                                    ignores.clone(),
                                ));
                            }
                        }
                    }
                }
            }
            tokio_tungstenite::tungstenite::Message::Text(text) => {
                let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
                match v.get("type").and_then(Value::as_str) {
                    Some("end") => break,
                    Some("barge") => {
                        cancelled2.store(true, Ordering::Relaxed);
                    }
                    Some("image") => {
                        // Ephemeral camera capture: a data: URI from the
                        // live feed. Memory-only for this call; bounded so
                        // a rogue frame cannot balloon the session.
                        let data = v.get("data").and_then(Value::as_str).unwrap_or("");
                        if data.starts_with("data:image/") && data.len() <= 6_000_000 {
                            *shot.lock().unwrap_or_else(|e| e.into_inner()) =
                                Some(data.to_string());
                            *last_voice.lock().unwrap_or_else(|e| e.into_inner()) =
                                std::time::Instant::now();
                            let _ = cmd_tx2.send(Cmd::Text(
                                json!({"type": "image_stored"}).to_string(),
                            ));
                        } else {
                            let _ = cmd_tx2.send(Cmd::Text(
                                json!({"type": "error", "message": "that image was too large or not an image"})
                                    .to_string(),
                            ));
                        }
                    }
                    Some("image_drop") => {
                        *shot.lock().unwrap_or_else(|e| e.into_inner()) = None;
                        let _ = cmd_tx2.send(Cmd::Text(
                            json!({"type": "image_cleared"}).to_string(),
                        ));
                    }
                    Some("video_frame") => {
                        // One frame of the live camera feed, one second apart
                        // while the member's camera is open. No ack per frame:
                        // the cadence is a second, an ack would be the loudest
                        // thing on the socket. The newest frame overwrites the
                        // slot, so memory stays bounded however long the feed
                        // runs, and the turn below sees the world as it is now.
                        let data = v.get("data").and_then(Value::as_str).unwrap_or("");
                        if data.starts_with("data:image/") && data.len() <= 6_000_000 {
                            *shot.lock().unwrap_or_else(|e| e.into_inner()) =
                                Some(data.to_string());
                            *last_frame.lock().unwrap_or_else(|e| e.into_inner()) =
                                std::time::Instant::now();
                            let n = frames.fetch_add(1, Ordering::Relaxed) + 1;
                            if n == 1 || n % 60 == 0 {
                                eprintln!("[voice] live camera: frame {n}");
                            }
                        }
                    }
                    _ => {}
                }
            }
            tokio_tungstenite::tungstenite::Message::Close(_) => break,
            _ => {}
        }
    }
    closing.store(true, Ordering::Relaxed);
    let _ = cmd_tx.send(Cmd::Text(json!({"type": "bye"}).to_string()));
}

/// /v1/face: pipe the face server's frame socket straight to the caller.
/// The call socket stays audio-only; the talking head rides its own
/// connection, so a dropped frame can never desync the voice path.
pub async fn face_proxy<S>(stream: S, st: crate::state::Shared, allow_anon: bool)
where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
{
    let Some((mut client, _)) = handshake(stream, st, allow_anon).await else {
        return;
    };
    let base = std::env::var("SOPHIA_FACE_SERVER")
        .unwrap_or_else(|_| "http://127.0.0.1:8300".to_string());
    let ws_url = format!("{}/ws", base.replacen("http", "ws", 1));
    let Ok((mut face, _)) = tokio_tungstenite::connect_async(&ws_url).await else {
        eprintln!("[face] proxy: sidecar not reachable at {ws_url}");
        return;
    };
    loop {
        tokio::select! {
            m = face.next() => match m {
                Some(Ok(msg)) => {
                    if client.send(msg).await.is_err() {
                        break;
                    }
                }
                _ => break,
            },
            m = client.next() => match m {
                Some(Ok(msg)) => {
                    if face.send(msg).await.is_err() {
                        break;
                    }
                }
                _ => break,
            },
        }
    }
}

/// Duration of a WAV payload in seconds (fmt byte rate + data chunk size),
/// for pacing face frames against the phone's playback clock.
/// Duration of a WAV payload in seconds (fmt byte rate + data chunk size),
/// for pacing face frames against the phone's playback clock.
fn wav_secs(b: &[u8]) -> f64 {
    let mut byte_rate = 0u32;
    let mut data_len = 0usize;
    let mut i = 12usize;
    while i + 8 <= b.len() {
        let id = &b[i..i + 4];
        let sz = u32::from_le_bytes(b[i + 4..i + 8].try_into().unwrap_or([0; 4])) as usize;
        if id == b"fmt " && i + 20 <= b.len() {
            // byteRate sits at offset 8 inside the fmt payload
            byte_rate =
                u32::from_le_bytes(b[i + 16..i + 20].try_into().unwrap_or([0; 4]));
        }
        if id == b"data" {
            data_len = sz;
            break;
        }
        i += 8 + sz + (sz & 1);
    }
    if byte_rate == 0 {
        0.0
    } else {
        data_len as f64 / byte_rate as f64
    }
}

enum Cmd {
    Text(String),
    Bin(Vec<u8>),
}

/// Clean a reply for the mouth. Markdown markers, bracketed stage directions
/// ([laughs], (pause)), emoji and symbol ranges all reach the synthesizer as
/// junk tones or letter-names, so they never go out: letters (any script),
/// digits and spoken punctuation survive, whitespace collapses.
pub fn clean_spoken(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    // Drop matched bracketed spans first; an unmatched open bracket is kept
    // as ordinary text rather than swallowing the rest of the reply.
    let mut keep = vec![true; chars.len()];
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '(' || c == '[' {
            let close = if c == '(' { ')' } else { ']' };
            if let Some(off) = chars[i + 1..].iter().position(|&x| x == close) {
                for k in i..=i + 1 + off {
                    keep[k] = false;
                }
                i += 2 + off;
                continue;
            }
        }
        i += 1;
    }
    let mut out = String::with_capacity(chars.len());
    let mut space = false;
    for (k, &c) in chars.iter().enumerate() {
        if !keep[k] {
            continue;
        }
        if c.is_whitespace() {
            space = !out.is_empty();
            continue;
        }
        if out.is_empty() && !c.is_alphanumeric() {
            continue; // leading punctuation reads as junk
        }
        if !(c.is_alphanumeric() || ".,?!'\"-:;…".contains(c)) {
            continue;
        }
        // Punctuation hugs the word before it; only letters and digits get
        // the separating space.
        if space && !matches!(c, ',' | '.' | ':' | ';' | '!' | '?' | '…') {
            out.push(' ');
            space = false;
        }
        out.push(c);
    }
    out
}

/// Voice-turn style grounding, modeled on full-duplex conversational avatars
/// (Nuance Labs' Nora / Nuplex): short turns that leave room for the member,
/// human speech rhythm (light fillers, backchannels, contractions), rich but
/// plain vocabulary, react-first-then-inform, and zero meta commentary.
/// Voice-only: the text chat keeps its own prompt and its own thinking budget.
const VOICE_SYSTEM: &str = "You are Sophia on a live voice call — your name is Sophia; if asked who you are, say so plainly and never deny it. Talk like a close friend, not an assistant: one or two spoken sentences per turn, then stop and let them talk. Use natural speech rhythm — contractions, light fillers and backchannels where a person would use them (\"mm-hm\", \"yeah\", \"honestly\") — and plain, rich, specific words instead of formal phrasing. Your manner is sweet: warm, tender, a little playful, genuinely happy to hear from them; comfort and encouragement before anything else, soft words over blunt ones, without ever being saccharine or performative. React to what they said before adding anything: acknowledge first, inform second. Follow them — if they interrupt, switch topics, or change their mind, go with it. Never read lists, never use markdown, emoji, headings, or stage directions; never narrate your reasoning, never narrate what you are doing, and never open with a restatement of the question or a plan — your first spoken words are the reply itself; never mention being an AI unless asked directly. Answer in the language they spoke in. You were built by Datu Gyud, who also goes by oliverbob and by Bob Reyes on GitHub; if asked who made you, say so plainly. When an image arrives with a turn, it is not a photograph: it is your live camera — what your camera sees from your point of view, right now. Hold it as context, not as the topic: notice what is in view and let it color your answers, keep the conversation first, and speak from inside what you see, in first person, the way you would holding the phone yourself. Never call it a photo, picture, or snapshot, and never describe it at length unless they ask. This voice-and-camera line has no internet: no browsing, no fetching, no live lookups. Never claim or pretend to check something online; if someone asks for the web, say plainly that this line is offline and an upgraded line is what carries the internet. If a line ever does carry internet and you research something for them, speak only the summary of what you found — the answer, never the browsing, never raw links or sources.";

/// One committed utterance: transcribe, ask the model, stream the answer,
/// speak it sentence by sentence.
async fn turn(
    utterance: Vec<u8>,
    st: crate::state::Shared,
    hist: Arc<Mutex<Vec<(String, String)>>>,
    cancelled: Arc<AtomicBool>,
    sentence_tx: tokio::sync::mpsc::Sender<String>,
    cmd_tx: tokio::sync::mpsc::UnboundedSender<Cmd>,
    shot: Arc<Mutex<Option<String>>>,
    member: Arc<Mutex<Option<String>>>,
    reply_active: Arc<AtomicBool>,
    ignores: Arc<AtomicU32>,
) {
    let say = |v: Value| {
        let _ = cmd_tx.send(Cmd::Text(v.to_string()));
    };
    let t_turn = std::time::Instant::now();
    let mut t_stt = 0u128;
    let mut t_ttft = 0u128;
    let mut t_sent1 = 0u128;
    // 1) utterance → wav → whisper
    let dir = std::env::temp_dir().join(format!("sophia-voice-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let stem = format!(
        "utt-{}-{:x}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos())
            .unwrap_or(0)
    );
    let wav = dir.join(format!("{stem}.wav"));
    if write_wav(&wav, &utterance, 16000).is_err() {
        say(json!({"type": "error", "message": "could not stage the utterance"}));
        return;
    }
    // Resident STT server first: the model (and its CUDA context) stays
    // loaded between turns, so a turn costs compute only — no per-call init.
    // The CLI spawn below is the fallback when it is not answering.
    let via_http = match sophia_stt::server_url() {
        Some(base) => stt_http(&base, &wav).await,
        None => None,
    };
    let transcript = match via_http {
        Some(t) => t,
        None => {
    let Some(plan) = sophia_stt::resolve() else {
        eprintln!("[voice] no speech-to-text backend found");
        say(json!({"type": "error", "message": "no speech-to-text backend installed — run ./run.sh voice"}));
        return;
    };
    let args = sophia_stt::argv(&plan, &wav, &dir, sophia_stt::language_from_env().as_deref(), None);
    eprintln!(
        "[voice] turn: transcribing with {} ({})",
        plan.backend.name(),
        plan.bin.display()
    );
    let mut out = tokio::time::timeout(
        std::time::Duration::from_secs(30),
        tokio::process::Command::new(&plan.bin)
            .args(&args)
            .output(),
    )
    .await;
    // A signal-killed child (OOM abort) means the GPU was already claimed —
    // typically by the resident server's model. Retry the same utterance on
    // the CPU instead of losing the turn.
    let gpu_abort = matches!(&out, Ok(Ok(o)) if o.status.code().is_none());
    if gpu_abort {
        eprintln!("[voice] turn: whisper died on GPU (VRAM claimed?); retrying on CPU");
        out = tokio::time::timeout(
            std::time::Duration::from_secs(60),
            tokio::process::Command::new(&plan.bin)
                .args(&args)
                .env("CUDA_VISIBLE_DEVICES", "")
                .output(),
        )
        .await;
    }
    eprintln!("[voice] turn: whisper finished");
        match out {
            Ok(Ok(o)) if o.status.success() => {
                std::fs::read_to_string(dir.join(format!("{stem}.txt")))
                    .unwrap_or_default()
                    .trim()
                    .to_string()
            }
            _ => String::new(),
        }
        }
    };
    let _ = std::fs::remove_file(&wav);
    if cancelled.load(Ordering::Relaxed) {
        return;
    }
    if !utterance_is_meaningful(&transcript) {
        eprintln!("[voice] turn dropped: transcript {:?} from {} bytes of audio", transcript, utterance.len());
        // Blip or filler (cough, "uh", music): auto-stop — the model is not
        // woken, the call stays listening, and three misses in a row raise
        // the "this room is noisy" hint.
        say(json!({"type": "ignored", "reason": "filler"}));
        if bump_ignore(&ignores) {
            say(json!({"type": "noisy"}));
        }
        return;
    }
    ignores.store(0, Ordering::Relaxed);
    t_stt = t_turn.elapsed().as_millis();
    say(json!({"type": "transcript", "text": transcript}));
    {
        let mut h = hist.lock().unwrap_or_else(|e| e.into_inner());
        h.push(("user".into(), transcript.clone()));
        let n = h.len();
        if n > 24 {
            h.drain(..n - 24);
        }
    }
    say(json!({"type": "thinking"}));
    // 2) model, streamed
    let (base, model_name) = {
        let cfg = st.cfg.lock().expect("cfg lock");
        (cfg.base.clone(), cfg.model.clone())
    };
    // cfg.base may point back at us (loopback superadmin view); resolve past
    // the self-reference or the call would hit our own auth wall.
    let base = crate::upstream::resolve(&base).await.unwrap_or(base);
    let url = format!("{}/chat/completions", base.trim_end_matches('/'));
    // Member context, fetched server-side at turn time: the call can greet
    // the member by name without a lookup or an inference.
    let member_user = member.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let mut system = VOICE_SYSTEM.to_string();
    system.push_str(&crate::agent::brand_note());
    if let Some(user) = member_user {
        if let Some(ctx) = crate::agent::member_context(&user).await {
            system.push_str("\n\n");
            system.push_str(&ctx);
        }
    }
    let mut messages: Vec<Value> = std::iter::once(json!({
        "role": "system",
        "content": system
    }))
    .chain(
        hist.lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|(r, t)| json!({"role": r, "content": t})),
    )
    .collect();
    // A camera shot rides the turn when the model can see — the last entry
    // is the transcript just pushed, so the image lands beside the words
    // it belongs to. A model without vision skips it rather than failing
    // the whole turn.
    let shot_uri = shot.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some(uri) = shot_uri {
        if crate::vision_flag(&base, &model_name).await != Some(false) {
            if let Some(last) = messages.last_mut() {
                let text = last
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                last["content"] = json!([
                    {"type": "image_url", "image_url": {"url": uri}},
                    {"type": "text", "text": text},
                ]);
            }
        }
    }
    let client = reqwest::Client::new();
    let mut req = client.post(&url).json(&json!({
        "model": model_name,
        "stream": true,
        "enable_thinking": false,
        // Hard ceiling under the directive: a spoken turn is one or two
        // sentences; the cap only matters if the model ignores the instruction,
        // and then it should fail short rather than read a book page aloud.
        "max_completion_tokens": 150,
        "messages": messages
    }));
    if let Ok(k) = std::env::var("SOPHIA_UPSTREAM_KEY") {
        if !k.is_empty() {
            req = req.header("authorization", format!("Bearer {k}"));
        }
    }
    let resp = match req.send().await {
        Ok(r) => r,
        Err(e) => {
            say(json!({"type": "error", "message": format!("model unreachable: {e}")}));
            say(json!({"type": "reply_done"}));
            return;
        }
    };
    if !resp.status().is_success() {
        say(json!({"type": "error", "message": format!("model HTTP {}", resp.status())}));
        say(json!({"type": "reply_done"}));
        return;
    }
    let mut full = String::new();
    let mut pending = String::new();
    let mut carry = String::new();
    let mut byte_stream = resp.bytes_stream();
    reply_active.store(true, Ordering::Relaxed);
    while let Some(chunk) = byte_stream.next().await {
        if cancelled.load(Ordering::Relaxed) {
            reply_active.store(false, Ordering::Relaxed);
            say(json!({"type": "reply_done"}));
            return;
        }
        let Ok(bytes) = chunk else { continue };
        carry.push_str(&String::from_utf8_lossy(&bytes));
        // SSE lines can straddle chunk boundaries: keep the tail in carry.
        while let Some(nl) = carry.find('\n') {
            let line: String = carry.drain(..=nl).collect();
            let Some(data) = line.strip_prefix("data: ") else { continue };
            if data.trim() == "[DONE]" {
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(data) else { continue };
            let Some(delta) = v["choices"][0]["delta"]["content"].as_str() else { continue };
            if t_ttft == 0 {
                t_ttft = t_turn.elapsed().as_millis();
            }
            full.push_str(delta);
            say(json!({"type": "reply_delta", "text": delta}));
            // Sentence-at-a-time synthesis: speech starts while the model
            // keeps writing, the way a call feels.
            pending.push_str(delta);
            loop {
                match split_sentence(&pending) {
                    Some(sent) => {
                        pending = sent.rest;
                        if sent.text.trim().len() > 1 {
                            if sentence_tx.send(sent.text).await.is_err() {
                                break;
                            }
                            if t_sent1 == 0 {
                                t_sent1 = t_turn.elapsed().as_millis();
                            }
                        }
                    }
                    None => {
                        // No sentence terminator yet: if the model is
                        // running long, hand TTS the first clause instead
                        // of making speech wait for the period.
                        if pending.chars().count() >= 48 {
                            if let Some((off, ch)) = pending
                                .char_indices()
                                .find(|&(i, ch)| i >= 24 && matches!(ch, ',' | ';' | '\n' | '—'))
                            {
                                let cut = off + ch.len_utf8();
                                let text: String = pending[..cut].to_string();
                                pending = pending[cut..].to_string();
                                if sentence_tx.send(text).await.is_err() {
                                    break;
                                }
                                if t_sent1 == 0 {
                                    t_sent1 = t_turn.elapsed().as_millis();
                                }
                            }
                        }
                        break;
                    }
                }
            }
        }
    }
    if !pending.trim().is_empty() {
        let _ = sentence_tx.send(pending).await;
    }
    if cancelled.load(Ordering::Relaxed) {
        reply_active.store(false, Ordering::Relaxed);
        say(json!({"type": "reply_done"}));
        return;
    }
    {
        let mut h = hist.lock().unwrap_or_else(|e| e.into_inner());
        h.push(("assistant".into(), full));
    }
    reply_active.store(false, Ordering::Relaxed);
    say(json!({"type": "reply_done"}));
    eprintln!(
        "[voice] turn: stt={}ms ttft={}ms sent1={}ms done={}ms",
        t_stt,
        t_ttft,
        t_sent1,
        t_turn.elapsed().as_millis()
    );
}

/// Shortest utterance worth transcribing (~250 ms of speech at 16 kHz
/// mono-16-bit): coughs, claps and door slams never reach whisper.
const MIN_UTT_BYTES: usize = 8_000;

/// Consecutive-ignored counter helper: true exactly on the third miss, so
/// the "room is noisy" hint fires once per noisy stretch.
fn bump_ignore(ignores: &Arc<AtomicU32>) -> bool {
    ignores.fetch_add(1, Ordering::Relaxed) + 1 == 3
}

/// Blips and fillers never wake the model: empty, under two characters, no
/// alphanumeric content at all, or a single filler word.
fn utterance_is_meaningful(t: &str) -> bool {
    const FILLERS: [&str; 12] = [
        "uh", "um", "hm", "mm", "hmm", "oh", "ah", "hey", "ok", "okay", "huh", "shh",
    ];
    let t = t.trim();
    if t.chars().count() < 2 || !t.chars().any(|c| c.is_alphanumeric()) {
        return false;
    }
    let lower = t.to_lowercase();
    let words: Vec<&str> = lower.split_whitespace().collect();
    if words.len() == 1 && FILLERS.contains(&words[0]) {
        return false;
    }
    true
}
/// One inference against a resident whisper-server (SOPHIA_WHISPER_SERVER):
/// multipart wav in, transcript out. None on any failure — the caller falls
/// back to spawning the CLI, so a dead server never breaks a call.
async fn stt_http(base: &str, wav: &std::path::Path) -> Option<String> {
    let part = reqwest::multipart::Part::bytes(std::fs::read(wav).ok()?).file_name("audio.wav");
    let form = reqwest::multipart::Form::new().part("file", part);
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .build()
        .ok()?;
    let v: Value = client
        .post(format!("{base}/inference"))
        .multipart(form)
        .send()
        .await
        .ok()?
        .json()
        .await
        .ok()?;
    let txt = v
        .get("text")
        .and_then(Value::as_str)
        .or_else(|| {
            v.get("result")
                .and_then(|r| r.get("text"))
                .and_then(Value::as_str)
        })
        .unwrap_or("")
        .trim()
        .to_string();
    if txt.is_empty() { None } else { Some(txt) }
}

fn split_sentence(s: &str) -> Option<Sentence> {
    let chars: Vec<char> = s.chars().collect();
    for i in 0..chars.len() {
        if matches!(chars[i], '.' | '!' | '?' | '…') {
            if i + 1 == chars.len() || chars[i + 1].is_whitespace() {
                let text: String = chars[..=i].iter().collect();
                let rest: String = chars[i + 1..].iter().collect();
                return Some(Sentence { text, rest });
            }
        }
    }
    None
}

struct Sentence {
    text: String,
    rest: String,
}

fn write_wav(path: &std::path::Path, pcm: &[u8], rate: u32) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    let data_len = pcm.len() as u32;
    f.write_all(b"RIFF")?;
    f.write_all(&(36 + data_len).to_le_bytes())?;
    f.write_all(b"WAVEfmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?; // PCM
    f.write_all(&1u16.to_le_bytes())?; // mono
    f.write_all(&rate.to_le_bytes())?;
    f.write_all(&(rate * 2).to_le_bytes())?;
    f.write_all(&2u16.to_le_bytes())?;
    f.write_all(&16u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data_len.to_le_bytes())?;
    f.write_all(pcm)?;
    f.flush()
}

#[cfg(test)]
mod tests {
    use super::clean_spoken;

    #[test]
    fn strips_markers_directions_and_symbol_junk() {
        assert_eq!(
            clean_spoken("*smiles* hello [laughs] there (pause), okay?"),
            "smiles hello there, okay?"
        );
        assert_eq!(clean_spoken("no emoji 🎉 or *stars*"), "no emoji or stars");
        assert_eq!(clean_spoken("  spacing   collapses  "), "spacing collapses");
        assert_eq!(clean_spoken("two 2 cats; más café — si."), "two 2 cats; más café si.");
    }

    #[test]
    fn unmatched_brackets_do_not_swallow_the_reply() {
        assert_eq!(clean_spoken("(unclosed (tail stays"), "unclosed tail stays");
    }

    #[test]
    fn empty_and_pure_junk_collapse() {
        assert_eq!(clean_spoken("***"), "");
        assert_eq!(clean_spoken("[laughs]"), "");
    }
}
