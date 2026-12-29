# Voice — speech-to-text backends and the NeuTTS Mini 1 TTS server

Sophia's voice surfaces all funnel through two pieces:

- **STT** — what turns speech into text: the realtime voice call
  (`SOPHIA_VOICE=1`, WebSocket on the harness port), the TUI mic key, and
  audio/video attachment transcription.
- **TTS** — what turns text back into speech: the NeuTTS Mini 1 server in
  `tools/voice/`, proxied by the harness at `POST /v1/speech`.

Both are provisioned by **`./run.sh voice`** (→ `tools/voice-setup.sh`) and
configured from **`.env`**. Nothing here needs the GPU: on a box where the
model engine owns the graphics card, all of this runs on CPU by design.

## Choosing an STT backend

`SOPHIA_STT_BACKEND` in `.env` picks the engine. `./run.sh voice` installs
whichever one you name and downloads its model; a plain `./run.sh start`
auto-installs a backend named in `.env`, once (`SOPHIA_AUTOINSTALL=0` opts
out).

| value | engine | install | speed (CPU, `base`) | notes |
|---|---|---|---|---|
| `whisper` | OpenAI whisper CLI (PyTorch) | pip (CPU torch) | slowest of the three | the historical default; what sophia used before this |
| `ctranslate2` | whisper-ctranslate2 | pip | ~4× faster than the above | same CLI flags as openai-whisper; CTranslate2 runtime, int8 on CPU |
| `whisper-cpp` | whisper.cpp | built from source | fastest | different CLI dialect; the harness speaks it natively |
| `auto` (default) | first found, in table order | — | — | what an untouched install probes |

Measured on a 32-core box, 7 s of speech, `base` model: whisper.cpp ≈ 1.9 s,
ctranslate2 (int8) ≈ 2.2 s wall. Both transcribe faster than realtime, so a
spoken utterance is back as text before you've finished saying the next
sentence.

**Which to pick:** `whisper-cpp` if you want the best CPU speed and don't
mind a one-time source build; `ctranslate2` if you'd rather pip-install;
`whisper` only if something already depends on it. All three produce the
same transcript for the same audio (same weights, different runtimes).

### Install layout

`tools/voice-setup.sh <backend>` puts everything outside the repo, under
`${SOPHIA_STT_DIR:-~/.local/share/sophia/stt}`:

```
stt/
├── venv/                        # python venv (whisper / ctranslate2 backends)
├── src/whisper.cpp/             # source + build (whisper-cpp backend)
│   └── build/bin/whisper-cli
└── models/
    ├── ctranslate2/<model>/     # pre-downloaded CT2 model (ctranslate2)
    └── whisper-cpp/ggml-<model>.bin   # pre-downloaded ggml model (whisper-cpp)
```

Models are pre-downloaded at install time so the first utterance never
waits on a download. Re-running the setup script is cheap: every step skips
when already done.

### Models

`SOPHIA_WHISPER_MODEL` (default `base`) names the model for whichever
backend is active:

| name | params | notes |
|---|---|---|
| `tiny` | 39M | fastest, noticeably worse |
| `base` | 74M | default; fine for dictation-sized clips |
| `small` | 244M | good quality/speed middle |
| `medium` | 769M | clearly better on accents/noise; still realtime on CPU |
| `large-v3` | 1.55B | best quality; slow on CPU |
| `large-v3-turbo` (or `turbo`) | 809M | near-large quality, near-medium speed — the sweet spot if your CPU allows |

Extras: `.en` variants (English-only, e.g. `base.en`) and quantized
whisper.cpp names (`medium-q5_0`, `large-v3-turbo-q8_0`, …) pass through.
Changing the model needs no reinstall — just set it and restart; the setup
script fetches a missing model file on its next run (or `./run.sh voice`).

## Environment reference

| variable | default | meaning |
|---|---|---|
| `SOPHIA_STT_BACKEND` | `auto` | `whisper` \| `ctranslate2` \| `whisper-cpp` \| `auto` |
| `SOPHIA_WHISPER_MODEL` | `base` | model name (see table above) |
| `SOPHIA_WHISPER_DEVICE` | backend default | `cpu`/`cuda` for the whisper & ctranslate2 backends; attachments transcribe on `cpu` unless set |
| `SOPHIA_WHISPER_BIN` | — | hard override: path to a whisper-compatible binary (driven with openai-whisper flags, bypasses backend selection) |
| `SOPHIA_STT_DIR` | `~/.local/share/sophia/stt` | where the setup script installs |
| `SOPHIA_VOICE` | off | enables the realtime voice call surface (WebSocket) |
| `SOPHIA_TTS_PORT` | `8199` | NeuTTS server port (loopback) |
| `SOPHIA_TTS_VOICE` | `amelia` | default NeuTTS Mini 1 voice |

## TTS — NeuTTS Mini 1

`tools/voice/tts-server.py` is a small resident HTTP server around
**NeuTTS Mini 1** (Neuphonic's ~80 MB on-device model): the model loads
once, sentences synthesize in milliseconds, and the harness proxies
`POST /v1/speech` → it, so the web UI never sees the model path or port.
`./run.sh voice tts` provisions it (venv + ~80 MB of model files under
`tools/voice/models/neutts/`); `./run.sh start` launches it automatically
when `SOPHIA_VOICE=1` and it's down.

The model repo on Hugging Face is **gated**: accept the terms at
<https://huggingface.co/neuphonic/neutts-mini-1>, then `hf auth login` (or
set `HF_TOKEN`) before provisioning — the setup script stops with these
instructions if the token is missing.

```bash
./run.sh voice tts                      # provision (venv + models)
tools/voice/.venv/bin/python tools/voice/tts-server.py   # run it by hand
curl -s localhost:8199/health           # {"ok": true, "engine": "neutts-mini-1", ...}
```

22 stock voices across nine languages (English, French, German, Spanish,
Portuguese, Italian, Korean, Chinese, Japanese); `GET /health` lists them.
The default is `amelia`; `SOPHIA_TTS_VOICE` changes it, and a `voice` field
in the `/synthesize` payload overrides it per request. A `language` field
does the same for the language of the text. Numbers, dates and times are
read out the way the language says them. One call speaks at most 30
seconds — the call path synthesizes sentence by sentence, so that limit is
never in the way.

## Checking what's installed

```bash
./run.sh voice status
```

prints the backend `.env` names, which engines are present (and where),
whether their model files are downloaded, and the TTS state. The harness
logs which backend it uses per turn (`[voice] turn: transcribing with
whisper-cpp (...)`), set `SOPHIA_VOICE_TRACE=1` for more.

## Troubleshooting

- **"no speech-to-text backend installed"** — nothing is on PATH and the
  state dir is empty: run `./run.sh voice` (installs what `.env` names).
- **whisper-cpp build fails** — needs `cmake` ≥ 3.14, a C++ compiler and
  `git`; the build is plain `-DCMAKE_BUILD_TYPE=Release`, no CUDA involved.
- **model download fails** — the NeuTTS files come from huggingface.co and
  the repo is gated: a 401/403 means the token is missing or its account
  hasn't accepted the terms; behind a proxy set the usual `HTTPS_PROXY` and
  re-run the setup script.
- **transcripts empty / garbage** — check the mic input actually records
  (`arecord` test), and try a bigger model (`SOPHIA_WHISPER_MODEL=small`).
- **voice call dark in the web UI** — `SOPHIA_VOICE` must be set in `.env`
  *and* the harness restarted; TTS needs its server up (`./run.sh voice
  status` says which).

## Turn-taking & robustness

How the call decides what counts as speech, and what it refuses to act on:

- **Pauses / turn ends.** Server-side energy VAD with an adaptive noise floor
  (EMA over silent frames) gates every 32 ms frame; speech starts after 4
  consecutive frames above `max(floor*3.5, 180)` RMS and a turn closes after
  ~700 ms (22 frames) below threshold. The floor re-adapts while quiet, so a
  noisier room raises the gate instead of pinning it.
- **Auto-stop on unintelligent input.** Two gates, both silent to the model:
  a committed utterance under ~250 ms of audio (coughs, claps, door slams) is
  dropped before whisper ever sees it; after transcription, empty captures,
  sub-two-character captures, captures with no alphanumeric content, and
  single filler words (`uh`, `um`, `hm`, `oh`, `ok`, …) are dropped and the
  call stays listening. The client shows "Didn't catch that — still listening."
  Three consecutive drops emit a `noisy` event: the client advises moving
  closer or pausing other audio.
- **Noisy environments.** Beyond the adaptive floor: the browser capture asks
  for `echoCancellation`, `noiseSuppression` and `autoGainControl`, so the
  first two stages of cleaning happen at the mic. The VAD floor is the third.
- **Voiced layers / echoes.** While Sophia's own reply is streaming, the VAD
  demands 2.5× the usual energy before treating sound as a barge-in, so her
  TTS echoing back into the mic cannot cancel her; an explicit client-side
  `barge` message (which sees the playback state) still cancels instantly.
  Multiple simultaneous speakers are not separated — they merge into one
  utterance stream, which the quality gates above catch when the result is
  noise rather than speech.
