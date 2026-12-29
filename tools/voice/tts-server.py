#!/usr/bin/env python3
"""NeuTTS Mini 1 speech service for Sophia.

One resident process: the model loads once, sentences synthesize in
milliseconds afterwards. The harness proxies /v1/speech here, so nothing on
the web needs the model path or the voice list — they ask for words and get
audio.

    GET  /health            -> {"ok": true, "engine": ..., "voices": [...]}
    POST /synthesize        -> {"text": "...", "voice": "amelia", "language": "en"}
                               -> audio/wav bytes (mono, 24 kHz)

NeuTTS Mini 1 is the ~80 MB on-device model from Neuphonic: 22 stock voices
across nine languages, numbers and dates read out naturally, first speech in
tens of milliseconds. The model files live in models/neutts/ (provisioned by
tools/voice-setup.sh tts; the Hugging Face repo is gated, so the download
needs an account that accepted its terms). The default voice is amelia, the
warm English female one Sophia speaks with.
"""

import io
import json
import os
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Sophia keeps voice local by default: no usage reports unless asked for.
os.environ.setdefault("NEUTTS_TELEMETRY", "0")

import numpy as np
from neutts import NeuTTSMini

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models", "neutts")
HOST = os.environ.get("SOPHIA_TTS_HOST", "127.0.0.1")
PORT = int(os.environ.get("SOPHIA_TTS_PORT", "8199"))
DEFAULT_VOICE = os.environ.get("SOPHIA_TTS_VOICE", "amelia")

if not os.path.isdir(MODELS):
    raise SystemExit(
        "NeuTTS Mini 1 model files are missing (tools/voice/models/neutts/).\n"
        "Provision them with: ./run.sh voice tts"
    )

# The library serializes calls internally; one instance serves every request.
_TTS = NeuTTSMini(MODELS)
_VOICES = list(NeuTTSMini.SPEAKERS)


def synthesize(text: str, voice: str = "", language: str = "") -> bytes:
    """WAV bytes for one short passage. `speed` is gone: NeuTTS Mini 1 has no
    speed control, and the field is ignored if a caller still sends it."""
    text = (text or "").strip()
    if not text:
        return b""
    voice = voice or DEFAULT_VOICE
    if voice not in _VOICES:
        raise ValueError(f"unknown voice {voice!r}; known voices: {', '.join(_VOICES)}")
    samples = _TTS.infer(
        text,
        speaker=voice,
        language=language.strip() or None,
    )
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(int(_TTS.sample_rate))
        wav.writeframes(pcm.tobytes())
    return buf.getvalue()


class Handler(BaseHTTPRequestHandler):
    server_version = "sophia-tts/2.0"

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/health"):
            body = json.dumps({
                "ok": True,
                "engine": "neutts-mini-1",
                "sample_rate": _TTS.sample_rate,
                "voices": _VOICES,
            }).encode()
            self._send(200, body, "application/json")
        else:
            self._send(404, b"", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
        if not self.path.startswith("/synthesize"):
            self._send(404, b"", "text/plain")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            wav = synthesize(
                str(payload.get("text", "")),
                str(payload.get("voice", "")),
                str(payload.get("language", "")),
            )
            self._send(200, wav, "audio/wav")
        except ValueError as exc:
            self._send(400, json.dumps({"error": str(exc)}).encode(), "application/json")
        except Exception as exc:  # noqa: BLE001
            self._send(500, json.dumps({"error": str(exc)}).encode(), "application/json")

    def log_message(self, fmt: str, *args) -> None:  # quiet: the harness logs
        return


if __name__ == "__main__":
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()