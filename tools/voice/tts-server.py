#!/usr/bin/env python3
"""Kokoro-82M speech service for Sophia.

One resident process: the model loads once, sentences synthesize in milliseconds
afterwards. The harness proxies /v1/speech here, so nothing on the web needs
the model path, the voice list or a GPU driver — they ask for words and get
audio.

    GET  /health            -> {"ok": true, "voices": [...]}
    POST /synthesize        -> {"text": "...", "voice": "af_heart", "speed": 1.0}
                              -> audio/wav bytes

Voice list comes from the voices.bin the model ships with; the default is
af_heart, the warm one Sophia has always been given.
"""

import io
import json
import os
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from kokoro_onnx import Kokoro

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models", "kokoro-v1.0.onnx")
VOICES = os.path.join(HERE, "models", "voices.bin")
HOST = os.environ.get("SOPHIA_TTS_HOST", "127.0.0.1")
PORT = int(os.environ.get("SOPHIA_TTS_PORT", "8199"))
DEFAULT_VOICE = os.environ.get("SOPHIA_TTS_VOICE", "af_heart")

_lock = threading.Lock()
_kokoro = Kokoro(MODEL, VOICES)
_voice_names = sorted(_kokoro.get_voices()) if hasattr(_kokoro, "get_voices") else []


def synthesize(text: str, voice: str = "", speed: float = 1.0) -> bytes:
    """WAV bytes for one short passage. The lock keeps concurrent requests
    from interleaving inside the onnx runtime session."""
    text = (text or "").strip()
    if not text:
        return b""
    voice = voice or DEFAULT_VOICE
    with _lock:
        samples, rate = _kokoro.create(text, voice=voice, speed=float(speed))
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(int(rate))
        wav.writeframes(pcm.tobytes())
    return buf.getvalue()


class Handler(BaseHTTPRequestHandler):
    server_version = "sophia-tts/1.0"

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/health"):
            self._send(200, json.dumps({"ok": True, "voices": _voice_names}).encode(), "application/json")
        else:
            self._send(404, b"", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
        if not self.path.startswith("/synthesize"):
            self._send(404, b"", "text/plain")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            wav = synthesize(str(payload.get("text", "")), str(payload.get("voice", "")), float(payload.get("speed", 1.0)))
            self._send(200, wav, "audio/wav")
        except Exception as exc:  # noqa: BLE001
            self._send(500, json.dumps({"error": str(exc)}).encode(), "application/json")

    def log_message(self, fmt: str, *args) -> None:  # quiet: the harness logs
        return


if __name__ == "__main__":
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()