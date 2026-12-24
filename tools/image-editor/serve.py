#!/usr/bin/env python3
"""Local image editor: the `local` backend behind SOPHIA_IMAGE_LOCAL_URL.

Exposes POST /edit {"prompt": ...} on a small port, drives a headless ComfyUI
with the Qwen-Image-Edit-2511 GGUF stack, and answers in the contract the
harness' generate_image tool expects: {"image_b64": "<png>"}.

ComfyUI is started lazily on the first /edit so an idle box never holds a CUDA
context in the VRAM headroom reserved for image work. Model files are located
by pattern under the standard ComfyUI model dirs, so renames of the exact
quant are tolerated; a missing piece answers 503 with what is missing.
"""
import base64
import json
import os
import random
import re
import subprocess
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

COMFY_DIR = Path(os.environ.get("SOPHIA_COMFY_DIR", str(Path.home() / "repo/ComfyUI")))
COMFY_PORT = int(os.environ.get("SOPHIA_COMFY_PORT", "8188"))
EDIT_PORT = int(os.environ.get("SOPHIA_IMAGE_LOCAL_PORT", "8295"))
COMFY = f"http://127.0.0.1:{COMFY_PORT}"
MODELS = COMFY_DIR / "models"
STEPS = int(os.environ.get("SOPHIA_IMAGE_STEPS", "28"))
CFG = float(os.environ.get("SOPHIA_IMAGE_CFG", "3.5"))
SIZE = int(os.environ.get("SOPHIA_IMAGE_SIZE", "1024"))

_comfy_proc: subprocess.Popen | None = None


def find(pattern: str, subdir: str) -> Path | None:
    d = MODELS / subdir
    if not d.is_dir():
        return None
    hits = sorted(p for p in d.iterdir() if re.search(pattern, p.name, re.I))
    return hits[0] if hits else None


def locate() -> dict:
    return {
        "dit": find(r"qwen.*edit.*2511.*q4_k_s.*\.gguf$|qwen.*edit.*\.gguf$", "diffusion_models"),
        "clip": find(r"qwen2\.5-vl.*\.gguf$", "text_encoders"),
        "vae": find(r"qwen.*vae.*\.safetensors$|qwen_image.*\.safetensors$", "vae"),
    }


def comfy_up() -> bool:
    try:
        with urllib.request.urlopen(COMFY + "/system_stats", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def comfy_flags() -> list:
    """Pick ComfyUI's memory mode from what is free right now: a plain load
    needs the whole DiT on the GPU, --lowvram/--novram stream it instead so the
    editor fits in the headroom the engine leaves behind."""
    extra = os.environ.get("SOPHIA_COMFY_FLAGS", "").split()
    if extra:
        return extra
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        free_mib = float(out.stdout.splitlines()[0].strip())
    except Exception:
        return []
    if free_mib < 2500:
        return ["--novram"]
    if free_mib < 7000:
        return ["--lowvram"]
    return []


def comfy_start() -> bool:
    global _comfy_proc
    if comfy_up():
        return True
    _comfy_proc = subprocess.Popen(
        ["python3", "main.py", "--listen", "127.0.0.1", "--port", str(COMFY_PORT)] + comfy_flags(),
        cwd=COMFY_DIR,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.time() + 120
    while time.time() < deadline:
        if comfy_up():
            return True
        time.sleep(2)
    return False


def get(path: str) -> bytes:
    with urllib.request.urlopen(COMFY + path, timeout=60) as r:
        return r.read()


def edit(prompt: str) -> bytes:
    parts = locate()
    missing = [k for k, v in parts.items() if v is None]
    if missing:
        raise RuntimeError(f"local editor models missing: {', '.join(missing)}")
    if not comfy_start():
        raise RuntimeError("comfyui did not come up")
    wf = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": parts["dit"].name}},
        "2": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": parts["clip"].name, "type": "qwen_image"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": parts["vae"].name}},
        "4": {"class_type": "TextEncodeQwenImageEdit", "inputs": {"clip": ["2", 0], "prompt": prompt, "vae": ["3", 0]}},
        "5": {"class_type": "TextEncodeQwenImageEdit", "inputs": {"clip": ["2", 0], "prompt": "", "vae": ["3", 0]}},
        "6": {"class_type": "EmptyLatentImage", "inputs": {"width": SIZE, "height": SIZE, "batch_size": 1}},
        "7": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "positive": ["4", 0],
                "negative": ["5", 0],
                "latent_image": ["6", 0],
                "seed": random.randrange(1 << 30),
                "steps": STEPS,
                "cfg": CFG,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "sophia_edit"}},
    }
    req = urllib.request.Request(
        COMFY + "/prompt",
        data=json.dumps({"prompt": wf, "client_id": "sophia-image-editor"}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        pid = json.loads(r.read()).get("prompt_id")
    if not pid:
        raise RuntimeError("comfyui rejected the workflow")
    deadline = time.time() + 600
    hist = None
    while time.time() < deadline:
        with urllib.request.urlopen(COMFY + f"/history/{pid}", timeout=10) as r:
            h = json.loads(r.read())
        if pid in h:
            hist = h[pid]
            break
        time.sleep(2)
    if hist is None:
        raise RuntimeError("comfyui generation timed out")
    status = (hist.get("status") or {}).get("status_str")
    if status == "error":
        raise RuntimeError("comfyui workflow failed")
    imgs = ((hist.get("outputs") or {}).get("9") or {}).get("images") or []
    if not imgs:
        raise RuntimeError("comfyui produced no image")
    i0 = imgs[0]
    q = f"filename={i0['filename']}&subfolder={i0.get('subfolder', '')}&type={i0.get('type', 'output')}"
    data = get(f"/view?{q}")
    # Hand the VRAM back: weights stay cached in RAM, but the headroom the
    # engine (and the next job's gate check) needs is freed immediately.
    try:
        req = urllib.request.Request(
            COMFY + "/free",
            data=json.dumps({"unload_models": True, "free_memory": True}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            r.read()
    except Exception:
        pass
    return data


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # silence default access log
        pass

    def _send(self, code: int, body: bytes, ctype: str = "application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, b'{"ok":true}')
        else:
            self._send(404, b'{"error":"not found"}')

    def do_POST(self):
        if self.path != "/edit":
            self._send(404, b'{"error":"not found"}')
            return
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
            prompt = (body.get("prompt") or "").strip()
            if not prompt:
                raise ValueError("prompt required")
            img = edit(prompt)
            self._send(200, json.dumps({"image_b64": base64.b64encode(img).decode()}).encode())
        except Exception as e:  # noqa: BLE001 — surface as a clean 503/500
            code = 503 if any(k in str(e) for k in ("missing", "comfyui", "timed out")) else 500
            self._send(code, json.dumps({"error": str(e)}).encode())


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", EDIT_PORT), Handler).serve_forever()