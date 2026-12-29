#!/usr/bin/env python3
"""sophia face server — MuseTalk talking-head sidecar for voice mode.

POST /speak  : WAV body -> lip-synced frames rendered at 25 fps
GET  /ws     : websocket; binary msg = [pts_ms u32le][seq u32le] + jpeg bytes
GET  /still  : idle frame (avatar base image)
POST /stop   : abort the current utterance (barge-in)
"""
import argparse
import glob
import io
import os
import pickle
import queue
import struct
import sys
import threading
import time

LT = os.path.expanduser("~/repo/LiveTalking")
os.chdir(LT)
sys.path.insert(0, LT)

import asyncio

import cv2
import numpy as np
import soundfile as sf
import torch
import torchaudio
from aiohttp import web

# NOTE: utils.image must import BEFORE the avatars.* modules: one of them puts
# avatars/musetalk/utils on sys.path, whose utils.py shadows this root
# utils/ namespace package.
from utils.image import read_imgs

from avatars.musetalk.myutil import get_image_blending
from avatars.musetalk.utils.utils import load_all_model
from avatars.musetalk.whisper.audio2feature import Audio2Feature
from avatars.musetalk.myutil import get_image_blending
from avatars.musetalk.whisper.audio2feature import Audio2Feature

FPS = 25
BATCH = 4
JPEG_Q = 82
# VRAM partition: this process may never take more than ~3.1 GB of the card,
# so the engine keeps its budget and spikes land somewhere safe.
VRAM_FRACTION = 0.18
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)


def mirror_index(size, index):
    turn, res = divmod(index, size)
    return res if turn % 2 == 0 else size - res - 1


def sorted_imgs(pattern):
    # numbered frames only: the builder also leaves the source image here
    paths = [p for p in glob.glob(pattern)
             if os.path.splitext(os.path.basename(p))[0].isdigit()]
    return sorted(paths, key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))


class Head:
    """MuseTalk v1.5 fp16 renderer for one avatar."""

    def __init__(self, avatar_id):
        # Build the unet straight to fp16: load_all_model() leaves it fp32 on
        # the GPU and the .half() transition peaks ~5.3 GiB, which OOMs next
        # to the engine. use_float16 halves before anything touches VRAM.
        from avatars.musetalk.models.unet import UNet, PositionalEncoding
        from avatars.musetalk.models.vae import VAE
        vae = VAE(model_path=os.path.join("models", "sd-vae"))
        unet = UNet(
            unet_config=os.path.join("models", "musetalkV15", "musetalk.json"),
            model_path=os.path.join("models", "musetalkV15", "unet.pth"),
            use_float16=True,
            # cpu first: unet.pth was saved on a gpu, so torch.load restores
            # its 3.2 GiB of fp32 weights straight to VRAM and holds them
            # through __init__; on cpu they die when it returns.
            device=torch.device("cpu"),
        )
        pe = PositionalEncoding(d_model=384)
        self.vae = vae
        self.vae.vae = vae.vae.half().to(DEVICE)
        self.timesteps = torch.tensor([0], device=DEVICE)
        self.pe = pe.half().to(DEVICE)
        self.unet = unet
        self.unet.model = unet.model.to(DEVICE)
        self.audio_processor = Audio2Feature(model_path="./models/whisper")
        p = f"data/avatars/{avatar_id}"
        self.latents = torch.load(f"{p}/latents.pt")
        with open(f"{p}/coords.pkl", "rb") as f:
            self.coords = pickle.load(f)
        with open(f"{p}/mask_coords.pkl", "rb") as f:
            self.mask_coords = pickle.load(f)
        self.frames = read_imgs(sorted_imgs(f"{p}/full_imgs/*.[jpJP][pnPN]*[gG]"))
        self.masks = read_imgs(sorted_imgs(f"{p}/mask/*.[jpJP][pnPN]*[gG]"))
        self.still_jpeg = cv2.imencode(
            ".jpg", self.frames[0], [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
        self.gen = 0
        self.batch = BATCH
        self.lock = threading.Lock()
        self._warmup()
        # hand the load-time fragmentation back to the driver; the call path
        # only needs the resident weights
        torch.cuda.empty_cache()

    def _warmup(self):
        with torch.no_grad():
            af = self.pe(torch.from_numpy(
                np.ones((BATCH, 50, 384), dtype=np.uint8))
                .to(device=DEVICE, dtype=self.unet.model.dtype))
            lat = torch.ones(BATCH, 8, 32, 32, device=DEVICE,
                             dtype=self.unet.model.dtype)
            pred = self.unet.model(lat, self.timesteps,
                                   encoder_hidden_states=af).sample
            self.vae.decode_latents(pred)
        torch.cuda.synchronize()
        # pay the whisper encoder's first-call cost here, not on a live sentence
        try:
            self.audio_processor.audio2feat(np.zeros(16000, dtype=np.float32))
        except Exception:
            pass

    def feats(self, wav16k):
        """Whisper features -> one 50x384 slice per output video frame."""
        f = self.audio_processor.audio2feat(wav16k)
        n = max(1, len(f) // 2)
        return [self.audio_processor.get_sliced_feature_sparse(f, i)[0]
                for i in range(n)]

    @torch.no_grad()
    def render(self, wav16k, gen):
        """Yield (pts_ms, jpeg) per video frame; aborts when gen bumps."""
        fl = self.feats(wav16k)
        t0 = time.time()
        for start in range(0, len(fl), self.batch):
            if gen != self.gen:
                return
            idxs = range(start, min(start + self.batch, len(fl)))
            audio = np.stack([fl[i] for i in idxs])
            lat = torch.cat([self.latents[mirror_index(len(self.latents), i)]
                             for i in idxs])
            af = self.pe(torch.from_numpy(audio).to(
                device=DEVICE, dtype=self.unet.model.dtype))
            lat = lat.to(device=DEVICE, dtype=self.unet.model.dtype)
            for attempt in range(3):
                try:
                    pred = self.unet.model(
                        lat, self.timesteps, encoder_hidden_states=af).sample
                    frames = self.vae.decode_latents(pred)
                    break
                except torch.cuda.OutOfMemoryError:
                    # shrink our slice and retry; never let the head take
                    # the whole card away from the engine
                    torch.cuda.empty_cache()
                    self.batch = max(1, self.batch // 2)
                    time.sleep(2.0)
            else:
                print("[face] render starved of VRAM, dropping utterance",
                      flush=True)
                return
            for k, i in enumerate(idxs):
                bbox = self.coords[mirror_index(len(self.coords), i)]
                x1, y1, x2, y2 = bbox
                face = cv2.resize(frames[k].astype(np.uint8), (x2 - x1, y2 - y1))
                out = get_image_blending(
                    self.frames[mirror_index(len(self.frames), i)],
                    face,
                    bbox,
                    self.masks[mirror_index(len(self.masks), i)],
                    self.mask_coords[mirror_index(len(self.mask_coords), i)])
                ok, buf = cv2.imencode(".jpg", out,
                                       [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
                yield int(round(i * 1000 / FPS)), buf.tobytes()
            slack = (t0 + (start + BATCH) / FPS) - time.time()
            if slack > 0:
                time.sleep(min(slack, 0.2))


def resample_16k(wav_bytes):
    data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        data = torchaudio.functional.resample(
            torch.from_numpy(data), sr, 16000).numpy()
    return data


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--avatar", default="sophia_test")
    ap.add_argument("--port", type=int, default=8300)
    args = ap.parse_args()

    head = Head(args.avatar)
    print(f"[face] ready avatar={args.avatar} port={args.port}", flush=True)

    clients = set()
    frame_q = queue.Queue()   # (gen, pts_ms, jpeg); pts -1 = utterance boundary
    utter_q = queue.Queue()   # wav bytes

    def renderer():
        while True:
            wav = utter_q.get()
            gen = head.gen
            frame_q.put((gen, -1, None))   # utterance boundary sentinel
            try:
                data = resample_16k(wav)
                for pts, jpeg in head.render(data, gen):
                    frame_q.put((gen, pts, jpeg))
            except Exception as e:
                print(f"[face] render error: {e}", flush=True)

    threading.Thread(target=renderer, daemon=True).start()

    async def ws_handler(req):
        ws = web.WebSocketResponse(max_msg_size=2**20)
        await ws.prepare(req)
        clients.add(ws)
        await ws.send_bytes(struct.pack("<II", 0xFFFFFFFF, 0) + head.still_jpeg)
        try:
            async for _ in ws:
                pass
        finally:
            clients.discard(ws)
        return ws

    async def pump():
        start = None
        while True:
            gen, pts, jpeg = await asyncio.to_thread(frame_q.get)
            if gen != head.gen:
                start = None
                continue
            if pts < 0:
                start = time.time()
                continue
            if start is None:
                start = time.time()
            delay = start + pts / 1000.0 - time.time()
            if delay > 0:
                await asyncio.sleep(delay)
            msg = struct.pack("<II", pts, 0) + jpeg
            dead = []
            for ws in list(clients):
                try:
                    await ws.send_bytes(msg)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                clients.discard(ws)

    async def speak(req):
        body = await req.read()
        if not body:
            return web.json_response({"error": "empty"}, status=400)
        print(f"[face] /speak {len(body)} B at {time.time():.3f}", flush=True)
        utter_q.put(body)
        return web.json_response({"ok": True, "bytes": len(body)})

    async def stop(req):
        with head.lock:
            head.gen += 1
        while not frame_q.empty():
            try:
                frame_q.get_nowait()
            except queue.Empty:
                break
        while not utter_q.empty():
            try:
                utter_q.get_nowait()
            except queue.Empty:
                break
        return web.json_response({"ok": True})

    async def still(req):
        return web.Response(body=head.still_jpeg, content_type="image/jpeg")

    app = web.Application()
    app.add_routes([
        web.get("/ws", ws_handler),
        web.post("/speak", speak),
        web.post("/stop", stop),
        web.get("/still", still),
    ])
    asyncio.ensure_future(pump())
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", args.port)
    await site.start()
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
