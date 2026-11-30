from __future__ import annotations

import asyncio
import multiprocessing as mp
import os
import queue
import time
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
import pybullet_data

from .llm.client import available_models
from .policies import PLANNED, POLICIES
from .sim.embodiments import EMBODIMENTS
from .sim.scenes import SCENES, embodiments_for
from .worker import worker_main

MAX_SESSIONS = int(os.environ.get("MAX_SESSIONS", "4"))
IDLE_TIMEOUT_S = float(os.environ.get("IDLE_TIMEOUT_S", "900"))
CTX = mp.get_context("spawn")

app = FastAPI(title="agentic policies playground")
app.mount("/assets/pybullet_data", StaticFiles(directory=pybullet_data.getDataPath()), name="pybullet_data")
app.mount("/assets/robots", StaticFiles(directory=Path(__file__).resolve().parent.parent / "assets" / "robots"), name="robots")
app.mount("/assets/objects", StaticFiles(directory=Path(__file__).resolve().parent.parent / "assets" / "objects"), name="objects")
slots = asyncio.Semaphore(MAX_SESSIONS)
# opencode runs take ~200 MB each on top of the worker
agent_slots = CTX.BoundedSemaphore(int(os.environ.get("MAX_AGENTIC", "2")))
waiting: list[WebSocket] = []


@app.get("/api/config")
def config():
    return {
        "embodiments": [{"name": e.name, "label": e.label} for e in EMBODIMENTS.values()],
        "scenes": [{"name": k, "label": SCENES[k]["label"], "embodiments": embodiments_for(k)} for k in SCENES],
        "policies": [{"name": p.name, "label": p.label, "blurb": p.blurb, "uses_llm": p.uses_llm,
                      "differs": list(p.differs)}
                     for p in POLICIES.values()]
                    + [{"name": k, "label": l, "blurb": b, "planned": True} for k, (l, b) in PLANNED.items()],
        "models": available_models(),
        "max_sessions": MAX_SESSIONS,
    }


@app.get("/api/health")
def health():
    return {"ok": True, "free_slots": slots._value, "waiting": len(waiting)}


async def _wait_for_slot(ws: WebSocket) -> None:
    waiting.append(ws)
    try:
        while True:
            try:
                await asyncio.wait_for(slots.acquire(), timeout=2.0)
                return
            except asyncio.TimeoutError:
                await ws.send_json({"type": "queue", "position": waiting.index(ws) + 1})
    finally:
        waiting.remove(ws)


@app.websocket("/ws")
async def session(ws: WebSocket):
    await ws.accept()
    params = dict(ws.query_params)
    await _wait_for_slot(ws)
    inbox, out, replies = CTX.Queue(), CTX.Queue(), CTX.Queue()     # replies: the page's model output
    interrupt, stop = CTX.Event(), CTX.Event()
    init = {"embodiment": params.get("embodiment", "panda"), "scene": params.get("scene", "cubes")}
    proc = CTX.Process(target=worker_main, args=(inbox, out, interrupt, stop, init, agent_slots, replies), daemon=True)
    proc.start()
    last_seen = time.monotonic()
    closed = asyncio.Event()

    async def pump():
        """Worker -> browser. Drops all but the newest frame when the socket falls behind."""
        while not closed.is_set():
            try:
                first = await asyncio.to_thread(out.get, True, 0.5)
            except queue.Empty:
                if not proc.is_alive():
                    await ws.send_json({"type": "status", "state": "error", "detail": "simulator stopped"})
                    return
                continue
            batch = [first]
            while True:
                try:
                    batch.append(out.get_nowait())
                except queue.Empty:
                    break
            frames = [m for m in batch if m.get("type") == "frame"]
            for m in batch:
                if m.get("type") != "frame":
                    await ws.send_json(m)
            if frames:
                await ws.send_json(frames[-1])

    async def watchdog():
        while not closed.is_set():
            await asyncio.sleep(10)
            if time.monotonic() - last_seen > IDLE_TIMEOUT_S:
                await ws.send_json({"type": "status", "state": "error", "detail": "closed after inactivity"})
                await ws.close()
                return

    tasks = [asyncio.create_task(pump()), asyncio.create_task(watchdog())]
    try:
        while True:
            msg = await ws.receive_json()
            last_seen = time.monotonic()
            kind = msg.get("type")
            if kind == "interrupt":
                interrupt.set()
            elif kind == "stop":
                stop.set()
            elif kind in ("start", "reset"):
                stop.set()          # cancel whatever is running; the worker clears it
                inbox.put(msg)
            elif kind in ("say", "approve", "forget", "memory_add", "memory_edit", "memory_delete"):
                inbox.put(msg)
            elif kind in ("llm_chunk", "llm_done", "llm_error"):
                replies.put(msg)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        closed.set()
        stop.set()
        inbox.put({"type": "close"})
        replies.put(None)
        for t in tasks:
            t.cancel()
        await asyncio.to_thread(proc.join, 3)
        if proc.is_alive():
            proc.kill()
        slots.release()
