"""Run the showcase's methods on this machine, with the site's code: a Panda at a table in MuJoCo."""

from __future__ import annotations

import asyncio
import sys
import threading
import time

from .session import Session, scenes

METHODS = ("memo", "droc", "trajgen", "scripted")


def run_arm(task: str, method: str = "memo", model: str = "mock", scene: str = "cubes", review_s: float | None = None,
            viewer: bool = False, interactive: bool = False, log=print) -> dict:
    """One episode. model: mock, or any spec of agentic_policies.models (hf:, ollama:, openrouter:, openai:).
    interactive: type corrections in the terminal (an empty line approves). review_s: how long MEMO's reviews
    wait before silence approves (default 15 s when interactive, otherwise at once). viewer: watch in MuJoCo's
    viewer, in real time. Returns the final relations."""
    return asyncio.run(_run(task, method, model, scene, review_s, viewer, interactive, log))


async def _run(task, method, model, scene, review_s, viewer, interactive, log):
    if scene not in scenes():
        raise ValueError(f"scene must be one of {list(scenes())}")
    view, clock = None, {}

    def emit(m: dict) -> None:
        kind = m.get("type")
        if kind == "log":
            log(f"{m['role']}: {m['text']}")
        elif kind == "stream_end" and m.get("text"):
            log(f"model: {m['text']}")
        elif kind == "review":
            log(f"review: {m['subject']}" + ("  (Enter approves; or type a correction)" if interactive else ""))
        elif kind == "ask":
            log(f"question: {m['question']}")
        elif kind == "status" and m.get("state") in ("done", "error"):
            log(f"{m['state']}{': ' + m['detail'] if m.get('detail') else ''}")
        elif kind == "frame" and view is not None:
            now = time.monotonic()           # real time: the sim runs far faster
            clock.setdefault("start", (now, m["t"]))
            w0, t0 = clock["start"]
            if (ahead := w0 + m["t"] - t0 - now) > 0:
                time.sleep(ahead)
            view.sync()

    session = Session(emit)
    session.build("panda", scene)
    if viewer:
        import mujoco.viewer
        view = mujoco.viewer.launch_passive(session.world.h.model, session.world.h.data)
    if interactive:
        loop = asyncio.get_running_loop()

        def read():
            for line in sys.stdin:
                text = line.strip()
                loop.call_soon_threadsafe(session.receive, {"type": "say", "text": text} if text else {"type": "approve"})
        threading.Thread(target=read, daemon=True).start()
    session.receive({"type": "start", "policy": method, "model": model, "task": task,
                     "review_s": review_s if review_s is not None else (15 if interactive else 0.01)})
    await session.task
    relations = sorted(session.world.relations())
    log("relations: " + ", ".join(relations))
    if view is not None:
        view.close()
    return {"relations": relations}
