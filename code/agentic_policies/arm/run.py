"""Run the showcase's agentic policy on this machine, with the site's code: robot arms at a table in MuJoCo."""

from __future__ import annotations

import asyncio
import sys
import threading
import time

from .session import Session, scenes


def run_arm(tasks, model: str = "mock", robot: str = "panda", scene: str = "cubes", skills: bool = False,
            viewer: bool = False, interactive: bool = False, policy: str = "agentic", log=print) -> list[dict]:
    """Run one or more tasks in one session, so skills saved in one task are tools in the next.
    model: mock, or any spec of agentic_policies.models (hf:, ollama:, openrouter:, openai:). skills: let the model
    save skills. interactive: type corrections and answers in the terminal. viewer: watch in MuJoCo's viewer, in
    real time. Returns the relations after each task."""
    tasks = [tasks] if isinstance(tasks, str) else list(tasks)
    return asyncio.run(_run(tasks, model, robot, scene, skills, viewer, interactive, policy, log))


async def _run(tasks, model, robot, scene, skills, viewer, interactive, policy, log):
    if scene not in scenes():
        raise ValueError(f"scene must be one of {list(scenes())}")
    if robot not in scenes()[scene]:
        raise ValueError(f"robot must be one of {scenes()[scene]} in the {scene} scene")
    view, clock = None, {}

    def emit(m: dict) -> None:
        kind = m.get("type")
        if kind == "log":
            log(f"{m['role']}: {m['text']}")
        elif kind == "stream_end" and m.get("text"):
            log(f"model: {m['text']}")
        elif kind == "ask":
            log(f"question: {m['question']}" + ("  (type an answer)" if interactive else ""))
        elif kind == "tools" and not clock.get("tools_shown"):
            clock["tools_shown"] = True
            log("tools: " + ", ".join(t["name"] for t in m["tools"]))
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
    session.memory["_use_skills"] = skills
    session.build(robot, scene)
    if viewer:
        import mujoco.viewer
        view = mujoco.viewer.launch_passive(session.world.h.model, session.world.h.data)
    if interactive:
        loop = asyncio.get_running_loop()

        def read():
            for line in sys.stdin:
                if line.strip():
                    loop.call_soon_threadsafe(session.receive, {"type": "say", "text": line.strip()})
        threading.Thread(target=read, daemon=True).start()
    results = []
    for i, task in enumerate(tasks):
        if i:
            session.build(robot, scene)       # a fresh table; the skills stay
            if view is not None:
                view.close()
                view = mujoco.viewer.launch_passive(session.world.h.model, session.world.h.data)
        session.receive({"type": "start", "policy": policy, "model": model, "task": task, "skills": skills})
        await session.task
        relations = sorted(session.world.relations())
        log("relations: " + ", ".join(relations))
        results.append({"task": task, "relations": relations, "skills": sorted(session.memory["skills"])})
    if view is not None:
        view.close()
    return results
