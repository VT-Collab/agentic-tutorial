"""One process per visitor: world + policy. Talks to the web process through queues/events."""

from __future__ import annotations

import json
import os
import queue
import resource
import time
import traceback

from . import memory as mem
from .errors import Interrupted, Stopped
from .human import Human
from .llm.bridge import Bridge
from .llm.client import make_llm
from .policies import POLICIES
from .policies.memo_agentic import cleanup_session
from .policies.base import Context
from .sim.embodiments import EMBODIMENTS
from .sim.robot_api import RobotAPI
from .sim.scenes import SCENES, embodiments_for
from .sim.world import World

MEM_LIMIT = 3 * 1024**3


AGENT_SLOTS = None    # shared across workers; set by worker_main


def worker_main(inbox, out, interrupt, stop, init: dict, agent_slots=None, replies=None) -> None:
    global AGENT_SLOTS
    AGENT_SLOTS = agent_slots
    try:
        # soft limit only, so the opencode child (whose runtime reserves lots of address space) can lift it
        resource.setrlimit(resource.RLIMIT_AS, (MEM_LIMIT, resource.RLIM_INFINITY))
    except (ValueError, OSError):
        pass
    emit = out.put
    bridge = Bridge(emit, replies, stop) if replies is not None else None

    def on_step():
        if stop.is_set():
            raise Stopped()
        if interrupt.is_set():
            interrupt.clear()
            raise Interrupted()

    memory: dict = {}
    world = human = None

    def memory_message(m: dict) -> bool:
        """Edits from the memory panel. Returns True if m was one."""
        kind = m.get("type")
        if kind == "memory_add":
            mem.add_note(memory, m.get("text", ""))
        elif kind == "memory_edit":
            mem.edit(memory, str(m.get("id", "")), m.get("text", ""))
        elif kind == "memory_delete":
            mem.edit(memory, str(m.get("id", "")), None)
        else:
            return False
        emit({"type": "memory", "entries": mem.view(memory)})
        return True

    def build(emb: str, scene: str):
        nonlocal world, human
        if world:
            world.close()
        emb = emb if emb in EMBODIMENTS else "panda"
        scene = scene if scene in SCENES else "cubes"
        if emb not in embodiments_for(scene):     # e.g. a fixed arm picked with the kitchen
            emb = embodiments_for(scene)[0]
        world = World(emb, scene, publish=emit, on_step=on_step, speed=float(init.get("speed", 1.0)))
        human = Human(world, inbox, emit, side=memory_message)
        emit(world.scene_msg())
        emit({"type": "memory", "entries": mem.view(memory)})
        emit({"type": "status", "state": "idle"})

    build(init.get("embodiment", "panda"), init.get("scene", "cubes"))
    while True:
        if human.deferred:
            msg = human.deferred.pop(0)
        else:
            try:
                msg = inbox.get(timeout=0.5)
            except queue.Empty:
                continue
        kind = msg.get("type")
        stop.clear()
        interrupt.clear()
        if kind == "close":
            break
        if kind == "reset":
            build(msg.get("embodiment", world.emb.name), msg.get("scene", world.scene_name))
        elif kind == "forget":
            cleanup_session(memory)
            memory.clear()
            emit({"type": "memory", "entries": []})
        elif memory_message(msg):
            pass
        elif kind == "start":
            run_episode(msg, world, human, memory, emit, bridge)
        elif kind == "say":       # a correction while idle: keep it for the next task
            human.notes.append(msg.get("text", ""))
    cleanup_session(memory)
    if world:
        world.close()


RUNS_DIR = os.environ.get("RUNS_DIR", os.path.join(os.path.dirname(os.path.dirname(__file__)), "runs"))
SESSION = time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"
SKIP = {"frame", "ghost", "stream", "stream_start", "llm_request", "llm_cancel"}   # bulky; replies are in stream_end


def episode_log(emit, task: str, policy: str, model: str, world: World):
    """Wrap emit so the episode is also written to runs/<session>/<time>-<policy>.jsonl (for debugging)."""
    try:
        os.makedirs(f"{RUNS_DIR}/{SESSION}", exist_ok=True)
        f = open(f"{RUNS_DIR}/{SESSION}/{time.strftime('%H%M%S')}-{policy}.jsonl", "a")
    except OSError:          # read-only deployments just don't log
        return emit
    t0 = time.monotonic()
    f.write(json.dumps({"t": 0, "type": "start", "task": task, "policy": policy, "model": model,
                        "embodiment": world.emb.name, "scene": world.scene_name}) + "\n")

    def logged(msg):
        if msg.get("type") not in SKIP:
            rec = {k: v for k, v in msg.items() if k != "image"}
            f.write(json.dumps({"t": round(time.monotonic() - t0, 2), **rec}, default=str) + "\n")
            f.flush()
        emit(msg)
    return logged


def run_episode(msg: dict, world: World, human: Human, memory: dict, emit, bridge=None) -> None:
    policy_cls = POLICIES.get(msg.get("policy", ""))
    task = (msg.get("task") or "").strip()[:500]
    if policy_cls is None or not task:
        emit({"type": "log", "role": "system", "text": "Pick a method and enter a task."})
        return
    llm = make_llm(msg.get("model"), bridge, vision=bool(msg.get("vision")), tools=bool(msg.get("tools")))
    model = llm.name
    review_s = msg.get("review_s", 5)
    base_emit = emit
    emit = episode_log(emit, task, policy_cls.name, model, world)
    human.emit = emit
    ctx = Context(world=world, robot=RobotAPI(world), human=human, llm=llm, emit=emit,
                  review_s=None if review_s in (None, 0) else float(review_s), memory=memory)
    label = f"{policy_cls.label}" + (f" with {model}" if policy_cls.uses_llm else "")
    emit({"type": "episode", "task": task, "policy": policy_cls.name})
    ctx.log("system", f"{label}: {task}")
    slot = AGENT_SLOTS if policy_cls.heavy and AGENT_SLOTS is not None else None
    if slot and not slot.acquire(timeout=0):
        ctx.log("system", f"{policy_cls.label} is busy with other visitors. Try another method or wait a minute.")
        ctx.status("idle")
        human.emit = base_emit
        return
    try:
        policy_cls().run(task, ctx)
        ctx.status("done")
    except Interrupted:
        world.hold()
        ctx.log("system", "Stopped. This method has no handler for interrupts here.")
        ctx.status("idle")
    except Stopped:
        world.hold()
        ctx.log("system", "Cancelled.")
        ctx.status("idle")
    except Exception as e:  # model/network errors should not kill the session
        world.hold()
        ctx.log("error", f"{type(e).__name__}: {e}")
        traceback.print_exc()
        ctx.status("error", str(e)[:200])
    finally:
        human.emit = base_emit
        if slot:
            slot.release()
