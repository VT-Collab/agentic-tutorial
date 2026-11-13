"""One process per visitor: world + policy. Talks to the web process through queues/events."""

from __future__ import annotations

import queue
import resource
import traceback

from .errors import Interrupted, Stopped
from .human import Human
from .llm.client import available_models, make_llm
from .policies import POLICIES
from .policies.memo_agentic import cleanup_session
from .policies.base import Context
from .sim.embodiments import EMBODIMENTS
from .sim.robot_api import RobotAPI
from .sim.scenes import SCENES, embodiments_for
from .sim.world import World

MEM_LIMIT = 3 * 1024**3


def worker_main(inbox, out, interrupt, stop, init: dict) -> None:
    try:
        # soft limit only, so the opencode child (whose runtime reserves lots of address space) can lift it
        resource.setrlimit(resource.RLIMIT_AS, (MEM_LIMIT, resource.RLIM_INFINITY))
    except (ValueError, OSError):
        pass
    emit = out.put

    def on_step():
        if stop.is_set():
            raise Stopped()
        if interrupt.is_set():
            interrupt.clear()
            raise Interrupted()

    memory: dict = {}
    world = human = None

    def build(emb: str, scene: str):
        nonlocal world, human
        if world:
            world.close()
        emb = emb if emb in EMBODIMENTS else "panda"
        scene = scene if scene in SCENES else "cubes"
        if emb not in embodiments_for(scene):     # e.g. a fixed arm picked with the kitchen
            emb = embodiments_for(scene)[0]
        world = World(emb, scene, publish=emit, on_step=on_step, speed=float(init.get("speed", 1.0)))
        human = Human(world, inbox, emit)
        emit(world.scene_msg())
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
            emit({"type": "memory", "skillbook": []})
        elif kind == "start":
            run_episode(msg, world, human, memory, emit)
        elif kind == "say":       # a correction while idle: keep it for the next task
            human.notes.append(msg.get("text", ""))
    cleanup_session(memory)
    if world:
        world.close()


def run_episode(msg: dict, world: World, human: Human, memory: dict, emit) -> None:
    policy_cls = POLICIES.get(msg.get("policy", ""))
    task = (msg.get("task") or "").strip()[:500]
    if policy_cls is None or not task:
        emit({"type": "log", "role": "system", "text": "Pick a method and enter a task."})
        return
    model = msg.get("model") if msg.get("model") in available_models() else "mock"
    review_s = msg.get("review_s", 5)
    ctx = Context(world=world, robot=RobotAPI(world), human=human, llm=make_llm(model), emit=emit,
                  review_s=None if review_s in (None, 0) else float(review_s), memory=memory)
    label = f"{policy_cls.label}" + (f" with {model}" if policy_cls.uses_llm else "")
    emit({"type": "episode", "task": task, "policy": policy_cls.name})
    ctx.log("system", f"{label}: {task}")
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
