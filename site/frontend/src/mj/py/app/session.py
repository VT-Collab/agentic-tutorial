"""One visitor's showcase session in the browser: the world, memory, and episodes.

The page calls receive(msg) for everything it sends. An episode runs as an asyncio task, so stops,
corrections and approvals keep arriving while the model thinks. (Browser counterpart of the backend's
worker.py.)
"""

from __future__ import annotations

import asyncio
import queue
import traceback

from . import memory as mem
from .errors import Interrupted, Stopped
from .human import Human
from .llm.client import available_models, make_llm
from .policies import POLICIES
from .policies.base import Context
from .sim.embodiments import EMBODIMENTS
from .sim.robot_api import RobotAPI
from .sim.scenes import SCENES
from .sim.world import World

try:
    import js as _js
except ImportError:       # plain Python (no browser)
    _js = None


def scenes() -> dict:
    """Scenes this build can show, with the robots offered in each."""
    out = {}
    for name, spec in SCENES.items():
        if spec.get("kind", "tabletop") != "tabletop":
            continue           # the kitchen comes with the mobile robots
        out[name] = [e.name for e in EMBODIMENTS.values() if e.tabletop]
    return out


class Session:
    def __init__(self, emit):
        self.emit = emit
        self.inbox: queue.Queue = queue.Queue()
        self.memory: dict = {}
        self.world: World | None = None
        self.human: Human | None = None
        self.task: asyncio.Task | None = None
        self._stop = self._interrupt = False

    # --- page -> session ---------------------------------------------------------------------------
    def config(self) -> dict:
        return {
            "embodiments": [{"name": e.name, "label": e.label} for e in EMBODIMENTS.values()],
            "scenes": [{"name": k, "label": SCENES[k]["label"], "embodiments": embs} for k, embs in scenes().items()],
            "policies": [{"name": p.name, "label": p.label, "blurb": p.blurb, "uses_llm": p.uses_llm,
                          "differs": list(p.differs)} for p in POLICIES.values()],
            "models": available_models(),
        }

    def receive(self, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "stop":
            self._stop = True
        elif kind == "interrupt":
            self._interrupt = True
        elif kind in ("say", "approve"):
            if self.running():
                self.inbox.put(msg)
            elif kind == "say" and self.human:
                self.human.notes.append(msg.get("text", ""))     # a correction while idle: keep it for the next task
        elif self._memory_message(msg):
            pass
        elif self.running():
            self.emit({"type": "log", "role": "system", "text": "Busy: stop the current episode first."})
        elif kind == "reset":
            self.build(msg.get("embodiment", "panda"), msg.get("scene", "cubes"))
        elif kind == "forget":
            self.memory.clear()
            self.emit({"type": "memory", "entries": []})
        elif kind == "start":
            self.task = asyncio.ensure_future(self.run_episode(msg))

    def running(self) -> bool:
        return self.task is not None and not self.task.done()

    def _memory_message(self, m: dict) -> bool:
        kind = m.get("type")
        if kind == "memory_add":
            mem.add_note(self.memory, m.get("text", ""))
        elif kind == "memory_edit":
            mem.edit(self.memory, str(m.get("id", "")), m.get("text", ""))
        elif kind == "memory_delete":
            mem.edit(self.memory, str(m.get("id", "")), None)
        else:
            return False
        self.emit({"type": "memory", "entries": mem.view(self.memory)})
        return True

    # --- world --------------------------------------------------------------------------------------
    def _on_step(self) -> None:
        """Called every few physics steps. Messages can't arrive while model code runs, so the page's
        stop/interrupt buttons also set flags in shared memory (worker.js checkFlags)."""
        flags = int(_js.checkFlags()) if _js is not None and hasattr(_js, "checkFlags") else 0
        if self._stop or flags & 1:
            raise Stopped()
        if self._interrupt or flags & 2:
            self._interrupt = False
            raise Interrupted()

    def build(self, embodiment: str, scene: str) -> None:
        if scene not in scenes():
            scene = "cubes"
        if embodiment not in scenes()[scene]:
            embodiment = scenes()[scene][0]
        self.world = World(embodiment, scene, publish=self.emit, on_step=self._on_step)
        self.human = Human(self.world, self.inbox, self.emit, side=self._memory_message)
        self.emit(self.world.scene_msg())
        self.emit({"type": "memory", "entries": mem.view(self.memory)})
        self.emit({"type": "status", "state": "idle"})

    # --- episodes -----------------------------------------------------------------------------------
    async def run_episode(self, msg: dict) -> None:
        world, human, emit = self.world, self.human, self.emit
        policy_cls = POLICIES.get(msg.get("policy", ""))
        task = (msg.get("task") or "").strip()[:500]
        if policy_cls is None or not task:
            emit({"type": "log", "role": "system", "text": "Pick a method and enter a task."})
            return
        model = make_llm(msg.get("model")).name     # the page's own models plus OpenRouter and Ollama ones
        review_s = msg.get("review_s", 5)
        self._stop = self._interrupt = False
        ctx = Context(world=world, robot=RobotAPI(world), human=human, llm=make_llm(model), emit=emit,
                      review_s=None if review_s in (None, 0) else float(review_s), memory=self.memory)
        label = policy_cls.label + (f" with {model}" if policy_cls.uses_llm else "")
        emit({"type": "episode", "task": task, "policy": policy_cls.name})
        ctx.log("system", f"{label}: {task}")
        try:
            await policy_cls().run(task, ctx)
            ctx.status("done")
        except Interrupted:
            world.hold()
            ctx.log("system", "Stopped. This method has no handler for interrupts here.")
            ctx.status("idle")
        except Stopped:
            world.hold()
            ctx.log("system", "Cancelled.")
            ctx.status("idle")
        except Exception as e:     # model errors should not end the session
            world.hold()
            ctx.log("error", f"{type(e).__name__}: {e}")
            traceback.print_exc()
            ctx.status("error", str(e)[:200])
        finally:
            self._stop = self._interrupt = False
