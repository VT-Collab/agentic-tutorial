"""One showcase session: the world, the saved skills, and episodes of the agentic policy.

The page (or arm/run.py) calls receive(msg) for everything it sends. An episode runs as an asyncio task, so
stops, corrections and answers keep arriving while the model thinks.
"""

from __future__ import annotations

import asyncio
import queue
import traceback

from .errors import Interrupted, Stopped
from .human import Human
from .llm.client import available_models, make_llm
from .policies import POLICIES
from .policies.agentic import announce, make_tools, skills_of
from .policies.base import Context
from .sim.embodiments import EMBODIMENTS
from .sim.robot_api import RobotAPI
from .sim.scenes import SCENES, embodiments_for
from .sim.world import World

try:
    import js as _js
except ImportError:       # plain Python (no browser)
    _js = None


def scenes() -> dict:
    """Scenes this build can show, with the robots offered in each."""
    return {name: embodiments_for(name) for name in SCENES}


class Session:
    def __init__(self, emit):
        self.emit = emit
        self.inbox: queue.Queue = queue.Queue()
        self.memory: dict = {"skills": {}, "_use_skills": False}    # long-term memory h_0: the saved skills
        self.world: World | None = None
        self.human: Human | None = None
        self.task: asyncio.Task | None = None
        self._stop = self._interrupt = False

    # --- page -> session ---------------------------------------------------------------------------
    def config(self) -> dict:
        return {
            "embodiments": [{"name": e.name, "label": e.label, "robots": sorted({r.dir for r in e.robots})}
                            for e in EMBODIMENTS.values()],
            "scenes": [{"name": k, "label": SCENES[k]["label"], "embodiments": embs} for k, embs in scenes().items()],
            "models": available_models(),
        }

    def receive(self, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "stop":
            self._stop = True
        elif kind == "interrupt":
            if self.running():        # one that arrives after the episode ended must not pause the next
                self._interrupt = True
        elif kind in ("say", "approve"):
            if self.running():
                self.inbox.put(msg)
            elif kind == "say" and self.human:
                self.human.notes.append(msg.get("text", ""))     # a correction while idle: keep it for the next task
        elif self._skills_message(msg):
            pass
        elif self.running():
            self.emit({"type": "log", "role": "system", "text": "Busy: stop the current episode first."})
        elif kind == "reset":
            notes = self.human.notes if self.human else []     # what the visitor said while idle is still for the next task
            self.build(msg.get("embodiment", "panda"), msg.get("scene", "cubes"))
            self.human.notes = notes
        elif kind == "start":
            self.task = asyncio.ensure_future(self.run_episode(msg))

    def running(self) -> bool:
        return self.task is not None and not self.task.done()

    def _skills_message(self, m: dict) -> bool:
        """Turn skill saving on or off, delete a skill, or forget them all; then show the tools again."""
        kind = m.get("type")
        if kind == "use_skills":
            self.memory["_use_skills"] = bool(m.get("value"))
        elif kind == "skill_delete":
            self.memory["skills"].pop(str(m.get("name", "")), None)
        elif kind == "forget":
            self.memory["skills"].clear()
        else:
            return False
        if not self.running():
            self.show_tools()
        return True

    def show_tools(self) -> None:
        if self.world is None:        # the world failed to build: there are no tools to show
            return
        ctx = self._context(None)
        announce(ctx, make_tools(ctx, ctx.namespace(), self.memory["_use_skills"]), self.memory["_use_skills"])

    def _context(self, llm) -> Context:
        return Context(world=self.world, robot=RobotAPI(self.world), human=self.human, llm=llm, emit=self.emit,
                       review_s=None, memory=self.memory)

    # --- world --------------------------------------------------------------------------------------
    def _clear_interrupt(self) -> None:
        self._interrupt = False
        if _js is not None and hasattr(_js, "clearInterrupt"):
            _js.clearInterrupt()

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
        self.human = Human(self.world, self.inbox, self.emit, side=self._skills_message)
        self.emit(self.world.scene_msg())
        self.show_tools()
        self.emit({"type": "status", "state": "idle"})

    # --- episodes -----------------------------------------------------------------------------------
    async def run_episode(self, msg: dict) -> None:
        world, emit = self.world, self.emit
        policy_cls = POLICIES.get(msg.get("policy") or "agentic")
        task = (msg.get("task") or "").strip()[:500]
        if policy_cls is None or not task:
            emit({"type": "log", "role": "system", "text": "Enter a task."})
            return
        if "skills" in msg:
            self.memory["_use_skills"] = bool(msg["skills"])
        llm = make_llm(msg.get("model"))
        self._stop = False
        self._clear_interrupt()
        ctx = self._context(llm)
        label = policy_cls.label + (f" with {llm.name}" if policy_cls.uses_llm else "")
        emit({"type": "episode", "task": task, "policy": policy_cls.name})
        ctx.log("system", f"{label}: {task}")
        try:
            await policy_cls().run(task, ctx)
            ctx.status("done")
        except Interrupted:
            world.hold()
            ctx.log("system", "Stopped.")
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
            self._stop = False
            self._clear_interrupt()


__all__ = ["Session", "scenes", "skills_of"]
