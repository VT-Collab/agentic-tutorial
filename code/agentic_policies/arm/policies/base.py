from __future__ import annotations

import base64

from dataclasses import dataclass, field
from pathlib import Path
from string import Template
from typing import Callable

from ..human import Human
from ..llm.client import LLM
from ..sim.robot_api import API_DOC, RobotAPI
from ..sim.sandbox import make_namespace, run_code, strip_fences
from ..sim.world import World

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"


def prompt(name: str, **kw) -> str:
    return Template((PROMPTS / f"{name}.md").read_text()).safe_substitute(**kw)


def describe(o: dict) -> str:
    """One line per thing in the scene, shared by every method's prompts."""
    line = f'- "{o["name"]}" ({o.get("kind", "object")}) at {o["position"]}, size {o["dimensions"]}, top_z {o["top_z"]}'
    if o.get("kind") == "articulated":
        line += f', handle {o["handle"]}, {o["joint"]}, open_fraction {o["open_fraction"]}'
    return line


@dataclass
class Context:
    world: World
    robot: RobotAPI
    human: Human
    llm: LLM
    emit: Callable[[dict], None]
    review_s: float | None = 5.0
    memory: dict = field(default_factory=dict)   # per-session, survives across tasks

    def log(self, role: str, text: str) -> None:
        self.emit({"type": "log", "role": role, "text": text})

    def status(self, state: str, detail: str = "") -> None:
        self.emit({"type": "status", "state": state, "detail": detail})

    def objects_text(self) -> str:
        lines = []
        for name in self.robot.objects():
            lines.append(describe(self.robot.get_object(name)))
        return "\n".join(lines)

    async def ask_llm(self, messages: list[dict]) -> str:
        self.status("thinking")
        if self.llm.vision:
            messages = self.with_scene_image(messages)
        sid = self.stream_start()
        reply = await self.llm.chat(messages, on_delta=lambda kind, text: self.emit(
            {"type": "stream", "id": sid, "kind": kind, "delta": text}))
        self.emit({"type": "stream_end", "id": sid, "text": reply})
        return reply

    def emit_memory(self, used: list[str] | None = None) -> None:
        """Send the memory panel its entries; `used` flashes the ones just retrieved."""
        from .. import memory as mem
        self.emit({"type": "memory", "entries": mem.view(self.memory)})
        if used:
            self.emit({"type": "memory_used", "ids": used})

    def stream_start(self) -> str:
        """Live bubble on the site; the final text arrives with stream_end (so non-streaming models still show)."""
        self.memory["_streams"] = self.memory.get("_streams", 0) + 1
        sid = f"s{self.memory['_streams']}"
        self.emit({"type": "stream_start", "id": sid})
        return sid

    def with_scene_image(self, messages: list[dict]) -> list[dict]:
        """Copy of messages with a picture of the scene added to the last user message.
        Only the newest request carries an image, so the history doesn't grow by an image per turn."""
        url = "data:image/png;base64," + base64.b64encode(self.world.render_png()).decode()
        self.emit({"type": "log", "role": "image", "text": "What the model sees", "image": url})
        out = [dict(m) for m in messages]
        last = max(i for i, m in enumerate(out) if m["role"] == "user")
        text = out[last]["content"]
        out[last]["content"] = [{"type": "text", "text": text},
                                {"type": "image_url", "image_url": {"url": url}}]
        return out

    def execute(self, code: str, ns: dict) -> tuple[str, str | None]:
        self.status("executing")
        self.log("code", code)
        out, err = run_code(code, ns)
        self.emit({"type": "relations", "items": sorted(self.world.relations())})
        if out.strip():
            self.log("stdout", out.rstrip())
        if err:
            self.log("error", err)
        return out, err

    def namespace(self) -> dict:
        return make_namespace(robot=self.robot)


class Policy:
    name = "base"
    label = "Base"
    blurb = ""
    differs: tuple[str, ...] = ()   # how this port differs from the original method, shown on the site
    uses_llm = True
    heavy = False    # runs a separate agent process; limited by MAX_AGENTIC

    def run(self, task: str, ctx: Context) -> None:
        raise NotImplementedError


__all__ = ["Context", "Policy", "prompt", "strip_fences", "API_DOC"]
