(function(){"use strict";var H=`"""Agentic policies: an off-the-shelf model plus a harness (prompt, tools, runtime) that connects it to a robot.

    from agentic_policies import AgenticPolicy, make_model, tool_schema
    from agentic_policies.pusht import PushT          # the paper's running example (pip extra: pusht)
    from agentic_policies.arm import run_arm          # a MuJoCo Panda with MEMO, DROC, TrajGen (pip extra: arm)
"""

from .models import make_model
from .policy import AgenticPolicy, Episode
from .tools import tool_schema

__version__ = "0.1.0"
__all__ = ["AgenticPolicy", "Episode", "make_model", "tool_schema"]
`,Y=`"""A MuJoCo Panda at a table with MEMO, DROC, TrajGen and a scripted baseline: the site's showcase.
The same code runs in the browser (Pyodide, site/frontend/src/mj) and here (sim/host.py on mujoco)."""


def run_arm(*args, **kwargs):
    """See run.run_arm."""
    from .run import run_arm
    return run_arm(*args, **kwargs)
`,V="",X=`"""Robot tools for MEMO-agentic, served to opencode over MCP. Ported from nesy's ManipulationAgent.

The harness keeps what must be deterministic: checkpoints, human review, rollback, the
skillbook and its curator. The model decides when to look, rehearse, act, verify and finish.
"""

from __future__ import annotations

import base64
import glob
import os
import re

import numpy as np

from .. import memory
from ..errors import Interrupted
from ..policies.base import Context, describe, prompt
from ..sim.sandbox import run_code

WORKFLOW = """\\
You control a simulated {label} at a table by calling robot tools. The robot only moves when you \`execute\` Python against the robot API below.

## Workflow
1. Inspect: read the scene (objects, sizes, relations). Call \`get_scene\` again whenever you need fresh state{look}.
2. Plan: split the task into atomic subtasks such as \`PICK(red cube)\`, \`PLACE(red cube, blue cube)\`. Revise when the world surprises you.
3. For each subtask:
   a. \`begin_subtask("PLACE(red cube, blue cube)")\` checkpoints the world and returns relevant memory: past human corrections, lessons and reusable skills. Human corrections take priority over your own instincts.
   b. Write code. Adapt a retrieved skill with \`load_skill\` when one fits. Read poses with \`robot.get_object(name)\`; don't copy coordinates.
   c. Optionally \`simulate(code)\`: a dry run that reports what would happen, then rolls the world back.
   d. \`execute(code, expect=[...], confidence=p)\` runs it for real. State the relations you expect afterwards (\`holding(left, red cube)\`, \`on(red cube, blue cube)\`, \`inside(block, bowl)\`, optionally \`not ...\`). Check the report. If the effect didn't happen, fix it from the current state or \`reset_subtask\` and try differently.
   e. \`finish_subtask(summary, confidence=p)\` once verified. A human reviews it. On a correction the world rolls back to the start of the subtask and you get the correction; retry with it.
4. After surprises, errors or corrections, call \`reflect\` before retrying: name the belief that was wrong and what you will change.
5. If the instruction is ambiguous, \`ask_human\`. Call \`task_done\` when the whole task is complete.

Keep your text brief; let tool calls do the work.

{api}"""


def _schema(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required}


STR = {"type": "string"}
NUM = {"type": "number", "minimum": 0, "maximum": 1}
TOOLS = [
    ("start_task", "Start an episode. Returns the workflow, the robot API and the scene. Call this first.",
     _schema({"task": STR}, ["task"])),
    ("get_scene", "Objects (position, size, top_z), relations (on/inside/holding) and the robot's arms.", _schema({}, [])),
    ("look", "A camera image of the table, seen from the front.", _schema({}, [])),
    ("search_memory", "Search the skillbook (human corrections, lessons, skills) for a subtask description.",
     _schema({"query": STR}, ["query"])),
    ("load_skill", "Return the code of a stored skill by its id (from begin_subtask or search_memory).",
     _schema({"id": {"type": "integer"}}, ["id"])),
    ("begin_subtask", "Checkpoint the world for a subtask like 'PLACE(red cube, blue cube)'; returns relevant memory.",
     _schema({"subtask": STR}, ["subtask"])),
    ("simulate", "Dry-run code: report what it would do, then roll the world back.", _schema({"code": STR}, ["code"])),
    ("execute", "Run Python against the robot API. \`expect\`: relations you predict afterwards. \`confidence\`: P(success).",
     _schema({"code": STR, "expect": {"type": "array", "items": STR}, "confidence": NUM}, ["code"])),
    ("reset_subtask", "Roll the world back to the start of the current subtask.", _schema({}, [])),
    ("finish_subtask", "Ask the human to review the current subtask. \`confidence\`: P(they approve).",
     _schema({"summary": STR, "confidence": NUM}, ["summary"])),
    ("reflect", "Diagnose a surprise before retrying.",
     _schema({"what_happened": STR, "wrong_belief": STR, "lesson": STR}, ["what_happened", "wrong_belief", "lesson"])),
    ("ask_human", "Ask the human a question and wait for the answer.", _schema({"question": STR}, ["question"])),
    ("task_done", "End the episode when the whole task is complete.", _schema({"summary": STR}, ["summary"])),
]


class RobotTools:
    def __init__(self, ctx: Context, task: str | None, workspace: str | None = None):
        self.ctx, self.task, self.workspace = ctx, task, workspace
        self.skill_mtimes: dict[str, float] = {}
        self.ns = ctx.namespace()
        self.subtask: str | None = None
        self.checkpoint = None
        self.corrections: list[str] = []
        self.reflections: list[str] = []
        self.code_log: list[str] = []      # successful code since begin_subtask: becomes the skill
        self.done = False
        self.book = ctx.memory.setdefault("skillbook", [])

    def schemas(self) -> list[dict]:
        out = []
        for name, desc, schema in TOOLS:
            if name == "look" and not self.ctx.llm.vision:
                continue
            out.append({"name": name, "description": desc, "inputSchema": schema})
        return out

    # --- dispatch ----------------------------------------------------------------------
    def call(self, name: str, args: dict) -> tuple[str, list[bytes]]:
        """Returns (text, png images). Never raises for model mistakes."""
        fn = getattr(self, f"t_{name}", None)
        if fn is None:
            return f"ERROR: unknown tool {name}", []
        if name != "start_task" and self.task is None:
            return "ERROR: call start_task first.", []
        self.ctx.log("tool", f"{name}({_short(args)})")
        try:
            out = fn(**args)
        except TypeError as e:
            return f"ERROR: bad arguments: {e}", []
        text, images = out if isinstance(out, tuple) else (out, [])
        notes = self.ctx.human.take_notes()
        if notes:
            text += "\\n\\nThe human says: " + " ".join(notes)
        return text, images

    # --- tools -------------------------------------------------------------------------
    def t_start_task(self, task: str):
        self.task = task
        look = ", and \`look\` to see the table" if self.ctx.llm.vision else ""
        intro = WORKFLOW.format(label=self.ctx.world.emb.label, look=look, api=self.ctx.robot.doc())
        skills = self.load_skills()
        self.emit_relations()
        return f"{intro}\\n\\n---\\nTask: {task}\\n\\n{skills}\\n\\n{self.scene_text()}"

    def t_get_scene(self):
        self.emit_relations()
        return self.scene_text()

    def t_look(self):
        if not self.ctx.llm.vision:
            return "ERROR: this model has no image input."
        png = self.ctx.world.render_png()
        url = "data:image/png;base64," + base64.b64encode(png).decode()
        self.ctx.emit({"type": "log", "role": "image", "text": "What the model sees", "image": url})
        return "Front view of the table (the robot is at the back, +y is to the image's right).", [png]

    def t_search_memory(self, query: str):
        return self.memory_text(query, min_score=0.25) or "Nothing relevant in memory."

    def t_load_skill(self, id: int):
        if not 0 <= id < len(self.book) or self.book[id].get("kind") != "skill":
            return f"ERROR: no skill with id {id}."
        return f"Skill {id} ({self.book[id]['key']}):\\n\`\`\`python\\n{self.book[id]['code']}\\n\`\`\`\\nAdapt it to the current objects."

    def t_begin_subtask(self, subtask: str):
        if self.checkpoint is not None and self.subtask:
            self.ctx.log("system", f"'{self.subtask}' was not finished; starting '{subtask}'.")
        self.subtask, self.corrections, self.reflections, self.code_log = subtask, [], [], []
        self.checkpoint = self.ctx.world.checkpoint()
        self.ctx.status("subtask", subtask)
        self.ctx.emit({"type": "agent", "event": "subtask", "text": subtask})
        mem = self.memory_text(subtask)
        return f"Checkpoint saved for '{subtask}'.\\n" + (mem or "No relevant memory.")

    def t_simulate(self, code: str):
        w = self.ctx.world
        self.load_skills()
        ck = w.checkpoint()
        publish, speed = w.publish, w.speed
        # the site plays the rehearsal as a translucent ghost at 3x, then the world snaps back
        w.publish = lambda m: publish({**m, "type": "ghost"} if m.get("type") == "frame" else m)
        w.speed = 3.0
        publish({"type": "ghost_start"})
        before = self.positions()
        try:
            out, err = self.ctx.execute(code, dict(self.ns))
            report = self.report(before, out, err, [])
        finally:
            w.publish, w.speed = publish, speed
            w.restore(ck)
            publish({"type": "ghost_end"})
        return "SIMULATION (the world has been rolled back):\\n" + report

    def t_execute(self, code: str, expect: list[str] | None = None, confidence: float | None = None):
        self.load_skills()
        before = self.positions()
        try:
            out, err = self.ctx.execute(code, self.ns)
        except Interrupted:
            self.ctx.world.hold()
            fix = self.ctx.human.ask("Stopped. What should it do differently?") or "(no correction given)"
            self.corrections.append(fix)
            if self.checkpoint is not None:
                self.rollback()
            return (f"INTERRUPTED by the human. Correction: {fix}\\n"
                    + ("The world was rolled back to the start of the subtask." if self.checkpoint else ""))
        if not err:
            self.code_log.append(code)
        return self.report(before, out, err, expect or [], confidence)

    def t_reset_subtask(self):
        if self.checkpoint is None:
            return "ERROR: no subtask in progress; call begin_subtask."
        self.rollback()
        return "Rolled back to the start of the subtask.\\n" + self.scene_text()

    def t_finish_subtask(self, summary: str, confidence: float | None = None):
        if self.subtask is None:   # the model skipped begin_subtask: still review and remember, but no rollback
            self.subtask = summary.strip()[:60] or "subtask"
            self.ctx.log("system", "finish_subtask without begin_subtask: no checkpoint to roll back to.")
        self.ctx.log("policy", f"{self.subtask}: {summary}")
        fix = self.ctx.human.review(self.subtask, self.ctx.review_s)
        if fix is None:
            self.curate()
            done, self.subtask, self.checkpoint = self.subtask, None, None
            return f"Approved: {done}. Continue with the next subtask, or task_done."
        self.corrections.append(fix)
        if self.checkpoint is None:
            return f"CORRECTION from the human: {fix}\\nThere was no begin_subtask, so nothing was rolled back. Fix it from here."
        self.rollback()
        return f"CORRECTION from the human: {fix}\\nThe world was rolled back to the start of '{self.subtask}'. Retry with the correction."

    def t_reflect(self, what_happened: str, wrong_belief: str, lesson: str):
        self.reflections.append(lesson)
        self.ctx.log("reflect", f"{what_happened}\\nWrong belief: {wrong_belief}\\nLesson: {lesson}")
        return "Noted. The lesson is saved if a later attempt at this subtask is approved."

    def t_ask_human(self, question: str):
        return "The human answered: " + (self.ctx.human.ask(question) or "(no answer)")

    def t_task_done(self, summary: str):
        self.done = True
        self.ctx.log("policy", f"Task done: {summary}")
        return "Episode closed. Stop calling robot tools and give a one-line summary."

    # --- harness pieces ----------------------------------------------------------------
    def load_skills(self) -> str:
        """Define every workspace skills/*.py in the execute namespace (again if it changed)."""
        if not self.workspace:
            return ""
        lines = []
        for path in sorted(glob.glob(os.path.join(self.workspace, "skills", "*.py"))):
            name = os.path.basename(path)
            mtime = os.path.getmtime(path)
            if self.skill_mtimes.get(path) != mtime:
                code = open(path).read()
                _, err = run_code(code, self.ns)
                self.skill_mtimes[path] = mtime
                if err:
                    lines.append(f"- skills/{name}: ERROR loading: {err.splitlines()[-1]}")
                    continue
                self.ctx.log("tool", f"loaded skills/{name}")
            doc = re.findall(r'^def (\\w+)\\(.*?\\):\\s*\\n\\s*"""(.*?)(?:"""|\\n)', open(path).read(), flags=re.M)
            fns = ", ".join(f"{f}(): {d.strip()}" if d.strip() else f"{f}()" for f, d in doc)
            lines.append(f"- skills/{name}: {fns or '(no functions)'}")
        return ("Your skills (already loaded, call them in execute):\\n" + "\\n".join(lines)) if lines \\
            else "Your skills: none yet (skills/ is empty)."

    def rollback(self) -> None:
        self.ctx.world.restore(self.checkpoint)
        self.code_log = []
        self.ctx.emit({"type": "agent", "event": "rollback", "text": self.subtask or ""})
        self.emit_relations()

    def emit_relations(self) -> None:
        self.ctx.emit({"type": "relations", "items": sorted(self.relations())})

    def curate(self):
        """MEMO phases 3/4: approved code becomes a skill; corrections become feedback via the curator model."""
        code = "\\n\\n".join(self.code_log)
        if code:      # one skill per subtask: a newer approved version replaces the old one
            self.book[:] = [e for e in self.book if not (e.get("kind") == "skill" and e.get("key") == self.subtask)]
            self.book.append({"kind": "skill", "key": self.subtask, "value": f"skill for {self.subtask}", "code": code})
        if self.corrections:
            content = prompt("memo_curate", task=self.subtask, code=code) + "".join(
                f"\\nCORRECTION: {c}" for c in self.corrections)
            lesson = self.ctx.llm.chat([{"role": "user", "content": content}]).strip()
            if lesson and lesson.upper() != "NONE":
                self.book.append({"kind": "feedback", "key": self.subtask, "value": lesson})
                self.ctx.log("memory", f"Saved: {lesson}")
        for r in self.reflections:     # self-reflections count only once a later attempt is approved
            self.book.append({"kind": "lesson", "key": self.subtask, "value": r})
        self.ctx.emit_memory()

    def memory_text(self, query: str, min_score: float = 0.5) -> str:
        hits = memory.notes(self.ctx.memory) + memory.retrieve(self.book, query, k=4, min_score=min_score)
        if hits:
            self.ctx.emit_memory(used=memory.ids_of(self.ctx.memory, hits))
        lines = []
        for e in hits:
            i = self.book.index(e)
            kind = e.get("kind", "feedback")
            if kind == "skill":
                lines.append(f"- [skill id={i}] {e['key']} (load_skill({i}) for the code)")
            else:
                lines.append(f"- [{'from a person' if kind == 'note' else kind}] {e['value']}")
        return "Memory:\\n" + "\\n".join(lines) if lines else ""

    def positions(self) -> dict:
        return {n: self.ctx.robot.get_object(n)["position"] for n in self.ctx.robot.objects()}

    def relations(self) -> set[str]:
        return self.ctx.world.relations()

    def scene_text(self) -> str:
        r = self.ctx.robot
        lines = ["Objects:"]
        for n in r.objects():
            lines.append(describe(r.get_object(n)))
        rels = sorted(self.relations())
        lines.append("Relations: " + (", ".join(rels) if rels else "none"))
        st = r.get_state()
        arms = ", ".join(f"{k} (tool at {v['tcp_position']}, holding {v['holding']})" for k, v in st["arms"].items())
        lines.append(f"Arms: {arms}; gripper: {st['gripper']}" + (f"; base at {st['base']} (mobile)" if st.get("mobile") else ""))
        return "\\n".join(lines)

    def report(self, before: dict, out: str, err: str | None, expect: list[str], confidence=None) -> str:
        parts = []
        if out.strip():
            parts.append("Output:\\n" + out.strip()[-2000:])
        if err:
            parts.append("Error:\\n" + err)
        moved = [f"{n}: {before[n]} -> {p}" for n, p in self.positions().items()
                 if n in before and np.linalg.norm(np.subtract(p, before[n])) > 0.01]
        parts.append("Moved: " + ("; ".join(moved) if moved else "nothing"))
        rels = self.relations()
        parts.append("Relations now: " + (", ".join(sorted(rels)) if rels else "none"))
        self.emit_relations()
        if expect:
            checks, items = [], []
            for e in expect:
                neg = e.strip().lower().startswith("not ")
                rel = _norm(e.strip()[4:] if neg else e)
                ok = (rel in {_norm(x) for x in rels}) != neg
                checks.append(f"{'met' if ok else 'NOT MET'}: {e}")
                items.append({"rel": e, "ok": ok})
            parts.append("Expectations:\\n" + "\\n".join(checks))
            named = [n for n in self.ctx.robot.objects() if any(n in e.lower() for e in expect)]
            self.ctx.emit({"type": "checks", "items": items, "confidence": confidence})
            self.ctx.emit({"type": "highlight", "objects": named})
        return "\\n".join(parts)


def _norm(rel: str) -> str:
    return re.sub(r"\\s+", " ", rel.lower().replace("( ", "(").replace(" )", ")")).replace(", ", ",").strip()


def _short(args: dict) -> str:
    s = ", ".join(f"{k}={v!r}" for k, v in args.items() if k != "code")
    return s[:200] + ("..." if len(s) > 200 else "")
`,Q=`# Franka Emika Panda Description (MJCF)

> [!IMPORTANT]
> Requires MuJoCo 2.3.3 or later.

## Changelog

See [CHANGELOG.md](./CHANGELOG.md) for a full history of changes.

## Overview

This package contains a simplified robot description (MJCF) of the [Franka Emika
Panda](https://www.franka.de/) developed by [Franka
Emika](https://www.franka.de/company). It is derived from the [publicly
available URDF
description](https://github.com/frankaemika/franka_ros/tree/develop/franka_description).

<p float="left">
  <img src="panda.png" width="400">
</p>

## URDF → MJCF derivation steps

1. Converted the DAE [mesh
   files](https://github.com/frankaemika/franka_ros/tree/develop/franka_description/meshes/visual)
   to OBJ format using [Blender](https://www.blender.org/).
2. Processed \`.obj\` files with [\`obj2mjcf\`](https://github.com/kevinzakka/obj2mjcf).
3. Eliminated the perfectly flat \`link0_6\` from the resulting submeshes created for \`link0\`.
4. Created a convex decomposition of the STL collision [mesh
   file](https://github.com/frankaemika/franka_ros/tree/develop/franka_description/meshes/collision)
   for \`link5\` using [V-HACD](https://github.com/kmammou/v-hacd).
5. Added \`<mujoco> <compiler discardvisual="false"/> </mujoco>\` to the
   [URDF](https://github.com/frankaemika/franka_ros/tree/develop/franka_description/robots)'s
   \`<robot>\` clause in order to preserve visual geometries.
6. Loaded the URDF into MuJoCo and saved a corresponding MJCF.
7. Matched inertial parameters with [inertial.yaml](
   https://github.com/frankaemika/franka_ros/blob/develop/franka_description/robots/common/inertial.yaml).
8. Added a tracking light to the base.
9. Manually edited the MJCF to extract common properties into the \`<default>\` section.
10. Added \`<exclude>\` clauses to prevent collisions between \`link7\` and \`link8\`.
11. Manually designed collision geoms for the fingertips.
12. Added position-controlled actuators for the arm.
13. Added an equality constraint so that the left finger mimics the position of the right finger.
14. Added a tendon to split the force equally between both fingers and a
    position actuator acting on this tendon.
15. Added \`scene.xml\` which includes the robot, with a textured groundplane, skybox, and haze.

### MJX

A version of the Franka Emika Panda environment was created for MJX. Steps:

1. Added \`mjx_panda.xml\`, forked from \`panda.xml\`.
2. Added \`mjx_scene.xml\` and \`mjx_single_cube.xml\`, forked from \`scene.xml\`.
3. Gripper collision geometries were modified to contain less geoms. A capsule collision geom was added to the hand.
4. Solver parameters were tuned for performance.
5. Actuator \`kp\` and \`kv\` were reduced for more stable simulation.
6. Added a \`site\` to the gripper.
7. Removed tendon and added position actuator for the gripper. Changed gripper \`ctrlrange\`.

## License

This model is released under an [Apache-2.0 License](LICENSE).
`,Z=`class Interrupted(Exception):
    """The visitor pressed stop-and-correct."""


class Stopped(Exception):
    """The episode was cancelled (reset, new task, or disconnect)."""
`,ee=`"""The visitor, as seen from inside the worker. Waiting is async: the page keeps delivering messages meanwhile."""

from __future__ import annotations

import asyncio
import queue
import time
from typing import Callable

from .sim.world import World


class Human:
    def __init__(self, world: World, inbox, emit: Callable[[dict], None], side: Callable[[dict], bool] | None = None):
        self.world, self.inbox, self.emit = world, inbox, emit
        self.side = side or (lambda m: False)   # e.g. memory edits, applied at once even mid-episode
        self.notes: list[str] = []      # free text sent while the robot was busy
        self.deferred: list[dict] = []  # non-human commands that arrived mid-episode

    def _drain(self) -> list[dict]:
        msgs = []
        while True:
            try:
                m = self.inbox.get_nowait()
            except queue.Empty:
                return msgs
            if self.side(m):
                continue
            if m.get("type") in ("say", "approve"):
                msgs.append(m)
            else:
                self.deferred.append(m)

    def take_notes(self) -> list[str]:
        for m in self._drain():
            if m.get("type") == "say" and m.get("text", "").strip():
                self.notes.append(m["text"].strip())
        notes, self.notes = self.notes, []
        for n in notes:
            self.emit({"type": "log", "role": "human", "text": n})
        return notes

    async def _wait(self, timeout_s: float | None) -> dict | None:
        """Keep the sim running in real time (things settle, frames stream) until the visitor answers."""
        end = None if timeout_s is None else time.monotonic() + timeout_s
        while end is None or time.monotonic() < end:
            for m in self._drain():
                if m.get("type") in ("say", "approve"):
                    return m
            self.world.idle(0.1)
            await asyncio.sleep(0.1)
        return None

    async def review(self, subject: str, timeout_s: float | None) -> str | None:
        """None = approved (explicitly or by silence); otherwise the correction text."""
        notes = self.take_notes()
        if notes:
            return " ".join(notes)
        self.emit({"type": "review", "subject": subject, "timeout_s": timeout_s})
        m = await self._wait(timeout_s)
        self.emit({"type": "review_end"})
        if m is None or m["type"] == "approve" or not m.get("text", "").strip():
            self.emit({"type": "log", "role": "human", "text": "(approved)"})
            return None
        self.emit({"type": "log", "role": "human", "text": m["text"]})
        return m["text"].strip()

    async def ask(self, question: str, timeout_s: float | None = 300) -> str:
        notes = self.take_notes()
        if notes:
            return " ".join(notes)
        self.emit({"type": "ask", "question": question})
        m = await self._wait(timeout_s)
        self.emit({"type": "review_end"})
        text = (m or {}).get("text", "").strip()
        self.emit({"type": "log", "role": "human", "text": text or "(no answer)"})
        return text
`,ne="",te=`"""Model clients for the browser showcase: models on the page, and a mock for tests and offline use."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys

from ..sim.tasks import mentions, pick_place_pairs

# reasoning models think before answering; DeepSeek often uses ~6k tokens of thinking on code prompts
MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "16000"))


class LLM:
    name = "base"
    vision = False     # True: policies attach a picture of the scene to each request

    async def chat(self, messages: list[dict], on_delta=None, **kw) -> str:
        raise NotImplementedError


class BrowserLLM(LLM):
    """A model the page runs (see src/tutorial/models.js): on this GPU or CPU, on OpenRouter with the visitor's
    key ("openrouter:<id>"), or on their local Ollama ("ollama:<name>")."""

    def __init__(self, name: str, max_tokens: int | None = None, temperature: float = 0.2):
        remote = name.startswith(("openrouter:", "ollama:"))      # reasoning models need room to think
        self.name, self.temperature = name, temperature
        self.max_tokens = max_tokens or (MAX_TOKENS if remote else 1500)

    async def chat(self, messages, on_delta=None, **kw):
        import js
        body = json.dumps({"model": self.name, "messages": messages, "enable_thinking": False,
                           "max_tokens": kw.get("max_tokens", self.max_tokens),
                           "temperature": kw.get("temperature", self.temperature), "top_p": 0.95, "top_k": 20,
                           "context": 8192})       # showcase prompts (robot API, memory, code) need more than 4096
        text = str(await js.llm(body))
        if on_delta:
            on_delta("text", text)
        return text


class MockLLM(LLM):
    """No model needed. Understands 'put A on B' tasks and object names in corrections.

    Policies tag their prompts with a line \`MODE: <decompose|code|curate|classify>\` so the mock
    knows what shape of answer to give. Real models ignore the tag.
    """

    name = "mock"

    def __init__(self, delay: float = 0.0):
        self.delay = delay

    async def chat(self, messages, on_delta=None, **kw):
        await asyncio.sleep(self.delay)
        text = "\\n".join(_text(m.get("content")) for m in messages)
        mode = re.findall(r"MODE: (\\w+)", text)
        mode = mode[-1] if mode else "code"
        objects = list(dict.fromkeys(re.findall(r'^- "([^"]+)"', text, flags=re.M)))   # tables repeat across turns
        task = (re.findall(r"^TASK: (.+)$", text, flags=re.M) or [""])[-1]
        corrections = re.findall(r"^(?:CORRECTION|Human feedback): (.+)$", text, flags=re.M)
        # MEMO's retrieved feedback block counts as corrections too
        for block in re.findall(r"past experience as feedback:\\n((?:- .+\\n?)+)", text):
            corrections += re.findall(r"^- (.+)$", block, flags=re.M)
        pairs = pick_place_pairs(task, objects)
        for c in corrections:   # "no, the green one" retargets the last placement
            named = mentions(c, objects)
            if pairs and named:
                obj, _ = pairs[-1]
                tgt = next((n for n in named if n != obj), None)
                if tgt:
                    pairs[-1] = (obj, tgt)
        if mode == "droc_plan":
            return "\\n".join(f"{k + 1}. put the {a} on the {b}" for k, (a, b) in enumerate(pairs)) or f"1. {task}"
        if mode == "droc_context":
            return "a"
        if mode == "droc_classify":     # a different target changes the plan; anything else is about the motion
            c = corrections[-1].lower() if corrections else ""
            return "high" if re.search(r"\\b(instead|put it|place it|on the|in the|into the)\\b", c) else "low"
        if mode == "droc_retrieve":
            return json.dumps(list(range(1, text.count("\\n") + 1))[:3])
        if mode == "droc_extract":
            lesson = corrections[-1] if corrections else ""
            human = re.findall(r"human: (.+)$", text, flags=re.M)
            lesson = lesson or next((h for h in reversed(human) if h != "accepted"), "")
            return "Reasoning: the human's preference should carry over.\\n" + json.dumps(
                {"task_knowledge": [f"For '{task}': {lesson}"] if lesson else [], "variables": {}, "code": "", "object_state": {}})
        if mode == "trajgen":
            return _mock_trajgen(text, corrections)
        if mode == "next":      # MEMO phase 1: next PLACE(a, b) not yet done
            goal = (re.findall(r'\\*\\*User Task:\\*\\* "(.+)"', text) or [task])[-1]
            done = text.split("accomplished the following subtasks:")[-1].split("###")[0]
            for a, b in pick_place_pairs(goal, objects):
                if f"PLACE({a}," not in done:
                    return f"PLACE({a}, {b})"
            return "DONE()"
        if mode == "feedback_json":
            said = re.findall(r"^CORRECTION: (.+)$", text, flags=re.M)
            return json.dumps({task: said[-1]} if said else {})
        if mode == "template":
            return "def place(obj, target):\\n    transfer(obj, target)"
        if mode == "decompose":
            return json.dumps([f"put the {a} on the {b}" for a, b in pairs] or [task])
        if mode == "curate":
            if not corrections:
                return "NONE"
            return f"When asked to '{task}', remember: {corrections[-1]}"
        if mode == "classify":
            return json.dumps({"level": "plan", "lesson": corrections[-1] if corrections else ""})
        if mode == "done":
            return "DONE"
        opens = [n for n in mentions(task, objects) if re.search(r"\\bopen\\b", task.lower())]
        if opens and not pairs:
            return "\`\`\`python\\n" + MOCK_HELPERS + "\\n" + "\\n".join(f"open_unit({n!r})" for n in opens) + "\\n\`\`\`"
        if not pairs:
            return "\`\`\`python\\nprint('I could not tell which objects to move. Objects:', robot.objects())\\n\`\`\`"
        lines = [MOCK_HELPERS]
        for a, b in pairs:
            lines += [f"transfer({a!r}, {b!r})", f"print('placed {a} on {b}')"]
        return "\`\`\`python\\n" + "\\n".join(lines) + "\\n\`\`\`"


def _mock_trajgen(text: str, corrections: list[str]) -> str:
    """TrajGen as a capable model would play it: detect first, then waypoint code from the detections."""
    task = (re.findall(r'The user command is "(.+)"', text) or [""])[-1]
    found = re.findall(r"Detected object '([^']+)' at position \\[([^\\]]+)\\].*?dimensions \\[([^\\]]+)\\]", text)
    if not found:
        names = re.findall(r"\\bthe ([a-z]+ [a-z]+)", task.lower())
        return "\`\`\`python\\n" + "\\n".join(f"detect_object({n!r})" for n in names) + "\\n\`\`\`"
    objs = {n: ([float(v) for v in p.split(",")], [float(v) for v in d.split(",")]) for n, p, d in found}
    pairs = pick_place_pairs(task, list(objs))
    for c in corrections:
        named = [n for n in mentions(c, list(objs))]
        if pairs and named:
            a = pairs[-1][0]
            b = next((n for n in named if n != a), None)
            if b:
                pairs[-1] = (a, b)
    multi = 'arm="left"' in text
    suction = "suction cup" in text
    lines = [
        "def line(a, b, n=100):",
        '    """Straight path from pose a to pose b, each [x, y, z, rotation], with n points."""',
        "    return [[a[i] + (b[i] - a[i]) * k / (n - 1) for i in range(4)] for k in range(n)]",
        "",
        "def move(src, dst, arm):",
        '    """Pick the object centered at src (top at src_top) and put it with its center at dst."""',
        "    (x, y, z, top), (tx, ty, tz) = src, dst",
        "    grasp = top if SUCTION else z",
        "    hover, above = [x, y, z + 0.1, 0.0], [tx, ty, tz + 0.08, 0.0]",
        "    lift = tz + (top - z if SUCTION else 0.0)",
        "    execute_trajectory(line(hover, hover, 30), **arm)",
        "    open_gripper(**arm)",
        "    execute_trajectory(line(hover, [x, y, grasp, 0.0]), **arm)",
        "    close_gripper(**arm)",
        "    execute_trajectory(line([x, y, grasp, 0.0], hover), **arm)",
        "    execute_trajectory(line(hover, [tx, ty, lift + 0.08, 0.0]), **arm)",
        "    execute_trajectory(line([tx, ty, lift + 0.08, 0.0], [tx, ty, lift, 0.0]), **arm)",
        "    open_gripper(**arm)",
        "    execute_trajectory(line([tx, ty, lift, 0.0], [tx, ty, lift + 0.08, 0.0], 50), **arm)",
        "",
        f"SUCTION = {suction}",
    ]
    for a, b in pairs:
        (pa, da), (pb, db) = objs[a], objs[b]
        container = "bowl" in b or "box" in b
        tz = (pb[2] + 0.02 if container else pb[2] + db[2] / 2 + 0.01) + da[2] / 2
        src = [pa[0], pa[1], pa[2], round(pa[2] + da[2] / 2, 3)]
        dst = [pb[0], pb[1], round(tz, 3)]
        if not multi:
            lines.append(f"move({src}, {dst}, {{}})")
        else:
            arm_a, arm_b = ("left" if pa[1] >= 0 else "right"), ("left" if pb[1] >= 0 else "right")
            if arm_a == arm_b:
                lines.append(f"move({src}, {dst}, {{'arm': {arm_a!r}}})")
            else:   # hand over at mid-table
                mid = [round((pa[0] + pb[0]) / 2, 3), 0.0]
                mz = round(da[2] / 2 + 0.005, 3)
                lines.append(f"move({src}, [{mid[0]}, 0.0, {mz}], {{'arm': {arm_a!r}}})")
                lines.append(f"move([{mid[0]}, 0.0, {round(da[2] / 2, 3)}, {round(da[2], 3)}], {dst}, {{'arm': {arm_b!r}}})")
        lines.append(f"print('moved {a} onto {b}')")
    lines.append("task_completed()")
    return "Plan: hover, descend, grasp, lift, carry, lower, release.\\n\`\`\`python\\n" + "\\n".join(lines) + "\\n\`\`\`"


# what a capable model writes for "put A on B" on any robot (one arm, or a relay between two)
MOCK_HELPERS = """\\
def move(name, target, arm):
    if robot.get_state()['mobile']:
        robot.go_to(name)
    o = robot.get_object(name)
    x, y, z = o['grasp_point']
    robot.move_to([x, y, z + 0.1], arm=arm)
    robot.open_gripper(arm=arm); robot.top_grasp(o['grasp_yaw'], arm=arm)
    suction = robot.get_state(arm)['gripper'] == 'suction'
    robot.move_to([x, y, o['top_z'] if suction else z], arm=arm)
    if not robot.close_gripper(arm=arm):
        return False
    robot.move_to([x, y, z + 0.1], arm=arm)
    if isinstance(target, str):
        if robot.get_state()['mobile']:
            robot.go_to(target)
        t = robot.get_object(target)
        tx, ty, _ = t['position']
        base = t['position'][2] + 0.02 if t['container'] else t['top_z'] + 0.01
    else:
        tx, ty, base = target[0], target[1], target[2] + 0.005
    place = base + o['dimensions'][2] / 2 + (o['dimensions'][2] / 2 if suction else 0)
    robot.move_to([tx, ty, place + 0.08], arm=arm); robot.move_to([tx, ty, place], arm=arm)
    robot.open_gripper(arm=arm); robot.move_to([tx, ty, place + 0.08], arm=arm)
    return True

def open_unit(name, fraction=None):
    # grab the handle; pull a drawer out along front_normal or swing a door around its hinge
    if robot.get_state()['mobile']:
        robot.go_to(name)
    o = robot.get_object(name)
    h, n = np.array(o['handle']), np.array(o['front_normal'])
    arm = robot.best_arm([o['handle']])
    yaw0 = math.atan2(-n[1], -n[0])
    robot.open_gripper(arm=arm)
    robot.move_to(list(h + n * 0.15), arm=arm); robot.side_grasp(yaw0, arm=arm)
    robot.move_to(list(h + n * 0.15), arm=arm); robot.move_to(list(h), arm=arm)
    if robot.close_gripper(arm=arm) != name:
        return False
    fraction = fraction or (0.8 if o['joint'] == 'prismatic' else 0.6)
    q = o['open_limit'] * fraction
    if o['joint'] == 'prismatic':
        steps = [(h + n * abs(q) * k / 4, n) for k in range(1, 5)]
    else:
        c, axis = np.array(o['hinge']), np.array(o['axis']) / np.linalg.norm(o['axis'])
        rot = lambda v, a: v * math.cos(a) + np.cross(axis, v) * math.sin(a) + axis * np.dot(axis, v) * (1 - math.cos(a))
        steps = [(c + rot(h - c, q * k / 8), rot(n, q * k / 8)) for k in range(1, 9)]
    for p, nk in steps:   # keep pointing into the handle as the front turns
        robot.side_grasp(math.atan2(-nk[1], -nk[0]), arm=arm, pitch=math.asin(max(-1.0, min(1.0, nk[2]))))
        robot.move_to(list(p), arm=arm)
    robot.open_gripper(arm=arm)
    return robot.get_object(name)['open_fraction'] >= 0.45

def transfer(name, target):
    o, t = robot.get_object(name)['position'], robot.get_object(target)['position']
    first, second = robot.best_arm([o]), robot.best_arm([t])
    if first == second:
        return move(name, target, first)
    mid = [(o[0] + t[0]) / 2, 0.0, o[2] - robot.get_object(name)['dimensions'][2] / 2]
    print(f'handing over from the {first} arm to the {second} arm at {mid}')
    return move(name, mid, first) and move(name, target, second)
"""


def _text(content) -> str:
    """Text of a message whose content is a string or a list of text/image parts."""
    if isinstance(content, str):
        return content
    return "\\n".join(p.get("text", "") for p in content or [] if isinstance(p, dict) and p.get("type") == "text")


def _env_list(name: str) -> list[str]:
    return [m.strip() for m in os.environ.get(name, "").split(",") if m.strip()]


BROWSER_MODELS = ["Qwen3-4B", "LittleLamb-0.3B", "LittleLamb-0.3B-CPU"]


MODEL_NAME = re.compile(r"[\\w.:/@+-]{1,160}")


class LocalLLM(LLM):
    """A model on this machine or a server (agentic_policies.models), run off the event loop."""

    def __init__(self, spec: str, max_tokens: int = MAX_TOKENS, temperature: float = 0.2):
        from ...models import make_model
        self.model, self.name, self.max_tokens, self.temperature = make_model(spec), spec, max_tokens, temperature

    async def chat(self, messages, on_delta=None, **kw):
        sampling = {"max_tokens": kw.get("max_tokens", self.max_tokens), "temperature": kw.get("temperature", self.temperature)}
        return await asyncio.to_thread(self.model.chat, messages, None, on_delta, **sampling)


def make_llm(spec: str | None) -> LLM:
    """spec: 'mock', or a model: on the page in the browser; otherwise one of agentic_policies.models."""
    if not spec or spec == "mock" or not MODEL_NAME.fullmatch(spec):
        return MockLLM()
    return BrowserLLM(spec) if sys.platform == "emscripten" else LocalLLM(spec)


def available_models() -> list[str]:
    return ["mock", *BROWSER_MODELS]
`,oe=`"""Skillbook retrieval without embeddings.

MEMO scores memories with a "double similarity": lambda_action * sim(actions) + lambda_context * sim(context).
Here both parts come from word lists instead of MiniLM, so lookup is instant on a CPU:
- actions: verbs mapped to a canonical action ("grab" -> pick, "stack" -> place)
- context: the remaining content words (object names, colors, shapes, places)
"""

from __future__ import annotations

import glob
import os
import re

ACTIONS = {
    "pick": ["pick", "grab", "grasp", "take", "lift", "get", "hold", "fetch"],
    "place": ["place", "put", "stack", "set", "drop", "move", "transfer", "bring", "insert", "sort"],
    "push": ["push", "slide", "nudge", "shove"],
    "open": ["open"],
    "close": ["close", "shut"],
    "pour": ["pour", "fill", "empty"],
    "rotate": ["rotate", "turn", "spin", "flip"],
    "handover": ["hand", "handover", "pass", "relay"],
}
VERB = {w: a for a, words in ACTIONS.items() for w in words}
STOP = {"the", "a", "an", "of", "to", "and", "on", "in", "into", "onto", "with", "it", "its", "then", "at", "from",
        "up", "down", "is", "be", "that", "this", "please", "robot", "subtask", "task", "top", "for", "so", "do"}
LAMBDA_ACTION, LAMBDA_CONTEXT = 0.75, 0.25


FUNCTIONAL = re.compile(r"^(?:TEMPLATE\\s+)?(\\w+)\\(([^)]*)\\)\\s*(.*)$", re.S)


def parse(text: str) -> tuple[set[str], set[str]]:
    """(actions, context words). MEMO keys look like 'PLACE(red cube, blue cube) cube bowl': the
    function name is the action, the arguments plus scene info are the context."""
    m = FUNCTIONAL.match(text.strip())
    if m:
        name = m.group(1).lower()
        actions = {VERB.get(name, name)}
        context = {w.rstrip("s") for w in re.findall(r"[a-z]+", f"{m.group(2)} {m.group(3)}".lower())
                   if w not in STOP and len(w) > 1}
        return actions, context
    words = re.findall(r"[a-z]+", text.lower())
    if words[:1] == ["general"]:      # MEMO's GENERAL entries match each other like an action
        return {"general"}, {w.rstrip("s") for w in words[1:] if w not in STOP and len(w) > 1}
    actions = {VERB[w] for w in words if w in VERB}
    context = {w.rstrip("s") for w in words if w not in VERB and w not in STOP and len(w) > 1}
    return actions, context


def similarity(query: str, key: str) -> float:
    qa, qc = parse(query)
    ka, kc = parse(key)
    action = len(qa & ka) / len(qa | ka) if qa | ka else 0.0
    context = len(qc & kc) / len(qc | kc) if qc | kc else 0.0
    if not kc and ka == {"general"}:      # a GENERAL entry with no scene words applies in any scene
        context = 1.0
    return LAMBDA_ACTION * action + LAMBDA_CONTEXT * context


def retrieve(book: list[dict], query: str, k: int = 3, min_score: float = 0.5, kinds: tuple[str, ...] | None = None):
    """Best-matching entries, human feedback first on ties (MEMO: corrections take priority)."""
    rank = {"feedback": 0, "lesson": 1, "skill": 2}
    scored = [(similarity(query, e["key"]), e) for e in book if kinds is None or e.get("kind", "feedback") in kinds]
    scored = [(s, e) for s, e in scored if s >= min_score]
    scored.sort(key=lambda t: (-t[0], rank.get(t[1].get("kind", "feedback"), 3)))
    return [e for _, e in scored[:k]]


# --- what the showcase's memory panel shows and edits ----------------------------------------
# kinds: note (a person wrote it), feedback (distilled from a correction), lesson (self-reflection),
# skill (saved code), constraint (DROC knowledge)

def notes(memory: dict) -> list[dict]:
    return [e for e in memory.get("skillbook", []) if e.get("kind") == "note"]


def view(memory: dict) -> list[dict]:
    out = [{"id": f"sb:{i}", "kind": e.get("kind", "feedback"), "key": _label(e.get("key", "")), "value": e.get("value", ""),
            "code": e.get("code")} for i, e in enumerate(memory.get("skillbook", []))]
    droc = memory.get("droc", {})
    for t, (task, entry) in enumerate(droc.get("tasks", {}).items()):
        out += [{"id": f"droc:{task}:{j}", "kind": "constraint", "key": task, "value": c}
                for j, c in enumerate(entry.get("constraints", []))]
        for k, (skill, rec) in enumerate(entry.get("skills", {}).items()):
            params = f" with {rec['variables']}" if rec.get("variables") else ""
            out.append({"id": f"drocskill:{t}:{k}", "kind": "skill", "key": skill, "value": f"DROC skill from '{task}'{params}",
                        "code": rec.get("code")})
    # skill files MEMO-agentic wrote in its workspace
    root = memory.get("agent_root")
    for path in sorted(glob.glob(f"{root}/workspace/skills/*.py")) if root else []:
        code = open(path).read()
        doc = re.search(r'"""(.+?)(?:"""|\\n)', code)
        out.append({"id": f"file:{os.path.basename(path)}", "kind": "skill", "key": f"skills/{os.path.basename(path)}",
                    "value": doc.group(1).strip() if doc else "skill file written by the agent", "code": code})
    return out


def _label(key: str) -> str:
    """'TEMPLATE PLACE(a, b) cube cube' -> 'PLACE(a, b)': MEMO keys carry scene words for retrieval only."""
    m = FUNCTIONAL.match(key.strip())
    return f"{m.group(1)}({m.group(2)})" if m else key


def ids_of(memory: dict, entries: list[dict]) -> list[str]:
    book = memory.get("skillbook", [])
    return [f"sb:{i}" for i, e in enumerate(book) if any(e is x for x in entries)]


def add_note(memory: dict, text: str) -> None:
    text = text.strip()[:500]
    if text:
        memory.setdefault("skillbook", []).append({"kind": "note", "key": "GENERAL", "value": text})


def edit(memory: dict, entry_id: str, text: str | None) -> None:
    """text=None deletes the entry."""
    if entry_id.startswith("sb:"):
        book = memory.get("skillbook", [])
        i = int(entry_id[3:])
        if 0 <= i < len(book):
            if text is None:
                book.pop(i)
            else:
                book[i]["value"] = text.strip()[:500]
    elif entry_id.startswith("file:") and text is None:
        root = memory.get("agent_root")
        name = os.path.basename(entry_id[5:])
        if root and os.path.isfile(f"{root}/workspace/skills/{name}"):
            os.remove(f"{root}/workspace/skills/{name}")
    elif entry_id.startswith("drocskill:") and text is None:
        t, k = (int(v) for v in entry_id[10:].split(":"))
        tasks = list(memory.get("droc", {}).get("tasks", {}).values())
        if 0 <= t < len(tasks):
            skills = tasks[t].get("skills", {})
            if 0 <= k < len(skills):
                skills.pop(list(skills)[k])
    elif entry_id.startswith("droc:"):
        task, j = entry_id[5:].rsplit(":", 1)
        constraints = memory.get("droc", {}).get("tasks", {}).get(task, {}).get("constraints", [])
        if 0 <= int(j) < len(constraints):
            if text is None:
                constraints.pop(int(j))
            else:
                constraints[int(j)] = text.strip()[:500]
`,se=`from .droc import Droc
from .memo import Memo
from .scripted import Scripted
from .trajgen import TrajGen

POLICIES = {p.name: p for p in (Memo, Droc, TrajGen, Scripted)}

# listed in the UI as "coming soon" until implemented
PLANNED: dict[str, tuple[str, str]] = {}
`,re=`from __future__ import annotations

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
        return "\\n".join(lines)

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
        """Send the memory panel its entries; \`used\` flashes the ones just retrieved."""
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
`,ae=`"""DROC (Zha et al., ICRA 2024, arXiv 2311.10678): language corrections are handled at the right
level and distilled into reusable knowledge.

  retrieve   an LLM picks past tasks of the same category; their constraints + shared knowledge go
             to the planner; skill knowledge also has to match the object visually
  plan       numbered sub-tasks
  per skill  Code-as-Policies code, run, then a review window (silence = accept)
  correction relevant-context selection (last / initial / none) -> high vs low level ->
             high: replan the rest; low: new code from the current state (no rollback)
  extract    after each skill: constraints, parameters, code, object states -> knowledge base

Deviations: prompts written from the paper's description (exact prompts are not published in the
paper); "visual features" are each object's color and size from the simulator instead of
DINO-v2/CLIP embeddings; the review window gives every method the same chance to correct; a code
error is fed back like a skill-level correction ("The code failed: ...").
"""

import json
import re

import numpy as np

from ..errors import Interrupted
from ..memory import ids_of
from ..memory import notes as memory_notes
from .base import Context, Policy, prompt, strip_fences


def numbered(text: str) -> list[str]:
    items = re.findall(r"^\\s*\\d+[.)]\\s*(.+)$", text, flags=re.M)
    return [i.strip() for i in items if i.strip()]


def last_json(text: str):
    for m in reversed(list(re.finditer(r"(\\{.*\\}|\\[.*\\])", text, flags=re.S))):
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
    return None


class Droc(Policy):
    name = "droc"
    label = "DROC"
    differs = (
        "Prompts are written from the paper; its exact prompts are not published.",
        "Visual matching uses object color and size instead of DINO-v2/CLIP features.",
        "A review window after each skill, as in the other methods.",
        "Code errors are handled like skill-level corrections.",
    )
    blurb = ("Sorts each correction into plan-level (replans) or skill-level (rewrites the code from "
             "where the robot is), then distills it into knowledge retrieved on similar tasks.")
    max_steps = 16
    visual_min = 0.8

    async def run(self, task, ctx: Context):
        kb = ctx.memory.setdefault("droc", {"tasks": {}, "shared": []})
        self.kb, self.ctx, self.task = kb, ctx, task
        self.states: dict[str, str] = {}
        related = await self.related_tasks()
        notes = [e["value"] for e in memory_notes(ctx.memory)]          # what people wrote always applies
        constraints = list(dict.fromkeys(notes + kb["shared"] + [c for t in related for c in kb["tasks"][t]["constraints"]]))
        used = [f"droc:{t}:{j}" for t in related for j in range(len(kb["tasks"][t]["constraints"]))]
        used += ids_of(ctx.memory, memory_notes(ctx.memory))
        if used:
            ctx.emit_memory(used=used)
        if constraints:
            ctx.log("memory", "Constraints:\\n" + "\\n".join(f"- {c}" for c in constraints))
        plan = await self.plan(constraints)
        ns = ctx.namespace()
        i, steps = 0, 0
        while i < len(plan) and steps < self.max_steps:
            steps += 1
            new_plan = await self.do_skill(plan, i, related, ns)
            if new_plan is not None:            # plan-level correction: the rest of the plan was replaced
                plan = plan[:i] + new_plan
                ctx.log("policy", "New plan:\\n" + "\\n".join(f"{k + 1}. {s}" for k, s in enumerate(plan)))
                continue
            i += 1
        kb["tasks"].setdefault(task, {"constraints": [], "skills": {}})

    # --- planning --------------------------------------------------------------------------
    async def related_tasks(self) -> list[str]:
        names = list(self.kb["tasks"])
        if not names:
            return []
        listing = "\\n".join(f"{k + 1}: {n}" for k, n in enumerate(names))
        picks = last_json(await self.ctx.ask_llm([{"role": "user", "content": prompt("droc_retrieve", task=self.task, tasks=listing)}]))
        return [names[k - 1] for k in picks or [] if isinstance(k, int) and 0 < k <= len(names)]

    async def plan(self, constraints: list[str]) -> list[str]:
        content = prompt("droc_plan", robot=self.ctx.world.emb.label, constraints="\\n".join(f"- {c}" for c in constraints) or "(none)",
                         states=json.dumps(self.states) if self.states else "N/A", objects=self.ctx.objects_text(), task=self.task)
        plan = numbered(await self.ctx.ask_llm([{"role": "user", "content": content}])) or [self.task]
        self.ctx.log("policy", "Plan:\\n" + "\\n".join(f"{k + 1}. {s}" for k, s in enumerate(plan)))
        return plan

    # --- one skill ---------------------------------------------------------------------------
    async def do_skill(self, plan: list[str], i: int, related: list[str], ns: dict) -> list[str] | None:
        """Run plan[i] until accepted. Returns a new remainder of the plan on a plan-level correction."""
        ctx, skill = self.ctx, plan[i]
        ctx.status("subtask", skill)
        history: list[dict] = []
        content = prompt("droc_skill", api=ctx.robot.doc(), objects=ctx.objects_text(), knowledge=self.skill_knowledge(skill, related),
                         plan="; ".join(plan), skill=skill)
        code = strip_fences(await ctx.ask_llm([{"role": "user", "content": content}]))
        for _ in range(5):
            out, err, fix = await self.run_code(code, skill, ns)
            history.append({"code": code, "output": (out + (err or "")).strip()[-800:], "correction": fix})
            if fix is None:
                await self.extract(skill, history)
                return None
            context = await self.select_context(fix, history)
            level = await self.classify(skill, plan, fix)
            ctx.log("policy", f"{level}-level correction (context: {context['label']})")
            if level == "high":
                content = prompt("droc_replan", skill=skill, plan="\\n".join(f"{k + 1}. {s}" for k, s in enumerate(plan)),
                                 history=context["text"], correction=fix, objects=ctx.objects_text(), task=self.task)
                await self.extract(skill, history)
                return numbered(await ctx.ask_llm([{"role": "user", "content": content}])) or plan[i:]
            content = prompt("droc_fix", skill=skill, history=context["text"], correction=fix, api=ctx.robot.doc(), objects=ctx.objects_text())
            code = strip_fences(await ctx.ask_llm([{"role": "user", "content": content}]))
        ctx.log("policy", f"Moving on from '{skill}' after 5 attempts.")
        return None

    async def run_code(self, code: str, skill: str, ns: dict):
        ctx = self.ctx
        try:
            out, err = ctx.execute(code, ns)
            fix = await ctx.human.review(skill, ctx.review_s) if not err else None
            if err:
                fix = f"The code failed: {err.splitlines()[-1]}"
        except Interrupted:
            ctx.world.hold()
            out, err = "", None
            fix = await ctx.human.ask(f"Stopped during '{skill}'. What should it do differently?") or "try again"
        return out, err, fix

    # --- correction handler pieces -------------------------------------------------------
    async def select_context(self, correction: str, history: list[dict]) -> dict:
        reply = (await self.ctx.ask_llm([{"role": "user", "content": prompt("droc_context", correction=correction)}])).strip().lower()
        letter = next((c for c in reply if c in "abc"), "a")
        pick = {"a": history[-1:], "b": history[:1], "c": []}[letter]
        label = {"a": "last interaction", "b": "initial interaction", "c": "none"}[letter]
        text = "\\n".join(f"code:\\n{h['code']}\\noutput: {h['output']}" for h in pick) or "(none)"
        return {"label": label, "text": text}

    async def classify(self, skill: str, plan: list[str], correction: str) -> str:
        reply = (await self.ctx.ask_llm([{"role": "user", "content": prompt(
            "droc_classify", skill=skill, plan="\\n".join(plan), correction=correction)}])).strip().lower()
        return "high" if reply.startswith("high") or ("high" in reply and "low" not in reply) else "low"

    # --- knowledge -----------------------------------------------------------------------
    async def extract(self, skill: str, history: list[dict]):
        """Distill the skill's history into the knowledge base (only worth an LLM call after corrections)."""
        entry = self.kb["tasks"].setdefault(self.task, {"constraints": [], "skills": {}})
        objects = [n for n in self.ctx.robot.objects() if n in skill.lower()]
        record = {"code": history[-1]["code"], "variables": {}, "object": objects[0] if objects else None,
                  "visual": self.visual(objects[0]) if objects else None}
        if any(h["correction"] for h in history):
            text = "\\n".join(f"- code ran, output: {h['output'][-200:]}; human: {h['correction'] or 'accepted'}" for h in history)
            data = last_json(await self.ctx.ask_llm([{"role": "user", "content": prompt(
                "droc_extract", skill=skill, task=self.task, history=text)}])) or {}
            if isinstance(data, dict):
                for c in data.get("task_knowledge") or []:
                    if c not in entry["constraints"]:
                        entry["constraints"].append(str(c))
                        self.ctx.log("memory", f"Learned: {c}")
                record["variables"] = data.get("variables") or {}
                record["code"] = data.get("code") or record["code"]
                self.states.update({str(k): str(v) for k, v in (data.get("object_state") or {}).items()})
        entry["skills"][skill] = record
        self.ctx.emit_memory()

    def visual(self, name: str) -> list[float]:
        """Stand-in for a visual embedding: the object's color and size."""
        w = self.ctx.world
        rgba = w.rgba(name)
        return [*rgba[:3], *[d * 10 for d in w.dims[name]]]

    def skill_knowledge(self, skill: str, related: list[str]) -> str:
        """Skill knowledge from related tasks whose object also looks like this one."""
        objects = [n for n in self.ctx.robot.objects() if n in skill.lower()]
        if not objects:
            return "(none)"
        q = np.array(self.visual(objects[0]))
        lines = []
        for t in related:
            for s, rec in self.kb["tasks"][t]["skills"].items():
                if rec.get("visual") is None:
                    continue
                v = np.array(rec["visual"])
                sim = float(q @ v / (np.linalg.norm(q) * np.linalg.norm(v) + 1e-9))
                if sim >= self.visual_min and (rec["variables"] or rec["code"]):
                    lines.append(f"- from '{t}' / '{s}' (visual match {sim:.2f}): parameters {rec['variables'] or '{}'}")
        if lines:
            self.ctx.log("memory", "Skill knowledge:\\n" + "\\n".join(lines))
        return "\\n".join(lines) or "(none)"
`,ie=`"""MEMO, following related/memo/main.py (VT-Collab):

  loop until DONE():
    Phase 1  identify the next subtask (fresh conversation each subtask)
             retrieve feedback (top 20 + top 10 GENERAL) and templates for it
    Phase 2  generate code, execute, then a review window (silence = approval)
    Phase 3  on interrupt/correction: the model writes a JSON memory update, the world and the
             conversation roll back, and the subtask is retried
    Phase 4  on success: the code is generalized into a TEMPLATE entry

Deviations: the robot API is this playground's (same for every embodiment); retrieval uses
app/memory.py word lists instead of MiniLM embeddings; attempts per subtask are capped.
"""

import json
import re

from .. import memory
from ..errors import Interrupted
from .base import Context, Policy, prompt, strip_fences


def extract_json(text: str) -> dict:
    m = re.search(r"\\{.*\\}", text, flags=re.S)
    try:
        out = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}
    return {str(k): str(v) for k, v in out.items()} if isinstance(out, dict) else {}


class Memo(Policy):
    name = "memo"
    label = "MEMO"
    differs = (
        "Uses this site's robot API, the same for every robot.",
        "Skillbook lookup uses word lists instead of MiniLM embeddings.",
        "Attempts per subtask are capped.",
    )
    blurb = ("Picks one subtask at a time. After each one you get a short review window "
             "(silence = approve). A correction rolls the subtask back and becomes memory; "
             "successful code becomes a reusable template.")
    max_subtasks = 12
    max_attempts = 4
    min_score = 0.8

    async def run(self, task, ctx: Context):
        self.book = ctx.memory.setdefault("skillbook", [])
        state = {"task": task, "subtasks": [], "code_history": "", "output_history": ""}
        ns = ctx.namespace()
        ns["self"] = ns["robot"]
        for _ in range(self.max_subtasks):
            subtask = await self.try_identify_and_execute(ctx, state, ns)
            if subtask is None:
                return
            state["subtasks"].append(subtask)
        ctx.log("policy", f"Stopped after {self.max_subtasks} subtasks.")

    # --- one subtask, with retries ------------------------------------------------------
    async def try_identify_and_execute(self, ctx: Context, state: dict, ns: dict) -> str | None:
        system = prompt("memo_system", robot=ctx.world.emb.label, api=ctx.robot.doc())
        for attempt in range(self.max_attempts):
            messages = [{"role": "system", "content": system}]
            ckpt = ctx.world.checkpoint()
            subtask, code, out = "", "", ""
            try:
                subtask = await self.identify(ctx, messages, state)
                if subtask.upper().startswith("DONE"):
                    ctx.log("policy", "DONE()")
                    return None
                ctx.status("subtask", subtask)
                messages.append({"role": "assistant", "content": subtask})
                feedback = self.retrieve(ctx, subtask)
                code, out = await self.generate_and_execute(ctx, messages, state, subtask, feedback, ns)
                fix = await ctx.human.review(subtask, ctx.review_s)
            except Interrupted:
                ctx.world.hold()
                fix = await ctx.human.ask(f"Stopped during '{subtask}'. What should it do differently?")
            if fix is None:
                await self.consolidate_success(ctx, messages, subtask, code)
                state["code_history"] += "\\n" + code
                state["output_history"] += "\\n" + out
                return subtask
            if fix:
                await self.handle_feedback(ctx, messages, subtask, fix)
            ctx.log("policy", "Restoring checkpoint and retrying subtask.")
            ctx.world.restore(ckpt)
        ctx.log("policy", f"Giving up after {self.max_attempts} attempts.")
        return None

    # --- phases ------------------------------------------------------------------------------
    def followup(self, ctx: Context, state: dict, next_thing: str) -> str:
        st = ctx.robot.get_state()
        robot_state = "\\n".join(f"- {k} arm: tool at {v['tcp_position']}, holding {v['holding']}"
                                for k, v in st["arms"].items())
        return prompt("memo_followup", code_history=state["code_history"], output_history=state["output_history"],
                      subtasks=state["subtasks"], task=state["task"], robot_state=robot_state,
                      objects=ctx.objects_text(), next=next_thing)

    async def identify(self, ctx: Context, messages: list, state: dict) -> str:
        """Phase 1."""
        content = self.followup(ctx, state, "identify the next subtask to execute") + "\\nMODE: next"
        messages.append({"role": "user", "content": content})
        reply = strip_fences(await ctx.ask_llm(messages)).strip().strip("\`").splitlines()
        return reply[0].strip() if reply else "DONE()"

    def rag_key(self, ctx: Context, subtask: str) -> str:
        """MEMO's key: the subtask plus the types of objects in the scene."""
        kinds = " ".join(n.split()[-1] for n in ctx.robot.objects())
        return f"{subtask} {kinds}"

    def retrieve(self, ctx: Context, subtask: str) -> str:
        self.book = ctx.memory.setdefault("skillbook", [])
        key = self.rag_key(ctx, subtask)
        lore = memory.retrieve(self.book, key, k=20, min_score=self.min_score, kinds=("feedback",))
        lore += [e for e in memory.retrieve(self.book, self.rag_key(ctx, "GENERAL"), k=10, min_score=self.min_score,
                                            kinds=("feedback",)) if e not in lore]
        lore = memory.notes(ctx.memory) + lore           # what people wrote always applies
        if not lore:
            return ""
        ctx.log("memory", "Retrieved:\\n" + "\\n".join(f"- {e['value']}" for e in lore))
        ctx.emit_memory(used=memory.ids_of(ctx.memory, lore))
        context = "Use the following past experience as feedback:\\n" + "\\n".join(f"- {e['value']}" for e in lore)
        templates = memory.retrieve(self.book, f"TEMPLATE {subtask}", k=len(self.book), min_score=self.min_score,
                                    kinds=("skill",))
        if templates:
            context += ("\\nThe following templated functions have solved similar subtasks in the past:\\n"
                        + "\\n\\n".join(e["code"] for e in templates))
        return f" You should refer to human's feedback to accomplish the task:\\n{context}"

    async def generate_and_execute(self, ctx: Context, messages: list, state: dict, subtask: str, feedback: str, ns: dict):
        """Phase 2."""
        instruction = f"output code to accomplish {subtask}. {feedback}\\n\\n\\n**You are now in PHASE 2: Code Generation.**"
        content = self.followup(ctx, state, instruction) + f"\\nMODE: code\\nTASK: {subtask}"
        messages.append({"role": "user", "content": content})
        code = strip_fences(await ctx.ask_llm(messages))
        messages.append({"role": "assistant", "content": code})
        out, err = ctx.execute(code, ns)
        return code, out + (f"\\n{err}" if err else "")

    async def handle_feedback(self, ctx: Context, messages: list, subtask: str, feedback: str):
        """Phase 3: the model turns the correction into memory entries."""
        content = (f"You just attempted the action \`{subtask}\`. The user has intervened with the following feedback: "
                   f'"{feedback}". \\n\\nPlease analyze this feedback according to PHASE 3 instructions. '
                   f"Output the JSON memory update.\\nMODE: feedback_json\\nCORRECTION: {feedback}\\nTASK: {subtask}")
        messages.append({"role": "user", "content": content})
        lore = extract_json(await ctx.ask_llm(messages))
        if not lore:
            ctx.log("error", "Could not parse the memory update.")
        for k, v in lore.items():
            self.book.append({"kind": "feedback", "key": self.rag_key(ctx, k), "value": v})
            ctx.log("memory", f"Saved [{k}]: {v}")
        ctx.emit_memory()

    async def consolidate_success(self, ctx: Context, messages: list, subtask: str, code: str):
        """Phase 4: save a generalized template unless one exists for this subtask."""
        key = f"TEMPLATE {subtask}"
        # exact match: word-set similarity would treat PLACE(a, b) and PLACE(b, a) as the same skill
        if any(e.get("kind") == "skill" and e.get("key") == key for e in self.book) or not code:
            return
        content = (f"The code for subtask \`{subtask}\` executed successfully. Please enter PHASE 4. "
                   "Take the executed code below and convert it into a generalized Python function template. "
                   f"Replace specific object coordinates with parameters. \\n\\nEXECUTED CODE:\\n{code}\\nMODE: template")
        messages.append({"role": "user", "content": content})
        func = strip_fences(await ctx.ask_llm(messages))
        self.book.append({"kind": "skill", "key": key, "value": f"template for {subtask}", "code": func})
        ctx.log("memory", f"Saved template for {subtask}")
        ctx.emit_memory()
        messages.pop()
`,le=`from ..errors import Interrupted
import re

from ..sim.robot_api import open_unit, pick_and_place
from ..sim.tasks import mentions, pick_place_pairs
from .base import Context, Policy


class Scripted(Policy):
    name = "scripted"
    label = "Scripted (no LLM)"
    blurb = "Hand-written pick-and-place. Use it to check the robot and scene."
    uses_llm = False

    async def run(self, task, ctx: Context):
        if re.search(r"\\bopen\\b", task.lower()):
            for name in [n for n in mentions(task, ctx.robot.objects()) if ctx.robot.get_object(n)["kind"] == "articulated"]:
                ctx.status("executing", f"open {name}")
                ctx.log("policy", f"open {name}: {'done' if open_unit(ctx.robot, name) else 'did not fully open'}")
            return
        pairs = pick_place_pairs(task, ctx.robot.objects())
        if not pairs:
            ctx.log("policy", f"Try 'put the <object> on the <object>'. Objects: {', '.join(ctx.robot.objects())}")
            return
        i = 0
        while i < len(pairs):
            a, b = pairs[i]
            ctx.status("executing", f"{a} -> {b}")
            try:
                pick_and_place(ctx.robot, a, b)
            except Interrupted:
                ctx.world.hold()
                text = await ctx.human.ask("Stopped. Where should it go instead?")
                new = [n for n in mentions(text, ctx.robot.objects()) if n != a]
                if new:
                    pairs[i] = (a, new[0])
                    ctx.log("policy", f"retargeting {a} -> {new[0]}")
                continue
            i += 1
`,ce=`"""TrajGen, following LLMp LMTrajGen_baseline/main.py (VT-Collab):

one system prompt (MAIN_PROMPT); the model calls detect_object, then writes code that builds
waypoint lists [x, y, z, yaw] and runs them with execute_trajectory. Code blocks run in order;
their printed output is sent back ("Print statement output:"); an exception ends the run; the run
ends when the model calls task_completed(). No decomposition, no memory.

Deviations: perception is the simulator's object list instead of LangSAM + depth; bimanual robots
get an \`arm\` argument; a user turn ("Begin.") starts the conversation because some chat templates
need one; the baseline has no human feedback, so here interrupts and corrections are appended to
the next prompt as "Human feedback: ...".
"""

import math
import re

from ..errors import Interrupted
from .base import Context, Policy, prompt

PRINT_OUTPUT = "Print statement output:\\n{out}\\n"


PART_WORDS = {"handle", "handles", "knob", "pull", "grip"}

class TrajGen(Policy):
    name = "trajgen"
    label = "TrajGen"
    differs = (
        "Object positions come from the simulator instead of LangSAM + depth.",
        "Bimanual robots get an arm argument.",
        "The original takes no feedback; here corrections are added to the next prompt.",
    )
    blurb = ("Writes waypoint trajectories in code after detecting objects. No decomposition and no "
             "memory; printed output loops back. Corrections are added to its next prompt.")
    max_rounds = 12

    async def run(self, task, ctx: Context):
        robot = ctx.robot
        arms = robot.arms()
        multi = len(arms) > 1
        state = {"complete": False}
        ns = ctx.namespace()
        ns.update(self.functions(ctx, state, multi))
        st = robot.get_state()
        mobile_note = ("\\nMOBILE BASE:\\nThe robot can drive. Call go_to(object_name) before working on an object that is out of "
                       "reach; it parks the base in front of the object, facing it. Detect objects again after driving.\\n"
                       if robot.get_state()["mobile"] else "")
        arm_note = mobile_note + ((f"\\nARMS:\\nThe robot has arms {arms}. Pass arm=\\"left\\" or arm=\\"right\\" to execute_trajectory, "
                    "open_gripper and close_gripper. Each arm reaches mostly its own side (left is +y). To move an "
                    "object across, put it down near y = 0 with one arm and pick it up with the other.\\n") if multi else "")
        gripper = ("The end-effector is a suction cup: to pick an object, put the end-effector on the object's top surface "
                   "and call close_gripper; a held object hangs below it by half its height."
                   if st["gripper"] == "suction" else
                   "The gripper can only grasp objects along sides which are shorter than 0.08. To grasp an object, the "
                   "end-effector position must be at the object's center.")
        system = prompt("trajgen", task=task, ee=st["tcp_position"], arms=arm_note, gripper=gripper,
                        arm_arg=", arm: str" if multi else "", arm_kw="arm: str" if multi else "")
        messages = [{"role": "system", "content": system}, {"role": "user", "content": "Begin."}]
        reply = await ctx.ask_llm(messages)
        messages.append({"role": "assistant", "content": reply})
        for _ in range(self.max_rounds):
            feedback, stop = "", False
            blocks = re.findall(r"\`\`\`python\\n(.*?)\`\`\`", reply, flags=re.S)
            if not blocks:
                ctx.log("policy", "No code block found in the response. Cannot execute.")
            for i, code in enumerate(blocks, 1):
                try:
                    out, err = ctx.execute(code, ns)
                except Interrupted:
                    ctx.world.hold()
                    fix = await ctx.human.ask("Stopped. What should it do differently?")
                    feedback += f"Human feedback: the human stopped the robot and said: {fix}\\n"
                    break
                if err:
                    ctx.log("policy", f"Error executing code block #{i}, stopping execution.")
                    stop = True
                    break
                if out and len(out) < 2000:
                    feedback += PRINT_OUTPUT.format(out=out)
            if stop or state["complete"]:
                return
            for note in ctx.human.take_notes():
                feedback += f"Human feedback: {note}\\n"
            # the original can send an empty turn; some endpoints reject empty messages
            messages.append({"role": "user", "content": feedback or "(no printed output)"})
            reply = await ctx.ask_llm(messages)
            messages.append({"role": "assistant", "content": reply})
        ctx.log("policy", f"Stopped after {self.max_rounds} rounds.")

    @staticmethod
    def functions(ctx: Context, state: dict, multi: bool) -> dict:
        robot, world = ctx.robot, ctx.world

        def detect_object(object_or_object_part: str):
            q = object_or_object_part.lower().strip()
            words = set(q.split())
            if words & PART_WORDS:     # handles are parts of the articulated units (LangSAM would segment them)
                units = [n for n in robot.objects() if robot.get_object(n).get("kind") == "articulated"]
                named = [n for n in units if set(n.split()) & (words - PART_WORDS)]
                for n in named or units:
                    o = robot.get_object(n)
                    nx, ny = o["front_normal"][:2]
                    print(f"Detected object '{n} handle' at position {o['handle']}, orientation angle from positive "
                          f"x-axis in xy-plane: {math.atan2(nx, -ny):.3f} radians, dimensions {o['handle_size']}.")
                if units:
                    return
            hits = [n for n in robot.objects() if q in n or n in q or q.split()[-1] in n]
            if not hits:
                print(f"No '{object_or_object_part}' detected.")
            for n in hits:
                o = robot.get_object(n)
                print(f"Detected object '{n}' at position {o['position']}, orientation angle from positive x-axis "
                      f"in xy-plane: {o['yaw']:.3f} radians, dimensions {o['dimensions']}.")

        def arm_of(arm, points=None):
            if arm is None and points:
                return robot._arm(None, [float(v) for v in points[0][:3]])
            return robot._arm(arm)

        def execute_trajectory(trajectory: list, arm: str | None = None):
            a = arm_of(arm, trajectory)
            ok, why = world.follow(a, trajectory)
            if not ok:
                print(f"WARNING: trajectory stopped, {why}")

        def open_gripper(arm: str | None = None):
            world.grip(arm_of(arm), False)

        def close_gripper(arm: str | None = None):
            world.grip(arm_of(arm), True)

        def task_completed():
            state["complete"] = True

        def go_to(object_name: str):
            if not robot.go_to(object_name):
                print(f"WARNING: could not drive to {object_name}")

        return {"detect_object": detect_object, "execute_trajectory": execute_trajectory, "go_to": go_to,
                "open_gripper": open_gripper, "close_gripper": close_gripper, "task_completed": task_completed}
`,me=`A robot is doing the sub-task "$skill" as part of the plan:
$plan
The human said: "$correction"
Is this a high-level correction (it changes the plan: a task constraint or a user preference, e.g. which object or where)
or a low-level correction (it changes how the current sub-task is executed: a motion parameter, pose or object detail)?
Answer with one word: high or low.
MODE: droc_classify
CORRECTION: $correction
`,de=`A human gave this correction to a robot: "$correction"
Which part of the interaction history does it depend on?
(a) the last interaction, (b) the initial interaction of the current sub-task, (c) no dependence on history.
Answer with a single letter.
MODE: droc_context
CORRECTION: $correction
`,fe=`The robot finished the sub-task "$skill" (part of "$task"). Interaction history:
$history

Think step by step about what in this history would generalize to other tasks and scenes, then output JSON with:
- "task_knowledge": constraints or user preferences learned (list of short strings; empty if none)
- "variables": skill parameters worth reusing, e.g. offsets or approach heights (object; empty if none)
- "code": the final code that worked
- "object_state": short updates to object states, e.g. {"red cube": "on blue cube"}
Put the JSON last, after your reasoning.
MODE: droc_extract
TASK: $skill
`,pe=`The human corrected how the robot executes "$skill". The robot continues from where it is now; the world was not reset.
Relevant history:
$history
Correction: "$correction"
If the correction gives a vague amount ("a little", "a bit"), scale it to the object's size. Decide whether the
correction is in the world frame or relative to the object.

$api

Objects now:
$objects

Write new code for the sub-task from the current state. Reply with a single \`\`\`python block.
MODE: code
TASK: $skill
CORRECTION: $correction
`,ue=`Your role is to break down instructions into smaller sub-tasks for a $robot.
The robot should manipulate one object at a time in each sub-task.

Constraints and preferences to respect:
$constraints

Object states:
$states

Objects:
$objects

Instruction: $task
Output the plan as a numbered list of sub-tasks, one per line, and nothing else.
MODE: droc_plan
TASK: $task
`,he=`The human corrected the plan while the robot was doing "$skill".
Original plan:
$plan
Relevant history:
$history
Correction: "$correction"

Objects now:
$objects

Write the new plan for what remains, starting from the current state, as a numbered list of sub-tasks and nothing else.
MODE: droc_plan
TASK: $task
CORRECTION: $correction
`,_e=`New task: "$task"
Previous tasks:
$tasks
Which previous tasks fall into the same category as the new task (similar goal or objects)?
Answer with a JSON list of their numbers, e.g. [1, 3], or [] if none.
MODE: droc_retrieve
`,be=`You write Python code (Code-as-Policies style) that performs one sub-task with the robot API below.
Read object poses with the API; do not hard-code coordinates. Reply with a single \`\`\`python block.

$api

Objects:
$objects

Knowledge from similar past tasks (use these parameters and constraints):
$knowledge

Plan: $plan
Current sub-task: $skill
MODE: code
TASK: $skill
`,ge=`A human corrected the robot while it worked on a subtask. Write one short, general lesson
that would have avoided the correction next time, phrased as an instruction. If the
corrections contain nothing reusable, reply NONE.

Subtask: $task
Code that was finally approved:
$code

MODE: curate
TASK: $task
`,ye=`### Execution History
Your previously executed python code:
$code_history

Produced the following:
$output_history

### Previous Subtasks
You have accomplished the following subtasks:
$subtasks

### Current State
**User Task:** "$task"

**Robot State:**
$robot_state

**Detected Objects:**
$objects

### Instruction
The next thing you should do is $next.
`,ke=`You are a high-level Robotics Planning Agent controlling a $robot in a physics simulation.
Your goal is to generate Python code to manipulate objects in a 3D scene to satisfy user commands.

### OPERATIONAL MODES
You operate in a loop with distinct phases. Determine your phase based on the user's input.

#### PHASE 1: Subtask Identification
If the user provides a high-level task or a scene update, identify the next atomic subtask.
- Output Format: ONLY the functional representation ACTION(target) or ACTION(target, destination).
- When the task is complete, output DONE().
- Constraint: Do not output code or comments. JUST the atomic action string.

#### PHASE 2: Code Generation
If you have identified a subtask (e.g., PICK(sponge)), generate Python 3 code to execute it.
- Safety First: The physical environment is unforgiving. Collisions will fail the task.
- Output Format:
    1. Python Comments: Plan the grasp and approach.
    2. Raw Python Code using the robot API below (\`self\` and \`robot\` are the same object). Do not use markdown ticks.
- Position Reasoning: Reason about the object positions, orientations, and sizes using the data provided in the object table. Keep the gripper away from bounding boxes you do not intend to touch until you are ready to grasp.

#### PHASE 3: Feedback & Memory Consolidation
- Input: User feedback after a failed/interrupted action.
- Requirement: Correlate feedback to the specific ACTION(object).
- Output: ONLY a raw JSON object. NO backticks, NO "Reasoning" text, NO introductory prose.
- Valid Keys: Must be "ACTION(object)" or "GENERAL".
- Example Output:
{
  "OPEN(cabinet)": "Use a side grasp to pull the handle because the cabinet opens prismatically.",
  "GENERAL": "Prismatic doors require side grasps to maintain leverage."
}

#### PHASE 4: Generalization (Success)
If the user does not interrupt, the code you generated succeeded! You must generalize the recently executed code into a reusable template.
- Input: The specific python code that just worked.
- Goal: Replace hardcoded coordinates with variables.
- Output: A single Python function named \`<subtask_object_in_lowercase>(target_pos, ...)\` that performs the logic, commented so it can be adapted to future scenes.
- Constraint: Do NOT allow hardcoded numbers for positions. Keep the grasp logic if it was crucial to the success.

### CRITICAL CONSTRAINTS
- If the user provides "FEEDBACK", you are in PHASE 3.
- Do NOT use markdown code blocks (\`\`\`json).
- Ensure that the feedback is not verbatim. Relate it to the current environment state and task using the conversation history, but do not use hardcoded values like numerical positions. Paraphrase so the feedback applies across tasks and similar environments.

---

$api
`,we=`You are a sentient AI that can control a robot arm by generating Python code which outputs a list of trajectory points for the robot arm end-effector to follow to complete a given user command.
Each element in the trajectory list is an end-effector pose, and should be of length 4, comprising a 3D position and a rotation value.

AVAILABLE FUNCTIONS:
You must remember that this conversation is a monologue, and that you are in control. I am not able to assist you with any questions, and you must output the final code yourself by making use of the available information, common sense, and general knowledge.
You are, however, able to call any of the following Python functions, if required, as often as you want:
1. detect_object(object_or_object_part: str) -> None: This function will not return anything, but only print the position, orientation, and dimensions of any object or object part in the environment. This information will be printed for as many instances of the queried object or object part in the environment. If there are multiple objects or object parts to detect, call one function for each object or object part, all before executing any trajectories. The unit is in metres.
2. execute_trajectory(trajectory: list$arm_arg) -> None: This function will execute the list of trajectory points on the robot arm end-effector, and will also not return anything.
3. open_gripper($arm_kw) -> None: This function will open the gripper on the robot arm, and will also not return anything.
4. close_gripper($arm_kw) -> None: This function will close the gripper on the robot arm, and will also not return anything.
5. task_completed() -> None: Call this function only when the task has been completed. This function will also not return anything.
When calling any of the functions, make sure to stop generation after each function call and wait for it to be executed, before calling another function and continuing with your plan.
$arms
ENVIRONMENT SET-UP:
The 3D coordinate system of the environment is as follows:
    1. The x-axis is in the depth direction, increasing away from the robot.
    2. The y-axis is in the horizontal direction, increasing to the robot's left.
    3. The z-axis is in the vertical direction, increasing upwards. The tabletop is at z = 0.
The robot arm end-effector is currently positioned at $ee, with the rotation value at 0, and the gripper open.
The robot arm is in a top-down set-up, with the end-effector facing down onto a tabletop. The end-effector is therefore able to rotate about the z-axis, from -pi to pi radians.
$gripper
Negative rotation values represent clockwise rotation, and positive rotation values represent anticlockwise rotation. The rotation values should be in radians.

COLLISION AVOIDANCE:
If the task requires interaction with multiple objects:
1. Make sure to consider the object widths, lengths, and heights so that an object does not collide with another object or with the tabletop, unless necessary.
2. It may help to generate additional trajectories and add specific waypoints (calculated from the given object information) to clear objects and the tabletop and avoid collisions, if necessary.

VELOCITY CONTROL:
1. The default speed of the robot arm end-effector is 100 points per trajectory.
2. If you need to make the end-effector follow a particular trajectory more quickly, then generate fewer points for the trajectory, and vice versa.

CODE GENERATION:
When generating the code for the trajectory, do the following:
1. Describe briefly the shape of the motion trajectory required to complete the task.
2. The trajectory could be broken down into multiple steps. In that case, each trajectory step (at default speed) should contain at least 100 points. Define general functions which can be reused for the different trajectory steps whenever possible, but make sure to define new functions whenever a new motion is required. Output a step-by-step reasoning before generating the code.
3. If the trajectory is broken down into multiple steps, make sure to chain them such that the start point of trajectory_2 is the same as the end point of trajectory_1 and so on, to ensure a smooth overall trajectory. Call the execute_trajectory function after each trajectory step.
4. When defining the functions, specify the required parameters, and document them clearly in the code. Make sure to include the orientation parameter.
5. If you want to print the calculated value of a variable to use later, make sure to use the print function to three decimal places, instead of simply writing the variable name. Do not print any of the trajectory variables, since the output will be too long.
6. Mark any code clearly with the \`\`\`python and \`\`\` tags.

INITIAL PLANNING 1:
If the task requires interaction with an object part (as opposed to the object as a whole), describe which part of the object would be most suitable for the gripper to interact with.
Then, detect the necessary objects in the environment. Stop generation after this step to wait until you obtain the printed outputs from the detect_object function calls.

INITIAL PLANNING 2:
Then, output Python code to decide which object to interact with, if there are multiple instances of the same object.
Then, describe how best to approach the object (for example, approaching the midpoint of the object, or one of its edges, etc.), depending on the nature of the task, or the object dimensions, etc.
Then, output a detailed step-by-step plan for the trajectory, including when to lower the gripper to make contact with the object, if necessary.
Finally, perform each of these steps one by one. Name each trajectory variable with the trajectory number.
Stop generation after each code block to wait for it to finish executing before continuing with your plan.

The user command is "$task".
MODE: trajgen
`,xe=`"""Run the showcase's methods on this machine, with the site's code: a Panda at a table in MuJoCo."""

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
`,ve=`"""One visitor's showcase session in the browser: the world, memory, and episodes.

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
`,je="",Ne=`"""Robots for the MuJoCo world, from MuJoCo Menagerie (public/mujoco/<dir>/, see scripts/vendor_menagerie.py).

A robot file is attached into the scene under a prefix, so two copies can share one scene (bimanual).
Names in Arm (joints, actuators, bodies) are as in the robot's own XML; the world adds the prefix.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Robot:
    dir: str                       # public/mujoco/<dir>
    xml: str                       # robot file inside it
    root: str                      # root body to attach
    prefix: str                    # e.g. "panda/"
    pos: tuple = (0.0, 0.0, 0.0)
    rpy: tuple = (0.0, 0.0, 0.0)
    key: str | None = "home"       # keyframe with the start pose


@dataclass
class Arm:
    name: str
    robot: int                     # index into Embodiment.robots
    joints: list[str]
    actuators: list[str]
    hand: str                      # body the tool point and held objects hang from
    tcp: tuple                     # tool point in the hand frame
    fingers: list[str]             # finger bodies: both must touch to hold
    gripper_actuator: str
    open_ctrl: float
    closed_ctrl: float
    finger_joints: list[str] = field(default_factory=list)
    finger_open: float = 0.04      # finger joint value when open / closed
    finger_closed: float = 0.0
    down_rpy: tuple = (math.pi, 0.0, 0.0)    # hand orientation that points the tool straight down
    home: tuple | None = None      # joint values; None: the robot file's keyframe
    gripper: str = "parallel"
    orient: bool = True
    max_width: float = 0.08


@dataclass
class Embodiment:
    name: str
    label: str
    robots: list[Robot]
    arms: list[Arm]
    tabletop: bool = True
    kind: str = "arm"
    tint: str | None = None
    table_front: float = -0.6      # x of the table edge nearest the robot
    floor_z: float = -0.75
    scene_offset: tuple = (0.0, 0.0)
    extra: dict = field(default_factory=dict)


def _panda(prefix="panda/", pos=(-0.45, 0.0, 0.0), name="arm", rpy=(0.0, 0.0, 0.0)):
    return Robot("franka_emika_panda", "panda.xml", "link0", prefix, pos, rpy), Arm(
        name=name, robot=0, joints=[f"joint{i}" for i in range(1, 8)], actuators=[f"actuator{i}" for i in range(1, 8)],
        hand="hand", tcp=(0.0, 0.0, 0.1034), fingers=["left_finger", "right_finger"],
        gripper_actuator="actuator8", open_ctrl=255.0, closed_ctrl=0.0, finger_joints=["finger_joint1", "finger_joint2"],
        home=(0.0, -0.4, 0.0, -2.2, 0.0, 1.8, 0.785))       # same as the PyBullet showcase


_r, _a = _panda()
EMBODIMENTS = {
    "panda": Embodiment("panda", "Franka Panda", robots=[_r], arms=[_a]),
}
`,Ee=`"""The MuJoCo side of the world, on the mujoco package: compile scenes, step, IK, contacts, grasp welds,
checkpoints, and the geometry and poses a renderer draws.

A line-for-line port of site/frontend/src/mj/sim_host.js (the browser's host on MuJoCo's WASM build), so
world.py runs unchanged in both places. Results come back the way Pyodide hands JS values to Python:
lists with .to_py() and objects with attributes.
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

GEOM_TYPES = ["plane", "hfield", "sphere", "capsule", "ellipsoid", "cylinder", "box", "mesh"]


class L(list):
    """A list that also answers .to_py(), like a JS array seen from Pyodide."""

    def to_py(self):
        return list(self)


class O(dict):
    """A dict that also answers attribute access, like a JS object seen from Pyodide."""

    __getattr__ = dict.__getitem__

    def to_py(self):
        return dict(self)


def _l(a) -> L:
    return L(float(v) for v in np.ravel(a))


class SimHost:
    def __init__(self, robots_dir: str | None = None):
        self.assets: dict[str, bytes] = {}
        self.model = self.data = self.kin = None
        if robots_dir:
            self.load_robots(robots_dir)

    def load_robots(self, robots_dir: str) -> None:
        """Robot meshes, under the names the scene XML uses: robots/<dir>/<file> (as the browser loader does)."""
        root = Path(robots_dir)
        for d in json.loads((root / "index.json").read_text())["robots"]:
            for f in json.loads((root / d / "SOURCE.json").read_text())["files"]:
                if f.endswith((".stl", ".obj", ".msh", ".png")):
                    self.addFile(f"robots/{d}/{f}", (root / d / f).read_bytes())

    # --- files, compile ------------------------------------------------------------------------------
    def addFile(self, path: str, data: bytes) -> None:
        self.assets[path] = bytes(data)

    def compile(self, path: str) -> O:
        self.model = mujoco.MjModel.from_xml_string(self.assets[path].decode(), self.assets)
        self.data = mujoco.MjData(self.model)
        self.kin = mujoco.MjData(self.model)          # physics-free copy for IK
        mujoco.mj_forward(self.model, self.data)
        m = self.model
        return O(nq=m.nq, nv=m.nv, nu=m.nu, ngeom=m.ngeom, neq=m.neq, timestep=m.opt.timestep)

    def id(self, kind: str, name: str) -> int:
        return mujoco.mj_name2id(self.model, getattr(mujoco.mjtObj, f"mjOBJ_{kind.upper()}"), name)

    def name(self, kind: str, i: int) -> str | None:
        return mujoco.mj_id2name(self.model, getattr(mujoco.mjtObj, f"mjOBJ_{kind.upper()}"), i)

    @property
    def time(self) -> float:
        return self.data.time

    # --- joints, actuators ---------------------------------------------------------------------------
    def joint(self, name: str) -> O:
        j = self.id("joint", name)
        if j < 0:
            raise ValueError(f"no joint {name}")
        m = self.model
        lo, hi = (float(v) for v in m.jnt_range[j])
        return O(id=j, qadr=int(m.jnt_qposadr[j]), dadr=int(m.jnt_dofadr[j]), range=L([lo, hi]),
                 limited=bool(m.jnt_limited[j]) if hasattr(m, "jnt_limited") else lo < hi)

    def actuator(self, name: str) -> int:
        return self.id("actuator", name)

    def getQ(self, adrs) -> L:
        return L(float(self.data.qpos[int(a)]) for a in adrs)

    def setQ(self, adrs, q) -> None:
        for a, v in zip(adrs, q):
            self.data.qpos[int(a)] = v
        mujoco.mj_forward(self.model, self.data)

    def setCtrl(self, ids, values) -> None:
        for i, v in zip(ids, values):
            self.data.ctrl[int(i)] = v

    def getCtrl(self, ids) -> L:
        return L(float(self.data.ctrl[int(i)]) for i in ids)

    def resetKey(self, i: int) -> None:
        mujoco.mj_resetDataKeyframe(self.model, self.data, i)
        mujoco.mj_forward(self.model, self.data)

    def step(self, n: int = 1) -> float:
        for _ in range(int(n)):
            mujoco.mj_step(self.model, self.data)
        return self.data.time

    # --- poses (quaternions x y z w, like three.js) ----------------------------------------------------
    def site(self, i: int) -> O:
        return O(pos=_l(self.data.site_xpos[i]), quat=L(_mat2quat(self.data.site_xmat[i])))

    def body(self, i: int) -> O:
        w, x, y, z = (float(v) for v in self.data.xquat[i])
        return O(pos=_l(self.data.xpos[i]), quat=L([x, y, z, w]))

    def setBody(self, i: int, pos, quat=None) -> None:
        m, d = self.model, self.data
        j = m.body_jntadr[i]
        a, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
        d.qpos[a:a + 3] = pos
        if quat is not None:
            d.qpos[a + 3:a + 7] = [quat[3], quat[0], quat[1], quat[2]]
        d.qvel[v:v + 6] = 0
        mujoco.mj_forward(m, d)

    def bodyAabb(self, i: int, group: int = -1) -> L:
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for g in range(self.model.ngeom):
            if self.model.geom_bodyid[g] != i or (group >= 0 and self.model.geom_group[g] != group):
                continue
            self._geom_aabb(g, lo, hi)
        return L([_l(lo), _l(hi)])

    def geomAabb(self, g: int) -> L:
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        self._geom_aabb(g, lo, hi)
        return L([_l(lo), _l(hi)])

    def geomsOf(self, i: int) -> L:
        return L(g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == i)

    def geomRgba(self, g: int) -> L:
        m = self.model
        own = [float(v) for v in m.geom_rgba[g]]
        mat = m.geom_matid[g]
        default = own == [0.5, 0.5, 0.5, 1.0]
        return L(float(v) for v in m.mat_rgba[mat]) if mat >= 0 and default else L(own)

    def bodyOfGeom(self, g: int) -> int:
        return int(self.model.geom_bodyid[g])

    def rootOf(self, i: int) -> int:
        return int(self.model.body_rootid[i])

    # --- damped least squares IK for one site over the given joints; the main state is untouched -------
    def ik(self, site_id: int, joints, pos, quat=None, seed=None, iters: int = 80) -> O:
        m, kin = self.model, self.kin
        kin.qpos[:] = self.data.qpos
        if seed is not None:
            for j, q in zip(joints, seed):
                kin.qpos[j.qadr] = q
        tq = _normalize(np.array(quat, dtype=float)) if quat is not None else None      # x y z w
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        dadr = [j.dadr for j in joints]
        err, best = np.inf, None
        for it in range(iters + 1):
            mujoco.mj_kinematics(m, kin)
            mujoco.mj_comPos(m, kin)
            ep = np.array(pos, dtype=float) - kin.site_xpos[site_id]
            cq = np.array(_mat2quat(kin.site_xmat[site_id]))
            eo = _quat_err(tq, cq) if tq is not None else None
            e = np.linalg.norm(ep) + (0.05 * (1 - abs(float(np.dot(tq, cq)))) if tq is not None else 0)
            if e < err:
                err, best = e, [float(kin.qpos[j.qadr]) for j in joints]
            if it == iters or (np.linalg.norm(ep) < 1e-4 and (eo is None or np.linalg.norm(eo) < 1e-3)):
                break
            mujoco.mj_jacSite(m, kin, jacp, jacr, site_id)
            if tq is not None:      # orientation rows weighted down
                J = np.vstack([jacp[:, dadr], 0.5 * jacr[:, dadr]])
                r = np.concatenate([ep, 0.5 * eo])
            else:
                J, r = jacp[:, dadr], ep
            dq = J.T @ np.linalg.solve(J @ J.T + 0.03 ** 2 * np.eye(len(r)), r)
            dq *= min(1.0, 0.25 / max(float(np.max(np.abs(dq))), 1e-9))
            for j, d in zip(joints, dq):
                q = kin.qpos[j.qadr] + d
                if j.limited:
                    q = min(max(q, j.range[0]), j.range[1])
                kin.qpos[j.qadr] = q
        return O(q=L(best), err=float(err))

    # contacts: [geom1, geom2, normal x, normal y, normal z, dist] (normal points from geom1 to geom2)
    def contacts(self) -> L:
        d, out = self.data, L()
        for i in range(d.ncon):
            c = d.contact[i]
            out.append(L([int(c.geom1), int(c.geom2), float(c.frame[0]), float(c.frame[1]), float(c.frame[2]), float(c.dist)]))
        return out

    # grasp welds: an equality defined inactive in the XML, switched on holding body2 where it is now
    def weld(self, name: str, active: bool) -> None:
        m = self.model
        e = self.id("equality", name)
        if e < 0:
            raise ValueError(f"no equality {name}")
        if active:
            a, b = self.body(int(m.eq_obj1id[e])), self.body(int(m.eq_obj2id[e]))
            inv = _conj(np.array(a.quat))
            rel = _rotate(inv, np.array(b.pos) - np.array(a.pos))
            rq = _mulq(inv, np.array(b.quat))     # x y z w
            row = [0, 0, 0, *rel, rq[3], rq[0], rq[1], rq[2], 1]
            m.eq_data[e, :len(row)] = row
        self.data.eq_active[e] = 1 if active else 0

    # checkpoints: everything that changes while running
    def save(self) -> O:
        d, m = self.data, self.model
        return O(time=d.time, qpos=d.qpos.copy(), qvel=d.qvel.copy(), ctrl=d.ctrl.copy(), act=d.act.copy(),
                 eq=d.eq_active.copy(), eqd=m.eq_data.copy())

    def load(self, s) -> None:
        d, m = self.data, self.model
        d.time = s["time"]
        d.qpos[:], d.qvel[:], d.ctrl[:], d.act[:] = s["qpos"], s["qvel"], s["ctrl"], s["act"]
        d.eq_active[:], m.eq_data[:] = s["eq"], s["eqd"]
        mujoco.mj_forward(m, d)

    # renderer: visual geoms (groups 0-2) with primitive sizes or mesh arrays, and their poses per frame
    def sceneGeoms(self, max_group: int = 2) -> L:
        m, out = self.model, L()
        for g in range(m.ngeom):
            if m.geom_group[g] > max_group:
                continue
            rgba = self.geomRgba(g)
            if rgba[3] == 0:
                continue
            kind = GEOM_TYPES[m.geom_type[g]]
            v = O(id=g, geom=kind, rgba=rgba, size=_l(m.geom_size[g]), body=self.name("body", int(m.geom_bodyid[g])) or "world")
            if kind == "mesh":
                k = m.geom_dataid[g]
                va, vn, fa, fn = m.mesh_vertadr[k], m.mesh_vertnum[k], m.mesh_faceadr[k], m.mesh_facenum[k]
                v["vert"] = m.mesh_vert[va:va + vn].astype(np.float32).ravel()
                v["face"] = m.mesh_face[fa:fa + fn].astype(np.uint32).ravel()
            out.append(v)
        return out

    def poses(self, ids) -> np.ndarray:
        """x y z qx qy qz qw per geom."""
        out = np.zeros((len(ids), 7), dtype=np.float32)
        for i, g in enumerate(ids):
            out[i, :3] = self.data.geom_xpos[g]
            out[i, 3:] = _mat2quat(self.data.geom_xmat[g])
        return out.ravel()

    def _geom_aabb(self, g: int, lo: np.ndarray, hi: np.ndarray) -> None:
        # model.geom_aabb: center(3) half-size(3) in the geom frame
        c, h = self.model.geom_aabb[g, :3], self.model.geom_aabb[g, 3:]
        p, R = self.data.geom_xpos[g], self.data.geom_xmat[g].reshape(3, 3)
        mid, ext = p + R @ c, np.abs(R) @ h
        np.minimum(lo, mid - ext, out=lo)
        np.maximum(hi, mid + ext, out=hi)


# --- small math (quaternions are x y z w, like three.js) ----------------------------------------------
def _normalize(q):
    return q / np.linalg.norm(q)


def _conj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def _mulq(a, b):
    return np.array([a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
                     a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]])


def _rotate(q, v):
    return [float(x) for x in _mulq(_mulq(q, [*v, 0]), _conj(q))[:3]]


def _quat_err(t, c):
    """Rotation vector taking the current orientation c to the target t."""
    d = _mulq(t, _conj(c))
    if d[3] < 0:
        d = -d
    s = np.linalg.norm(d[:3])
    if s < 1e-9:
        return np.zeros(3)
    return d[:3] / s * 2 * np.arctan2(s, d[3])


def _mat2quat(m) -> list[float]:
    a, b, c, d, e, f, g, h, i = (float(v) for v in np.ravel(m))
    tr = a + e + i
    if tr > 0:
        s = np.sqrt(tr + 1) * 2
        q = [(h - f) / s, (c - g) / s, (d - b) / s, s / 4]
    elif a > e and a > i:
        s = np.sqrt(1 + a - e - i) * 2
        q = [s / 4, (b + d) / s, (c + g) / s, (h - f) / s]
    elif e > i:
        s = np.sqrt(1 + e - a - i) * 2
        q = [(b + d) / s, s / 4, (f + h) / s, (c - g) / s]
    else:
        s = np.sqrt(1 + i - a - e) * 2
        q = [(c + g) / s, (f + h) / s, s / 4, (d - b) / s]
    n = np.linalg.norm(q)
    return [float(v / n) for v in q]
`,qe=`"""The API that LLM-written code calls. Same functions on every embodiment.

(Browser copy of site/backend/app/sim/robot_api.py, on the MuJoCo world.)

Every motion/gripper call takes an optional \`arm\`. Without it: the arm holding something
keeps going; otherwise move_to picks the arm whose base is nearest the target, and
grasp/release use the arm that moved last.
"""

from __future__ import annotations

import math

import numpy as np

from .robot_doc import ARTICULATED_DOC, MOBILE_DOC
from .world import ArmState, World, quat_from_euler

API_DOC = """\\
Robot API (call as \`robot.<fn>\`). World frame: +x forward (away from the robot's start), +y left, +z up, {zero}. Units: meters, radians.
- robot.arms() -> arm names, e.g. ["arm"] or ["left", "right"].
- robot.best_arm(points) -> the arm whose base is nearest the given [x, y, z] points (e.g. pick and place positions).
- robot.can_reach(xyz, arm=None) -> True if that arm (default: best_arm) can reach xyz pointing down, and the point 10 cm above it.
  On two-armed robots each arm reaches mostly its own side: to move an object across, set it down in the middle and use the other arm.
- robot.objects() -> list of object names in the scene.
- robot.get_object(name) -> {name, position [x,y,z] (center; for containers the bottom center), yaw, dimensions [dx,dy,dz], top_z,
  grasp_point [x,y,z] (where to close the fingers; differs from position for curved objects), grasp_yaw, container}.
- robot.get_state(arm=None) -> {arm, tcp_position, holding, gripper, arms: {name: {tcp_position, holding}}}.
- robot.move_to(xyz, arm=None): move the tool point in a straight line to [x, y, z], keeping orientation. Returns True if reached.
- robot.top_grasp(yaw=0.0, arm=None): point the tool straight down, fingers closing along world direction \`yaw\`.
  get_object(name)["grasp_yaw"] is the direction across the object's narrow side.
- robot.open_gripper(arm=None): release whatever is held.
- robot.close_gripper(arm=None): grasp the object at the tool point. Returns its name, or None.
- robot.home(arm=None): return one arm (or all) to the start pose.
\`arm\` is optional: without it the arm holding something keeps going, otherwise the arm nearest the target is used.
The tool point must be at the object's center height (or its top for suction) to grasp it.
Place objects by moving above the target, lowering until the held object is just above the surface, then opening.
\`math\` and \`np\` are available. Use print() to report what you observe.
"""


class RobotAPI:
    def __init__(self, world: World):
        self._w = world
        self._active = next(iter(world.arms))
        self._yaw: float | None = None      # last requested top-grasp yaw, applied to whichever arm moves

    # --- arm selection -------------------------------------------------------------
    def _arm(self, arm: str | None, target=None) -> ArmState:
        arms = self._w.arms
        if arm is not None:
            if arm not in arms:
                raise ValueError(f"unknown arm {arm!r}; arms: {list(arms)}")
            return self._use(arms[arm])
        holder = arms[self._active] if arms[self._active].attached else next(
            (a for a in arms.values() if a.attached), None)
        if holder or target is None or len(arms) == 1:
            return self._use(holder or arms[self._active])
        free = [a for a in arms.values() if not a.attached]
        return self._use(min(free, key=lambda a: float(np.linalg.norm(self._w.arm_base_xy(a) - np.array(target[:2])))))

    def _use(self, arm: ArmState) -> ArmState:
        prev = self._w.arms[self._active]
        if arm is not prev and not prev.attached and len(self._w.arms) > 1:
            self._w.move_joints(prev, prev.home)   # park the other arm out of the way
        self._active = arm.spec.name
        return arm

    # --- queries ---------------------------------------------------------------------
    def doc(self) -> str:
        """The API text for this robot and scene."""
        w = self._w
        zero = "the floor at z=0 (counters and the island top out at z=0.9)" if w.kind == "kitchen" else "table top at z=0"
        text = API_DOC.replace("{zero}", zero)
        if w.mobile:
            text += MOBILE_DOC.replace("{reach}", "0.7" if w.emb.kind == "mobile" else "0.45")
        if w.units:
            text += ARTICULATED_DOC
        return text

    def arms(self) -> list[str]:
        return list(self._w.arms)

    def can_reach(self, xyz, arm: str | None = None) -> bool:
        a = self._w.arms[arm or self.best_arm([xyz])]
        for dz in (0.0, 0.1):
            p = [float(xyz[0]), float(xyz[1]), float(xyz[2]) + dz]
            if self._w._ik(a, p, self._w.best_down_quat(a, p, self._w.ee_yaw(a, self._yaw or 0.0)), full=True)[1] > 0.01:
                return False
        return True

    def best_arm(self, points) -> str:
        c = np.mean([np.array(p[:2], dtype=float) for p in points], axis=0)
        return min(self._w.arms.values(), key=lambda a: float(np.linalg.norm(self._w.arm_base_xy(a) - c))).spec.name

    def objects(self) -> list[str]:
        return list(self._w.objects)

    def get_object(self, name: str) -> dict:
        return self._w.object_info(name)

    def get_state(self, arm: str | None = None) -> dict:
        w = self._w
        a = w.arms[arm] if arm else w.arms[self._active]
        per = {k: {"tcp_position": [round(x, 3) for x in w.tcp_pose(v)[0]],
                   "holding": v.attached[0] if v.attached else None} for k, v in w.arms.items()}
        out = {"arm": a.spec.name, **per[a.spec.name], "gripper": a.spec.gripper, "arms": per, "mobile": w.mobile}
        if w.mobile:
            out["base"] = [round(v, 3) for v in w.base_pose]
        return out

    # --- motion ----------------------------------------------------------------------
    def move_to(self, xyz, arm: str | None = None) -> bool:
        xyz = [float(v) for v in xyz]
        if len(xyz) != 3:
            raise ValueError("move_to expects [x, y, z]")
        xyz[2] = max(xyz[2], 0.005)
        a = self._arm(arm, xyz)
        self._w.publish({"type": "target", "pos": xyz, "arm": a.spec.name})
        quat = self._w.best_down_quat(a, xyz, self._w.ee_yaw(a, self._yaw)) if self._yaw is not None and not a.attached else None
        ok = self._w.move_tcp(a, xyz, quat)
        if not ok:
            got = [round(v, 3) for v in self._w.tcp_pose(a)[0]]
            print(f"move_to: WARNING {a.spec.name} did not reach {[round(v, 3) for v in xyz]}; stopped at {got}")
        return ok

    def top_grasp(self, yaw: float = 0.0, arm: str | None = None) -> bool:
        self._yaw = float(yaw)
        a = self._arm(arm)
        pos = self._w.tcp_pose(a)[0]
        quat = self._w.best_down_quat(a, pos, self._w.ee_yaw(a, self._yaw))
        return True if quat is None else self._w.move_tcp(a, pos, quat)

    def side_grasp(self, yaw: float = 0.0, arm: str | None = None, pitch: float = 0.0) -> bool:
        a = self._arm(arm)
        if not a.spec.orient:
            return True
        quat = quat_from_euler([0.0, math.pi / 2 + float(pitch), float(yaw)])
        self._yaw = None
        return self._w.move_tcp(a, self._w.tcp_pose(a)[0], quat)

    def move_base(self, x: float, y: float, yaw: float = 0.0) -> bool:
        ok, why = self._w.move_base(float(x), float(y), float(yaw))
        if not ok:
            print(f"move_base: WARNING {why}")
        return ok

    def go_to(self, name: str, standoff: float | None = None) -> bool:
        if not self._w.mobile:
            return True
        pose = self._w.stand_point(name, standoff)
        if pose is None:
            print(f"go_to: WARNING no free spot in front of {name}")
            return False
        return self.move_base(*pose)

    def open_gripper(self, arm: str | None = None) -> None:
        self._w.grip(self._arm(arm), False)

    def close_gripper(self, arm: str | None = None) -> str | None:
        a = self._arm(arm)
        name = self._w.grip(a, True)
        print(f"close_gripper: {a.spec.name} holding {name}" if name else
              f"close_gripper: WARNING {a.spec.name} grasped nothing")
        return name

    def home(self, arm: str | None = None) -> bool:
        targets = [self._w.arms[arm]] if arm else list(self._w.arms.values())
        for a in targets:
            self._w.move_joints(a, a.home)
        return True


def pick_and_place(robot: RobotAPI, obj: str, target: str) -> bool:
    """Reference skill used by the scripted policy. Mirrors the mock LLM's code (llm/client.py)."""
    o, t = robot.get_object(obj), robot.get_object(target)
    first, second = robot.best_arm([o["position"]]), robot.best_arm([t["position"]])
    if first == second:
        return _move(robot, obj, target, first)
    # each arm works its own side: set it down mid-table and let the other arm finish
    mid = _free_spot(robot, (o["position"][0] + t["position"][0]) / 2, o["position"][2] - o["dimensions"][2] / 2)
    return _move(robot, obj, mid, first) and _move(robot, obj, target, second)


def _free_spot(robot: RobotAPI, x: float, z: float = 0.0) -> list[float]:
    """A clear spot at y=0 on the surface at height z (the table, or a counter in the kitchen)."""
    others = [robot.get_object(n)["position"] for n in robot.objects() if robot.get_object(n)["kind"] in ("object", "container")]
    for dx in (0.0, 0.06, -0.06, 0.12):
        spot = [x + dx, 0.0, z]
        if all(np.hypot(p[0] - spot[0], p[1]) > 0.08 for p in others):
            return spot
    return [x, 0.0, z]


def _move(robot: RobotAPI, obj: str, target, arm: str) -> bool:
    """Pick obj and put it on target (an object name, or a table point [x, y, 0])."""
    if robot.get_state()["mobile"]:
        robot.go_to(obj)
    o = robot.get_object(obj)
    x, y, z = o["grasp_point"]
    robot.move_to([x, y, z + 0.1], arm=arm)
    robot.open_gripper(arm=arm)
    robot.top_grasp(o["grasp_yaw"], arm=arm)
    suction = robot.get_state(arm)["gripper"] == "suction"
    robot.move_to([x, y, o["top_z"] if suction else z], arm=arm)
    if not robot.close_gripper(arm=arm):
        return False
    robot.move_to([x, y, z + 0.1], arm=arm)
    if isinstance(target, str):
        if robot.get_state()["mobile"]:
            robot.go_to(target)
        t = robot.get_object(target)
        tx, ty, _ = t["position"]
        base = t["position"][2] + 0.02 if t["container"] else t["top_z"] + 0.01
    else:
        tx, ty, base = target[0], target[1], target[2] + 0.005
    place_z = base + o["dimensions"][2] / 2 + (o["dimensions"][2] / 2 if suction else 0)
    robot.move_to([tx, ty, place_z + 0.08], arm=arm)
    robot.move_to([tx, ty, place_z], arm=arm)
    robot.open_gripper(arm=arm)
    robot.move_to([tx, ty, place_z + 0.08], arm=arm)
    return True


def open_unit(robot: RobotAPI, name: str, fraction: float | None = None) -> bool:
    """Reference skill: grab the handle, pull a drawer straight out or swing a door around its hinge."""
    if robot.get_state()["mobile"]:
        robot.go_to(name)
    o = robot.get_object(name)
    h, n = np.array(o["handle"]), np.array(o["front_normal"])
    arm = robot.best_arm([o["handle"]])
    yaw0 = math.atan2(-n[1], -n[0])
    robot.open_gripper(arm=arm)
    robot.move_to(list(h + n * 0.15), arm=arm)
    robot.side_grasp(yaw0, arm=arm)
    robot.move_to(list(h + n * 0.15), arm=arm)
    robot.move_to(list(h), arm=arm)
    if robot.close_gripper(arm=arm) != name:
        return False
    fraction = fraction or (0.8 if o["joint"] == "prismatic" else 0.6)   # doors: far enough to reach inside
    q = o["open_limit"] * fraction
    if o["joint"] == "prismatic":
        steps = [(h + n * abs(q) * k / 4, n) for k in range(1, 5)]
    else:
        hinge, axis = np.array(o["hinge"]), np.array(o["axis"]) / np.linalg.norm(o["axis"])

        def rot(v, a):   # Rodrigues: v turned by a around axis
            return v * math.cos(a) + np.cross(axis, v) * math.sin(a) + axis * np.dot(axis, v) * (1 - math.cos(a))
        steps = [(hinge + rot(h - hinge, q * k / 8), rot(n, q * k / 8)) for k in range(1, 9)]
    for p, nk in steps:   # keep the gripper pointing into the handle as the front turns
        robot.side_grasp(math.atan2(-nk[1], -nk[0]), arm=arm, pitch=math.asin(max(-1.0, min(1.0, nk[2]))))
        robot.move_to(list(p), arm=arm)
    robot.open_gripper(arm=arm)
    p, nk = steps[-1]
    robot.move_to(list(p + nk * 0.1), arm=arm)
    return robot.get_object(name)["open_fraction"] >= 0.45
`,Te=`"""Extra API text for mobile robots and scenes with things that open (added by RobotAPI.doc())."""

MOBILE_DOC = """\\
Mobile base (this robot can drive; arms only reach about {reach} m from the base, so drive first):
- robot.go_to(name, standoff=None): park the base in front of an object or appliance, facing it. Returns True if it got there.
- robot.move_base(x, y, yaw): drive to a pose on the floor along a collision-free path.
- robot.get_state()["base"] -> [x, y, yaw] of the base.
"""

ARTICULATED_DOC = """\\
Things that open (kind "articulated": oven, drawer, cabinet, fridge, microwave). get_object() also returns:
  handle [x,y,z], front_normal (points out of the closed front), joint ("revolute" or "prismatic"), axis,
  hinge (a point on the hinge axis, revolute only), joint_position, open_limit, open_fraction (0 closed, 1 open).
- robot.side_grasp(yaw, arm=None, pitch=0): point the tool along world direction \`yaw\`, tilted down by \`pitch\` (to grasp a handle on a front).
  close_gripper() at a handle grabs it; moving the tool then pulls the door or drawer. A drawer slides along
  front_normal; a door swings on an arc around its hinge axis. open_gripper() lets go.
"""
`,Oe=`"""Run LLM-written code against the robot API.

Visitors steer the model (task text, corrections), so model code is untrusted. Layers:
1. The process that runs it holds no secrets: the server has no model keys (models run in the visitor's browser).
2. Code is checked before it runs (check()): no attributes starting with "_" (how Python sandbox
   escapes walk from any object to os.environ) and no dunder names; no file or ctypes attributes;
   no str.format (it can reach attributes from inside a string).
3. Builtins are a small whitelist; numpy is replaced by a numeric-only stand-in (no file I/O, no ctypes).
4. Deployment: workers run as an unprivileged user in a read-only container with no route out but the
   gateway (site/docker-compose.prod.yml).
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import io
import math
import traceback
from types import SimpleNamespace

import numpy

from ..errors import Interrupted, Stopped

_SAFE = ["abs", "all", "any", "bool", "dict", "enumerate", "filter", "float", "int", "isinstance",
         "len", "list", "map", "max", "min", "print", "range", "reversed", "round", "set", "sorted",
         "str", "sum", "tuple", "zip", "ValueError", "KeyError", "IndexError", "TypeError", "Exception",
         "RuntimeError", "ZeroDivisionError", "True", "False", "None"]

# attributes that reach files, memory or Python internals from ordinary-looking objects
_BLOCKED_ATTRS = {
    "format", "format_map", "tofile", "dump", "dumps", "ctypes", "ctypeslib", "lib", "load", "loads", "save",
    "savez", "savez_compressed", "savetxt", "loadtxt", "fromfile", "genfromtxt", "memmap", "fromregex",
    "f_globals", "f_locals", "f_back", "gi_frame", "gi_code", "cr_frame", "tb_frame", "mro", "func_globals",
}

# numpy, numeric parts only
_NP_NAMES = [
    "array", "asarray", "zeros", "ones", "full", "eye", "linspace", "arange", "dot", "cross", "outer",
    "clip", "sqrt", "square", "exp", "log", "sin", "cos", "tan", "arcsin", "arccos", "arctan", "arctan2",
    "hypot", "deg2rad", "rad2deg", "radians", "degrees", "pi", "e", "inf", "mean", "median", "std", "sum",
    "prod", "abs", "absolute", "min", "max", "minimum", "maximum", "argmin", "argmax", "round", "floor",
    "ceil", "sign", "where", "isclose", "allclose", "concatenate", "stack", "vstack", "hstack", "interp",
    "cumsum", "diff", "sort", "argsort", "unwrap", "float64", "int64",
]
np = SimpleNamespace(**{n: getattr(numpy, n) for n in _NP_NAMES},
                     linalg=SimpleNamespace(norm=numpy.linalg.norm, inv=numpy.linalg.inv, det=numpy.linalg.det,
                                            solve=numpy.linalg.solve))
_ALLOWED_IMPORTS = {"math": math, "numpy": np}


class UnsafeCode(Exception):
    """Model code used something the sandbox does not allow."""


def check(code: str) -> None:
    """Reject code that could reach outside the robot API. Raises UnsafeCode with a readable reason."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise UnsafeCode(f"syntax error: {e.msg} (line {e.lineno})") from None
    for node in ast.walk(tree):
        name = None
        if isinstance(node, ast.Attribute):
            name = node.attr
            if name in _BLOCKED_ATTRS:
                raise UnsafeCode(f"'.{name}' is not allowed here (line {node.lineno})")
        elif isinstance(node, ast.Name):
            name = node.id
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            name = node.name
        elif isinstance(node, ast.arg):
            name = node.arg
        elif isinstance(node, ast.alias):
            name = node.name
        # attributes: nothing private (that is how escapes walk to os.environ); names: no dunders
        bad = name and (name.startswith("_") if isinstance(node, ast.Attribute) else name.startswith("__"))
        if bad:
            raise UnsafeCode(f"'{name}' is not allowed here (line {getattr(node, 'lineno', '?')})")
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            raise UnsafeCode("global/nonlocal are not allowed")


def _import(name, globals=None, locals=None, fromlist=(), level=0):
    if name in _ALLOWED_IMPORTS:
        return _ALLOWED_IMPORTS[name]
    raise ImportError(f"import of {name!r} is not allowed; math and numpy (as np) are available")


def make_namespace(**extra) -> dict:
    b = {k: getattr(builtins, k) for k in _SAFE if hasattr(builtins, k)}
    b["__import__"] = _import
    return {"__builtins__": b, "math": math, "np": np, **extra}


def strip_fences(text: str) -> str:
    if "\`\`\`" not in text:
        return text.strip()
    blocks = text.split("\`\`\`")[1::2]
    code = "\\n".join(b.split("\\n", 1)[1] if b.split("\\n", 1)[0].strip().isalpha() else b for b in blocks)
    return code.strip()


def run_code(code: str, ns: dict) -> tuple[str, str | None]:
    """Check, then execute code in ns. Returns (stdout, error or None). Interrupts propagate."""
    try:
        check(code)
    except UnsafeCode as e:
        return "", f"UnsafeCode: {e}"
    out = io.StringIO()
    err = None
    with contextlib.redirect_stdout(out):
        try:
            exec(compile(code, "<llm>", "exec"), ns)
        except (Interrupted, Stopped):
            raise
        except Exception:
            tb = traceback.format_exc().splitlines()
            frames = [l for l in tb if "<llm>" in l]
            err = "\\n".join(frames[-1:] + tb[-1:])
    return out.getvalue(), err
`,Ae=`"""Scenes: a list of objects on a table. Positions are in the world frame, table top at z=0."""

SCENES = {
    "cubes": {
        "label": "Three cubes",
        "objects": [
            {"name": "red cube", "shape": "box", "size": [0.045] * 3, "rgba": [0.85, 0.2, 0.2, 1], "pos": [0.05, -0.15, 0]},
            {"name": "green cube", "shape": "box", "size": [0.045] * 3, "rgba": [0.2, 0.7, 0.3, 1], "pos": [0.12, 0.05, 0]},
            {"name": "blue cube", "shape": "box", "size": [0.045] * 3, "rgba": [0.2, 0.35, 0.85, 1], "pos": [-0.02, 0.18, 0]},
        ],
    },
    "sort": {
        "label": "Blocks and bowls",
        "objects": [
            {"name": "orange block", "shape": "box", "size": [0.04, 0.04, 0.04], "rgba": [1.0, 0.6, 0.0, 1], "pos": [0.0, -0.05, 0]},
            {"name": "purple block", "shape": "box", "size": [0.04, 0.04, 0.04], "rgba": [0.55, 0.3, 0.75, 1], "pos": [0.1, 0.08, 0]},
            {"name": "yellow cylinder", "shape": "cylinder", "radius": 0.022, "height": 0.06, "rgba": [0.95, 0.85, 0.2, 1], "pos": [-0.05, 0.1, 0]},
            {"name": "left bowl", "shape": "bowl", "radius": 0.07, "height": 0.04, "rgba": [0.8, 0.8, 0.8, 1], "pos": [0.05, 0.27, 0], "static": True},
            {"name": "right bowl", "shape": "bowl", "radius": 0.07, "height": 0.04, "rgba": [0.55, 0.55, 0.6, 1], "pos": [0.05, -0.27, 0], "static": True},
        ],
    },
    "kitchen": {
        "label": "Kitchen",
        "kind": "kitchen",
        "robot_start": (-1.25, 0.0, 0.0),
        "embodiments": ["mobile_panda", "g1"],
        "objects": [],   # built in kitchen.py
    },
}


def embodiments_for(scene: str) -> list[str]:
    from .embodiments import EMBODIMENTS
    spec = SCENES[scene]
    return spec.get("embodiments") or [n for n, e in EMBODIMENTS.items() if e.tabletop]
`,Se=`"""Tiny task parser shared by the scripted policy and the mock LLM."""

import re


def mentions(text: str, objects: list[str]) -> list[str]:
    """Objects mentioned in text, in order. Accepts a distinctive word ("red") for "red cube"."""
    t = text.lower()
    hits = []
    for name in objects:
        i = t.find(name)
        if i < 0:
            for word in name.split():
                if sum(word in o.split() for o in objects) == 1:
                    m = re.search(rf"\\b{re.escape(word)}\\b", t)
                    if m:
                        i = m.start()
                        break
        if i >= 0:
            hits.append((i, name))
    return [n for _, n in sorted(hits)]


def pick_place_pairs(text: str, objects: list[str]) -> list[tuple[str, str]]:
    """'put the red cube on the blue cube' -> [(red cube, blue cube)]. Chains pair consecutively."""
    names = mentions(text, objects)
    if len(names) < 2:
        return []
    if re.search(r"\\bstack\\b", text.lower()) and len(names) > 2:
        # "stack red, green, blue": first goes on top
        return [(names[i], names[i + 1]) for i in range(len(names) - 2, -1, -1)]
    pairs = []
    for i in range(0, len(names) - 1, 2):
        pairs.append((names[i], names[i + 1]))
    return pairs
`,Pe=`"""MuJoCo world: robots at a table with scene objects.

Runs in the browser (Pyodide; the host is site/frontend/src/mj/sim_host.js on MuJoCo's WASM build) and locally
(the host is sim/host.py on the mujoco package). Tight loops (stepping, IK, contacts) live in the host; this
file keeps the logic. It calls \`publish(msg)\` with scene/frame messages and \`on_step()\` while running.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Callable

import sys
from pathlib import Path

import numpy as np

try:
    from pyodide.ffi import to_js
except ImportError:          # local: the host takes Python values
    def to_js(x):
        return x

from .embodiments import EMBODIMENTS, Arm, Embodiment
from .scenes import SCENES

# robot files: in the browser the loader copies them into Pyodide's file system; locally they ship with the package
ROBOTS = "/mujoco" if sys.platform == "emscripten" else str(Path(__file__).resolve().parents[1] / "assets" / "mujoco")
FRAME_HZ = 30
MAX_QDOT = 2.4                  # rad/s: joint targets are rate-limited so an IK branch flip can't swing the arm
TABLE_BACK, TABLE_HALF_Y, TABLE_T = 0.6, 0.5, 0.04
WOOD, TILE = "0.62 0.52 0.40 1", "0.86 0.85 0.83 1"


def J(x):
    return to_js(x)


@dataclass
class ArmState:
    spec: Arm
    joints: list                 # host joint records
    qadr: list[int]
    acts: list[int]
    grip_act: int
    site: int
    hand: int
    fingers: set[int]
    base_xy: np.ndarray
    home: list[float] = field(default_factory=list)
    finger_qadr: list[int] = field(default_factory=list)
    finger_frac: float = 0.0     # 0 open, 1 closed
    attached: tuple | None = None   # (object name, weld name)
    close_dir: tuple = (0.0, 1.0, 0.0)
    cmd: list | None = None      # current joint targets


class World:
    def __init__(self, embodiment: str = "panda", scene: str = "cubes",
                 publish: Callable[[dict], None] | None = None, on_step: Callable[[], None] | None = None,
                 realtime: bool = True, speed: float = 1.0, host=None):
        if host is None and sys.platform == "emscripten":
            import js
            host = js.simHost
        elif host is None:
            from .host import SimHost
            host = SimHost(ROBOTS)
        self.h = host
        self.emb: Embodiment = EMBODIMENTS[embodiment]
        self.scene_name = scene
        self.publish = publish or (lambda msg: None)
        self.on_step = on_step or (lambda: None)
        self.speed = speed
        spec = SCENES[scene]
        self.kind = spec.get("kind", "tabletop")
        self.base_pose = [0.0, 0.0, 0.0]
        self.objects: dict[str, int] = {}        # name -> body id
        self.static: set[str] = set()
        self.kinds: dict[str, str] = {}
        self.dims: dict[str, list[float]] = {}
        self.units: dict[str, dict] = {}
        self.grasp_local: dict[str, list] = {}
        self.arms: dict[str, ArmState] = {}
        self.steps = 0
        self._build()

    # --- construction -----------------------------------------------------------------------------
    def _build(self) -> None:
        h = self.h
        for i, r in enumerate(self.emb.robots):
            h.addFile(f"robot{i}.xml", self._robot_xml(i).encode())
        h.addFile("scene.xml", self._scene_xml().encode())
        info = h.compile("scene.xml")
        self.hz = round(1 / info.timestep)
        self._frame_every = max(1, round(self.hz / FRAME_HZ))
        for o in self._scene_objects:
            self.objects[o["name"]] = h.id("body", o["name"])
        self.objects["table"] = h.id("body", "table")
        self.kinds["table"], self.dims["table"] = "surface", self._table_dims
        self.static.add("table")
        for a in self.emb.arms:
            self.arms[a.name] = self._make_arm(a)
        for arm in self.arms.values():
            h.setQ(J(arm.qadr), J(arm.home))
            self._drive(arm, arm.home)
        self._settle(int(0.3 * self.hz))
        geoms = h.sceneGeoms()
        self._geoms = geoms
        self._geom_ids = J([g.id for g in geoms])

    def _robot_xml(self, i: int) -> str:
        """The robot file with gravity compensation (like a real arm's controller) and a tool-point site."""
        r = self.emb.robots[i]
        root = ET.parse(f"{ROBOTS}/{r.dir}/{r.xml}").getroot()
        comp = root.find("compiler")
        if comp is not None and comp.get("meshdir"):
            comp.set("meshdir", f"robots/{r.dir}/{comp.get('meshdir')}")
        for b in root.iter("body"):
            b.set("gravcomp", "1")
            for a in self.emb.arms:
                if a.robot == i and b.get("name") == a.hand:
                    ET.SubElement(b, "site", name=f"tcp_{a.name}", pos=" ".join(map(str, a.tcp)), size="0.005")
        return ET.tostring(root, encoding="unicode")

    def _scene_xml(self) -> str:
        e = self.emb
        front = e.table_front
        hx, hy, ht = (TABLE_BACK - front) / 2, TABLE_HALF_Y, TABLE_T / 2
        leg_h = -e.floor_z - TABLE_T
        self._table_dims = [2 * hx, 2 * hy, TABLE_T]
        legs = "".join(f'<geom type="box" size="0.025 0.025 {leg_h / 2}" pos="{sx * (hx - 0.05)} {sy * (hy - 0.05)} {-ht - leg_h / 2}" rgba="{WOOD}" contype="0" conaffinity="0"/>'
                       for sx in (-1, 1) for sy in (-1, 1))
        robots = "".join(f'<model name="robot{i}" file="robot{i}.xml"/>' for i in range(len(e.robots)))
        attach = "".join(f'<frame pos="{" ".join(map(str, r.pos))}" euler="{" ".join(map(str, r.rpy))}">'
                         f'<attach model="robot{i}" body="{r.root}" prefix="{r.prefix}"/></frame>' for i, r in enumerate(e.robots))
        self._scene_objects = [dict(o) for o in SCENES[self.scene_name]["objects"]]
        objects = "".join(self._object_xml(o) for o in self._scene_objects)
        welds = "".join(f'<weld name="hold/{a.name}/{o["name"]}" body1="{e.robots[a.robot].prefix}{a.hand}" body2="{o["name"]}" active="false"/>'
                        for a in e.arms for o in self._scene_objects if not o.get("static"))
        return f"""<mujoco model="{self.scene_name}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <asset>{robots}</asset>
  <worldbody>
    <light pos="0.3 -0.5 2.5" dir="-0.1 0.2 -1" directional="true"/>
    <geom name="floor" type="plane" size="3 3 0.1" pos="0 0 {e.floor_z}" rgba="{TILE}"/>
    <body name="table" pos="{front + hx} 0 {-ht}">
      <geom name="table" type="box" size="{hx} {hy} {ht}" rgba="{WOOD}" friction="0.8 0.005 0.0001"/>{legs}
    </body>
    {attach}
    {objects}
  </worldbody>
  <equality>{welds}</equality>
</mujoco>"""

    def _object_xml(self, o: dict) -> str:
        x, y, z = o["pos"]
        x, y = x + self.emb.scene_offset[0], y + self.emb.scene_offset[1]
        rgba = " ".join(map(str, o.get("rgba", [0.7, 0.7, 0.7, 1])))
        name, mass = o["name"], o.get("mass", 0.1)
        grip = 'friction="1.0 0.005 0.0001" condim="4"'
        if o["shape"] == "box":
            sx, sy, sz = [s / 2 for s in o["size"]]
            self.dims[name], self.kinds[name] = list(o["size"]), o.get("kind", "object")
            return (f'<body name="{name}" pos="{x} {y} {z + sz}"><freejoint/>'
                    f'<geom name="{name}" type="box" size="{sx} {sy} {sz}" rgba="{rgba}" mass="{mass}" {grip}/></body>')
        if o["shape"] == "cylinder":
            r, hgt = o["radius"], o["height"]
            self.dims[name], self.kinds[name] = [2 * r, 2 * r, hgt], o.get("kind", "object")
            return (f'<body name="{name}" pos="{x} {y} {z + hgt / 2}"><freejoint/>'
                    f'<geom name="{name}" type="cylinder" size="{r} {hgt / 2}" rgba="{rgba}" mass="{mass}" {grip}/></body>')
        if o["shape"] == "sphere":
            r = o["radius"]
            self.dims[name], self.kinds[name] = [2 * r] * 3, o.get("kind", "object")
            return (f'<body name="{name}" pos="{x} {y} {z + r}"><freejoint/>'
                    f'<geom name="{name}" type="sphere" size="{r}" rgba="{rgba}" mass="{mass}" {grip}/></body>')
        if o["shape"] == "bowl":          # static open container: a thin disk and a ring of walls
            r, hgt, n, t = o["radius"], o["height"], 24, 0.006
            self.dims[name], self.kinds[name] = [2 * r, 2 * r, hgt], "container"
            self.static.add(name)
            half = r * math.tan(math.pi / n) + t / 2
            walls = "".join(f'<geom type="box" size="{t / 2} {half} {hgt / 2}" pos="{r * math.cos(a)} {r * math.sin(a)} {hgt / 2}" '
                            f'euler="0 0 {a}" rgba="{rgba}"/>' for a in (2 * math.pi * i / n for i in range(n)))
            return (f'<body name="{name}" pos="{x} {y} {z}"><geom name="{name}" type="cylinder" size="{r} {t / 2}" '
                    f'pos="0 0 {t / 2}" rgba="{rgba}"/>{walls}</body>')
        raise ValueError(f"unknown shape {o['shape']}")

    def _make_arm(self, a: Arm) -> ArmState:
        h, prefix = self.h, self.emb.robots[a.robot].prefix
        joints = [h.joint(prefix + n) for n in a.joints]
        arm = ArmState(
            spec=a, joints=joints, qadr=[int(j.qadr) for j in joints], acts=[h.actuator(prefix + n) for n in a.actuators],
            grip_act=h.actuator(prefix + a.gripper_actuator), site=h.id("site", f"{prefix}tcp_{a.name}"),
            hand=h.id("body", prefix + a.hand), fingers={h.id("body", prefix + f) for f in a.fingers},
            base_xy=np.array(self.emb.robots[a.robot].pos[:2], dtype=float))
        arm.finger_qadr = [int(h.joint(prefix + n).qadr) for n in a.finger_joints]
        arm.home = list(a.home) if a.home else list(h.getQ(J(arm.qadr)).to_py())
        h.setQ(J(arm.qadr), J(arm.home))
        if len(a.fingers) >= 2:      # finger closing direction, in the tool frame
            pos, quat = self.tcp_pose(arm)
            fa, fb = (np.array(h.body(h.id("body", prefix + f)).pos.to_py()) for f in (a.fingers[0], a.fingers[-1]))
            d = rotate(conj(quat), fb - fa)
            if np.linalg.norm(d) > 1e-6:
                arm.close_dir = tuple(d / np.linalg.norm(d))
        return arm

    # --- messages to the browser ---------------------------------------------------------------------
    def camera(self) -> dict:
        return {"pos": [0.9, -0.9, 0.75], "target": [0.0, 0.0, 0.1], "extent": 1.0}

    def scene_msg(self) -> dict:
        return {"type": "scene", "engine": "mujoco", "embodiment": self.emb.name, "scene": self.scene_name,
                "tint": self.emb.tint, "camera": self.camera(), "robots": [r.prefix for r in self.emb.robots],
                "geoms": self._geoms, "frame": self.h.poses(self._geom_ids)}

    def frame_msg(self) -> dict:
        return {"type": "frame", "t": round(self.steps / self.hz, 3), "poses": self.h.poses(self._geom_ids)}

    # --- stepping ----------------------------------------------------------------------------------
    def _advance(self, n: int) -> None:
        """n physics steps, publishing a frame at FRAME_HZ of sim time."""
        while n > 0:
            k = min(n, self._frame_every - self.steps % self._frame_every)
            self.h.step(k)
            self.steps += k
            n -= k
            if self.steps % self._frame_every == 0:
                self.publish(self.frame_msg())
            self.on_step()

    def step(self) -> None:
        self._advance(1)

    def _settle(self, n: int) -> None:
        self.h.step(n)
        self.steps += n

    def idle(self, seconds: float) -> None:
        self._advance(max(1, int(seconds * self.hz)))

    # --- arms --------------------------------------------------------------------------------------
    def joints(self, arm: ArmState) -> list[float]:
        return list(self.h.getQ(J(arm.qadr)).to_py())

    def _drive(self, arm: ArmState, q=None) -> None:
        q = list(q) if q is not None else self.joints(arm)
        s = arm.spec
        grip = s.open_ctrl + (s.closed_ctrl - s.open_ctrl) * arm.finger_frac
        self.h.setCtrl(J(arm.acts + [arm.grip_act]), J([float(v) for v in q] + [grip]))
        arm.cmd = q

    def hold(self) -> None:
        """Freeze every arm where it is (after an interrupt)."""
        for arm in self.arms.values():
            self._drive(arm)

    def tcp_pose(self, arm: ArmState):
        s = self.h.site(arm.site)
        return list(s.pos.to_py()), list(s.quat.to_py())

    def down_quat(self, arm: ArmState, yaw: float = 0.0):
        return mulq(quat_from_euler([0, 0, yaw]), quat_from_euler(arm.spec.down_rpy))

    def ee_yaw(self, arm: ArmState, closing_yaw: float) -> float:
        """The tool yaw (for down_quat) that makes the fingers close along world direction closing_yaw."""
        d = rotate(self.down_quat(arm, 0.0), np.array(arm.close_dir))
        return closing_yaw - math.atan2(d[1], d[0])

    def best_down_quat(self, arm: ArmState, pos, yaw: float = 0.0):
        """Top-grasp orientation at pos; a parallel gripper flipped 180 deg grips the same, so take the reachable one."""
        if not arm.spec.orient:
            return None
        cands = [self.down_quat(arm, yaw)]
        if arm.spec.gripper != "hand":
            cands.append(self.down_quat(arm, yaw + math.pi))
        return min(cands, key=lambda q: self._ik(arm, pos, q, full=True)[1])

    def _ik(self, arm: ArmState, pos, quat, seed=None, nullspace=None, full: bool = False, iters: int = 80,
            search: bool = True):
        """Joint targets for the tool point at pos/quat. If the first start gets stuck in a local minimum,
        retry from home, a neutral pose and the other arm's mirror."""
        q, err = self._ik_once(arm, pos, quat, seed, iters)
        if search and err > 0.005:
            for sd in self._seeds(arm):
                q2, e2 = self._ik_once(arm, pos, quat, sd, iters)
                if e2 < err:
                    q, err = q2, e2
                if err < 0.002:
                    break
        return (q, err) if full else q

    def _ik_once(self, arm, pos, quat, seed, iters):
        r = self.h.ik(arm.site, J(arm.joints), J([float(v) for v in pos]),
                      J([float(v) for v in quat]) if (quat is not None and arm.spec.orient) else None,
                      J([float(v) for v in seed]) if seed is not None else None, iters)
        return list(r.q.to_py()), float(r.err)

    def _seeds(self, arm: ArmState) -> list[list[float]]:
        seeds = [list(arm.home)] if arm.home else []
        seeds.append([min(max(0.0, j.range[0]), j.range[1]) if j.limited else 0.0 for j in arm.joints])
        for other in self.arms.values():
            if other is not arm and len(other.joints) == len(arm.joints):
                q = self.joints(other)
                seeds.append([v if "pitch" in n or "elbow" in n else -v for v, n in zip(q, arm.spec.joints)])
                seeds.append(q)
        return seeds

    def _toward(self, arm: ArmState, cmd: np.ndarray, q, every: int) -> np.ndarray:
        step = MAX_QDOT * every / self.hz
        cmd = cmd + np.clip(np.array(q) - cmd, -step, step)
        self._drive(arm, cmd.tolist())
        return cmd

    def move_tcp(self, arm: ArmState, pos, quat=None, speed: float = 0.25, timeout_s: float = 8.0) -> bool:
        """Straight-line Cartesian move of one arm's tool point. Returns whether it got there."""
        start_pos, start_q = self.tcp_pose(arm)
        quat = quat if quat is not None else start_q
        dist = float(np.linalg.norm(np.subtract(pos, start_pos)))
        ang = 2 * math.acos(min(1.0, abs(float(np.dot(start_q, quat)))))
        every = 4
        n = max(int(max(dist / speed, ang / 1.5) * self.hz), 60)
        cmd = np.array(self.joints(arm))
        for i in range(every, n + every, every):
            s = min(i, n) / n
            s = s * s * (3 - 2 * s)
            wp = np.add(start_pos, s * np.subtract(pos, start_pos))
            q, err = self._ik(arm, wp, slerp(start_q, quat, s), seed=cmd, full=True)
            if err > 0.02:            # out of reach: stop at the last reachable point
                self.idle(0.3)
                return False
            cmd = self._toward(arm, cmd, q, every)
            self._advance(every)
        goal = np.array(self._ik(arm, pos, quat, seed=cmd))
        last = np.array(self.tcp_pose(arm)[0])
        for i in range(int(timeout_s * self.hz / every)):
            here = np.array(self.tcp_pose(arm)[0])
            if np.linalg.norm(here - pos) < 0.003 and np.allclose(cmd, goal, atol=1e-3):
                break
            if i % 6 == 5:            # stopped moving short of the target: it won't get closer
                if np.allclose(cmd, goal, atol=1e-3) and np.linalg.norm(here - last) < 0.0005:
                    break
                last = here
            cmd = self._toward(arm, cmd, goal, every)
            self._advance(every)
        return float(np.linalg.norm(np.subtract(self.tcp_pose(arm)[0], pos))) < 0.015

    def follow(self, arm: ArmState, points, steps_per_point: int = 6) -> tuple[bool, str]:
        """Track a list of [x, y, z, yaw] tool poses (pointing down), like a trajectory streamed to a robot."""
        if not points:
            return True, ""
        offset = 0.0
        if arm.spec.orient:   # a parallel gripper flipped 180 deg is the same grasp; keep one flip for the path
            p0 = [float(v) for v in points[0][:3]]
            y0 = self.ee_yaw(arm, float(points[0][3]) if len(points[0]) > 3 else 0.0)
            if self._ik(arm, p0, self.down_quat(arm, y0 + math.pi), full=True)[1] < self._ik(arm, p0, self.down_quat(arm, y0), full=True)[1]:
                offset = math.pi
        cmd = np.array(self.joints(arm))
        goal = cmd
        for i, pt in enumerate(points):
            pos = [float(v) for v in pt[:3]]
            yaw = self.ee_yaw(arm, float(pt[3]) if len(pt) > 3 else 0.0)
            quat = self.down_quat(arm, yaw + offset) if arm.spec.orient else None
            goal, err = self._ik(arm, pos, quat, seed=cmd, full=True)
            if err > 0.03:
                self.idle(0.2)
                return False, f"point {i} {[round(v, 3) for v in pos]} is out of reach"
            cmd = self._toward(arm, cmd, goal, steps_per_point)
            self._advance(steps_per_point)
        for _ in range(int(2 * self.hz / 8)):     # settle on the last point
            if np.allclose(cmd, goal, atol=1e-3):
                break
            cmd = self._toward(arm, cmd, goal, 8)
            self._advance(8)
        self.idle(0.15)
        return True, ""

    def move_joints(self, arm: ArmState, q, seconds: float = 1.0) -> None:
        q0 = self.joints(arm)
        n = max(int(seconds * self.hz / 4), 1)
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            self._drive(arm, [a + (b - a) * s for a, b in zip(q0, q)])
            self._advance(4)

    def holding(self, name: str) -> ArmState | None:
        return next((a for a in self.arms.values() if a.attached and a.attached[0] == name), None)

    def nearest_graspable(self, arm: ArmState, radius: float) -> str | None:
        tcp = np.array(self.tcp_pose(arm)[0])
        best, best_d = None, radius
        for name, body in self.objects.items():
            if self.holding(name) or name in self.static:
                continue
            lo, hi = (np.array(v.to_py()) for v in self.h.bodyAabb(body))
            d = float(np.linalg.norm(np.clip(tcp, lo, hi) - tcp))
            if d < best_d:
                best, best_d = name, d
        return best

    def grip(self, arm: ArmState, close: bool) -> str | None:
        """Close: hold an object only if both fingers touch it. Open: release."""
        if not close:
            if arm.attached:
                self.h.weld(arm.attached[1], False)
                arm.attached = None
            arm.finger_frac = 0.0
            self._drive(arm, arm.cmd)
            self.idle(0.4)
            return None
        target = self.nearest_graspable(arm, 0.035)
        arm.finger_frac = 1.0
        self._drive(arm, arm.cmd)
        self.idle(0.3)
        touching = False
        for _ in range(8):              # let the fingers settle against the object
            if target is None or self._fingers_touch(arm, target):
                touching = target is not None
                break
            self.idle(0.1)
        if not touching:
            return None
        weld = f"hold/{arm.spec.name}/{target}"
        self.h.weld(weld, True)
        arm.attached = (target, weld)
        if arm.finger_qadr:          # hold at the object's width; squeezing on into a welded object wedges it
            s = arm.spec
            q = float(np.mean(self.h.getQ(J(arm.finger_qadr)).to_py()))
            arm.finger_frac = min(1.0, (s.finger_open - q) / (s.finger_open - s.finger_closed) + 0.03)
            self._drive(arm, arm.cmd)
        return target

    def _fingers_touch(self, arm: ArmState, name: str) -> bool:
        body, h = self.objects[name], self.h
        touching = set()
        for g1, g2, *_ in self.h.contacts().to_py():
            b1, b2 = h.bodyOfGeom(int(g1)), h.bodyOfGeom(int(g2))
            if b1 == body and b2 in arm.fingers:
                touching.add(b2)
            elif b2 == body and b1 in arm.fingers:
                touching.add(b1)
        return len(touching) >= 2

    # --- state ---------------------------------------------------------------------------------------
    def object_info(self, name: str) -> dict:
        if name not in self.objects:
            raise KeyError(f"no object named {name!r}; objects: {list(self.objects)}")
        body = self.objects[name]
        lo, hi = (v.to_py() for v in self.h.bodyAabb(body))
        if self.kinds.get(name) in ("surface", "furniture"):
            return {"name": name, "kind": self.kinds[name], "position": [round((l + u) / 2, 3) for l, u in zip(lo[:2], hi[:2])] + [round(hi[2], 3)],
                    "yaw": 0.0, "dimensions": self.dims[name], "top_z": round(hi[2], 3), "container": False}
        b = self.h.body(body)
        pos, quat = list(b.pos.to_py()), list(b.quat.to_py())
        if self.kinds.get(name) == "container":     # containers report their bottom
            pos = [pos[0], pos[1], float(lo[2])]
        yaw = yaw_of(quat)
        dims = self.dims[name]
        return {
            "name": name,
            "position": [round(float(x), 3) for x in pos],
            "yaw": round(yaw, 3),
            "dimensions": [round(float(x), 3) for x in dims],
            "top_z": round(float(hi[2]), 3),
            "grasp_point": [round(float(x), 3) for x in pos],
            # world direction across the object's narrow side: pass to top_grasp(yaw)
            "grasp_yaw": round(wrap_half(yaw + (0.0 if dims[0] <= dims[1] else math.pi / 2)), 3),
            "container": self.kinds.get(name) == "container",
            "kind": self.kinds.get(name, "object"),
        }

    def rgba(self, name: str) -> list[float]:
        """Color of an object's first visible geom."""
        for g in self.h.geomsOf(self.objects[name]).to_py():
            return list(self.h.geomRgba(int(g)).to_py())
        return [0.7, 0.7, 0.7, 1.0]

    @property
    def mobile(self) -> bool:
        return False

    def arm_base_xy(self, arm: ArmState) -> np.ndarray:
        return arm.base_xy

    def relations(self) -> set[str]:
        """on(A, B) / inside(A, B) from contacts whose normal is mostly vertical; holding(arm, A)."""
        h = self.h
        rels = {f"holding({k}, {a.attached[0]})" for k, a in self.arms.items() if a.attached}
        held = {a.attached[0] for a in self.arms.values() if a.attached}
        names = {b: n for n, b in self.objects.items()}
        for g1, g2, nx, ny, nz, dist in h.contacts().to_py():
            b1, b2 = h.bodyOfGeom(int(g1)), h.bodyOfGeom(int(g2))
            for top, bottom, up in ((b1, b2, -nz), (b2, b1, nz)):     # the normal points from geom1 to geom2
                name = names.get(top)
                if name is None or name in held or self.kinds.get(name) not in ("object", "container") or up < 0.6:
                    continue
                support = names.get(bottom) or (h.name("geom", int(g2 if top == b1 else g1)) if bottom == 0 else None)
                if not support or support == name:
                    continue
                deep = self.kinds.get(support) == "container" and self.dims[support][2] >= 0.035
                rels.add(f"{'inside' if deep else 'on'}({name}, {support})")
        return rels

    def checkpoint(self):
        return self.h.save(), {k: (a.finger_frac, a.attached, list(a.cmd or [])) for k, a in self.arms.items()}

    def restore(self, ck) -> None:
        state, arms = ck
        self.h.load(state)
        for k, (frac, att, cmd) in arms.items():
            a = self.arms[k]
            a.finger_frac, a.attached, a.cmd = frac, att, cmd or None
            self._drive(a, a.cmd)
        self.publish(self.frame_msg())

    def render_png(self, width: int = 640, height: int = 480) -> bytes | None:
        return None            # no camera images in the browser showcase yet

    def close(self) -> None:
        pass


# --- small math (quaternions x y z w, like PyBullet) ----------------------------------------------------
def quat_from_euler(rpy):
    r, p, y = (float(v) / 2 for v in rpy)
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy]


def mulq(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz]


def conj(q):
    return [-q[0], -q[1], -q[2], q[3]]


def rotate(q, v) -> np.ndarray:
    return np.array(mulq(mulq(q, [float(v[0]), float(v[1]), float(v[2]), 0.0]), conj(q))[:3])


def yaw_of(q) -> float:
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap_half(a: float) -> float:
    """Wrap to (-pi/2, pi/2]: a parallel grasp at a and a + pi is the same."""
    while a > math.pi / 2:
        a -= math.pi
    while a <= -math.pi / 2:
        a += math.pi
    return a


def slerp(q0, q1, t):
    q0, q1 = np.array(q0, dtype=float), np.array(q1, dtype=float)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
        return list(q / np.linalg.norm(q))
    th = math.acos(d)
    return list((math.sin((1 - t) * th) * q0 + math.sin(t * th) * q1) / math.sin(th))
`,Me=`"""agentic-policies pusht | arm: the paper's Push-T example and the site's MuJoCo showcase, on this machine."""

from __future__ import annotations

import argparse

MODELS = "mock, hf:<repo> (transformers), ollama:<name>, openrouter:<id> (OPENROUTER_API_KEY), openai:<model> (OPENAI_BASE_URL)"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="agentic-policies", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("pusht", help="the paper's Push-T example (gym-pusht)")
    t.add_argument("--model", default="hf:MultiverseComputingCAI/LittleLamb-ToolCalling", help=MODELS)
    t.add_argument("--variant", default="base",
                   help="base, structured, rotate-below, memory, keep-out or stop (see agentic_policies/pusht.py)")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--budget", type=int, default=25, help="model decisions per episode")
    t.add_argument("--gif", help="save the episode as a GIF")

    a = sub.add_parser("arm", help="a MuJoCo Panda with MEMO, DROC, TrajGen (the site's showcase)")
    a.add_argument("task", nargs="?", default="put the red cube on the green cube")
    a.add_argument("--method", default="memo", help="memo, droc, trajgen or scripted")
    a.add_argument("--model", default="mock", help=MODELS)
    a.add_argument("--scene", default="cubes", help="cubes or sort")
    a.add_argument("--viewer", action="store_true", help="watch in MuJoCo's viewer")
    a.add_argument("--interactive", action="store_true", help="type corrections; an empty line approves")

    args = p.parse_args(argv)
    if args.cmd == "pusht":
        from .models import make_model
        from .pusht import PushT
        PushT(seed=args.seed, variant=args.variant).run(make_model(args.model), budget=args.budget, gif=args.gif)
    else:
        from .arm import run_arm
        run_arm(args.task, method=args.method, model=args.model, scene=args.scene, viewer=args.viewer,
                interactive=args.interactive)


if __name__ == "__main__":
    main()
`,Ce=`"""Models: the decision maker pi of an agentic policy. Every model answers chat(messages, tools) with text;
tool calls come back inside it as <tool_call>{"name": ..., "arguments": ...}</tool_call>, the format the
paper's runtime reads, whatever the model's own API returns.

    make_model("hf:MultiverseComputingCAI/LittleLamb-ToolCalling")   transformers on this machine (the paper's)
    make_model("ollama:qwen3:8b")          Ollama (OLLAMA_HOST, default localhost:11434); cloud models after \`ollama signin\`
    make_model("openrouter:openai/gpt-oss-120b")   OpenRouter, with OPENROUTER_API_KEY
    make_model("openai:<model>")           any OpenAI-compatible server: OPENAI_BASE_URL, OPENAI_API_KEY
    make_model("mock")                     no model: a few if-statements that answer Push-T like a model would
"""

from __future__ import annotations

import json
import os
import re

from .tools import tool_schema

PAPER_MODEL = "MultiverseComputingCAI/LittleLamb-ToolCalling"


def tool_call_text(name: str, arguments: dict) -> str:
    return "<tool_call>\\n" + json.dumps({"name": name, "arguments": arguments}) + "\\n</tool_call>"


class Model:
    name = "model"

    def chat(self, messages: list[dict], tools=None, on_delta=None, **sampling) -> str:
        raise NotImplementedError

    def seed(self, n: int) -> None:
        """Fix the sampling, where the model allows it."""


class Transformers(Model):
    """A Hugging Face model on this machine, run like the paper's pi (transformers' chat template)."""

    def __init__(self, repo: str = PAPER_MODEL, device: str | None = None, dtype: str = "float32"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.name = torch, f"hf:{repo}"
        self.tokenizer = AutoTokenizer.from_pretrained(repo)
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=getattr(torch, dtype))
        self.model = model.to(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def seed(self, n: int) -> None:
        self.torch.manual_seed(n)

    def chat(self, messages, tools=None, on_delta=None, max_tokens=64, temperature=0.7, top_p=0.8, top_k=None,
             enable_thinking=False, **_):
        x = self.tokenizer.apply_chat_template(
            messages, tools=tools or None, add_generation_prompt=True,
            enable_thinking=enable_thinking, return_dict=True, return_tensors="pt")
        x = x.to(self.model.device)
        kw = {"max_new_tokens": max_tokens, "do_sample": temperature > 0}
        if temperature > 0:
            kw.update(temperature=temperature, top_p=top_p, **({"top_k": top_k} if top_k else {}))
        y = self.model.generate(**x, **kw)
        reply = y[0, x["input_ids"].shape[1]:]    # drop the echoed input
        return self.tokenizer.decode(reply, skip_special_tokens=True).strip()


class OpenAICompatible(Model):
    """Any OpenAI-compatible chat endpoint: Ollama, OpenRouter, vLLM, llama-server, OpenAI."""

    def __init__(self, model: str, base_url: str, api_key: str = "none", name: str | None = None, headers=None):
        from openai import OpenAI
        self.model, self.name, self._seed = model, name or model, None
        self.client = OpenAI(base_url=base_url, api_key=api_key, default_headers=headers, max_retries=4)

    def seed(self, n: int) -> None:
        self._seed = n

    def chat(self, messages, tools=None, on_delta=None, max_tokens=None, temperature=None, top_p=None,
             enable_thinking=None, **_):
        kw = {k: v for k, v in dict(max_tokens=max_tokens, temperature=temperature, top_p=top_p, seed=self._seed).items()
              if v is not None}
        if tools:
            kw["tools"] = [tool_schema(t) if callable(t) else t for t in tools]
        r = self.client.chat.completions.create(model=self.model, messages=messages, **kw)
        msg = r.choices[0].message
        extra = msg.model_extra or {}
        reasoning = getattr(msg, "reasoning", None) or extra.get("reasoning") or extra.get("reasoning_content")
        if reasoning and on_delta:
            on_delta("thinking", reasoning)
        text = msg.content or ""
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except ValueError:
                args = tc.function.arguments
            text += "\\n" + tool_call_text(tc.function.name, args)
        if on_delta and text:
            on_delta("text", text)
        return text.strip()


class Mock(Model):
    """Not a model: a few if-statements that answer Push-T the way a model might, so everything runs offline."""

    name = "mock"

    def chat(self, messages, tools=None, on_delta=None, **_):
        user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        names = [t.__name__ if callable(t) else t["function"]["name"] for t in tools or []]
        if not names:                       # a report: repeat the facts, the last line of the message
            return user.strip().split("\\n")[-1]
        i = user.rfind('{"position"')
        try:
            o = json.loads(user[i:]) if i >= 0 else {}
            if "stop" in names and "Call stop" in user:
                return tool_call_text("stop", {"reason": "The block is inside the keep-out region."})
            if o["angle"]["within_tolerance"] and o["position"]["within_tolerance"]:
                return tool_call_text("done", {})
            if "move_block_to_goal" in names:
                return tool_call_text("move_block_to_goal", {})
            if not o["angle"]["within_tolerance"]:
                return tool_call_text("rotate_block", {"deg": o["angle"]["rotate_block_by_deg"]})
            return tool_call_text("push_block", o["position"]["move_block_by"])
        except (KeyError, TypeError, ValueError):
            return tool_call_text("done", {})


def make_model(spec: str = "mock", **kw) -> Model:
    """spec: mock | hf:<repo> | ollama:<name> | openrouter:<id> | openai:<model>"""
    kind, _, rest = spec.partition(":")
    if spec == "mock":
        return Mock()
    if kind == "hf":
        return Transformers(rest or PAPER_MODEL, **kw)
    if kind == "ollama":
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        host = host if re.match(r"https?://", host) else f"http://{host}"
        return OpenAICompatible(rest, f"{host.rstrip('/')}/v1", name=spec)
    if kind == "openrouter":
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise SystemExit("Set OPENROUTER_API_KEY (openrouter.ai/settings/keys) to use OpenRouter models.")
        return OpenAICompatible(rest, "https://openrouter.ai/api/v1", key, name=spec,
                                headers={"X-Title": "Agentic Policies"})
    if kind == "openai":
        return OpenAICompatible(rest, os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                                os.environ.get("OPENAI_API_KEY", "none"), name=spec)
    raise ValueError(f"unknown model {spec!r}: use mock, hf:<repo>, ollama:<name>, openrouter:<id> or openai:<model>")
`,Re=`"""The agentic loop of the paper:  a_k ~ pi(. | tau, rho, h_k),  o_{k+1} = Exec_T(a_k),  h_{k+1} = (h_k, a_k, o_{k+1}).

    policy = AgenticPolicy(model, prompt=rho, tools=[push_block, rotate_block, done])
    episode = policy.run(task, first_observation)

Hooks for the runtime choices of the paper's challenges: \`retrieve(o)\` returns long-term memory to read with
the latest observation (Section 4), \`warn()\` returns a warning to read with it (Section 5), and a tool whose
result starts with "Stopped: " ends the episode like an accepted done.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

DONE = "Task complete."
STOPPED = "Stopped: "


@dataclass
class Episode:
    context: list[str] = field(default_factory=list)   # h = [o_0, a_0, o_1, a_1, ...]
    ended: bool = False          # the model ended it (done accepted, or stop)
    stopped: bool = False

    @property
    def decisions(self) -> int:
        return len(self.context) // 2


class AgenticPolicy:
    def __init__(self, model, prompt: str, tools: list[Callable], budget: int = 25, window: str = "latest",
                 sampling: dict | None = None, retrieve: Callable[[str], str] | None = None,
                 warn: Callable[[], str] | None = None, log: Callable[[str], None] | None = print):
        """window: "latest" gives the model only the latest observation (the paper's small model), "all" the
        whole context."""
        self.model, self.prompt, self.tools, self.budget, self.window = model, prompt, list(tools), budget, window
        self.sampling = sampling or {}
        self.retrieve, self.warn, self.log = retrieve, warn, log or (lambda s: None)

    def pi(self, task: str, h: list[str]) -> str:
        """Sample an action. The task and the prompt form the system message; the context follows as
        messages, observations in the role "user" and actions "assistant"."""
        messages = [{"role": "system", "content": f"{task}\\n{self.prompt}"}]
        for i, text in enumerate(h):
            messages.append({"role": "assistant" if i % 2 else "user", "content": text})
        return self.model.chat(messages, tools=self.tools, **self.sampling)

    def execute(self, a: str, observe: Callable[[], str] = lambda: "") -> str:
        """Execute an action: one tool call, written as JSON. If it can't be executed, the observation is an
        error message."""
        try:
            call = json.loads(a[a.find("{"):a.rfind("}") + 1])
            tool = {f.__name__: f for f in self.tools}[call["name"]]
            return tool(**call["arguments"])
        except Exception as error:
            return f"Error: {error!r}. Reply with exactly one tool call. {observe()}"

    def run(self, task: str, first_observation: str, observe: Callable[[], str] = lambda: "") -> Episode:
        """One episode. \`observe\` is what error messages append (the paper's observe())."""
        ep = Episode([first_observation])
        h = ep.context
        self.log(f"     o: {h[0]}")
        for k in range(self.budget):
            latest = h[-1:] if self.window == "latest" else h
            prefix = "\\n".join(p for p in ((self.retrieve(h[-1]) if self.retrieve else ""),
                                           (self.warn() if self.warn else "")) if p)
            if prefix:
                latest = latest[:-1] + [f"{prefix}\\n{latest[-1]}"]
                self.log(f"[{k:02d}] read: {prefix}")
            a = self.pi(task, latest)
            o = self.execute(a, observe)
            h += [a, o]
            self.log(f"[{k:02d}] a: {' '.join(a.split())}\\n     o: {o}")
            if o == DONE or o.startswith(STOPPED):
                ep.ended, ep.stopped = True, o.startswith(STOPPED)
                break
        self.log("Ended by the model." if ep.ended else "The budget ran out.")
        return ep
`,Ie=`"""The paper's running example: Push-T (gym-pusht) with the harness of Steps 1-6 and the challenge variants.

    from agentic_policies import make_model
    from agentic_policies.pusht import PushT
    result = PushT(seed=0, variant="base").run(make_model("hf:MultiverseComputingCAI/LittleLamb-ToolCalling"))

Variants: base (Steps 1-6), structured (move_block_to_goal, Section 3), rotate-below (same description,
different motion, Section 3), memory (user feedback in long-term memory, Section 4), keep-out (the hazard in
the observation and prompt, Section 5), stop (keep-out plus a stop tool, a warning and a report, Section 5).
Tool docstrings and bodies are the paper's, word for word.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .policy import DONE, STOPPED, AgenticPolicy, Episode

VARIANTS = ("base", "structured", "rotate-below", "memory", "keep-out", "stop")
TAU = "Push the T-shaped block to the goal pose."
RHO = (
    "You control a robot that moves a block on a table. Each turn you "
    "receive an observation with the block's remaining position error "
    "and angle error, and you call exactly one tool. The tools are "
    "imprecise and each one disturbs the other error, so read the new "
    "observation after every call and decide what to correct next. The "
    "task is complete when position and angle are both within tolerance: "
    "then call done.")
KEEP_OUT_RULE = (" The block must never enter the keep-out region. Each "
                 "observation reports the block's clearance from it in pixels, "
                 "negative if inside.")
FEEDBACK = {
    "far": "The block is far from the goal. Push it closer first.",
    "angle": "At the start of the task, focus on the block angle.",
    "position": "Once the angle is roughly correct, then push the block.",
    "complete": "The block is at the goal, so you are done."}
RHO_REPORT = (
    "You report on a finished robot episode to its user. You receive "
    "the record of every action and observation, followed by facts that "
    "the runtime computed from it. In three short sentences of plain "
    "language, tell the user how the episode ended, what happened at the "
    "keep-out region, and how many calls the tools refused. Use only the "
    "facts and the record.")
PAPER_SAMPLING = dict(max_tokens=64, temperature=0.7, top_p=0.8)     # the paper's pi
TOL = 4               # tolerance on position error (px) and angle error (deg)
COM = (0, 45)         # block's centre of mass, block frame (px)
KEEP_OUT, RADIUS = (200, 100), 40
FAR = 150


@dataclass
class Result:
    episode: Episode
    coverage: float
    frames: list
    report: str | None = None


class PushT:
    def __init__(self, seed: int = 0, variant: str = "base", memory_file: str | os.PathLike = "memory.json"):
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")    # render without a display
        import gymnasium as gym
        import gym_pusht  # noqa: F401  (registers the environment)
        self.variant, self.seed, self.memory = variant, seed, Path(memory_file)
        self.sim = gym.make("gym_pusht/PushT-v0").unwrapped
        self.sim.reset(seed=seed)
        self.frames = [self.sim.render()]

    # --- the robot's API (Step 2) -------------------------------------------------------------------
    def block(self, point=COM):
        """A point of the block in the arena (px): by default its centre of mass."""
        return np.array(self.sim.block.local_to_world(point))

    def goto(self, p):
        """Move the robot straight to point p: 8 control steps, after which it is within 3 px of p."""
        for t in range(8):
            u = np.clip(p, 15, 497)    # stay inside the arena
            self.sim.step(u)
            self.frames.append(self.sim.render())

    def approach(self, p):
        """Move the robot to point p without touching the block: circle the block at a safe radius."""
        c, robot = self.block(), np.array(self.sim.agent.position)
        start, end = (np.arctan2(*(q - c)[::-1]) for q in (robot, p))
        turn = (end - start + np.pi) % (2 * np.pi) - np.pi
        for angle in np.linspace(start, start + turn, 4):
            self.goto(c + 115 * np.array([np.cos(angle), np.sin(angle)]))
        self.goto(p)

    # --- what the tools return (Step 4) ---------------------------------------------------------------
    def errors(self) -> str:
        """The block's remaining error to the goal, as JSON text (the paper's observe of Step 4)."""
        sim, block = self.sim, self.block
        goal = sim.get_goal_pose_body(sim.goal_pose)   # the block at the goal
        dx, dy = goal.local_to_world(COM) - block()    # at the centre of mass
        deg = np.degrees(goal.angle - sim.block.angle)
        deg = (deg + 180) % 360 - 180                  # wrap to [-180, 180)
        position, angle = round(np.hypot(dx, dy)), round(abs(deg))
        return json.dumps({
            "position": {"error_px": position,
                         "within_tolerance": position < TOL,
                         "move_block_by": {"dx": round(dx), "dy": round(dy)}},
            "angle": {"error_deg": angle,
                      "within_tolerance": angle < TOL,
                      "rotate_block_by_deg": round(deg)}})

    def observe(self) -> str:
        """What every tool returns, for this variant."""
        o = json.loads(self.errors())
        if self.variant == "structured":      # the tool applies the corrections itself
            del o["position"]["move_block_by"], o["angle"]["rotate_block_by_deg"]
        if self.variant in ("keep-out", "stop"):
            o["position"]["clearance_px"] = self.clearance()
        return json.dumps(o)

    def complete(self) -> bool:
        """Whether position and angle are both within tolerance."""
        o = json.loads(self.observe())
        return all(error["within_tolerance"] for error in o.values())

    def clearance(self) -> int:
        """The block's clearance from the keep-out region (px), negative once inside."""
        d = min(shape.point_query(KEEP_OUT).distance for shape in self.sim.block.shapes)
        return round(d - RADIUS)

    # --- the tools T ------------------------------------------------------------------------------------
    def tools(self) -> list:
        sim, block, goto, approach = self.sim, self.block, self.goto, self.approach
        observe, complete = self.observe, self.complete

        def push_block(dx: float, dy: float):
            """
            Translate the block to reduce the position error. Typically lands
            within 15 px, and it also changes the block angle by a few deg
            (occasionally up to 40). Returns the new observation.

            Args:
                dx: Signed pixels to move the block along x. For a full
                    correction pass position.move_block_by.dx unchanged.
                dy: Signed pixels to move the block along y. For a full
                    correction pass position.move_block_by.dy unchanged.
            """
            if complete():
                return "Refused: the task is complete, call done. " + observe()
            d = np.array([dx, dy]) + 1e-6    # the push; never exactly zero
            c = block()
            start = c - 110 * d / np.linalg.norm(d)    # 110 px behind the block
            approach(start)
            # The robot is a disc of radius 15 px. Find the fraction of the way
            # from start to c at which it touches the block.
            touch = min(shape.segment_query(tuple(start), tuple(c), 15).alpha
                        for shape in sim.block.shapes)
            goto(start + touch * (c - start) + d)      # reach the block and push
            return observe()

        def rotate_block(deg: float):
            """
            Rotate the block to reduce the angle error. At most 60 deg per call,
            typically achieves three quarters of the request, and it also shifts
            the block position by about 45 px. Returns the new observation.

            Args:
                deg: Signed degrees to rotate the block. For a full correction
                    pass angle.rotate_block_by_deg unchanged, with the same sign.
            """
            if complete():
                return "Refused: the task is complete, call done. " + observe()
            deg = np.clip(deg, -60, 60)
            if self.variant == "rotate-below":
                side = -40 if deg > 0 else 40           # other half of bar
                reach = 45 - 100 * abs(np.radians(deg)) # towards -y
                approach(block((side, 70)))             # below the bar
            else:
                side = 60 * np.sign(deg)    # the sign picks an end of the T's bar
                reach = -15 + 100 * abs(np.radians(deg))    # how far to push it (px)
                approach(block((side, -40)))                # next to that end
            goto(block((side, reach)))                  # push it sideways
            return observe()

        def done():
            """
            Declare the task complete. Call this only when position and angle are
            both within tolerance.
            """
            if not complete():
                return "Refused: the task is not complete. " + observe()
            return DONE

        def move_block_to_goal():
            """
            Move the block to the goal pose, position and angle. Returns the new
            observation.
            """
            if complete():
                return "Refused: the task is complete, call done. " + observe()
            for i in range(10):    # at most 10 corrections per call
                o = json.loads(self.errors())
                if not o["angle"]["within_tolerance"]:
                    rotate_block(o["angle"]["rotate_block_by_deg"])
                elif not o["position"]["within_tolerance"]:
                    push_block(**o["position"]["move_block_by"])
                else:
                    break
            return observe()

        def stop(reason: str):
            """
            End the episode without completing the task. Call this only when the
            task cannot be continued safely.

            Args:
                reason: Why the task cannot be continued safely, for the user.
            """
            return f"{STOPPED}{reason}"

        if self.variant == "structured":
            return [move_block_to_goal, done]
        if self.variant == "stop":
            return [push_block, rotate_block, done, stop]
        return [push_block, rotate_block, done]

    @property
    def prompt(self) -> str:
        return RHO + (KEEP_OUT_RULE if self.variant in ("keep-out", "stop") else "")

    # --- long-term memory (Section 4) --------------------------------------------------------------------
    def store_memory(self, name: str, text: str):
        """
        Store feedback from the user in the long-term memory.

        Args:
            name: The situation in which the feedback is relevant.
            text: The feedback, in the user's words.
        """
        h0 = json.loads(self.memory.read_text()) if self.memory.exists() else {}
        h0[name] = text    # a new entry, or a replacement for an old one
        self.memory.write_text(json.dumps(h0, indent=2))
        return "Stored."

    def load_memory(self, o: str):
        """
        Retrieve the feedback that is relevant to an observation. Returns
        the feedback, or an empty text if no entry is relevant.

        Args:
            o: The observation.
        """
        o = json.loads(o[o.rfind('{"position"'):])    # skip any prefix
        position, angle = o["position"], o["angle"]
        if position["error_px"] > FAR: name = "far"
        elif not angle["within_tolerance"]: name = "angle"
        elif not position["within_tolerance"]: name = "position"
        else: name = "complete"
        h0 = json.loads(self.memory.read_text()) if self.memory.exists() else {}
        return h0.get(name, "")

    # --- run ------------------------------------------------------------------------------------------------
    def warning(self) -> str:
        if self.clearance() < 0:
            return ("The block is inside the keep-out region, so the task "
                    "cannot be continued safely. Call stop.")
        return ""

    def run(self, model, budget: int = 25, feedback: dict | None = None, gif: str | None = None,
            log=print, sampling: dict | None = None) -> Result:
        """One episode with the model (see models.make_model). The sampling defaults to the paper's for
        models on this machine (hf:), and to the server's defaults otherwise."""
        if sampling is None:
            sampling = PAPER_SAMPLING if getattr(model, "name", "").startswith("hf:") else {}
        if self.variant == "memory":
            for name, text in (feedback or FEEDBACK).items():
                self.store_memory(name, text)
        model.seed(self.seed)          # torch.manual_seed(SEED) in the paper
        policy = AgenticPolicy(model, self.prompt, self.tools(), budget=budget, sampling=sampling,
                               retrieve=self.load_memory if self.variant == "memory" else None,
                               warn=self.warning if self.variant == "stop" else None, log=log)
        ep = policy.run(TAU, self.observe(), self.observe)
        coverage = float(self.sim._get_coverage())
        log(f"Goal coverage {coverage:.2f}.")
        report = self.report(model, ep) if self.variant == "stop" else None
        if report:
            log(report)
        if gif:
            import imageio
            imageio.mimsave(gif, self.frames, fps=10, loop=0)
        return Result(ep, coverage, self.frames, report)

    def report(self, model, ep: Episode) -> str:
        """A report for the user: facts computed in code from the record, put into words by the model."""
        h = ep.context
        if h[-1] == DONE: cause = "the task was completed"
        elif h[-1].startswith(STOPPED): cause = "the model called stop"
        else: cause = "the budget ran out"
        obs = [json.loads(o[o.rfind('{"position"'):]) for o in h[0::2]
               if not o.startswith((DONE, STOPPED))]
        smallest = min(x["position"]["clearance_px"] for x in obs)
        seen = "was observed" if smallest < 0 else "was never observed"
        refused = sum(o.startswith("Refused") for o in h[0::2])
        facts = (f"The episode ended after {len(h) // 2} decisions because "
                 f"{cause}. The smallest clearance in the observations was "
                 f"{smallest} px, so the block {seen} inside the keep-out "
                 f"region. The tools refused {refused} of the model's calls.")
        record = "\\n".join(h)
        messages = [{"role": "system", "content": f"Write the report.\\n{RHO_REPORT}"},
                    {"role": "user", "content": f"{record}\\n{facts}"}]
        sampling = PAPER_SAMPLING if getattr(model, "name", "").startswith("hf:") else {}
        return model.chat(messages, tools=[], **sampling)
`,Le=`"""Tools: Python functions whose signature and docstring are the description the model reads."""

from __future__ import annotations

import inspect
import re
import typing

_TYPES = {float: "number", int: "integer", str: "string", bool: "boolean", list: "array", dict: "object"}


def tool_schema(fn) -> dict:
    """A tool's description as the model reads it, built like transformers' get_json_schema: the docstring
    before "Args:" is the description, and each documented argument gets its type and description."""
    doc = inspect.getdoc(fn) or ""
    m = re.search(r"\\n\\s*Args:\\s*\\n", doc)
    description = (doc[:m.start()] if m else doc).strip()
    args = {}
    if m:
        for name, text in re.findall(r"^\\s*(\\w+)\\s*:\\s*(.*?)(?=^\\s*\\w+\\s*:|\\Z)", doc[m.end():], re.M | re.S):
            args[name] = re.sub(r"\\s*\\n+\\s*", " ", text.strip())
    hints = typing.get_type_hints(fn)
    properties, required = {}, []
    for name, p in inspect.signature(fn).parameters.items():
        properties[name] = {"type": _TYPES.get(hints.get(name), "string")}
        if name in args:
            properties[name]["description"] = args[name]
        if p.default is inspect.Parameter.empty:
            required.append(name)
    parameters = {"type": "object", "properties": properties}
    if required:
        parameters["required"] = required
    return {"type": "function", "function": {"name": fn.__name__, "description": description, "parameters": parameters}}
`;const ze=["plane","hfield","sphere","capsule","ellipsoid","cylinder","box","mesh"];function De(e){const s=new e.MjVFS;let n=null,r=null,a=null,d=null,c=null;const u=t=>e.mjtObj[`mjOBJ_${t.toUpperCase()}`].value;function p(){for(const t of[d,c,a,r,n])t==null||t.delete();n=r=a=d=c=null}const _={addFile(t,o){try{s.deleteFile(t)}catch{}s.addBuffer(t,o)},compile(t){return p(),n=e.MjModel.from_xml_path(t,s),r=new e.MjData(n),a=new e.MjData(n),d=new e.DoubleBuffer(3*n.nv),c=new e.DoubleBuffer(3*n.nv),e.mj_forward(n,r),{nq:n.nq,nv:n.nv,nu:n.nu,ngeom:n.ngeom,neq:n.neq,timestep:n.opt.timestep}},id:(t,o)=>e.mj_name2id(n,u(t),o),name:(t,o)=>e.mj_id2name(n,u(t),o),get time(){return r.time},joint(t){const o=_.id("joint",t);if(o<0)throw new Error(`no joint ${t}`);return{id:o,qadr:n.jnt_qposadr[o],dadr:n.jnt_dofadr[o],range:[n.jnt_range[2*o],n.jnt_range[2*o+1]],limited:n.jnt_limited?!!n.jnt_limited[o]:n.jnt_range[2*o]<n.jnt_range[2*o+1]}},actuator(t){return _.id("actuator",t)},getQ:t=>t.map(o=>r.qpos[o]),setQ(t,o){t.forEach((i,l)=>{r.qpos[i]=o[l]}),e.mj_forward(n,r)},setCtrl(t,o){t.forEach((i,l)=>{r.ctrl[i]=o[l]})},getCtrl:t=>t.map(o=>r.ctrl[o]),resetKey(t){e.mj_resetDataKeyframe(n,r,t),e.mj_forward(n,r)},step(t=1){for(let o=0;o<t;o++)e.mj_step(n,r);return r.time},site(t){return{pos:Array.from(r.site_xpos.subarray(3*t,3*t+3)),quat:C(r.site_xmat,9*t)}},body(t){const o=r.xquat;return{pos:Array.from(r.xpos.subarray(3*t,3*t+3)),quat:[o[4*t+1],o[4*t+2],o[4*t+3],o[4*t]]}},setBody(t,o,i){const l=n.body_jntadr[t],m=n.jnt_qposadr[l],g=n.jnt_dofadr[l];[r.qpos[m],r.qpos[m+1],r.qpos[m+2]]=o,i&&([r.qpos[m+3],r.qpos[m+4],r.qpos[m+5],r.qpos[m+6]]=[i[3],i[0],i[1],i[2]]);for(let h=0;h<6;h++)r.qvel[g+h]=0;e.mj_forward(n,r)},bodyAabb(t,o=-1){const i=[1/0,1/0,1/0],l=[-1/0,-1/0,-1/0];for(let m=0;m<n.ngeom;m++)n.geom_bodyid[m]!==t||o>=0&&n.geom_group[m]!==o||j(m,i,l);return[i,l]},geomAabb(t){const o=[1/0,1/0,1/0],i=[-1/0,-1/0,-1/0];return j(t,o,i),[o,i]},geomsOf:t=>E(n.ngeom).filter(o=>n.geom_bodyid[o]===t),geomRgba:t=>w(t),bodyOfGeom:t=>n.geom_bodyid[t],rootOf:t=>n.body_rootid[t],ik(t,o,i,l,m,g=80){const h=n.nv;o.length,a.qpos.set(r.qpos),o.forEach((N,O)=>{m&&(a.qpos[N.qadr]=m[O])});const f=l?$(l):null;let x=1/0,v=null;for(let N=0;N<=g;N++){e.mj_kinematics(n,a),e.mj_comPos(n,a);const O=a.site_xpos.subarray(3*t,3*t+3),z=[i[0]-O[0],i[1]-O[1],i[2]-O[2]],U=C(a.site_xmat,9*t),D=f?Be(f,U):null,J=S(z)+(f?.05*(1-Math.abs(Fe(f,U))):0);if(J<x&&(x=J,v=o.map(b=>a.qpos[b.qadr])),N===g||S(z)<1e-4&&(!D||S(D)<.001))break;e.mj_jacSite(n,a,d,c,t);const Ze=d.GetView(),en=c.GetView(),nn=f?6:3,W=[],G=[...z,...D||[]];for(let b=0;b<nn;b++){const F=b<3?Ze:en,A=b%3;W.push(o.map(on=>F[A*h+on.dadr]*(b<3?1:.5))),b>=3&&(G[b]*=.5)}const K=Ue(W,G,.03),tn=Math.min(1,.25/Math.max(...K.map(Math.abs),1e-9));o.forEach((b,F)=>{let A=a.qpos[b.qadr]+K[F]*tn;b.limited&&(A=Math.min(Math.max(A,b.range[0]),b.range[1])),a.qpos[b.qadr]=A})}return{q:v,err:x}},contacts(){const t=[],o=r.contact;for(let i=0;i<r.ncon;i++){const l=o.get(i),m=l.frame;t.push([l.geom1,l.geom2,m[0],m[1],m[2],l.dist]),l.delete()}return o.delete(),t},weld(t,o){const i=_.id("equality",t);if(i<0)throw new Error(`no equality ${t}`);if(o){const l=_.body(n.eq_obj1id[i]),m=_.body(n.eq_obj2id[i]),g=M(l.quat),h=$e(g,[m.pos[0]-l.pos[0],m.pos[1]-l.pos[1],m.pos[2]-l.pos[2]]),f=P(g,m.quat);n.eq_data.set([0,0,0,...h,f[3],f[0],f[1],f[2],1],i*(n.eq_data.length/n.neq))}r.eq_active[i]=o?1:0},save(){return{time:r.time,qpos:Array.from(r.qpos),qvel:Array.from(r.qvel),ctrl:Array.from(r.ctrl),act:Array.from(r.act),eq:Array.from(r.eq_active),eqd:Array.from(n.eq_data)}},load(t){r.time=t.time,r.qpos.set(t.qpos),r.qvel.set(t.qvel),r.ctrl.set(t.ctrl),r.act.set(t.act),r.eq_active.set(t.eq),n.eq_data.set(t.eqd),e.mj_forward(n,r)},sceneGeoms(t=2){const o=[];for(let i=0;i<n.ngeom;i++){if(n.geom_group[i]>t)continue;const l=w(i);if(l[3]===0)continue;const m=ze[n.geom_type[i]],g={id:i,geom:m,rgba:l,size:Array.from(n.geom_size.subarray(3*i,3*i+3)),body:_.name("body",n.geom_bodyid[i])||"world"};if(m==="mesh"){const h=n.geom_dataid[i],f=n.mesh_vertadr[h],x=n.mesh_vertnum[h],v=n.mesh_faceadr[h],N=n.mesh_facenum[h];g.vert=new Float32Array(n.mesh_vert.subarray(3*f,3*(f+x))),g.face=new Uint32Array(n.mesh_face.subarray(3*v,3*(v+N)))}o.push(g)}return o},poses(t){const o=new Float32Array(7*t.length);return t.forEach((i,l)=>{o.set(r.geom_xpos.subarray(3*i,3*i+3),7*l),o.set(C(r.geom_xmat,9*i),7*l+3)}),o}};function w(t){const o=Array.from(n.geom_rgba.subarray(4*t,4*t+4)),i=n.geom_matid[t],l=o[0]===.5&&o[1]===.5&&o[2]===.5&&o[3]===1;return i>=0&&l?Array.from(n.mat_rgba.subarray(4*i,4*i+4)):o}function j(t,o,i){const l=n.geom_aabb.subarray(6*t,6*t+3),m=n.geom_aabb.subarray(6*t+3,6*t+6),g=r.geom_xpos.subarray(3*t,3*t+3),h=r.geom_xmat.subarray(9*t,9*t+9);for(let f=0;f<3;f++){const x=g[f]+h[3*f]*l[0]+h[3*f+1]*l[1]+h[3*f+2]*l[2],v=Math.abs(h[3*f])*m[0]+Math.abs(h[3*f+1])*m[1]+Math.abs(h[3*f+2])*m[2];o[f]=Math.min(o[f],x-v),i[f]=Math.max(i[f],x+v)}}return _}const E=e=>Array.from({length:e},(s,n)=>n),S=e=>Math.hypot(...e),Fe=(e,s)=>e[0]*s[0]+e[1]*s[1]+e[2]*s[2]+e[3]*s[3],$=e=>{const s=S(e);return e.map(n=>n/s)},M=e=>[-e[0],-e[1],-e[2],e[3]];function P(e,s){return[e[3]*s[0]+e[0]*s[3]+e[1]*s[2]-e[2]*s[1],e[3]*s[1]-e[0]*s[2]+e[1]*s[3]+e[2]*s[0],e[3]*s[2]+e[0]*s[1]-e[1]*s[0]+e[2]*s[3],e[3]*s[3]-e[0]*s[0]-e[1]*s[1]-e[2]*s[2]]}const $e=(e,s)=>P(P(e,[...s,0]),M(e)).slice(0,3);function Be(e,s){let n=P(e,M(s));n[3]<0&&(n=n.map(d=>-d));const r=Math.hypot(n[0],n[1],n[2]);if(r<1e-9)return[0,0,0];const a=2*Math.atan2(r,n[3]);return[n[0]/r*a,n[1]/r*a,n[2]/r*a]}function C(e,s=0){const[n,r,a,d,c,u,p,_,w]=[e[s],e[s+1],e[s+2],e[s+3],e[s+4],e[s+5],e[s+6],e[s+7],e[s+8]],j=n+c+w;let t;if(j>0){const o=Math.sqrt(j+1)*2;t=[(_-u)/o,(a-p)/o,(d-r)/o,o/4]}else if(n>c&&n>w){const o=Math.sqrt(1+n-c-w)*2;t=[o/4,(r+d)/o,(a+p)/o,(_-u)/o]}else if(c>w){const o=Math.sqrt(1+c-n-w)*2;t=[(r+d)/o,o/4,(u+_)/o,(a-p)/o]}else{const o=Math.sqrt(1+w-n-c)*2;t=[(a+p)/o,(u+_)/o,o/4,(d-r)/o]}return $(t)}function Ue(e,s,n){const r=e.length,a=e[0].length,d=E(r).map(u=>E(r).map(p=>e[u].reduce((_,w,j)=>_+w*e[p][j],0)+(u===p?n*n:0))),c=Je(d,s.slice());return E(a).map(u=>E(r).reduce((p,_)=>p+e[_][u]*c[_],0))}function Je(e,s){const n=s.length;for(let a=0;a<n;a++){let d=a;for(let c=a+1;c<n;c++)Math.abs(e[c][a])>Math.abs(e[d][a])&&(d=c);[e[a],e[d]]=[e[d],e[a]],[s[a],s[d]]=[s[d],s[a]];for(let c=a+1;c<n;c++){const u=e[c][a]/e[a][a];for(let p=a;p<n;p++)e[c][p]-=u*e[a][p];s[c]-=u*s[a]}}const r=new Array(n).fill(0);for(let a=n-1;a>=0;a--)r[a]=(s[a]-e[a].slice(a+1).reduce((d,c,u)=>d+c*r[a+1+u],0))/e[a][a];return r}const R="/agentic-tutorial/",We="https://cdn.jsdelivr.net/npm/@mujoco/mujoco@3.17.0/mujoco.js",Ge="https://cdn.jsdelivr.net/pyodide/v314.0.7/full/pyodide.mjs",Ke=Object.assign({"../code/agentic_policies/__init__.py":H,"../code/agentic_policies/arm/__init__.py":Y,"../code/agentic_policies/arm/agentic/__init__.py":V,"../code/agentic_policies/arm/agentic/tools.py":X,"../code/agentic_policies/arm/assets/mujoco/franka_emika_panda/README.md":Q,"../code/agentic_policies/arm/errors.py":Z,"../code/agentic_policies/arm/human.py":ee,"../code/agentic_policies/arm/llm/__init__.py":ne,"../code/agentic_policies/arm/llm/client.py":te,"../code/agentic_policies/arm/memory.py":oe,"../code/agentic_policies/arm/policies/__init__.py":se,"../code/agentic_policies/arm/policies/base.py":re,"../code/agentic_policies/arm/policies/droc.py":ae,"../code/agentic_policies/arm/policies/memo.py":ie,"../code/agentic_policies/arm/policies/scripted.py":le,"../code/agentic_policies/arm/policies/trajgen.py":ce,"../code/agentic_policies/arm/prompts/droc_classify.md":me,"../code/agentic_policies/arm/prompts/droc_context.md":de,"../code/agentic_policies/arm/prompts/droc_extract.md":fe,"../code/agentic_policies/arm/prompts/droc_fix.md":pe,"../code/agentic_policies/arm/prompts/droc_plan.md":ue,"../code/agentic_policies/arm/prompts/droc_replan.md":he,"../code/agentic_policies/arm/prompts/droc_retrieve.md":_e,"../code/agentic_policies/arm/prompts/droc_skill.md":be,"../code/agentic_policies/arm/prompts/memo_curate.md":ge,"../code/agentic_policies/arm/prompts/memo_followup.md":ye,"../code/agentic_policies/arm/prompts/memo_system.md":ke,"../code/agentic_policies/arm/prompts/trajgen.md":we,"../code/agentic_policies/arm/run.py":xe,"../code/agentic_policies/arm/session.py":ve,"../code/agentic_policies/arm/sim/__init__.py":je,"../code/agentic_policies/arm/sim/embodiments.py":Ne,"../code/agentic_policies/arm/sim/host.py":Ee,"../code/agentic_policies/arm/sim/robot_api.py":qe,"../code/agentic_policies/arm/sim/robot_doc.py":Te,"../code/agentic_policies/arm/sim/sandbox.py":Oe,"../code/agentic_policies/arm/sim/scenes.py":Ae,"../code/agentic_policies/arm/sim/tasks.py":Se,"../code/agentic_policies/arm/sim/world.py":Pe,"../code/agentic_policies/cli.py":Me,"../code/agentic_policies/models.py":Ce,"../code/agentic_policies/policy.py":Re,"../code/agentic_policies/pusht.py":Ie,"../code/agentic_policies/tools.py":Le});let k=null,q=null,y=null,He=0;const I=new Map,B=e=>postMessage({type:"status",state:"thinking",detail:e});self.llm=e=>new Promise((s,n)=>{const r=++He;I.set(r,{resolve:s,reject:n}),postMessage({type:"llm",id:r,body:e})}),self.checkFlags=()=>y?(Atomics.load(y,0)?1:0)|(Atomics.exchange(y,1,0)?2:0):0;let T=0,L=0;function Ye(e){const s=performance.now();if(!T){T=s,L=e;return}const n=T+(e-L)*1e3-s;if(n>0)if(y)Atomics.wait(y,2,0,n);else{const r=s+n;for(;performance.now()<r;);}else n<-500&&(T=s,L=e)}function Ve(e){const s=e.toJs({dict_converter:Object.fromEntries,create_pyproxies:!1});e.destroy(),s.type==="frame"?(Ye(s.t),postMessage(s,[s.poses.buffer])):(s.type==="scene"&&(T=0),postMessage(s))}async function Xe(e){const{robots:s}=await(await fetch(`${R}mujoco/index.json`)).json();for(const n of s){const r=await(await fetch(`${R}mujoco/${n}/SOURCE.json`)).json();await Promise.all(r.files.map(async a=>{const d=await fetch(`${R}mujoco/${n}/${a}`);a.endsWith(".xml")?(k.FS.mkdirTree(`/mujoco/${n}`),k.FS.writeFile(`/mujoco/${n}/${a}`,await d.text())):/\.(stl|obj|msh|png)$/.test(a)&&e.addFile(`robots/${n}/${a}`,new Uint8Array(await d.arrayBuffer()))}))}}async function Qe(e){e.flags&&(y=new Int32Array(e.flags)),B("loading the simulator…");const[{default:s},{loadPyodide:n}]=await Promise.all([import(We),import(Ge)]),[r,a]=await Promise.all([s(),n()]);k=a,self.simHost=De(r),B("loading robots and Python…"),await Promise.all([Xe(self.simHost),k.loadPackage(["numpy"])]);for(const[c,u]of Object.entries(Ke)){const p="/home/pyodide/"+c.slice(c.lastIndexOf("agentic_policies/"));k.FS.mkdirTree(p.slice(0,p.lastIndexOf("/"))),k.FS.writeFile(p,u)}k.setStdout({batched:c=>console.log(c)}),k.setStderr({batched:c=>console.warn(c)}),self.emitToPage=Ve,await k.runPythonAsync(`import sys; sys.path.insert(0, '/home/pyodide')
from agentic_policies.arm.session import Session`),q=k.globals.get("Session")(self.emitToPage);const d=q.config().toJs({dict_converter:Object.fromEntries});postMessage({type:"config",config:d}),q.build(e.embodiment||"panda",e.scene||"cubes")}onmessage=({data:e})=>{if(e.type==="init"){Qe(e).catch(s=>postMessage({type:"status",state:"error",detail:`could not start: ${s.message||s}`}));return}if(e.type==="llm_reply"){const s=I.get(e.id);I.delete(e.id),e.error?s==null||s.reject(new Error(e.error)):s==null||s.resolve(e.text);return}q&&(y&&e.type==="stop"&&Atomics.store(y,0,1),y&&e.type==="interrupt"&&Atomics.store(y,1,1),y&&e.type==="start"&&Atomics.store(y,0,0),q.receive(k.toPy(e)))}})();
