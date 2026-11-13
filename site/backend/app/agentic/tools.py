"""Robot tools for MEMO-agentic, served to opencode over MCP. Ported from nesy's ManipulationAgent.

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

WORKFLOW = """\
You control a simulated {label} at a table by calling robot tools. The robot only moves when you `execute` Python against the robot API below.

## Workflow
1. Inspect: read the scene (objects, sizes, relations). Call `get_scene` again whenever you need fresh state{look}.
2. Plan: split the task into atomic subtasks such as `PICK(red cube)`, `PLACE(red cube, blue cube)`. Revise when the world surprises you.
3. For each subtask:
   a. `begin_subtask("PLACE(red cube, blue cube)")` checkpoints the world and returns relevant memory: past human corrections, lessons and reusable skills. Human corrections take priority over your own instincts.
   b. Write code. Adapt a retrieved skill with `load_skill` when one fits. Read poses with `robot.get_object(name)`; don't copy coordinates.
   c. Optionally `simulate(code)`: a dry run that reports what would happen, then rolls the world back.
   d. `execute(code, expect=[...], confidence=p)` runs it for real. State the relations you expect afterwards (`holding(left, red cube)`, `on(red cube, blue cube)`, `inside(block, bowl)`, optionally `not ...`). Check the report. If the effect didn't happen, fix it from the current state or `reset_subtask` and try differently.
   e. `finish_subtask(summary, confidence=p)` once verified. A human reviews it. On a correction the world rolls back to the start of the subtask and you get the correction; retry with it.
4. After surprises, errors or corrections, call `reflect` before retrying: name the belief that was wrong and what you will change.
5. If the instruction is ambiguous, `ask_human`. Call `task_done` when the whole task is complete.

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
    ("execute", "Run Python against the robot API. `expect`: relations you predict afterwards. `confidence`: P(success).",
     _schema({"code": STR, "expect": {"type": "array", "items": STR}, "confidence": NUM}, ["code"])),
    ("reset_subtask", "Roll the world back to the start of the current subtask.", _schema({}, [])),
    ("finish_subtask", "Ask the human to review the current subtask. `confidence`: P(they approve).",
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
        self.last_code = ""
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
            text += "\n\nThe human says: " + " ".join(notes)
        return text, images

    # --- tools -------------------------------------------------------------------------
    def t_start_task(self, task: str):
        self.task = task
        look = ", and `look` to see the table" if self.ctx.llm.vision else ""
        intro = WORKFLOW.format(label=self.ctx.world.emb.label, look=look, api=self.ctx.robot.doc())
        skills = self.load_skills()
        self.emit_relations()
        return f"{intro}\n\n---\nTask: {task}\n\n{skills}\n\n{self.scene_text()}"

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
        return f"Skill {id} ({self.book[id]['key']}):\n```python\n{self.book[id]['code']}\n```\nAdapt it to the current objects."

    def t_begin_subtask(self, subtask: str):
        if self.checkpoint is not None and self.subtask:
            self.ctx.log("system", f"'{self.subtask}' was not finished; starting '{subtask}'.")
        self.subtask, self.corrections, self.reflections = subtask, [], []
        self.checkpoint = self.ctx.world.checkpoint()
        self.ctx.status("subtask", subtask)
        self.ctx.emit({"type": "agent", "event": "subtask", "text": subtask})
        mem = self.memory_text(subtask)
        return f"Checkpoint saved for '{subtask}'.\n" + (mem or "No relevant memory.")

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
        return "SIMULATION (the world has been rolled back):\n" + report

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
            return (f"INTERRUPTED by the human. Correction: {fix}\n"
                    + ("The world was rolled back to the start of the subtask." if self.checkpoint else ""))
        if not err:
            self.last_code = code
        return self.report(before, out, err, expect or [], confidence)

    def t_reset_subtask(self):
        if self.checkpoint is None:
            return "ERROR: no subtask in progress; call begin_subtask."
        self.rollback()
        return "Rolled back to the start of the subtask.\n" + self.scene_text()

    def t_finish_subtask(self, summary: str, confidence: float | None = None):
        if self.subtask is None:
            return "ERROR: no subtask in progress; call begin_subtask first."
        self.ctx.log("policy", f"{self.subtask}: {summary}")
        fix = self.ctx.human.review(self.subtask, self.ctx.review_s)
        if fix is None:
            self.curate()
            done, self.subtask, self.checkpoint = self.subtask, None, None
            return f"Approved: {done}. Continue with the next subtask, or task_done."
        self.corrections.append(fix)
        self.rollback()
        return f"CORRECTION from the human: {fix}\nThe world was rolled back to the start of '{self.subtask}'. Retry with the correction."

    def t_reflect(self, what_happened: str, wrong_belief: str, lesson: str):
        self.reflections.append(lesson)
        self.ctx.log("reflect", f"{what_happened}\nWrong belief: {wrong_belief}\nLesson: {lesson}")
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
            doc = re.findall(r'^def (\w+)\(.*?\):\s*\n\s*"""(.*?)(?:"""|\n)', open(path).read(), flags=re.M)
            fns = ", ".join(f"{f}(): {d.strip()}" if d.strip() else f"{f}()" for f, d in doc)
            lines.append(f"- skills/{name}: {fns or '(no functions)'}")
        return ("Your skills (already loaded, call them in execute):\n" + "\n".join(lines)) if lines \
            else "Your skills: none yet (skills/ is empty)."

    def rollback(self) -> None:
        self.ctx.world.restore(self.checkpoint)
        self.ctx.emit({"type": "agent", "event": "rollback", "text": self.subtask or ""})
        self.emit_relations()

    def emit_relations(self) -> None:
        self.ctx.emit({"type": "relations", "items": sorted(self.relations())})

    def curate(self):
        """MEMO phases 3/4: approved code becomes a skill; corrections become feedback via the curator model."""
        if self.last_code:
            self.book.append({"kind": "skill", "key": self.subtask, "value": f"skill for {self.subtask}", "code": self.last_code})
        if self.corrections:
            content = prompt("memo_curate", task=self.subtask, code=self.last_code) + "".join(
                f"\nCORRECTION: {c}" for c in self.corrections)
            lesson = self.ctx.llm.chat([{"role": "user", "content": content}]).strip()
            if lesson and lesson.upper() != "NONE":
                self.book.append({"kind": "feedback", "key": self.subtask, "value": lesson})
                self.ctx.log("memory", f"Saved: {lesson}")
        for r in self.reflections:     # self-reflections count only once a later attempt is approved
            self.book.append({"kind": "lesson", "key": self.subtask, "value": r})
        self.ctx.emit({"type": "memory", "skillbook": self.book})

    def memory_text(self, query: str, min_score: float = 0.5) -> str:
        hits = memory.retrieve(self.book, query, k=4, min_score=min_score)
        lines = []
        for e in hits:
            i = self.book.index(e)
            kind = e.get("kind", "feedback")
            if kind == "skill":
                lines.append(f"- [skill id={i}] {e['key']} (load_skill({i}) for the code)")
            else:
                lines.append(f"- [{kind}] {e['value']}")
        return "Memory:\n" + "\n".join(lines) if lines else ""

    def positions(self) -> dict:
        return {n: self.ctx.robot.get_object(n)["position"] for n in self.ctx.robot.objects()}

    def relations(self) -> set[str]:
        w, r = self.ctx.world, self.ctx.robot
        info = {n: r.get_object(n) for n in r.objects()}
        rels = set()
        for k, a in w.arms.items():
            if a.attached:
                rels.add(f"holding({k}, {a.attached[0]})")
        held = {a.attached[0] for a in w.arms.values() if a.attached}
        for n, o in info.items():
            if n in held or o["container"]:
                continue
            bottom = o["position"][2] - o["dimensions"][2] / 2
            for m, b in info.items():
                if m == n:
                    continue
                dx, dy = abs(o["position"][0] - b["position"][0]), abs(o["position"][1] - b["position"][1])
                if b["container"]:
                    if dx < b["dimensions"][0] / 2 and dy < b["dimensions"][1] / 2 and bottom < b["top_z"]:
                        rels.add(f"inside({n}, {m})")
                elif dx < b["dimensions"][0] / 2 and dy < b["dimensions"][1] / 2 and abs(bottom - b["top_z"]) < 0.015:
                    rels.add(f"on({n}, {m})")
        return rels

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
        return "\n".join(lines)

    def report(self, before: dict, out: str, err: str | None, expect: list[str], confidence=None) -> str:
        parts = []
        if out.strip():
            parts.append("Output:\n" + out.strip()[-2000:])
        if err:
            parts.append("Error:\n" + err)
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
            parts.append("Expectations:\n" + "\n".join(checks))
            named = [n for n in self.ctx.robot.objects() if any(n in e.lower() for e in expect)]
            self.ctx.emit({"type": "checks", "items": items, "confidence": confidence})
            self.ctx.emit({"type": "highlight", "objects": named})
        return "\n".join(parts)


def _norm(rel: str) -> str:
    return re.sub(r"\s+", " ", rel.lower().replace("( ", "(").replace(" )", ")")).replace(", ", ",").strip()


def _short(args: dict) -> str:
    s = ", ".join(f"{k}={v!r}" for k, v in args.items() if k != "code")
    return s[:200] + ("..." if len(s) > 200 else "")
