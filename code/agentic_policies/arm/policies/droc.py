"""DROC (Zha et al., ICRA 2024, arXiv 2311.10678): language corrections are handled at the right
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
    items = re.findall(r"^\s*\d+[.)]\s*(.+)$", text, flags=re.M)
    return [i.strip() for i in items if i.strip()]


def last_json(text: str):
    for m in reversed(list(re.finditer(r"(\{.*\}|\[.*\])", text, flags=re.S))):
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
            ctx.log("memory", "Constraints:\n" + "\n".join(f"- {c}" for c in constraints))
        plan = await self.plan(constraints)
        ns = ctx.namespace()
        i, steps = 0, 0
        while i < len(plan) and steps < self.max_steps:
            steps += 1
            new_plan = await self.do_skill(plan, i, related, ns)
            if new_plan is not None:            # plan-level correction: the rest of the plan was replaced
                plan = plan[:i] + new_plan
                ctx.log("policy", "New plan:\n" + "\n".join(f"{k + 1}. {s}" for k, s in enumerate(plan)))
                continue
            i += 1
        kb["tasks"].setdefault(task, {"constraints": [], "skills": {}})

    # --- planning --------------------------------------------------------------------------
    async def related_tasks(self) -> list[str]:
        names = list(self.kb["tasks"])
        if not names:
            return []
        listing = "\n".join(f"{k + 1}: {n}" for k, n in enumerate(names))
        picks = last_json(await self.ctx.ask_llm([{"role": "user", "content": prompt("droc_retrieve", task=self.task, tasks=listing)}]))
        return [names[k - 1] for k in picks or [] if isinstance(k, int) and 0 < k <= len(names)]

    async def plan(self, constraints: list[str]) -> list[str]:
        content = prompt("droc_plan", robot=self.ctx.world.emb.label, constraints="\n".join(f"- {c}" for c in constraints) or "(none)",
                         states=json.dumps(self.states) if self.states else "N/A", objects=self.ctx.objects_text(), task=self.task)
        plan = numbered(await self.ctx.ask_llm([{"role": "user", "content": content}])) or [self.task]
        self.ctx.log("policy", "Plan:\n" + "\n".join(f"{k + 1}. {s}" for k, s in enumerate(plan)))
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
                content = prompt("droc_replan", skill=skill, plan="\n".join(f"{k + 1}. {s}" for k, s in enumerate(plan)),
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
        text = "\n".join(f"code:\n{h['code']}\noutput: {h['output']}" for h in pick) or "(none)"
        return {"label": label, "text": text}

    async def classify(self, skill: str, plan: list[str], correction: str) -> str:
        reply = (await self.ctx.ask_llm([{"role": "user", "content": prompt(
            "droc_classify", skill=skill, plan="\n".join(plan), correction=correction)}])).strip().lower()
        return "high" if reply.startswith("high") or ("high" in reply and "low" not in reply) else "low"

    # --- knowledge -----------------------------------------------------------------------
    async def extract(self, skill: str, history: list[dict]):
        """Distill the skill's history into the knowledge base (only worth an LLM call after corrections)."""
        entry = self.kb["tasks"].setdefault(self.task, {"constraints": [], "skills": {}})
        objects = [n for n in self.ctx.robot.objects() if n in skill.lower()]
        record = {"code": history[-1]["code"], "variables": {}, "object": objects[0] if objects else None,
                  "visual": self.visual(objects[0]) if objects else None}
        if any(h["correction"] for h in history):
            text = "\n".join(f"- code ran, output: {h['output'][-200:]}; human: {h['correction'] or 'accepted'}" for h in history)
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
            self.ctx.log("memory", "Skill knowledge:\n" + "\n".join(lines))
        return "\n".join(lines) or "(none)"
