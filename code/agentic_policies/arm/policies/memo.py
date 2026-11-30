"""MEMO, following related/memo/main.py (VT-Collab):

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
    m = re.search(r"\{.*\}", text, flags=re.S)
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
                state["code_history"] += "\n" + code
                state["output_history"] += "\n" + out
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
        robot_state = "\n".join(f"- {k} arm: tool at {v['tcp_position']}, holding {v['holding']}"
                                for k, v in st["arms"].items())
        return prompt("memo_followup", code_history=state["code_history"], output_history=state["output_history"],
                      subtasks=state["subtasks"], task=state["task"], robot_state=robot_state,
                      objects=ctx.objects_text(), next=next_thing)

    async def identify(self, ctx: Context, messages: list, state: dict) -> str:
        """Phase 1."""
        content = self.followup(ctx, state, "identify the next subtask to execute") + "\nMODE: next"
        messages.append({"role": "user", "content": content})
        reply = strip_fences(await ctx.ask_llm(messages)).strip().strip("`").splitlines()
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
        ctx.log("memory", "Retrieved:\n" + "\n".join(f"- {e['value']}" for e in lore))
        ctx.emit_memory(used=memory.ids_of(ctx.memory, lore))
        context = "Use the following past experience as feedback:\n" + "\n".join(f"- {e['value']}" for e in lore)
        templates = memory.retrieve(self.book, f"TEMPLATE {subtask}", k=len(self.book), min_score=self.min_score,
                                    kinds=("skill",))
        if templates:
            context += ("\nThe following templated functions have solved similar subtasks in the past:\n"
                        + "\n\n".join(e["code"] for e in templates))
        return f" You should refer to human's feedback to accomplish the task:\n{context}"

    async def generate_and_execute(self, ctx: Context, messages: list, state: dict, subtask: str, feedback: str, ns: dict):
        """Phase 2."""
        instruction = f"output code to accomplish {subtask}. {feedback}\n\n\n**You are now in PHASE 2: Code Generation.**"
        content = self.followup(ctx, state, instruction) + f"\nMODE: code\nTASK: {subtask}"
        messages.append({"role": "user", "content": content})
        code = strip_fences(await ctx.ask_llm(messages))
        messages.append({"role": "assistant", "content": code})
        out, err = ctx.execute(code, ns)
        return code, out + (f"\n{err}" if err else "")

    async def handle_feedback(self, ctx: Context, messages: list, subtask: str, feedback: str):
        """Phase 3: the model turns the correction into memory entries."""
        content = (f"You just attempted the action `{subtask}`. The user has intervened with the following feedback: "
                   f'"{feedback}". \n\nPlease analyze this feedback according to PHASE 3 instructions. '
                   f"Output the JSON memory update.\nMODE: feedback_json\nCORRECTION: {feedback}\nTASK: {subtask}")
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
        content = (f"The code for subtask `{subtask}` executed successfully. Please enter PHASE 4. "
                   "Take the executed code below and convert it into a generalized Python function template. "
                   f"Replace specific object coordinates with parameters. \n\nEXECUTED CODE:\n{code}\nMODE: template")
        messages.append({"role": "user", "content": content})
        func = strip_fences(await ctx.ask_llm(messages))
        self.book.append({"kind": "skill", "key": key, "value": f"template for {subtask}", "code": func})
        ctx.log("memory", f"Saved template for {subtask}")
        ctx.emit_memory()
        messages.pop()
