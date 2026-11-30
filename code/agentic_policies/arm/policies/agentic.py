"""The paper's agentic policy on the arm:  a_k ~ pi(. | tau, rho, h_k),  o_{k+1} = Exec_T(a_k),  h_{k+1} = (h_k, a_k, o_{k+1}).

The tools T: robot primitives (scene, motion, gripper), execute(code) for anything else, ask_human, done and stop.
With skills on, save_skill too, and every saved skill becomes a tool: a skill is an action the model saved for
later episodes (the paper's Section 2). The human can correct or interrupt at any time; that reaches the model
as an observation.
"""

from __future__ import annotations

import inspect
import json
import re

from ...tools import tool_schema
from ..errors import Interrupted, Stopped
from ..sim.sandbox import run_code
from .base import Context, Policy

BUDGET = 30                 # model decisions per episode
KEEP = 16                   # context entries the model reads besides the first observation (small models' context)
DONE, STOPPED = "Task complete.", "Stopped: "
PROMPT = """You control {label} {where}. Each turn you call exactly one tool, read what it returns, and decide again.
The robot tools move the robot; `execute` runs Python against the robot API below, for anything the tools don't cover.
Units are meters: +x away from the robot's start, +y left, +z up, {zero}.
Call `done` when the task is complete, and `stop` if it can't be done safely. If the task is unclear, `ask_human`.{skills}

{api}"""
SKILLS = ("\nWhen code works and you would use it again, save it with `save_skill`: saved skills become tools in later "
          "tasks. Use a saved skill when one fits.")


def render_tools(system: str, schemas: list[dict]) -> str:
    """The system message with tool descriptions, as Qwen's chat template writes them (the paper's model reads this)."""
    sigs = "".join("\n" + json.dumps(t, ensure_ascii=False) for t in schemas)
    return (system + "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>" + sigs +
            "\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
            "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": "
            "<args-json-object>}\n</tool_call>")


def parse_call(a: str):
    """The first tool call in the model's text: (name, arguments), or None."""
    for block in re.findall(r"<tool_call>(.*?)</tool_call>", a, re.S) or [a]:
        i = block.find("{")
        if i < 0:
            continue
        try:
            call = json.JSONDecoder().raw_decode(block[i:])[0]
        except ValueError:
            continue
        if isinstance(call, dict) and isinstance(call.get("name"), str):
            args = call.get("arguments") or {}
            return call["name"], json.loads(args) if isinstance(args, str) else args
    return None


def skills_of(ctx: Context) -> dict:
    return ctx.memory.setdefault("skills", {})


def make_tools(ctx: Context, ns: dict, use_skills: bool) -> dict:
    """name -> tool. Each docstring is the description the model reads; the body is what runs."""
    robot, world = ctx.robot, ctx.world

    def report(text: str) -> str:
        return f"{text}\nRelations: {', '.join(sorted(world.relations()))}"

    def get_scene():
        """The objects (position, size, top height, grasp point), their relations (on, inside, holding) and the
        arms (tool position, what each holds)."""
        state = robot.get_state()
        arms = "; ".join(f"{a}: tool at {[round(v, 3) for v in s['tcp_position']]}, holding {s['holding']}"
                         for a, s in state["arms"].items())
        base = f"\nBase at {state['base']} (x, y, yaw)." if state.get("base") else ""
        return report(f"Objects:\n{ctx.objects_text()}") + f"\nArms: {arms}" + base

    def move_to(x: float, y: float, z: float, arm: str = ""):
        """
        Move an arm's tool point in a straight line to [x, y, z]. Returns whether it got there.

        Args:
            x: Meters, +x away from the robot's start.
            y: Meters, +y to the left.
            z: Meters up (from the table top, or the floor in a kitchen).
            arm: "left" or "right" on two-armed robots; empty picks the arm holding something, else the nearest.
        """
        ok = robot.move_to([x, y, z], arm=arm or None)
        here = [round(v, 3) for v in robot.get_state(arm or None)["tcp_position"]]
        return report(("Reached " if ok else "Did not reach the target; stopped at ") + str(here))

    def top_grasp(yaw: float, arm: str = ""):
        """
        Point the gripper straight down, fingers closing along the world direction yaw. Call it above an
        object before going down to grasp it.

        Args:
            yaw: Radians; an object's grasp_yaw is across its narrow side.
            arm: "left" or "right" on two-armed robots; empty uses the arm that moved last.
        """
        return "Gripper pointing down." if robot.top_grasp(yaw, arm=arm or None) else "Could not point the gripper down here."

    def open_gripper(arm: str = ""):
        """
        Open the gripper, releasing whatever it holds.

        Args:
            arm: "left" or "right" on two-armed robots; empty uses the arm that moved last.
        """
        robot.open_gripper(arm=arm or None)
        return report("Opened.")

    def close_gripper(arm: str = ""):
        """
        Close the gripper on the object at the tool point (the tool point must be at the object's grasp_point).

        Args:
            arm: "left" or "right" on two-armed robots; empty uses the arm that moved last.
        """
        held = robot.close_gripper(arm=arm or None)
        return report(f"Holding {held}." if held else "Grasped nothing.")

    def go_to(name: str):
        """
        Drive the base to the spot in front of a counter, appliance or object, facing it. The arms reach only
        a short way, so drive before working on something.

        Args:
            name: What to drive to, as get_scene names it.
        """
        ok = robot.go_to(name)
        return report(("Arrived" if ok else "Could not get there") + f"; base at {robot.get_state()['base']}.")

    def execute(code: str):
        """
        Run Python against the robot API (`robot`, `math`, `np`) for anything the other tools don't cover.
        Returns what it printed, any error, and the relations afterwards.

        Args:
            code: The Python to run. Use print() to report what you observe.
        """
        out, err = ctx.execute(code, ns)
        return report((out.strip() or "(no output)") + (f"\nError: {err}" if err else ""))

    async def ask_human(question: str):
        """
        Ask the human a question and wait for the answer.

        Args:
            question: What you need to know.
        """
        return "The human answered: " + (await ctx.human.ask(question) or "(no answer)")

    def done(summary: str):
        """
        End the episode when the whole task is complete.

        Args:
            summary: What was done.
        """
        return DONE

    def stop(reason: str):
        """
        End the episode without completing the task, when it can't be done safely.

        Args:
            reason: Why, for the human.
        """
        return f"{STOPPED}{reason}"

    def save_skill(name: str, description: str, code: str):
        """
        Save code that worked as a skill for later tasks: it becomes a tool you can call.

        Args:
            name: A Python identifier, e.g. pick_and_place.
            description: What the skill does and when to use it.
            code: Python that defines a function with this name (and its arguments) using the robot API.
        """
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,40}", name or "") or name in builtin:
            return f"Error: choose a new lowercase name (not one of {sorted(builtin)})."
        entry = {"description": description.strip(), "code": code}
        fn, err = define(name, entry)
        if err:
            return f"Error: {err}. Nothing saved."
        skills_of(ctx)[name] = entry
        tools[name] = skill_tool(name, entry["description"], fn)
        announce(ctx, tools, use_skills)
        return f"Saved skill {name}{inspect.signature(fn)}. Call it as a tool from now on."

    def define(name: str, entry: dict):
        """Run a skill's code in the execute namespace (checked like execute); returns (function, error)."""
        out, err = run_code(entry["code"], ns)
        fn = ns.get(name)
        if err or not callable(fn):
            return None, err or f"the code must define a function named {name}"
        return fn, None

    def skill_tool(name: str, description: str, fn):
        """A saved skill as a tool: the model reads its description and signature."""
        def tool(**kwargs):
            ns["skill_args"] = kwargs
            return execute(f"skill_result = {name}(**skill_args)\nif skill_result is not None:\n    print(skill_result)")
        params = inspect.signature(fn).parameters
        args_doc = "".join(f"\n    {p}: An argument of {name}." for p in params)
        tool.__name__, tool.__doc__ = name, description + (f"\n\nArgs:{args_doc}" if params else "")
        tool.__signature__ = inspect.signature(fn)
        tool.__annotations__ = dict(getattr(fn, "__annotations__", {}))
        return tool

    base = [get_scene] + ([go_to] if world.mobile else []) + [move_to, top_grasp, open_gripper, close_gripper,
                                                               execute, ask_human, done, stop]
    if use_skills:
        base.append(save_skill)
    builtin = {f.__name__ for f in base}
    tools = {f.__name__: f for f in base}
    if use_skills:
        for name, entry in list(skills_of(ctx).items()):
            fn, err = define(name, entry)
            if fn:
                tools[name] = skill_tool(name, entry["description"], fn)
            else:
                ctx.log("error", f"skill {name}: {err}")
    return tools


def announce(ctx: Context, tools: dict, use_skills: bool) -> None:
    """Tell the page what the model reads: the tool descriptions, the robot API, and the saved skills with code."""
    ctx.emit({"type": "tools", "tools": [tool_schema(t)["function"] for t in tools.values()], "api": ctx.robot.doc(),
              "skills": [{"name": n, **e} for n, e in skills_of(ctx).items()], "use_skills": use_skills})


class Agentic(Policy):
    name = "agentic"
    label = "Agentic policy"
    blurb = "The paper's agentic policy: the model calls one tool per turn and reads what it returns."
    uses_llm = True

    async def run(self, task: str, ctx: Context) -> None:
        use_skills = bool(ctx.memory.get("_use_skills"))
        ns = ctx.namespace()
        tools = make_tools(ctx, ns, use_skills)
        announce(ctx, tools, use_skills)
        kitchen = ctx.world.kind == "kitchen"
        rho = PROMPT.format(label=ctx.world.emb.label, where="in a kitchen" if kitchen else "at a table",
                            zero="the floor at z=0" if kitchen else "the table top at z=0",
                            skills=SKILLS if use_skills else "", api=ctx.robot.doc())
        h = [tools["get_scene"]()]          # the first observation
        for k in range(BUDGET):
            notes = ctx.human.take_notes()
            latest = ("The human says: " + " ".join(notes) + "\n" if notes else "") + h[-1]
            context = (h[:1] + h[-KEEP:] if len(h) > KEEP + 1 else h)[:-1] + [latest]
            system = render_tools(f"{task}\n{rho}", [tool_schema(t) for t in tools.values()])
            messages = [{"role": "system", "content": system}] + [
                {"role": "assistant" if i % 2 else "user", "content": text} for i, text in enumerate(context)]
            a = await ctx.ask_llm(messages)
            o = await self._execute(a, tools, ctx)
            ctx.log("observation", o)
            h += [a, o]
            if o == DONE or o.startswith(STOPPED):
                ctx.log("system", "Ended by the model.")
                return
        ctx.log("system", f"The budget of {BUDGET} decisions ran out.")

    @staticmethod
    async def _execute(a: str, tools: dict, ctx: Context) -> str:
        """o_{k+1} = Exec_T(a_k): run the tool call; anything that goes wrong becomes the observation."""
        call = parse_call(a)
        if call is None:
            return "Error: no tool call found. Reply with exactly one tool call."
        name, args = call
        if name not in tools:
            return f"Error: there is no tool {name!r}. Tools: {', '.join(tools)}."
        ctx.log("tool", f"{name}({', '.join(f'{k}={v!r}' for k, v in args.items())})")
        ctx.status("executing")
        try:
            o = tools[name](**args)
            if inspect.isawaitable(o):
                o = await o
        except Interrupted:
            ctx.world.hold()
            o = "Interrupted by the human: " + (await ctx.human.ask("Paused. What should the robot do instead?") or "(no answer)")
        except Stopped:
            raise
        except TypeError as e:
            o = f"Error: {e}. Check the arguments."
        except Exception as e:
            o = f"Error: {type(e).__name__}: {e}"
        return str(o)
