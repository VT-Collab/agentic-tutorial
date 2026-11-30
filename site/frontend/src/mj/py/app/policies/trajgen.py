"""TrajGen, following LLMp LMTrajGen_baseline/main.py (VT-Collab):

one system prompt (MAIN_PROMPT); the model calls detect_object, then writes code that builds
waypoint lists [x, y, z, yaw] and runs them with execute_trajectory. Code blocks run in order;
their printed output is sent back ("Print statement output:"); an exception ends the run; the run
ends when the model calls task_completed(). No decomposition, no memory.

Deviations: perception is the simulator's object list instead of LangSAM + depth; bimanual robots
get an `arm` argument; a user turn ("Begin.") starts the conversation because some chat templates
need one; the baseline has no human feedback, so here interrupts and corrections are appended to
the next prompt as "Human feedback: ...".
"""

import math
import re

from ..errors import Interrupted
from .base import Context, Policy, prompt

PRINT_OUTPUT = "Print statement output:\n{out}\n"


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
        mobile_note = ("\nMOBILE BASE:\nThe robot can drive. Call go_to(object_name) before working on an object that is out of "
                       "reach; it parks the base in front of the object, facing it. Detect objects again after driving.\n"
                       if robot.get_state()["mobile"] else "")
        arm_note = mobile_note + ((f"\nARMS:\nThe robot has arms {arms}. Pass arm=\"left\" or arm=\"right\" to execute_trajectory, "
                    "open_gripper and close_gripper. Each arm reaches mostly its own side (left is +y). To move an "
                    "object across, put it down near y = 0 with one arm and pick it up with the other.\n") if multi else "")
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
            blocks = re.findall(r"```python\n(.*?)```", reply, flags=re.S)
            if not blocks:
                ctx.log("policy", "No code block found in the response. Cannot execute.")
            for i, code in enumerate(blocks, 1):
                try:
                    out, err = ctx.execute(code, ns)
                except Interrupted:
                    ctx.world.hold()
                    fix = await ctx.human.ask("Stopped. What should it do differently?")
                    feedback += f"Human feedback: the human stopped the robot and said: {fix}\n"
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
                feedback += f"Human feedback: {note}\n"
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
