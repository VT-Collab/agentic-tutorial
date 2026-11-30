from ..errors import Interrupted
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
        if re.search(r"\bopen\b", task.lower()):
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
