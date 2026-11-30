"""The paper's running example: Push-T (gym-pusht) with the harness of Steps 1-6 and the challenge variants.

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
        record = "\n".join(h)
        messages = [{"role": "system", "content": f"Write the report.\n{RHO_REPORT}"},
                    {"role": "user", "content": f"{record}\n{facts}"}]
        sampling = PAPER_SAMPLING if getattr(model, "name", "").startswith("hf:") else {}
        return model.chat(messages, tools=[], **sampling)
