(function(){"use strict";var $=`"""Agentic policies: an off-the-shelf model plus a harness (prompt, tools, runtime) that connects it to a robot.

    from agentic_policies import AgenticPolicy, make_model, tool_schema
    from agentic_policies.pusht import PushT          # the paper's running example (pip extra: pusht)
    from agentic_policies.arm import run_arm          # the agentic policy on robot arms in MuJoCo (pip extra: arm)
"""

from .models import make_model
from .policy import AgenticPolicy, Episode
from .tools import tool_schema

__version__ = "0.1.0"
__all__ = ["AgenticPolicy", "Episode", "make_model", "tool_schema"]
`,Z=`"""Robot arms at a table in MuJoCo with the paper's agentic policy: the site's showcase.
The same code runs in the browser (Pyodide, site/frontend/src/mj) and here (sim/host.py on mujoco)."""


def run_arm(*args, **kwargs):
    """See run.run_arm."""
    from .run import run_arm
    return run_arm(*args, **kwargs)
`,ee=`## AgileX PiPER Description (MJCF)

> [!IMPORTANT]
> Requires MuJoCo 2.3.4 or later.

## Changelog

See [CHANGELOG.md](./CHANGELOG.md) for a full history of changes.

### Overview

This package contains a simplified robot description (MJCF) of the [AgileX PiPER](https://global.agilex.ai/products/piper). It is derived from the publicly available [model](https://github.com/agilexrobotics/Piper_ros/tree/ros-noetic-no-aloha/src/piper_description/urdf).

<p float="left">
  <img src="piper.png" width="400">
</p>

### Derivation steps

1.  Added \`<mujoco> <compiler balanceinertia="true" discardvisual="false"/> </mujoco>\` to the URDF's
   \`<robot>\` clause in order to preserve visual geometries.
2. Loaded the URDF into MuJoCo and saved a corresponding MJCF.
3. Converted the the .objs to .xmls using [obj2mjcf](https://github.com/kevinzakka/obj2mjcf) and replaced the original stls with them (since each obj in mujoco can have 1 color).
4. Merged similar materials between the .objs
5. Created a \`<default>\` section to define common properties for joints, actuators, and geoms.
6. Added an equality constraint so that the right finger mimics the position of the left finger.
7. Manually designed box collision geoms for the gripper.
8. Added \`exclude\` clause to prevent collisions between \`base_link\` and \`link1\`.
9. Added position controlled actuators.
10. Added \`impratio=10\` and \`cone=elliptic\` for better noslip.
11. Added \`scene.xml\` which includes the robot, with a textured groundplane, skybox, and haze.

## License

This model is released under an [MIT License](LICENSE).

## Acknowledgement

This model was graciously contributed by [Omar Rayyan](https://orayyan.com/).
`,ne=`# ALOHA Description (MJCF)

> [!IMPORTANT]
> Requires MuJoCo 3.1.1 or later.

## Changelog

See [CHANGELOG.md](./CHANGELOG.md) for a full history of changes.

## Overview

This package contains a simplified robot description (MJCF) of the bimanual [ALOHA 2](https://aloha-2.github.io/) robot. It is derived from the publicly available [ViperX 300 6DOF](https://github.com/google-deepmind/mujoco_menagerie/tree/main/trossen_vx300s) MJCF model.

<p float="left">
  <img src="aloha.png" width="400">
  <img src="aloha_wrist.png" width="400">
</p>

## URDF → MJCF derivation steps

1. Branched XML from [ViperX 300](../trossen_vx300s/), duplicating robot kinematic tree twice, one for the left arm and one for the right arm.
2. Replaced default ViperX gripper model with the updated ALOHA 2 design and modeled the actuation using a position controlled linear actuator with an equality constraint between the left and right gripper fingers.
3. Performed system identification of actuator gain and torque limits and joint damping, armature and friction parameters as follows:
    1. Collected 11 trajectories in real using the leader arms consisting of sinusoidal motions targeting the control limits of the motors in the follower arms.
    2. Recorded joint positions and velocities on the follower arms.
    3. Solved a box-constrained nonlinear least squares problem that minimizes the residual between real and simulated data.
    4. Updated aforementioned parameters in the MJCF model.
4. Added \`scene.xml\` which includes the robots mounted on an aluminum extrusion frame bolted to a wooden table.
5. Added 4 cameras: overhead camera, worms-eye camera and left and right wrist cameras. The intrinsic parameters of the simulated cameras are matched with an [Intel RealSense D405](https://www.intelrealsense.com/depth-camera-d405/).

## License

This model is released under a [BSD-3-Clause License](LICENSE).

## Publications

If you use this model in your work, please use the following citation:

\`\`\`bibtex
@misc{aloha2_2024,
    title = {ALOHA 2: An Enhanced Low-Cost Hardware for Bimanual Teleoperation},
    url = {https://aloha-2.github.io/},
    author = {ALOHA 2 Team},
    year = {2024},
}
\`\`\`
`,te=`# Franka Emika Panda Description (MJCF)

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
`,oe=`# Yet Another Manipulator (YAM) Description (MJCF)

> [!IMPORTANT]
> Requires MuJoCo 3.2.0 or later.

## Changelog

See [CHANGELOG.md](./CHANGELOG.md) for a full history of changes.

## Overview

This package contains simplified robot descriptions (MJCF) of the [YAM
robot](https://i2rt.com/products/yam-manipulator) developed by [I2RT
Robotics](https://i2rt.com/):

- [\`yam.xml\`](yam.xml) ([\`scene.xml\`](scene.xml)): YAM with the \`linear_3507\`
  gripper, derived from I2RT's [publicly available URDF
  description](https://github.com/i2rt-robotics/i2rt/blob/main/robot_models/yam/yam.urdf).
- [\`yam_linear_4310.xml\`](yam_linear_4310.xml)
  ([\`scene_linear_4310.xml\`](scene_linear_4310.xml)): YAM / YAM Pro with the
  \`linear_4310\` gripper and wrist-mounted Intel RealSense D405 camera on I2RT's
  camera bracket, derived from I2RT's SDK repository
  ([i2rt-robotics/i2rt](https://github.com/i2rt-robotics/i2rt) at tag \`v1.3.6\`,
  commit \`120c3c81400171174604e503943f8d1ebc891058\`).

<p float="left">
  <img src="yam.png" width="400">
  <img src="yam_linear_4310.png" width="400">
</p>

## MJCF derivation steps (\`yam.xml\`)

1. Started from \`yam.urdf\` (commit SHA d4efb66d81bd8bde42909880b16591d4af82e8c0).
2. Added the following to the URDF \`<robot>\` tag \`<mujoco><compiler balanceinertia="true" discardvisual="false" fusestatic="false" strippath="false"/></mujoco>\`.
3. Loaded the URDF into MuJoCo and saved a corresponding MJCF.
4. Added home keyframe.
5. Added tracking light.
6. Add frictionloss (not identified).
7. Added armature based on reflected inertia values provided by the manufacturer.
8. Switched to implicitfast and used position actuators with kp/kv semantics.

## \`linear_4310\` gripper and wrist camera variant (\`yam_linear_4310.xml\`)

Derived from \`yam.xml\` and I2RT's SDK repository ([i2rt-robotics/i2rt](https://github.com/i2rt-robotics/i2rt), tag \`v1.3.6\`):

1. Added meshes for the \`linear_4310\` gripper and D405 bracket into \`assets/linear_4310/\`.
2. Updated arm joint ranges and actuator PD gains to match the YAM Pro + \`linear_4310\` SDK configuration.
3. Replaced the gripper on \`link_6\` with the \`linear_4310\` linear gripper:
   - Finger travel is 0 to 47.5 mm, with joint and control limits extending 5 mm past closed to allow grasp squeezing.
   - Actuator PD gains and force limits match the hardware's 50 N per-pad grip force limit.
   - Modeled finger collision geometry using box primitives fitted to the visual meshes, with flat contact pads aligned for parallel grasping.
4. Added the wrist-mounted Intel RealSense D405 camera on \`link_6\` using extrinsics, intrinsics, and mass properties from I2RT's CAD station model.

## License

This model is released under an [MIT License](LICENSE).
`,se=`# Stanford TidyBot Description (MJCF)

> [!IMPORTANT]
> Requires MuJoCo 3.1.0 or later.

## Changelog

See [CHANGELOG.md](./CHANGELOG.md) for a full history of changes.

## Overview

This package contains a simplified robot description (MJCF) of the [Stanford TidyBot](https://tidybot.cs.princeton.edu) developed by Jimmy Wu and collaborators from the [Interactive Perception and Robot Learning Lab](https://iprl.stanford.edu) at Stanford University.

<p float="left">
  <img src="tidybot.png" width="400">
  <img src="tidybot_base.png" width="400">
</p>

## MJCF Model

* The mobile base MJCF was created from a CAD model of the base.
* The Kinova Gen3 MJCF is taken from Menagerie. See [kinova_gen3](../kinova_gen3/).
* The Robotiq 2F-85 MJCF is taken from Menagerie. See [robotiq_2f85](../robotiq_2f85/).

## License

The TidyBot base is released under an MIT License. The Kinova Gen3 and Robotiq 2F-85 MJCFs retain
their original licenses. For more information, see the [LICENSE](LICENSE) file.

## Publications

If you use this work in an academic context, please cite the following publication:

\`\`\`bibtex
@article{wu2023tidybot,
  title = {TidyBot: Personalized Robot Assistance with Large Language Models},
  author = {Wu, Jimmy and Antonova, Rika and Kan, Adam and Lepert, Marion and Zeng, Andy and Song, Shuran and Bohg, Jeannette and Rusinkiewicz, Szymon and Funkhouser, Thomas},
  journal = {Autonomous Robots},
  year = {2023}
}
\`\`\`
`,ae=`# Unitree G1 Description (MJCF)

> [!IMPORTANT]
> Requires MuJoCo 2.3.4 or later.

## Changelog

See [CHANGELOG.md](./CHANGELOG.md) for a full history of changes.

## Overview

This package contains a simplified robot description (MJCF) of the [G1 Humanoid
Robot](https://www.unitree.com/g1/) developed by [Unitree
Robotics](https://www.unitree.com/). It is derived from the [publicly available
MJCF
description](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/g1_description/g1_29dof_rev_1_0.xml).

<p float="left">
  <img src="g1.png" width="400">
  <img src="g1_with_hands.png" width="400">
</p>

## MJCF derivation steps

1. Copied the MJCF description from [g1_description](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/g1_description/g1_29dof_rev_1_0.xml).
2. Manually edited the MJCF to extract common properties into the \`<default>\` section.
3. Added stand keyframe.
4. Added joint position actuators (needs tuning).
5. Applied similar edits to \`g1_with_hands.xml\`.

## MJX

A version of [g1.xml](g1.xml) for use in [MJX](https://mujoco.readthedocs.io/en/stable/mjx.html) is available in \`scene_mjx.xml\` with the following changes:

* Manually designed collision geoms and corresponding contact pairs (see figure below).
* Tuned solver and line search iterations.
* Used lower, more realistic PD gains.
* Added \`home\` and \`knees_bent\` keyframes.

The above model was successfully transfered to hardware in [MuJoCo Playground](https://playground.mujoco.org/).

<p float="left">
  <img src="g1_mjx_colliders.png" width="400">
</p>

## License

This model is released under a [BSD-3-Clause License](LICENSE).

## Publications

If you use the MJX model in your work, please use the following citation:

\`\`\`bibtex
@misc{zakka2025mujocoplayground,
  title={MuJoCo Playground},
  author={Kevin Zakka and Baruch Tabanpour and Qiayuan Liao and Mustafa Haiderbhai and Samuel Holt and Jing Yuan Luo and Arthur Allshire and Erik Frey and Koushil Sreenath and Lueder A. Kahrs and Carmelo Sferrazza and Yuval Tassa and Pieter Abbeel},
  year={2025},
  eprint={2502.08844},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2502.08844},
}
\`\`\`
`,re=`class Interrupted(Exception):
    """The visitor pressed stop-and-correct."""


class Stopped(Exception):
    """The episode was cancelled (reset, new task, or disconnect)."""
`,ie=`"""The visitor, as seen from inside the worker. Waiting is async: the page keeps delivering messages meanwhile."""

from __future__ import annotations

import asyncio
import queue
import time
from typing import Callable

from .sim.world import World


class Human:
    def __init__(self, world: World, inbox, emit: Callable[[dict], None], side: Callable[[dict], bool] | None = None):
        self.world, self.inbox, self.emit = world, inbox, emit
        self.side = side or (lambda m: False)   # e.g. skill edits, applied at once even mid-episode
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
`,le="",de=`"""Model clients for the browser showcase: models on the page, and a mock for tests and offline use."""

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
                           "context": 8192})       # showcase prompts (tools, robot API, code) need more than 4096
        text = str(await js.llm(body))
        if on_delta:
            on_delta("text", text)
        return text


class MockLLM(LLM):
    """No model needed: plays the agentic policy through 'put A on B' and 'open X' tasks, so everything runs offline.
    Like a model would: act with code, save that code as a skill when it may, reuse a saved skill, finish.
    The human's corrections ("no, the green one") retarget the last placement."""

    name = "mock"

    def __init__(self, delay: float = 0.0):
        self.delay = delay

    async def chat(self, messages, on_delta=None, **kw):
        await asyncio.sleep(self.delay)
        reply = _mock_agentic(messages)
        if on_delta:
            on_delta("text", reply)
        return reply


SKILL = "put_on"


def _call(tool: str, **args) -> str:
    return "<tool_call>\\n" + json.dumps({"name": tool, "arguments": args}) + "\\n</tool_call>"


def _mock_agentic(messages: list[dict]) -> str:
    system = _text(messages[0].get("content"))
    text = "\\n".join(_text(m.get("content")) for m in messages[1:])
    tools = re.findall(r'"function": \\{"name": "(\\w+)"', system)
    task = system.split("\\n", 1)[0]
    objects = list(dict.fromkeys(re.findall(r'^- "([^"]+)"', text, flags=re.M)))
    pairs = pick_place_pairs(task, objects)
    for c in re.findall(r"^The human says: (.+)$", text, flags=re.M):    # "no, the green one" retargets
        named = mentions(c, objects)
        if pairs and named:
            tgt = next((n for n in named if n != pairs[-1][0]), None)
            if tgt:
                pairs[-1] = (pairs[-1][0], tgt)
    called = [c for m in messages[1:] if m["role"] == "assistant"
              for c in re.findall(r'"name": "(\\w+)"', _text(m.get("content")))]
    units = mentions(task, re.findall(r'^- "([^"]+)" \\(articulated\\)', text, flags=re.M))
    if units and re.search(r"\\bopen\\b", task.lower()):      # "open the fridge": by its handle
        if "execute" not in called:
            code = MOCK_HELPERS + "\\n" + "\\n".join(f"print({u!r}, 'open' if open_unit({u!r}) else 'not fully open')" for u in units)
            return "Open it by the handle.\\n" + _call("execute", code=code)
        return _call("done", summary="Opened the " + ", ".join(units))
    if not pairs:
        return _call("ask_human", question="Which object should go where?") if "ask_human" not in called else \\
            _call("stop", reason="I could not tell which objects to move.")
    if SKILL in tools and "execute" not in called:       # a skill saved in an earlier task
        if called.count(SKILL) < len(pairs):
            a, b = pairs[called.count(SKILL)]
            return f"I'll reuse my {SKILL} skill.\\n" + _call(SKILL, name=a, target=b)
        return _call("done", summary=f"Used {SKILL} for " + ", ".join(f"{a} on {b}" for a, b in pairs))
    if "execute" not in called:
        code = MOCK_HELPERS + "\\n" + "\\n".join(f"transfer({a!r}, {b!r})\\nprint('placed {a} on {b}')" for a, b in pairs)
        return "Pick and place with the robot API.\\n" + _call("execute", code=code)
    if "save_skill" in tools and "save_skill" not in called:
        return _call("save_skill", name=SKILL, description="Pick up the object \`name\` and put it on or in \`target\`; "
                     "hands it over between arms when needed.",
                     code=MOCK_HELPERS + f"\\ndef {SKILL}(name, target):\\n    return transfer(name, target)")
    return _call("done", summary=", ".join(f"put the {a} on the {b}" for a, b in pairs))


# what a capable model writes for "put A on B" on any robot (one arm, or a relay between two)
MOCK_HELPERS = """\\
def move(name, target, arm=None):
    if robot.get_state()['mobile']:
        robot.go_to(name)
    o = robot.get_object(name)
    arm = arm or robot.best_arm([o['position']])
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
        if t['kind'] == 'surface' and robot.get_state()['mobile']:   # a counter: the spot in front of the robot
            b, half = robot.get_state()['base'], [d / 2 - 0.15 for d in t['dimensions'][:2]]
            tx, ty = (min(max(b[k], t['position'][k] - half[k]), t['position'][k] + half[k]) for k in (0, 1))
        base = t['position'][2] + 0.02 if t['container'] else t['top_z'] + 0.01
    else:
        tx, ty, base = target[0], target[1], target[2] + 0.005
    place = base + (o['dimensions'][2] if suction else z - (o['top_z'] - o['dimensions'][2]))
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
    yaw = math.atan2(-n[1], -n[0])
    if robot.get_state()['mobile']:   # point from the base toward the handle, up to 60 deg off the front
        b = robot.get_state()['base']
        yaw += max(-1.05, min(1.05, (math.atan2(h[1] - b[1], h[0] - b[0]) - yaw + math.pi) % (2 * math.pi) - math.pi))
    d = np.array([-math.cos(yaw), -math.sin(yaw), 0.0])
    robot.open_gripper(arm=arm); robot.side_grasp(yaw, arm=arm)
    robot.move_to(list(h + d * 0.15), arm=arm); robot.move_to(list(h), arm=arm)
    if robot.close_gripper(arm=arm) != name:
        return False
    q = o['open_limit'] * (fraction or (0.8 if o['joint'] == 'prismatic' else 0.6))
    if o['joint'] == 'prismatic':
        path = [h + n * abs(q) * k / 4 for k in range(1, 5)]
    else:
        c, axis = np.array(o['hinge']), np.array(o['axis']) / np.linalg.norm(o['axis'])
        turn = lambda v, a: v * math.cos(a) + np.cross(axis, v) * math.sin(a) + axis * np.dot(axis, v) * (1 - math.cos(a))
        path = [c + turn(h - c, q * k / 8) for k in range(1, 9)]
    if o['joint'] == 'prismatic' and robot.get_state()['mobile']:   # back up, pulling the drawer along
        b = robot.get_state()['base']
        robot.move_base(b[0] + n[0] * abs(q), b[1] + n[1] * abs(q), b[2])
    else:
        for p in path:
            robot.move_to(list(p), arm=arm)
    robot.open_gripper(arm=arm)
    return robot.get_object(name)['open_fraction'] >= 0.45

def transfer(name, target):
    if robot.get_state()['mobile']:
        return move(name, target)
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
`,me=`from .agentic import Agentic
from .scripted import Scripted

POLICIES = {p.name: p for p in (Agentic, Scripted)}     # scripted: a fixed pick-and-place, for tests
`,fe=`"""The paper's agentic policy on the arm:  a_k ~ pi(. | tau, rho, h_k),  o_{k+1} = Exec_T(a_k),  h_{k+1} = (h_k, a_k, o_{k+1}).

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
The robot tools move the robot; \`execute\` runs Python against the robot API below, for anything the tools don't cover.
Units are meters: +x away from the robot's start, +y left, +z up, {zero}.
Call \`done\` when the task is complete, and \`stop\` if it can't be done safely. If the task is unclear, \`ask_human\`.{skills}

{api}"""
SKILLS = ("\\nWhen code works and you would use it again, save it with \`save_skill\`: saved skills become tools in later "
          "tasks. Use a saved skill when one fits.")


def render_tools(system: str, schemas: list[dict]) -> str:
    """The system message with tool descriptions, as Qwen's chat template writes them (the paper's model reads this)."""
    sigs = "".join("\\n" + json.dumps(t, ensure_ascii=False) for t in schemas)
    return (system + "\\n\\n# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\n"
            "You are provided with function signatures within <tools></tools> XML tags:\\n<tools>" + sigs +
            "\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments within "
            "<tool_call></tool_call> XML tags:\\n<tool_call>\\n{\\"name\\": <function-name>, \\"arguments\\": "
            "<args-json-object>}\\n</tool_call>")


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
        return f"{text}\\nRelations: {', '.join(sorted(world.relations()))}"

    def get_scene():
        """The objects (position, size, top height, grasp point), their relations (on, inside, holding) and the
        arms (tool position, what each holds)."""
        state = robot.get_state()
        arms = "; ".join(f"{a}: tool at {[round(v, 3) for v in s['tcp_position']]}, holding {s['holding']}"
                         for a, s in state["arms"].items())
        base = f"\\nBase at {state['base']} (x, y, yaw)." if state.get("base") else ""
        return report(f"Objects:\\n{ctx.objects_text()}") + f"\\nArms: {arms}" + base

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
        Run Python against the robot API (\`robot\`, \`math\`, \`np\`) for anything the other tools don't cover.
        Returns what it printed, any error, and the relations afterwards.

        Args:
            code: The Python to run. Use print() to report what you observe.
        """
        out, err = ctx.execute(code, ns)
        return report((out.strip() or "(no output)") + (f"\\nError: {err}" if err else ""))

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
            return execute(f"skill_result = {name}(**skill_args)\\nif skill_result is not None:\\n    print(skill_result)")
        params = inspect.signature(fn).parameters
        args_doc = "".join(f"\\n    {p}: An argument of {name}." for p in params)
        tool.__name__, tool.__doc__ = name, description + (f"\\n\\nArgs:{args_doc}" if params else "")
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
            latest = ("The human says: " + " ".join(notes) + "\\n" if notes else "") + h[-1]
            context = (h[:1] + h[-KEEP:] if len(h) > KEEP + 1 else h)[:-1] + [latest]
            system = render_tools(f"{task}\\n{rho}", [tool_schema(t) for t in tools.values()])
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
`,pe=`from __future__ import annotations

import base64

from dataclasses import dataclass, field
from typing import Callable

from ..human import Human
from ..llm.client import LLM
from ..sim.robot_api import API_DOC, RobotAPI
from ..sim.sandbox import make_namespace, run_code, strip_fences
from ..sim.world import World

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
    memory: dict = field(default_factory=dict)   # per-session long-term memory: the saved skills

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
    uses_llm = True

    def run(self, task: str, ctx: Context) -> None:
        raise NotImplementedError


__all__ = ["Context", "Policy", "strip_fences", "API_DOC"]
`,ce=`from ..errors import Interrupted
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
`,he=`"""Run the showcase's agentic policy on this machine, with the site's code: robot arms at a table in MuJoCo."""

from __future__ import annotations

import asyncio
import sys
import threading
import time

from .session import Session, scenes


def run_arm(tasks, model: str = "mock", robot: str = "panda", scene: str = "cubes", skills: bool = False,
            viewer: bool = False, interactive: bool = False, policy: str = "agentic", log=print) -> list[dict]:
    """Run one or more tasks in one session, so skills saved in one task are tools in the next.
    model: mock, or any spec of agentic_policies.models (hf:, ollama:, openrouter:, openai:). skills: let the model
    save skills. interactive: type corrections and answers in the terminal. viewer: watch in MuJoCo's viewer, in
    real time. Returns the relations after each task."""
    tasks = [tasks] if isinstance(tasks, str) else list(tasks)
    return asyncio.run(_run(tasks, model, robot, scene, skills, viewer, interactive, policy, log))


async def _run(tasks, model, robot, scene, skills, viewer, interactive, policy, log):
    if scene not in scenes():
        raise ValueError(f"scene must be one of {list(scenes())}")
    if robot not in scenes()[scene]:
        raise ValueError(f"robot must be one of {scenes()[scene]} in the {scene} scene")
    view, clock = None, {}

    def emit(m: dict) -> None:
        kind = m.get("type")
        if kind == "log":
            log(f"{m['role']}: {m['text']}")
        elif kind == "stream_end" and m.get("text"):
            log(f"model: {m['text']}")
        elif kind == "ask":
            log(f"question: {m['question']}" + ("  (type an answer)" if interactive else ""))
        elif kind == "tools" and not clock.get("tools_shown"):
            clock["tools_shown"] = True
            log("tools: " + ", ".join(t["name"] for t in m["tools"]))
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
    session.memory["_use_skills"] = skills
    session.build(robot, scene)
    if viewer:
        import mujoco.viewer
        view = mujoco.viewer.launch_passive(session.world.h.model, session.world.h.data)
    if interactive:
        loop = asyncio.get_running_loop()

        def read():
            for line in sys.stdin:
                if line.strip():
                    loop.call_soon_threadsafe(session.receive, {"type": "say", "text": line.strip()})
        threading.Thread(target=read, daemon=True).start()
    results = []
    for i, task in enumerate(tasks):
        if i:
            session.build(robot, scene)       # a fresh table; the skills stay
            if view is not None:
                view.close()
                view = mujoco.viewer.launch_passive(session.world.h.model, session.world.h.data)
        session.receive({"type": "start", "policy": policy, "model": model, "task": task, "skills": skills})
        await session.task
        relations = sorted(session.world.relations())
        log("relations: " + ", ".join(relations))
        results.append({"task": task, "relations": relations, "skills": sorted(session.memory["skills"])})
    if view is not None:
        view.close()
    return results
`,_e=`"""One showcase session: the world, the saved skills, and episodes of the agentic policy.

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
`,ue="",ge=`"""Robots for the MuJoCo world, from MuJoCo Menagerie (public/mujoco/<dir>/, see scripts/vendor_menagerie.py).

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
    riser: tuple | None = None     # (body, height): mount that body higher, on a column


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
    gripper: str = "parallel"      # "parallel", or "hand": fingers curl and the object attaches (no finger contact)
    orient: bool = True            # False: position-only IK (the hand keeps a natural orientation)
    max_width: float = 0.08
    hand_actuators: list[str] = field(default_factory=list)   # a hand: every finger actuator, with these poses
    hand_open: tuple = ()
    hand_closed: tuple = ()
    no_collide: str | None = None  # body whose subtree passes through objects (a hand grasps by attaching)
    base_body: str | None = None   # where the arm starts, for "the nearest arm" (default: the robot's root)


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
    fixed_base: bool = False       # drop the root's free joint (a humanoid standing without a balance controller)
    base_joints: tuple = ()        # x, y, yaw joints of a base that drives (in the kitchen); added to fixed_base robots
    footprint: float = 0.3         # base radius for path planning
    base_height: float = 1.6       # planning ignores what is higher (a low base drives under a counter's overhang)
    standoff: float = 0.5          # base to target when parking to work on something
    gait: bool = False             # swing the legs while the base slides (cosmetic)
    extra: dict = field(default_factory=dict)


def _panda(prefix="panda/", pos=(-0.45, 0.0, 0.0), name="arm", rpy=(0.0, 0.0, 0.0)):
    return Robot("franka_emika_panda", "panda.xml", "link0", prefix, pos, rpy), Arm(
        name=name, robot=0, joints=[f"joint{i}" for i in range(1, 8)], actuators=[f"actuator{i}" for i in range(1, 8)],
        hand="hand", tcp=(0.0, 0.0, 0.1034), fingers=["left_finger", "right_finger"],
        gripper_actuator="actuator8", open_ctrl=255.0, closed_ctrl=0.0, finger_joints=["finger_joint1", "finger_joint2"],
        home=(0.0, -0.4, 0.0, -2.2, 0.0, 1.8, 0.785))       # same as the PyBullet showcase


def _piper(side: str, robot: int, home=None) -> Arm:
    return Arm(name=side, robot=robot, joints=[f"joint{i}" for i in range(1, 7)], actuators=[f"joint{i}" for i in range(1, 7)],
               hand="link6", tcp=(0.0, 0.0, 0.12), fingers=["link7", "link8"], gripper_actuator="gripper",
               open_ctrl=0.035, closed_ctrl=0.0, finger_joints=["joint7"], finger_open=0.035, finger_closed=0.0,
               max_width=0.07, home=home)


def _yam(side: str, robot: int, home=None) -> Arm:
    return Arm(name=side, robot=robot, joints=[f"joint{i}" for i in range(1, 7)], actuators=[f"joint{i}" for i in range(1, 7)],
               hand="link_6", tcp=(0.0, -0.042, 0.14), fingers=["lf_down", "rf_down"],
               gripper_actuator="gripper", open_ctrl=0.038, closed_ctrl=0.0, finger_joints=["left_finger"],
               finger_open=0.038, finger_closed=0.0, max_width=0.076, home=home)


def _aloha(side: str, robot: int, home=None) -> Arm:
    n = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]
    return Arm(name=side, robot=robot, joints=[f"{side}/{j}" for j in n], actuators=[f"{side}/{j}" for j in n],
               hand=f"{side}/gripper_base", tcp=(0.0, 0.0, 0.096),
               fingers=[f"{side}/left_finger_link", f"{side}/right_finger_link"], gripper_actuator=f"{side}/gripper",
               open_ctrl=0.037, closed_ctrl=0.002, finger_joints=[f"{side}/left_finger"], finger_open=0.037,
               finger_closed=0.002, max_width=0.074, home=home)


# tool point 0.2-0.25 m from the base toward the table center, 0.15-0.18 m up, pointing down (IK, random starts)
def _g1(side: str) -> Arm:
    s = 1 if side == "left" else -1
    hand = ["thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1"]
    return Arm(name=side, robot=0, joints=[f"{side}_{j}_joint" for j in (
                   "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")],
               actuators=[f"{side}_{j}_joint" for j in (
                   "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")],
               hand=f"{side}_wrist_yaw_link", tcp=(0.1, -0.03 * s, 0.0), fingers=[f"{side}_hand_thumb_2_link", f"{side}_hand_index_1_link"],
               gripper_actuator=f"{side}_hand_thumb_0_joint", open_ctrl=0.0, closed_ctrl=0.0, gripper="hand", orient=False,
               hand_actuators=[f"{side}_hand_{j}_joint" for j in hand], hand_open=(0.0,) * 7,
               hand_closed=(0.0, 0.6 * s, 1.0 * s, -1.0 * s, -1.0 * s, -1.0 * s, -1.0 * s),
               no_collide=f"{side}_wrist_roll_link", home=(0.2, 0.2 * s, 0.0, 1.28, 0.0, 0.0, 0.0), max_width=0.1,
               base_body=f"{side}_shoulder_pitch_link")


def _tidybot() -> Arm:
    return Arm(name="arm", robot=0, joints=[f"joint_{i}" for i in range(1, 8)], actuators=[f"joint_{i}" for i in range(1, 8)],
               hand="bracelet_link", tcp=(0.0, 0.0, -0.181525), fingers=["left_pad", "right_pad"],
               gripper_actuator="fingers_actuator", open_ctrl=0.0, closed_ctrl=255.0,
               finger_joints=["right_driver_joint", "left_driver_joint"], finger_open=0.0, finger_closed=0.8,
               down_rpy=(0.0, 0.0, 0.0), max_width=0.085, home=(0.0, 0.172, 3.142, -1.885, 0.0, -1.085, 1.571))   # tool 0.35 m ahead, 1 m up


HOMES: dict[str, dict[str, tuple]] = {
    "piper": {"left": (-0.754, 1.433, -1.06, 0.0, 1.22, 0.0), "right": (0.731, 1.423, -1.065, 0.017, 1.22, 0.0)},
    "yam": {"left": (-0.811, 1.316, 1.347, -1.571, -0.027, 1.568), "right": (0.794, 1.329, 1.358, -1.571, 0.0, 1.571)},
    "aloha": {"left": (0.037, -0.51, 0.702, -0.001, 1.379, -1.571), "right": (-0.045, -0.51, 0.702, -0.001, 1.379, -1.571)},
}

_r, _a = _panda()
EMBODIMENTS = {
    "panda": Embodiment("panda", "Franka Panda", robots=[_r], arms=[_a]),
    "piper": Embodiment(
        "piper", "AgileX Piper (bimanual)", kind="bimanual",
        robots=[Robot("agilex_piper", "piper.xml", "base_link", "left/", (-0.25, 0.28, 0.0)),
                Robot("agilex_piper", "piper.xml", "base_link", "right/", (-0.25, -0.28, 0.0))],
        arms=[_piper("left", 0, HOMES.get("piper", {}).get("left")), _piper("right", 1, HOMES.get("piper", {}).get("right"))]),
    "yam": Embodiment(
        "yam", "I2RT YAM (bimanual)", kind="bimanual",
        robots=[Robot("i2rt_yam", "yam.xml", "arm", "left/", (-0.25, 0.305, 0.0)),
                Robot("i2rt_yam", "yam.xml", "arm", "right/", (-0.25, -0.305, 0.0))],
        arms=[_yam("left", 0, HOMES.get("yam", {}).get("left")), _yam("right", 1, HOMES.get("yam", {}).get("right"))]),
    "aloha": Embodiment(       # ALOHA's own layout: the two arms face each other across the table
        "aloha", "ALOHA (bimanual)", kind="bimanual",
        robots=[Robot("aloha", "aloha.xml", "left/base_link", "aL/", key=None),
                Robot("aloha", "aloha.xml", "right/base_link", "aR/", key=None)],
        arms=[_aloha("left", 0, HOMES.get("aloha", {}).get("left")), _aloha("right", 1, HOMES.get("aloha", {}).get("right"))]),
    "g1": Embodiment(          # pelvis fixed at the table, sliding on the floor in the kitchen; the hands attach what they close on
        "g1", "Unitree G1 (humanoid)", kind="humanoid", fixed_base=True, table_front=-0.2, floor_z=-0.85,
        base_joints=("base_x", "base_y", "base_yaw"), footprint=0.2, standoff=0.25, gait=True,
        scene_offset=(-0.12, 0.0),     # its arms are short: the objects move toward it, the table is counter height
        robots=[Robot("unitree_g1", "g1_with_hands.xml", "pelvis", "g1/", (-0.36, 0.0, -0.85), key=None)],
        arms=[_g1("left"), _g1("right")]),
    "tidybot": Embodiment(     # Stanford TidyBot: a Kinova Gen3 with a Robotiq 2F-85 on a holonomic base
        "tidybot", "TidyBot (mobile)", kind="mobile", tabletop=False, footprint=0.38, standoff=0.5, base_height=0.4,
        base_joints=("joint_x", "joint_y", "joint_th"),
        # the arm on a riser: from the stock 0.335 m mount it can't point down at counter height (0.9 m)
        robots=[Robot("stanford_tidybot", "tidybot.xml", "base_link", "tb/", key=None, riser=("gen3/base_link", 0.4))],
        arms=[_tidybot()]),
}
`,be=`"""The MuJoCo side of the world, on the mujoco package: compile scenes, step, IK, contacts, grasp welds,
checkpoints, and the geometry and poses a renderer draws.

A line-for-line port of site/frontend/src/mj/sim_host.js (the browser's host on MuJoCo's WASM build), so
world.py runs unchanged in both places. Results come back the way Pyodide hands JS values to Python:
lists with .to_py() and objects with attributes.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import mujoco
import numpy as np

ORIENT_WEIGHT = 0.02      # IK error per radian of orientation error (m/rad); same in sim_host.js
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
        # the mujoco package matches asset files by base name, and robots share names (base_link.stl), so pass
        # only the files of the robots this scene uses (the browser's file system keys on full paths)
        xmls = {k: v for k, v in self.assets.items() if k.endswith(".xml")}
        used = set(re.findall(r'robots/([^/"]+)/', "".join(v.decode(errors="ignore") for v in xmls.values())))
        assets = {**xmls, **{k: v for k, v in self.assets.items() if k.split("/")[1:2] and k.split("/")[1] in used}}
        self.model = mujoco.MjModel.from_xml_string(self.assets[path].decode(), assets)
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
            # orientation counts 2 cm per radian, so a twisted grasp isn't taken for a good one
            e = np.linalg.norm(ep) + (ORIENT_WEIGHT * 2 * np.arccos(min(1.0, abs(float(np.dot(tq, cq))))) if tq is not None else 0)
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

    # grasp welds: an equality defined inactive in the XML, switched on holding body2 where it is now. A connect
    # (a handle) is a ball joint at \`point\` (world), so a door can turn about the grasp
    def weld(self, name: str, active: bool, point=None) -> None:
        m = self.model
        e = self.id("equality", name)
        if e < 0:
            raise ValueError(f"no equality {name}")
        if active:
            a, b = self.body(int(m.eq_obj1id[e])), self.body(int(m.eq_obj2id[e]))
            if m.eq_type[e] == mujoco.mjtEq.mjEQ_CONNECT:
                p = np.array(point if point is not None else b.pos, dtype=float)
                row = [*_rotate(_conj(np.array(a.quat)), p - np.array(a.pos)), *_rotate(_conj(np.array(b.quat)), p - np.array(b.pos))]
            else:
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
`,ye=`"""A kitchen in MJCF: a wall oven in a tall unit, a counter run over a drawer unit and a cabinet; a fridge; a
microwave on the counter; an island. Floor at z=0. Fronts face -x (toward the robot's start).

Each unit that opens is a static carcass body with one moving child (door or drawer) on a hinge or slide joint;
the handle is a geom of the moving body. Ported from the PyBullet showcase, with the oven raised and the cabinet
narrowed so a humanoid and a wide mobile base can both open everything.
"""

from __future__ import annotations

FRONT = 1.4          # x of the counter fronts
DEPTH = 0.58
COUNTER_H = 0.9      # top of the counter slab
T = 0.02             # panel thickness
ISLAND_X = -0.3      # island center; its far edge leaves a 1.3 m aisle to the counter

WHITE = [0.93, 0.92, 0.89, 1]
GRANITE = [0.24, 0.24, 0.26, 1]
STEEL = [0.72, 0.73, 0.75, 1]
DARK = [0.16, 0.16, 0.18, 1]
GLASS = [0.1, 0.12, 0.15, 1]
WOOD = [0.62, 0.52, 0.40, 1]
FRIDGE = [0.85, 0.86, 0.87, 1]
FLOOR = [0.8, 0.78, 0.74, 1]


def _v(x) -> str:
    return " ".join(f"{float(a):.4g}" for a in x)


def _geom(q, name=None, at=(0, 0, 0)) -> str:
    pos = [a + b + c for a, b, c in zip(at, q.get("pos", (0, 0, 0)), q.get("offset", (0, 0, 0)))]
    collide = "" if q.get("collide", True) else ' contype="0" conaffinity="0"'
    mass = f' mass="{q["mass"]}"' if "mass" in q else ""
    label = f' name="{name}"' if name else ""
    return (f'<geom{label} type="box" size="{_v(q["half"])}" pos="{_v(pos)}" rgba="{_v(q["rgba"])}"{mass}{collide}/>')


def carcass(width, height, shelf=None, color=WHITE):
    """Box open at the front, in the unit frame (x into the unit, origin front-bottom-center)."""
    w2 = width / 2
    parts = [
        {"pos": (DEPTH / 2, w2 - T / 2, height / 2), "half": (DEPTH / 2, T / 2, height / 2), "rgba": color},
        {"pos": (DEPTH / 2, -w2 + T / 2, height / 2), "half": (DEPTH / 2, T / 2, height / 2), "rgba": color},
        {"pos": (DEPTH / 2, 0, 0.09), "half": (DEPTH / 2, w2, T / 2), "rgba": color},
        {"pos": (0.04, 0, 0.04), "half": (0.01, w2, 0.04), "rgba": DARK},
        {"pos": (DEPTH / 2, 0, height - T / 2), "half": (DEPTH / 2, w2, T / 2), "rgba": color},
        {"pos": (DEPTH - T / 2, 0, height / 2), "half": (T / 2, w2, height / 2), "rgba": color},     # back
    ]
    if shelf:
        parts.append({"pos": (DEPTH / 2, 0, shelf), "half": (DEPTH / 2 - 0.02, w2 - T, T / 2), "rgba": color})
    return parts


def side_door(width, z0, z1, hinge_left=True, color=WHITE, handle_z=None, handle_half=0.1):
    """A door hinged on a vertical edge at the front plane: (moving part, its children, joint).
    Hinged on the +y side it opens outward (toward -x) with negative angles."""
    s = 1 if hinge_left else -1
    h = z1 - z0
    hz = handle_z if handle_z is not None else h * 0.75     # above the door's bottom edge
    door = {"pos": (-T / 2, s * width / 2, z0), "half": (T / 2, width / 2 - 0.005, h / 2),
            "offset": (0, -s * width / 2, h / 2), "rgba": color, "mass": 1.0}
    kids = [{"handle": True, "pos": (-0.045, -s * (width - 0.05), hz), "half": (0.01, 0.01, handle_half), "rgba": STEEL},
            {"pos": (-0.025, -s * (width - 0.05), hz), "half": (0.012, 0.008, 0.6 * handle_half), "rgba": STEEL,
             "collide": False}]
    lim = (-1.9, 0.0) if s > 0 else (0.0, 1.9)
    return door, kids, {"type": "revolute", "axis": (0, 0, 1), "limits": lim, "sign": -s, "width": width}


def _unit(name, pos, fixed, moving, kids, joint, friction):
    """MJCF for one unit, and what the world needs to know about it."""
    jt = "hinge" if joint["type"] == "revolute" else "slide"
    lo, hi = joint["limits"]
    inner = "".join(_geom({**q, "mass": q.get("mass", 0.05)}, f"{name}/handle" if q.get("handle") else None)
                    for q in kids)
    xml = (f'<body name="{name}" pos="{_v(pos)}">' + "".join(_geom(q) for q in fixed) +
           f'<body name="{name}/front" pos="{_v(moving["pos"])}">'
           f'<joint name="{name}/joint" type="{jt}" axis="{_v(joint["axis"])}" range="{lo} {hi}" damping="2" '
           f'frictionloss="{friction}" armature="0.05"/>'
           + _geom({**moving, "pos": (0, 0, 0)}) + inner + "</body></body>")
    return xml, {"type": joint["type"], "axis": list(joint["axis"]), "limits": (lo, hi), "sign": joint["sign"],
                 "width": joint.get("width")}


def build() -> tuple[str, dict]:
    """(worldbody MJCF, {"units": name -> joint info, "furniture": name -> kind, "objects": [specs], "walls": [bodies]})."""
    xml, units = [], {}
    xml.append(f'<geom name="floor" type="plane" size="2.6 2.6 0.1" rgba="{_v(FLOOR)}"/>')
    # the wall behind the counter run, deep enough that nothing plans a path behind it
    xml.append(f'<body name="wall" pos="{FRONT + DEPTH + 0.32} 0 1.1"><geom type="box" size="0.3 2.6 1.1" rgba="0.9 0.89 0.86 1"/></body>')
    carcass_h = COUNTER_H - 0.04
    xml.append(f'<body name="counter" pos="{_v((FRONT + DEPTH / 2 - 0.02, 0.18, COUNTER_H - 0.02))}">'
               f'<geom type="box" size="{_v((DEPTH / 2 + 0.02, 0.88, 0.02))}" rgba="{_v(GRANITE)}"/></body>')
    xml.append(f'<body name="plain cabinet" pos="{_v((FRONT + DEPTH / 2, 0.725, carcass_h / 2))}">'
               f'<geom type="box" size="{_v((DEPTH / 2, 0.325, carcass_h / 2))}" rgba="{_v(WHITE)}"/></body>')
    xml.append(f'<body name="island" pos="{_v((ISLAND_X, 0, COUNTER_H / 2))}">'
               f'<geom type="box" size="{_v((0.3, 0.5, COUNTER_H / 2))}" rgba="{_v(WOOD)}"/></body>')

    def add(name, pos, fixed, moving, kids, joint, friction):
        x, info = _unit(name, pos, fixed, moving, kids, joint, friction)
        xml.append(x)
        units[name] = info

    # wall oven in a tall unit: door hinged at the bottom (0.72 m), handle at 1.16 m
    fixed = carcass(0.6, 2.0) + [
        {"pos": (DEPTH / 2, 0, 0.71), "half": (DEPTH / 2 - 0.02, 0.28, T / 2), "rgba": DARK},     # oven floor
        {"pos": (DEPTH / 2, 0, 1.25), "half": (DEPTH / 2 - 0.02, 0.28, T / 2), "rgba": DARK},     # oven top
        {"pos": (DEPTH - 0.03, 0, 0.98), "half": (0.01, 0.28, 0.26), "rgba": DARK},                # oven back
        {"pos": (-T / 2, 0, 0.4), "half": (T / 2, 0.29, 0.3), "rgba": WHITE},                     # fronts
        {"pos": (-T / 2, 0, 1.31), "half": (T / 2, 0.29, 0.05), "rgba": DARK},
        {"pos": (-T / 2, 0, 1.68), "half": (T / 2, 0.29, 0.3), "rgba": WHITE}]
    door = {"pos": (-T / 2, 0, 0.72), "half": (T / 2, 0.29, 0.26), "offset": (0, 0, 0.26), "rgba": STEEL, "mass": 2.0}
    kids = [{"pos": (-0.012, 0, 0.28), "half": (0.002, 0.2, 0.12), "rgba": GLASS, "collide": False},
            {"handle": True, "pos": (-0.05, 0, 0.44), "half": (0.01, 0.22, 0.01), "rgba": STEEL},
            {"pos": (-0.03, 0, 0.44), "half": (0.012, 0.2, 0.006), "rgba": STEEL, "collide": False}]
    add("oven", (FRONT, -1.0, 0), fixed, door, kids, {"type": "revolute", "axis": (0, 1, 0), "limits": (-1.5, 0.0), "sign": -1}, 6.0)

    # drawer unit: a wide top drawer over a closed lower front
    dz, w2 = 0.62, 0.35
    fixed = carcass(2 * w2, carcass_h) + [{"pos": (-T / 2, 0, 0.35), "half": (T / 2, w2 - 0.005, 0.26), "rgba": WHITE}]
    drawer = {"pos": (0, 0, dz), "half": (0.23, w2 - 0.03, 0.008), "offset": (0.25, 0, 0.0), "rgba": WHITE, "mass": 1.0}
    kids = [{"pos": (-T / 2, 0, 0.09), "half": (T / 2, w2 - 0.005, 0.1), "rgba": WHITE},
            {"pos": (0.25, w2 - 0.035, 0.05), "half": (0.23, 0.008, 0.05), "rgba": WHITE},
            {"pos": (0.25, -w2 + 0.035, 0.05), "half": (0.23, 0.008, 0.05), "rgba": WHITE},
            {"pos": (0.47, 0, 0.05), "half": (0.008, w2 - 0.03, 0.05), "rgba": WHITE},
            {"handle": True, "pos": (-0.055, 0, 0.12), "half": (0.01, 0.1, 0.01), "rgba": STEEL},
            {"pos": (-0.035, 0, 0.12), "half": (0.012, 0.08, 0.006), "rgba": STEEL, "collide": False}]
    add("top drawer", (FRONT, -0.35, 0), fixed, drawer, kids, {"type": "prismatic", "axis": (1, 0, 0), "limits": (-0.38, 0.0), "sign": -1}, 8.0)

    # cabinet with a shelf; one narrow door hinged on its left (+y) edge
    door, kids, joint = side_door(0.4, 0.1, carcass_h - 0.02, handle_z=0.66)
    add("cabinet", (FRONT, 0.2, 0), carcass(0.4, carcass_h, shelf=0.45), door, kids, joint, 2.0)

    # microwave on the counter, door hinged on the left
    mw_w, mw_h = 0.48, 0.3
    fixed = [{"pos": (0.18, mw_w / 2 - T / 2, mw_h / 2), "half": (0.18, T / 2, mw_h / 2), "rgba": DARK},
             {"pos": (0.18, -mw_w / 2 + T / 2, mw_h / 2), "half": (0.18, T / 2, mw_h / 2), "rgba": DARK},
             {"pos": (0.18, 0, T / 2), "half": (0.18, mw_w / 2, T / 2), "rgba": DARK},
             {"pos": (0.18, 0, mw_h - T / 2), "half": (0.18, mw_w / 2, T / 2), "rgba": DARK},
             {"pos": (0.36 - T / 2, 0, mw_h / 2), "half": (T / 2, mw_w / 2, mw_h / 2), "rgba": DARK}]
    door, kids, joint = side_door(mw_w, 0.0, mw_h, color=GLASS, handle_z=0.15, handle_half=0.08)
    add("microwave", (FRONT + 0.15, 0.75, COUNTER_H), fixed, door, kids, joint, 1.0)

    # fridge, door hinged on its left (+y) edge
    fr_w, fr_h = 0.65, 1.8
    door, kids, joint = side_door(fr_w, 0.1, fr_h - 0.02, color=FRIDGE, handle_z=0.95, handle_half=0.25)
    add("fridge", (FRONT, 1.45, 0), carcass(fr_w, fr_h, shelf=0.9, color=FRIDGE), door, kids, joint, 2.0)

    def box(name, x, y, z, size, rgba, mass=0.15, yaw=0.0):
        return {"name": name, "shape": "box", "size": size, "rgba": rgba, "pos": [x, y, z], "mass": mass, "yaw": yaw}

    def cyl(name, x, y, z, r, h, rgba, mass=0.15):
        return {"name": name, "shape": "cylinder", "radius": r, "height": h, "rgba": rgba, "pos": [x, y, z], "mass": mass}

    def ball(name, x, y, z, r, rgba, mass=0.05):
        return {"name": name, "shape": "sphere", "radius": r, "rgba": rgba, "pos": [x, y, z], "mass": mass}

    F, C, I = FRONT, COUNTER_H, ISLAND_X + 0.05     # I: island positions as in the PyBullet kitchen (island at -0.05)
    objects = [
        # island
        {"name": "bowl", "shape": "bowl", "radius": 0.07, "height": 0.05, "rgba": [0.9, 0.9, 0.87, 1], "pos": [I - 0.2, 0.17, C]},
        {"name": "plate", "shape": "bowl", "radius": 0.1, "height": 0.015, "rgba": [0.96, 0.96, 0.95, 1], "pos": [I - 0.15, -0.25, C]},
        ball("apple", I - 0.27, 0.38, C, 0.036, [0.8, 0.1, 0.1, 1]),
        box("banana", I - 0.26, -0.01, C, [0.035, 0.17, 0.035], [0.95, 0.85, 0.25, 1], 0.07),
        cyl("mug", I - 0.05, 0.35, C, 0.04, 0.09, [0.2, 0.4, 0.8, 1], 0.12),
        # counter
        cyl("coffee can", F + 0.12, -0.3, C, 0.035, 0.13, [0.55, 0.15, 0.1, 1], 0.4),
        box("cracker box", F + 0.4, -0.55, C, [0.06, 0.16, 0.21], [0.85, 0.2, 0.15, 1], 0.41),
        box("sugar box", F + 0.4, 0.3, C, [0.04, 0.09, 0.175], [0.95, 0.9, 0.55, 1], 0.5),
        box("sponge", F + 0.12, 0.15, C, [0.07, 0.11, 0.03], [0.55, 0.8, 0.25, 1], 0.01),
        # top drawer (its floor is at z=0.628)
        box("spoon", F + 0.25, -0.55, dz + 0.008, [0.15, 0.025, 0.012], [0.78, 0.79, 0.81, 1], 0.03),
        box("fork", F + 0.25, -0.35, dz + 0.008, [0.15, 0.025, 0.012], [0.7, 0.71, 0.74, 1], 0.03),
        box("knife", F + 0.25, -0.15, dz + 0.008, [0.17, 0.02, 0.012], [0.6, 0.61, 0.64, 1], 0.03),
        # cabinet: shelf and floor
        cyl("soup can", F + 0.2, 0.1, 0.46, 0.033, 0.1, [0.8, 0.15, 0.15, 1], 0.35),
        cyl("tuna can", F + 0.2, 0.28, 0.46, 0.042, 0.033, [0.3, 0.4, 0.7, 1], 0.17),
        box("gelatin box", F + 0.22, 0.1, 0.1, [0.028, 0.085, 0.073], [0.85, 0.3, 0.5, 1], 0.1),
        box("pudding box", F + 0.22, 0.28, 0.1, [0.035, 0.11, 0.089], [0.5, 0.3, 0.2, 1], 0.19),
        # fridge: shelf and floor
        box("mustard bottle", F + 0.22, 1.3, 0.91, [0.05, 0.09, 0.19], [0.95, 0.8, 0.1, 1], 0.6),
        ball("lemon", F + 0.2, 1.5, 0.91, 0.027, [0.95, 0.9, 0.2, 1], 0.03),
        ball("orange", F + 0.35, 1.58, 0.91, 0.037, [1.0, 0.55, 0.05, 1], 0.05),
        ball("peach", F + 0.22, 1.35, 0.1, 0.03, [1.0, 0.7, 0.45, 1], 0.03),
    ]
    furniture = {"counter": "surface", "island": "surface", "plain cabinet": "furniture"}
    return "".join(xml), {"units": units, "furniture": furniture, "objects": objects, "walls": ["wall"]}
`,we=`"""The API that LLM-written code calls. Same functions on every embodiment.

(Browser copy of site/backend/app/sim/robot_api.py, on the MuJoCo world.)

Every motion/gripper call takes an optional \`arm\`. Without it: the arm holding something
keeps going; otherwise move_to picks the arm whose base is nearest the target, and
grasp/release use the arm that moved last.
"""

from __future__ import annotations

import math

import numpy as np

from .robot_doc import ARTICULATED_DOC, MOBILE_DOC
from .world import ArmState, World

API_DOC = """\\
Robot API (call as \`robot.<fn>\`). World frame: +x forward (away from the robot's start), +y left, +z up, {zero}. Units: meters, radians.
- robot.arms() -> arm names, e.g. ["arm"] or ["left", "right"].
- robot.best_arm(points) -> the arm whose base is nearest the given [x, y, z] points (e.g. pick and place positions).
- robot.can_reach(xyz, arm=None) -> True if that arm (default: best_arm) can reach xyz pointing down, and the point 10 cm above it.
  On two-armed robots each arm reaches mostly its own side: to move an object across, set it down in the middle and use the other arm.
- robot.objects() -> list of object names in the scene.
- robot.get_object(name) -> {name, position [x,y,z] (center; for containers the bottom center), yaw, dimensions [dx,dy,dz], top_z,
  grasp_point [x,y,z] (where to close the fingers: the center, or near the top of a tall object), grasp_yaw, container}.
- robot.get_state(arm=None) -> {arm, tcp_position, holding, gripper, arms: {name: {tcp_position, holding}}}.
- robot.move_to(xyz, arm=None): move the tool point in a straight line to [x, y, z], keeping orientation. Returns True if reached.
- robot.top_grasp(yaw=0.0, arm=None): point the tool straight down, fingers closing along world direction \`yaw\`.
  get_object(name)["grasp_yaw"] is the direction across the object's narrow side.
- robot.open_gripper(arm=None): release whatever is held.
- robot.close_gripper(arm=None): grasp the object at the tool point. Returns its name, or None.
- robot.home(arm=None): return one arm (or all) to the start pose.
\`arm\` is optional: without it the arm holding something keeps going, otherwise the arm nearest the target is used.
The tool point must be at the object's grasp_point (or its top for suction) to grasp it.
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
        quat = self._w.side_quat(a, float(yaw), float(pitch))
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
        w = self._w
        pose = w.stand_point(name, standoff)
        if pose is None:
            print(f"go_to: WARNING no free spot in front of {name}")
            return False
        for a in w.arms.values():          # tuck free arms before driving
            if not a.attached:
                w.move_joints(a, a.home)
        holder = next((a for a in w.arms.values() if a.attached), None)
        if holder is not None and len(w.arms) > 1:     # step aside so the arm holding something faces the target
            bx, by, byaw = w.base_pose
            dx, dy = w.arm_base_xy(holder) - np.array([bx, by])
            side = -math.sin(byaw) * dx + math.cos(byaw) * dy
            x, y, yaw = pose
            shifted = (x + math.sin(yaw) * side, y - math.cos(yaw) * side, yaw)
            if w.move_base(*shifted)[0]:
                return True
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
    if robot.get_state()["mobile"]:      # drive to each; the arm nearest the object once there
        return _move(robot, obj, target, None)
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


def _move(robot: RobotAPI, obj: str, target, arm: str | None) -> bool:
    """Pick obj and put it on target (an object name, or a table point [x, y, 0])."""
    if robot.get_state()["mobile"]:
        robot.go_to(obj)
    o = robot.get_object(obj)
    arm = arm or robot.best_arm([o["position"]])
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
        if t["kind"] == "surface" and robot.get_state()["mobile"]:    # a counter: the spot in front of the robot
            b, half = robot.get_state()["base"], [d / 2 - 0.15 for d in t["dimensions"][:2]]
            tx, ty = (min(max(b[k], t["position"][k] - half[k]), t["position"][k] + half[k]) for k in (0, 1))
        base = t["position"][2] + 0.02 if t["container"] else t["top_z"] + 0.01
    else:
        tx, ty, base = target[0], target[1], target[2] + 0.005
    place_z = base + (o["dimensions"][2] if suction else z - (o["top_z"] - o["dimensions"][2]))   # held this high above its bottom
    robot.move_to([tx, ty, place_z + 0.08], arm=arm)
    robot.move_to([tx, ty, place_z], arm=arm)
    robot.open_gripper(arm=arm)
    robot.move_to([tx, ty, place_z + 0.08], arm=arm)
    return True


def open_unit(robot: RobotAPI, name: str, fraction: float | None = None) -> bool:
    """Reference skill: grab the handle, pull a drawer straight out or swing a door around its hinge.
    The grasp holds the handle at a point, so the door can turn while the gripper keeps its orientation."""
    if robot.get_state()["mobile"]:
        robot.go_to(name)
    o = robot.get_object(name)
    h, n = np.array(o["handle"]), np.array(o["front_normal"])
    arm = robot.best_arm([o["handle"]])
    yaw = math.atan2(-n[1], -n[0])
    if robot.get_state()["mobile"]:     # point along the line from the base, up to 60 deg off the front: easier to reach
        b = robot.get_state()["base"]
        off = (math.atan2(h[1] - b[1], h[0] - b[0]) - yaw + math.pi) % (2 * math.pi) - math.pi
        yaw += max(-1.05, min(1.05, off))
    d = np.array([-math.cos(yaw), -math.sin(yaw), 0.0])
    robot.open_gripper(arm=arm)
    robot.side_grasp(yaw, arm=arm)    # turn the gripper first: pointing down it can't get close
    robot.move_to(list(h + d * 0.15), arm=arm)
    robot.move_to(list(h), arm=arm)
    if robot.close_gripper(arm=arm) != name:
        return False
    q = o["open_limit"] * (fraction or (0.8 if o["joint"] == "prismatic" else 0.6))   # doors: far enough to reach inside
    if o["joint"] == "prismatic":
        path = [h + n * abs(q) * k / 4 for k in range(1, 5)]
    else:
        c, axis = np.array(o["hinge"]), np.array(o["axis"]) / np.linalg.norm(o["axis"])
        turn = lambda v, a: v * math.cos(a) + np.cross(axis, v) * math.sin(a) + axis * np.dot(axis, v) * (1 - math.cos(a))
        path = [c + turn(h - c, q * k / 8) for k in range(1, 9)]
    if o["joint"] == "prismatic" and robot.get_state()["mobile"]:    # back the base up, pulling the drawer along
        b = robot.get_state()["base"]
        robot.move_base(b[0] + n[0] * abs(q), b[1] + n[1] * abs(q), b[2])
    else:
        for p in path:
            robot.move_to(list(p), arm=arm)
    robot.open_gripper(arm=arm)
    return robot.get_object(name)["open_fraction"] >= 0.45
`,ke=`"""Extra API text for mobile robots and scenes with things that open (added by RobotAPI.doc())."""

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
`,ve=`"""Run LLM-written code against the robot API.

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
`,xe=`"""Scenes: a list of objects on a table. Positions are in the world frame, table top at z=0."""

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
        "embodiments": ["tidybot", "g1"],
        "objects": [],   # built in kitchen.py
    },
}


def embodiments_for(scene: str) -> list[str]:
    from .embodiments import EMBODIMENTS
    spec = SCENES[scene]
    return spec.get("embodiments") or [n for n, e in EMBODIMENTS.items() if e.tabletop]
`,je=`"""Tiny task parser shared by the scripted policy and the mock LLM."""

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
`,qe=`"""MuJoCo world: robots at a table with scene objects, or a mobile robot in a kitchen.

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

from . import kitchen
from .embodiments import EMBODIMENTS, Arm, Embodiment
from .scenes import SCENES

# robot files: in the browser the loader copies them into Pyodide's file system; locally they ship with the package
ROBOTS = "/mujoco" if sys.platform == "emscripten" else str(Path(__file__).resolve().parents[1] / "assets" / "mujoco")
FRAME_HZ = 30
APPROACH_SPEED = 0.1            # m/s, straight down onto an object
STIFF_KP = 1500                 # arm joints' position gain (N m / rad)
MAX_QDOT = 2.4                  # rad/s: joint targets are rate-limited so an IK branch flip can't swing the arm
TABLE_BACK, TABLE_HALF_Y, TABLE_T = 0.6, 0.5, 0.04
WOOD, TILE = "0.62 0.52 0.40 1", "0.86 0.85 0.83 1"


def J(x):
    return to_js(x)


def _inline_includes(root: ET.Element, folder: str) -> None:
    """Replace <include file="..."/> with the included file's elements (MuJoCo's file system holds only meshes)."""
    for parent in list(root.iter()):
        for k, child in reversed(list(enumerate(parent))):
            if child.tag == "include":
                inc = ET.parse(f"{folder}/{child.get('file')}").getroot()
                _inline_includes(inc, folder)
                parent.remove(child)
                for j, e in enumerate(list(inc)):
                    parent.insert(k + j, e)


@dataclass
class ArmState:
    spec: Arm
    joints: list                 # host joint records
    qadr: list[int]
    acts: list[int]
    grip_acts: list[int]
    site: int
    hand: int
    fingers: set[int]
    base_xy: np.ndarray
    base_id: int = -1            # body whose position is the arm's base (moves with a mobile base)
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
        self.start = list(spec.get("robot_start", (0.0, 0.0, 0.0)))
        self._base_cmd = list(self.start)
        self._gait = 0.0
        self._legs: dict[str, int] = {}
        self.objects: dict[str, int] = {}        # name -> body id
        self.static: set[str] = set()
        self.kinds: dict[str, str] = {}
        self.dims: dict[str, list[float]] = {}
        self.units: dict[str, dict] = {}
        self.owner: dict[int, str] = {}         # body id -> object, furniture or unit name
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
        if self.kind == "kitchen":
            for name, kind in self._kitchen["furniture"].items():
                self.objects[name], self.kinds[name] = h.id("body", name), kind
                self.static.add(name)
                lo, hi = (v.to_py() for v in h.bodyAabb(self.objects[name]))
                self.dims[name] = [round(b - a, 3) for a, b in zip(lo, hi)]
            for name, u in self._kitchen["units"].items():
                u.update(body=h.id("body", name), front=h.id("body", f"{name}/front"),
                         qadr=int(h.joint(f"{name}/joint").qadr), handle=h.id("geom", f"{name}/handle"))
                self.objects[name], self.kinds[name], self.units[name] = u["body"], "articulated", u
                self.static.add(name)
                self.owner[u["front"]] = name
        else:
            self.objects["table"] = h.id("body", "table")
            self.kinds["table"], self.dims["table"] = "surface", self._table_dims
            self.static.add("table")
        self.owner.update({b: n for n, b in self.objects.items()})
        if self.mobile:
            prefix = self.emb.robots[0].prefix
            self.base_qadr = [int(h.joint(prefix + n).qadr) for n in self.emb.base_joints]
            self.base_acts = [h.actuator(prefix + n) for n in self.emb.base_joints]
            self._legs = {f"{s}_{n}": h.actuator(f"{prefix}{s}_{n}_joint") for s in ("left", "right")
                          for n in ("hip_pitch", "knee", "ankle_pitch")} if self.emb.gait else {}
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
        _inline_includes(root, f"{ROBOTS}/{r.dir}")
        comp = root.find("compiler")
        if comp is not None and comp.get("meshdir"):
            comp.set("meshdir", f"robots/{r.dir}/{comp.get('meshdir')}")
        # stiff joint tracking, like a real arm's controller (some Menagerie arms ship kp ~10-80, which lags by cm)
        arm_joints = {j for a in self.emb.arms if a.robot == i for j in a.joints}
        for act in root.iter("position"):
            if act.get("joint") in arm_joints:
                for k in ("kv", "forcerange"):
                    act.attrib.pop(k, None)
                act.set("kp", str(STIFF_KP))
                act.set("dampratio", "1")
                act.set("forcelimited", "false")
        if self.emb.fixed_base:      # its keyframes would have the free joint's 7 values too many
            for k in root.findall("keyframe"):
                root.remove(k)
            for parent in root.iter("body"):
                for k, j in reversed(list(enumerate(parent))):
                    if j.tag == "freejoint" or (j.tag == "joint" and j.get("type") == "free"):
                        parent.remove(j)
                        if self.mobile:      # it slides on the floor instead: x, y, yaw, driven like a mobile base
                            axes = (("slide", "1 0 0"), ("slide", "0 1 0"), ("hinge", "0 0 1"))
                            for n, (kind, axis) in reversed(list(zip(self.emb.base_joints, axes))):
                                parent.insert(k, ET.Element("joint", name=n, type=kind, axis=axis, armature="0", frictionloss="0"))
            if self.mobile:
                acts = root.find("actuator")
                if acts is None:
                    acts = ET.SubElement(root, "actuator")
                for n, kp, kv in zip(self.emb.base_joints, (1e6, 1e6, 5e4), (5e4, 5e4, 1e3)):
                    ET.SubElement(acts, "position", name=n, joint=n, kp=str(kp), kv=str(kv))
        if r.riser:
            body, dz = r.riser
            b = next(b for b in root.iter("body") if b.get("name") == body)
            x, y, z = (float(v) for v in (b.get("pos") or "0 0 0").split())
            b.set("pos", f"{x} {y} {z + dz}")
            parent = next(p for p in root.iter("body") if b in list(p))
            ET.SubElement(parent, "geom", type="box", size=f"0.07 0.07 {dz / 2}", pos=f"{x} {y} {z + dz / 2}",
                          rgba="0.3 0.3 0.32 1", group="2", mass="0")
        for a in self.emb.arms:
            if a.robot == i and a.no_collide:
                sub = next((b for b in root.iter("body") if b.get("name") == a.no_collide), None)
                for g in (sub.iter("geom") if sub is not None else []):
                    g.set("contype", "0")
                    g.set("conaffinity", "0")
        for b in root.iter("body"):
            b.set("gravcomp", "1")
            for a in self.emb.arms:
                if a.robot == i and b.get("name") == a.hand:
                    ET.SubElement(b, "site", name=f"tcp_{a.name}", pos=" ".join(map(str, a.tcp)), size="0.005")
        return ET.tostring(root, encoding="unicode")

    def _scene_xml(self) -> str:
        if self.kind == "kitchen":
            return self._kitchen_xml()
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

    def _kitchen_xml(self) -> str:
        e = self.emb
        body, self._kitchen = kitchen.build()
        sx, sy, syaw = self.start
        attach = "".join(f'<frame pos="{sx} {sy} 0" euler="0 0 {syaw}"><attach model="robot{i}" body="{r.root}" prefix="{r.prefix}"/></frame>'
                         for i, r in enumerate(e.robots))
        robots = "".join(f'<model name="robot{i}" file="robot{i}.xml"/>' for i in range(len(e.robots)))
        self._scene_objects = [dict(o) for o in self._kitchen["objects"]]
        objects = "".join(self._object_xml(o) for o in self._scene_objects)
        hands = [(a.name, e.robots[a.robot].prefix + a.hand) for a in e.arms]
        welds = "".join(f'<weld name="hold/{a}/{o["name"]}" body1="{hb}" body2="{o["name"]}" active="false"/>'
                        for a, hb in hands for o in self._scene_objects if o["shape"] != "bowl")
        welds += "".join(f'<connect name="hold/{a}/{u}" body1="{hb}" body2="{u}/front" anchor="0 0 0" active="false"/>'
                         for a, hb in hands for u in self._kitchen["units"])
        # the base slides above the floor (its joints carry it); its own contact would drag on the floor
        exclude = "".join(f'<exclude body1="world" body2="{r.prefix}{r.root}"/>' for r in e.robots)
        return f"""<mujoco model="kitchen">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <asset>{robots}</asset>
  <worldbody>
    <light pos="0 -1 3.5" dir="0.1 0.3 -1" directional="true"/>
    {body}
    {attach}
    {objects}
  </worldbody>
  <contact>{exclude}</contact>
  <equality>{welds}</equality>
</mujoco>"""

    def _object_xml(self, o: dict) -> str:
        x, y, z = o["pos"]
        if self.kind == "tabletop":
            x, y = x + self.emb.scene_offset[0], y + self.emb.scene_offset[1]
        rgba = " ".join(map(str, o.get("rgba", [0.7, 0.7, 0.7, 1])))
        name, mass = o["name"], o.get("mass", 0.1)
        grip = 'friction="1.0 0.005 0.0001" condim="4"'
        if o["shape"] == "box":
            sx, sy, sz = [s / 2 for s in o["size"]]
            self.dims[name], self.kinds[name] = list(o["size"]), o.get("kind", "object")
            return (f'<body name="{name}" pos="{x} {y} {z + sz}" euler="0 0 {o.get("yaw", 0.0)}"><freejoint/>'
                    f'<geom name="{name}" type="box" size="{sx} {sy} {sz}" rgba="{rgba}" mass="{mass}" {grip}/></body>')
        if o["shape"] == "cylinder":
            r, hgt = o["radius"], o["height"]
            self.dims[name], self.kinds[name] = [2 * r, 2 * r, hgt], o.get("kind", "object")
            return (f'<body name="{name}" pos="{x} {y} {z + hgt / 2}"><freejoint/>'
                    f'<geom name="{name}" type="cylinder" size="{r} {hgt / 2}" rgba="{rgba}" mass="{mass}" {grip}/></body>')
        if o["shape"] == "sphere":
            r = o["radius"]
            self.dims[name], self.kinds[name] = [2 * r] * 3, o.get("kind", "object")
            return (f'<body name="{name}" pos="{x} {y} {z + r}"><freejoint/>'      # rolling friction: it stays put
                    f'<geom name="{name}" type="sphere" size="{r}" rgba="{rgba}" mass="{mass}" friction="1.0 0.005 0.002" condim="6"/></body>')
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
            grip_acts=[h.actuator(prefix + n) for n in (a.hand_actuators or [a.gripper_actuator])],
            site=h.id("site", f"{prefix}tcp_{a.name}"),
            hand=h.id("body", prefix + a.hand), fingers={h.id("body", prefix + f) for f in a.fingers},
            base_xy=np.array(h.body(h.id("body", prefix + (a.base_body or self.emb.robots[a.robot].root))).pos.to_py()[:2],
                             dtype=float),
            base_id=h.id("body", prefix + (a.base_body or self.emb.robots[a.robot].root)))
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
        if self.kind == "kitchen":
            return {"pos": [-2.6, -2.4, 2.4], "target": [0.3, 0.0, 0.6], "extent": 3.0}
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
        f = arm.finger_frac
        grip = ([o + (c - o) * f for o, c in zip(s.hand_open, s.hand_closed)] if s.hand_actuators
                else [s.open_ctrl + (s.closed_ctrl - s.open_ctrl) * f])
        self.h.setCtrl(J(arm.acts + arm.grip_acts), J([float(v) for v in q] + [float(v) for v in grip]))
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

    def side_quat(self, arm: ArmState, yaw: float, pitch: float = 0.0):
        """The tool pointing horizontally along world direction yaw, tilted down by pitch."""
        return mulq(quat_from_euler([0, 0, yaw]), mulq(quat_from_euler([0, pitch - math.pi / 2, 0]), quat_from_euler(arm.spec.down_rpy)))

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
        # when both flips reach, keep the one nearest the current orientation: the other turns the wrist half a turn
        now = np.array(self.tcp_pose(arm)[1])
        return min(cands, key=lambda q: (round(self._ik(arm, pos, q, full=True)[1] / 0.005), -abs(float(np.dot(now, q)))))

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

    def _ik_path(self, arm: ArmState, pos, quat, seed):
        """IK for the next point of a path: continue from the current joints, and only search other starts when
        the point is really out of reach (a distant solution would swing the arm through other poses)."""
        q, err = self._ik(arm, pos, quat, seed=seed, full=True, search=False)
        return (q, err) if err <= 0.02 else self._ik(arm, pos, quat, seed=seed, full=True)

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
        if pos[2] < start_pos[2] - 0.01 and np.hypot(pos[0] - start_pos[0], pos[1] - start_pos[1]) < 0.02:
            speed = min(speed, APPROACH_SPEED)    # final approach straight down: slow, so the fingers don't drift into it
        ang = 2 * math.acos(min(1.0, abs(float(np.dot(start_q, quat)))))
        every = 4
        n = max(int(max(dist / speed, ang / 1.5) * self.hz), 60)
        cmd = np.array(self.joints(arm))
        goal = None
        for i in range(every, n + every, every):
            s = min(i, n) / n
            s = s * s * (3 - 2 * s)
            wp = np.add(start_pos, s * np.subtract(pos, start_pos))
            q, err = self._ik_path(arm, wp, slerp(start_q, quat, s), seed=cmd)
            if err > 0.02:
                goal, gerr = self._ik(arm, pos, quat, seed=cmd, full=True)
                if gerr > 0.01:       # out of reach: stop at the last reachable point
                    self.idle(0.3)
                    return False
                break                 # the line leaves this IK branch but the goal is reachable: go there in joint space
            cmd = self._toward(arm, cmd, q, every)
            self._advance(every)
        goal = np.array(goal if goal is not None else self._ik_path(arm, pos, quat, seed=cmd)[0])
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
            goal, err = self._ik_path(arm, pos, quat, seed=cmd)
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
        for name, u in self.units.items():
            if self.holding(name):
                continue
            lo, hi = (np.array(v.to_py()) for v in self.h.geomAabb(u["handle"]))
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
        hand = arm.spec.gripper == "hand"
        target = self.nearest_graspable(arm, 0.06 if hand else 0.035)
        if target in self.units:            # a handle: hold it at the tool point; the door turns about the grasp
            arm.finger_frac = 0.7 if hand else 1 - min(0.02 / arm.spec.max_width, 1.0)
            self._drive(arm, arm.cmd)
            self.idle(0.3)
            weld = f"hold/{arm.spec.name}/{target}"
            self.h.weld(weld, True, J([float(v) for v in self.tcp_pose(arm)[0]]))
            arm.attached = (target, weld)
            return target
        if hand:      # the fingers curl and the object attaches to the hand
            arm.finger_frac = 0.7
            self._drive(arm, arm.cmd)
            self.idle(0.4)
            if target is None:
                return None
            weld = f"hold/{arm.spec.name}/{target}"
            self.h.weld(weld, True)
            arm.attached = (target, weld)
            return target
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
        if name in self.units:
            return self._unit_info(name)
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
            # fingers reach only so far down: a tall object is held near its top
            "grasp_point": [round(float(pos[0]), 3), round(float(pos[1]), 3), round(max(float(pos[2]), float(hi[2]) - 0.035), 3)],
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

    def _unit_aabb(self, name: str):
        u = self.units[name]
        (l1, h1), (l2, h2) = ((np.array(v.to_py()) for v in self.h.bodyAabb(b)) for b in (u["body"], u["front"]))
        return np.minimum(l1, l2), np.maximum(h1, h2)

    def _unit_info(self, name: str) -> dict:
        u = self.units[name]
        q = float(self.h.getQ(J([u["qadr"]])).to_py()[0])
        lo, hi = u["limits"]
        full = lo if u["sign"] < 0 else hi
        hlo, hhi = (np.array(v.to_py()) for v in self.h.geomAabb(u["handle"]))
        blo, bhi = self._unit_aabb(name)
        r = lambda v: [round(float(x), 3) for x in v]
        info = {"name": name, "kind": "articulated", "joint": u["type"], "position": r((blo + bhi) / 2),
                "dimensions": r(bhi - blo), "top_z": round(float(bhi[2]), 3), "container": False, "yaw": 0.0,
                "handle": r((hlo + hhi) / 2), "handle_size": r(hhi - hlo), "front_normal": [-1.0, 0.0, 0.0],
                "axis": r(u["axis"]), "joint_position": round(q, 3), "open_limit": round(full, 3),
                "open_fraction": round(max(0.0, min(1.0, q / full)) if full else 0.0, 2)}
        if u["type"] == "revolute":
            info["hinge"] = r(self.h.body(u["front"]).pos.to_py())    # the joint sits at the door body's origin
        return info

    # --- mobile base ---------------------------------------------------------------------------------
    @property
    def mobile(self) -> bool:
        """The base drives only in the kitchen (the tabletop has no room to drive in)."""
        return bool(self.emb.base_joints) and self.kind == "kitchen"

    @property
    def base_pose(self) -> list[float]:
        if not self.mobile:
            return [0.0, 0.0, 0.0]
        q = self.h.getQ(J(self.base_qadr)).to_py()
        return [self.start[0] + q[0], self.start[1] + q[1], self.start[2] + q[2]]

    def arm_base_xy(self, arm: ArmState) -> np.ndarray:
        return np.array(self.h.body(arm.base_id).pos.to_py()[:2], dtype=float)

    def _occupancy(self, radius: float, cell: float = 0.05):
        """Grid over the room; True where a base of \`radius\` would hit furniture or an open door."""
        lo, hi = np.array([-2.5, -2.5]), np.array([2.5, 2.5])
        n = ((hi - lo) / cell).astype(int)
        grid = np.zeros(n, dtype=bool)
        bodies = [self.objects[k] for k in self._kitchen["furniture"]] + [u[b] for u in self.units.values() for b in ("body", "front")]
        bodies += [self.h.id("body", k) for k in self._kitchen["walls"]]
        doors = {u["front"] for u in self.units.values() if u["type"] == "revolute" and abs(u["axis"][2]) > 0.9}
        for b in bodies:
            geoms = [int(g) for g in self.h.geomsOf(b).to_py()]
            for k, g in enumerate(geoms):
                blo, bhi = (np.array(v.to_py()) for v in self.h.geomAabb(g))
                if bhi[2] < 0.05 or blo[2] > self.emb.base_height:
                    continue
                if b in doors:     # a swung door: the thin slab from its hinge to its edge, not its box
                    if k == 0:
                        p0 = np.array(self.h.body(b).pos.to_py()[:2])
                        self._mark_segment(grid, lo, cell, p0, blo[:2] + bhi[:2] - p0, radius + 0.02)
                    continue
                i0 = np.clip(((blo[:2] - radius - lo) / cell).astype(int), 0, n - 1)
                i1 = np.clip(((bhi[:2] + radius - lo) / cell).astype(int), 0, n - 1)
                grid[i0[0]:i1[0] + 1, i0[1]:i1[1] + 1] = True
        return grid, lo, cell

    @staticmethod
    def _mark_segment(grid, lo, cell, a, b, r) -> None:
        n = np.array(grid.shape)
        i0 = np.clip(((np.minimum(a, b) - r - lo) / cell).astype(int), 0, n - 1)
        i1 = np.clip(((np.maximum(a, b) + r - lo) / cell).astype(int), 0, n - 1)
        xs = lo[0] + (np.arange(i0[0], i1[0] + 1) + 0.5) * cell
        ys = lo[1] + (np.arange(i0[1], i1[1] + 1) + 0.5) * cell
        px, py = np.meshgrid(xs, ys, indexing="ij")
        d = b - a
        t = np.clip(((px - a[0]) * d[0] + (py - a[1]) * d[1]) / max(float(d @ d), 1e-9), 0, 1)
        near = np.hypot(px - a[0] - t * d[0], py - a[1] - t * d[1]) < r
        grid[i0[0]:i1[0] + 1, i0[1]:i1[1] + 1] |= near

    def plan_path(self, goal_xy, radius: float):
        """8-connected BFS on the occupancy grid, then shortcut. None if unreachable."""
        grid, lo, cell = self._occupancy(radius)
        n = grid.shape
        to_i = lambda xy: tuple(np.clip(((np.array(xy) - lo) / cell).astype(int), 0, np.array(n) - 1))
        here = self.base_pose[:2]
        start, goal = to_i(here), to_i(goal_xy)
        if grid[goal]:
            return None
        # the robot is where it is: free the cells under it so it can drive out (e.g. after a door opened toward it)
        r = int(math.ceil((radius + 0.05) / cell))
        grid[max(0, start[0] - r):start[0] + r + 1, max(0, start[1] - r):start[1] + r + 1] = False
        prev, frontier = {start: None}, [start]
        while frontier and goal not in prev:
            nxt = []
            for c in frontier:
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        m = (c[0] + dx, c[1] + dy)
                        if (dx or dy) and 0 <= m[0] < n[0] and 0 <= m[1] < n[1] and not grid[m] and m not in prev:
                            prev[m] = c
                            nxt.append(m)
            frontier = nxt
        if goal not in prev:
            return None
        cells, c = [], goal
        while c is not None:
            cells.append(c)
            c = prev[c]
        pts = [lo + (np.array(c) + 0.5) * cell for c in reversed(cells)]
        pts[0], pts[-1] = np.array(here), np.array(goal_xy, dtype=float)

        def free(a, b):
            return all(not grid[to_i(a + t * (b - a))] for t in np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / (cell / 2)))))
        out, i = [pts[0]], 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not free(pts[i], pts[j]):
                j -= 1
            out.append(pts[j])
            i = j
        return out

    def _drive_base(self, pose) -> None:
        self._base_cmd = list(pose)
        self.h.setCtrl(J(self.base_acts), J([float(p - s) for p, s in zip(pose, self.start)]))

    def move_base(self, x: float, y: float, yaw: float, speed: float = 0.45, turn: float = 1.2) -> tuple[bool, str]:
        """Drive the base along a collision-free path, then turn to yaw. Arms keep their joint angles."""
        if not self.mobile:
            return False, "this robot's base does not move"
        path = self.plan_path([x, y], self.emb.footprint)
        if path is None:
            return False, f"no collision-free path to {[round(x, 2), round(y, 2)]}"
        every = 4
        for a, b in zip(path[:-1], path[1:]):
            d = b - a
            if np.linalg.norm(d) < 1e-3:
                continue
            if np.linalg.norm(d) > 0.6:     # short moves keep the heading (back up, step aside)
                self._turn_to(math.atan2(d[1], d[0]), turn)
            n = max(1, int(np.linalg.norm(d) / speed * self.hz / every))
            for i in range(1, n + 1):
                p = a + d * i / n
                self._drive_base([p[0], p[1], self._base_cmd[2]])
                self._step_gait(float(np.linalg.norm(d)) / n)
                self._advance(every)
        self._turn_to(yaw, turn)
        self._step_gait(0.0, stop=True)
        self.idle(0.3)
        got = self.base_pose
        if np.hypot(got[0] - x, got[1] - y) > 0.05:
            return False, f"stopped at {[round(v, 2) for v in got[:2]]}"
        return True, ""

    def _turn_to(self, yaw: float, rate: float) -> None:
        start = self._base_cmd[2]
        dy = (yaw - start + math.pi) % (2 * math.pi) - math.pi
        every = 4
        n = max(1, int(abs(dy) / rate * self.hz / every))
        for i in range(1, n + 1):
            self._drive_base([self._base_cmd[0], self._base_cmd[1], start + dy * i / n])
            self._step_gait(abs(dy) / n * 0.2)
            self._advance(every)

    def _step_gait(self, dist: float, stop: bool = False) -> None:
        """A humanoid swings its legs while the base slides (cosmetic)."""
        if not self._legs:
            return
        self._gait = 0.0 if stop else self._gait + dist / 0.35 * math.pi
        s = 0.0 if stop else math.sin(self._gait)
        ids, qs = [], []
        for side, sign in (("left", 1), ("right", -1)):
            swing, bend = sign * 0.35 * s, 0.45 * max(0.0, sign * s)
            for n, q in (("hip_pitch", -swing - bend * 0.5), ("knee", bend), ("ankle_pitch", -bend * 0.5 + swing * 0.3)):
                if self._legs[f"{side}_{n}"] >= 0:
                    ids.append(self._legs[f"{side}_{n}"])
                    qs.append(q)
        self.h.setCtrl(J(ids), J(qs))

    def _clear_spot(self, name: str, info: dict, near) -> np.ndarray:
        """A point on surface \`name\`, 15 cm in from its edge nearest \`near\`, at least 12 cm from what stands on it."""
        c, half = np.array(info["position"][:2]), np.maximum(np.array(info["dimensions"][:2]) / 2 - 0.15, 0.0)
        p = np.clip(near, c - half, c + half)
        along = 1 if abs(abs(p[0] - c[0]) - half[0]) < 1e-6 else 0      # slide along the edge we are on
        boxes = []
        for other in self.objects:
            if other == name or self.kinds.get(other) in ("surface", "furniture"):
                continue
            o = self.object_info(other)
            lo = np.array(o["position"][:2]) - np.array(o["dimensions"][:2]) / 2
            bottom = o["top_z"] - o["dimensions"][2]
            if abs(bottom - info["top_z"]) < 0.05:
                boxes.append((lo, lo + np.array(o["dimensions"][:2])))
        best, room = p, -1.0
        for step in (0.0, 0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.4, -0.4, 0.5, -0.5):
            q = p.copy()
            q[along] = np.clip(p[along] + step, c[along] - half[along], c[along] + half[along])
            gap = min((np.linalg.norm(np.clip(q, lo, hi) - q) for lo, hi in boxes), default=1.0)
            if gap >= 0.12:
                return q
            if gap > room:       # nothing clear: the roomiest
                best, room = q, gap
        return best

    def stand_point(self, name: str, standoff: float | None = None):
        """Where to park the base to work on \`name\`: in front of it, facing it, in free space."""
        info = self.object_info(name)
        target = np.array(info.get("handle", info["position"])[:2], dtype=float)
        if info["kind"] in ("surface", "furniture"):     # the part of a counter nearest the robot with room to put things
            target = self._clear_spot(name, info, np.array(self.base_pose[:2]))
        if info.get("joint") == "revolute" and abs(info["axis"][2]) > 0.9:
            # stand beside a swinging door, away from its hinge, so the door clears the base
            side = target - np.array(info["hinge"][:2])
            side -= np.dot(side, info["front_normal"][:2]) * np.array(info["front_normal"][:2])
            u = self.units.get(name, {})
            low = u and float(self.h.bodyAabb(u["front"]).to_py()[0][2]) < self.emb.base_height
            # a narrow door swinging as low as the base: park clear of its sweep (its handle stays in reach)
            aside = 0.05 + self.emb.footprint if low and (u.get("width") or 1.0) <= 0.45 else 0.15
            target = target + side / (np.linalg.norm(side) + 1e-9) * aside
        standoff = standoff or self.emb.standoff
        if info.get("joint") == "revolute" and abs(info["axis"][2]) < 0.1:
            standoff += 0.15    # a door that folds down comes toward the robot
        grid, lo, cell = self._occupancy(self.emb.footprint)
        n = np.array(grid.shape)
        options = [np.array(info["front_normal"][:2])] if "front_normal" in info else []
        options += [np.array([math.cos(a), math.sin(a)]) for a in np.linspace(-math.pi, math.pi, 16, endpoint=False)]
        here, best = np.array(self.base_pose[:2]), None
        for k, d in enumerate(options):
            for extra in (0.0, 0.05, 0.1, 0.2, 0.3):
                pt = target + d * (standoff + extra)
                if not grid[tuple(np.clip(((pt - lo) / cell).astype(int), 0, n - 1))]:
                    cost = np.linalg.norm(pt - here) + extra * 10 - (1.0 if k == 0 and "front_normal" in info else 0)
                    if best is None or cost < best[0]:
                        best = (cost, pt, math.atan2(-d[1], -d[0]))
                    break
        return None if best is None else (float(best[1][0]), float(best[1][1]), float(best[2]))

    def relations(self) -> set[str]:
        """on(A, B) / inside(A, B) from contacts whose normal is mostly vertical; holding(arm, A)."""
        h = self.h
        rels = {f"holding({k}, {a.attached[0]})" for k, a in self.arms.items() if a.attached}
        held = {a.attached[0] for a in self.arms.values() if a.attached}
        names = self.owner
        for g1, g2, nx, ny, nz, dist in h.contacts().to_py():
            b1, b2 = h.bodyOfGeom(int(g1)), h.bodyOfGeom(int(g2))
            for top, bottom, up in ((b1, b2, -nz), (b2, b1, nz)):     # the normal points from geom1 to geom2
                name = names.get(top)
                if name is None or name in held or self.kinds.get(name) not in ("object", "container") or up < 0.6:
                    continue
                support = names.get(bottom) or (h.name("geom", int(g2 if top == b1 else g1)) if bottom == 0 else None)
                if not support or support == name:
                    continue
                deep = self.kinds.get(support) == "articulated" or (
                    self.kinds.get(support) == "container" and self.dims[support][2] >= 0.035)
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
`,Ne=`"""agentic-policies pusht | arm: the paper's Push-T example and the site's MuJoCo showcase, on this machine."""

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

    a = sub.add_parser("arm", help="the site's showcase: an agentic policy on robots in MuJoCo")
    a.add_argument("tasks", nargs="*", default=["put the red cube on the green cube"],
                   help="one or more tasks, run in one session (skills saved in one are tools in the next)")
    a.add_argument("--model", default="mock", help=MODELS)
    a.add_argument("--robot", default="panda", help="panda, piper, yam, aloha or g1; in the kitchen tidybot or g1")
    a.add_argument("--scene", default="cubes", help="cubes, sort or kitchen")
    a.add_argument("--skills", action="store_true", help="let the model save skills")
    a.add_argument("--viewer", action="store_true", help="watch in MuJoCo's viewer")
    a.add_argument("--interactive", action="store_true", help="type corrections and answers")

    args = p.parse_args(argv)
    if args.cmd == "pusht":
        from .models import make_model
        from .pusht import PushT
        PushT(seed=args.seed, variant=args.variant).run(make_model(args.model), budget=args.budget, gif=args.gif)
    else:
        from .arm import run_arm
        run_arm(args.tasks, model=args.model, robot=args.robot, scene=args.scene, skills=args.skills, viewer=args.viewer,
                interactive=args.interactive)


if __name__ == "__main__":
    main()
`,Te=`"""Models: the decision maker pi of an agentic policy. Every model answers chat(messages, tools) with text;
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
`,Ee=`"""The agentic loop of the paper:  a_k ~ pi(. | tau, rho, h_k),  o_{k+1} = Exec_T(a_k),  h_{k+1} = (h_k, a_k, o_{k+1}).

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
`,Ae=`"""The paper's running example: Push-T (gym-pusht) with the harness of Steps 1-6 and the challenge variants.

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
COM = (0, 45)         # block's center of mass, block frame (px)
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
        """A point of the block in the arena (px): by default its center of mass."""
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
        dx, dy = goal.local_to_world(COM) - block()    # at the center of mass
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
`,Se=`"""Tools: Python functions whose signature and docstring are the description the model reads."""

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
`;const Oe=["plane","hfield","sphere","capsule","ellipsoid","cylinder","box","mesh"];function Me(e){const o=new e.MjVFS;let n=null,a=null,r=null,l=null,f=null;const c=t=>e.mjtObj[`mjOBJ_${t.toUpperCase()}`].value;function b(){for(const t of[l,f,r,a,n])t==null||t.delete();n=a=r=l=f=null}const u={addFile(t,s){try{o.deleteFile(t)}catch{}o.addBuffer(t,s)},compile(t){return b(),n=e.MjModel.from_xml_path(t,o),a=new e.MjData(n),r=new e.MjData(n),l=new e.DoubleBuffer(3*n.nv),f=new e.DoubleBuffer(3*n.nv),e.mj_forward(n,a),{nq:n.nq,nv:n.nv,nu:n.nu,ngeom:n.ngeom,neq:n.neq,timestep:n.opt.timestep}},id:(t,s)=>e.mj_name2id(n,c(t),s),name:(t,s)=>e.mj_id2name(n,c(t),s),get time(){return a.time},joint(t){const s=u.id("joint",t);if(s<0)throw new Error(`no joint ${t}`);return{id:s,qadr:n.jnt_qposadr[s],dadr:n.jnt_dofadr[s],range:[n.jnt_range[2*s],n.jnt_range[2*s+1]],limited:n.jnt_limited?!!n.jnt_limited[s]:n.jnt_range[2*s]<n.jnt_range[2*s+1]}},actuator(t){return u.id("actuator",t)},getQ:t=>t.map(s=>a.qpos[s]),setQ(t,s){t.forEach((i,d)=>{a.qpos[i]=s[d]}),e.mj_forward(n,a)},setCtrl(t,s){t.forEach((i,d)=>{a.ctrl[i]=s[d]})},getCtrl:t=>t.map(s=>a.ctrl[s]),resetKey(t){e.mj_resetDataKeyframe(n,a,t),e.mj_forward(n,a)},step(t=1){for(let s=0;s<t;s++)e.mj_step(n,a);return a.time},site(t){return{pos:Array.from(a.site_xpos.subarray(3*t,3*t+3)),quat:C(a.site_xmat,9*t)}},body(t){const s=a.xquat;return{pos:Array.from(a.xpos.subarray(3*t,3*t+3)),quat:[s[4*t+1],s[4*t+2],s[4*t+3],s[4*t]]}},setBody(t,s,i){const d=n.body_jntadr[t],m=n.jnt_qposadr[d],g=n.jnt_dofadr[d];[a.qpos[m],a.qpos[m+1],a.qpos[m+2]]=s,i&&([a.qpos[m+3],a.qpos[m+4],a.qpos[m+5],a.qpos[m+6]]=[i[3],i[0],i[1],i[2]]);for(let h=0;h<6;h++)a.qvel[g+h]=0;e.mj_forward(n,a)},bodyAabb(t,s=-1){const i=[1/0,1/0,1/0],d=[-1/0,-1/0,-1/0];for(let m=0;m<n.ngeom;m++)n.geom_bodyid[m]!==t||s>=0&&n.geom_group[m]!==s||j(m,i,d);return[i,d]},geomAabb(t){const s=[1/0,1/0,1/0],i=[-1/0,-1/0,-1/0];return j(t,s,i),[s,i]},geomsOf:t=>N(n.ngeom).filter(s=>n.geom_bodyid[s]===t),geomRgba:t=>x(t),bodyOfGeom:t=>n.geom_bodyid[t],rootOf:t=>n.body_rootid[t],ik(t,s,i,d,m,g=80){const h=n.nv;s.length,r.qpos.set(a.qpos),s.forEach((q,A)=>{m&&(r.qpos[q.qadr]=m[A])});const p=d?B(d):null;let w=1/0,_=null;for(let q=0;q<=g;q++){e.mj_kinematics(n,r),e.mj_comPos(n,r);const A=r.site_xpos.subarray(3*t,3*t+3),D=[i[0]-A[0],i[1]-A[1],i[2]-A[2]],W=C(r.site_xmat,9*t),H=p?ze(p,W):null,Y=O(D)+(p?.02*2*Math.acos(Math.min(1,Math.abs(Pe(p,W)))):0);if(Y<w&&(w=Y,_=s.map(y=>r.qpos[y.qadr])),q===g||O(D)<1e-4&&(!H||O(H)<.001))break;e.mj_jacSite(n,r,l,f,t);const We=l.GetView(),Ye=f.GetView(),Xe=p?6:3,X=[],V=[...D,...H||[]];for(let y=0;y<Xe;y++){const J=y<3?We:Ye,S=y%3;X.push(s.map(Qe=>J[S*h+Qe.dadr]*(y<3?1:.5))),y>=3&&(V[y]*=.5)}const Q=Ce(X,V,.03),Ve=Math.min(1,.25/Math.max(...Q.map(Math.abs),1e-9));s.forEach((y,J)=>{let S=r.qpos[y.qadr]+Q[J]*Ve;y.limited&&(S=Math.min(Math.max(S,y.range[0]),y.range[1])),r.qpos[y.qadr]=S})}return{q:_,err:w}},contacts(){const t=[],s=a.contact;for(let i=0;i<a.ncon;i++){const d=s.get(i),m=d.frame;t.push([d.geom1,d.geom2,m[0],m[1],m[2],d.dist]),d.delete()}return s.delete(),t},weld(t,s,i){const d=u.id("equality",t);if(d<0)throw new Error(`no equality ${t}`);if(s){const m=u.body(n.eq_obj1id[d]),g=u.body(n.eq_obj2id[d]),h=d*(n.eq_data.length/n.neq);if(n.eq_type[d]===0){const p=i?Array.from(i):g.pos,w=_=>K(M(_.quat),[p[0]-_.pos[0],p[1]-_.pos[1],p[2]-_.pos[2]]);n.eq_data.set([...w(m),...w(g)],h)}else{const p=M(m.quat),w=K(p,[g.pos[0]-m.pos[0],g.pos[1]-m.pos[1],g.pos[2]-m.pos[2]]),_=P(p,g.quat);n.eq_data.set([0,0,0,...w,_[3],_[0],_[1],_[2],1],h)}}a.eq_active[d]=s?1:0},save(){return{time:a.time,qpos:Array.from(a.qpos),qvel:Array.from(a.qvel),ctrl:Array.from(a.ctrl),act:Array.from(a.act),eq:Array.from(a.eq_active),eqd:Array.from(n.eq_data)}},load(t){a.time=t.time,a.qpos.set(t.qpos),a.qvel.set(t.qvel),a.ctrl.set(t.ctrl),a.act.set(t.act),a.eq_active.set(t.eq),n.eq_data.set(t.eqd),e.mj_forward(n,a)},sceneGeoms(t=2){const s=[];for(let i=0;i<n.ngeom;i++){if(n.geom_group[i]>t)continue;const d=x(i);if(d[3]===0)continue;const m=Oe[n.geom_type[i]],g={id:i,geom:m,rgba:d,size:Array.from(n.geom_size.subarray(3*i,3*i+3)),body:u.name("body",n.geom_bodyid[i])||"world"};if(m==="mesh"){const h=n.geom_dataid[i],p=n.mesh_vertadr[h],w=n.mesh_vertnum[h],_=n.mesh_faceadr[h],q=n.mesh_facenum[h];g.vert=new Float32Array(n.mesh_vert.subarray(3*p,3*(p+w))),g.face=new Uint32Array(n.mesh_face.subarray(3*_,3*(_+q)))}s.push(g)}return s},poses(t){const s=new Float32Array(7*t.length);return t.forEach((i,d)=>{s.set(a.geom_xpos.subarray(3*i,3*i+3),7*d),s.set(C(a.geom_xmat,9*i),7*d+3)}),s}};function x(t){const s=Array.from(n.geom_rgba.subarray(4*t,4*t+4)),i=n.geom_matid[t],d=s[0]===.5&&s[1]===.5&&s[2]===.5&&s[3]===1;return i>=0&&d?Array.from(n.mat_rgba.subarray(4*i,4*i+4)):s}function j(t,s,i){const d=n.geom_aabb.subarray(6*t,6*t+3),m=n.geom_aabb.subarray(6*t+3,6*t+6),g=a.geom_xpos.subarray(3*t,3*t+3),h=a.geom_xmat.subarray(9*t,9*t+9);for(let p=0;p<3;p++){const w=g[p]+h[3*p]*d[0]+h[3*p+1]*d[1]+h[3*p+2]*d[2],_=Math.abs(h[3*p])*m[0]+Math.abs(h[3*p+1])*m[1]+Math.abs(h[3*p+2])*m[2];s[p]=Math.min(s[p],w-_),i[p]=Math.max(i[p],w+_)}}return u}const N=e=>Array.from({length:e},(o,n)=>n),O=e=>Math.hypot(...e),Pe=(e,o)=>e[0]*o[0]+e[1]*o[1]+e[2]*o[2]+e[3]*o[3],B=e=>{const o=O(e);return e.map(n=>n/o)},M=e=>[-e[0],-e[1],-e[2],e[3]];function P(e,o){return[e[3]*o[0]+e[0]*o[3]+e[1]*o[2]-e[2]*o[1],e[3]*o[1]-e[0]*o[2]+e[1]*o[3]+e[2]*o[0],e[3]*o[2]+e[0]*o[1]-e[1]*o[0]+e[2]*o[3],e[3]*o[3]-e[0]*o[0]-e[1]*o[1]-e[2]*o[2]]}const K=(e,o)=>P(P(e,[...o,0]),M(e)).slice(0,3);function ze(e,o){let n=P(e,M(o));n[3]<0&&(n=n.map(l=>-l));const a=Math.hypot(n[0],n[1],n[2]);if(a<1e-9)return[0,0,0];const r=2*Math.atan2(a,n[3]);return[n[0]/a*r,n[1]/a*r,n[2]/a*r]}function C(e,o=0){const[n,a,r,l,f,c,b,u,x]=[e[o],e[o+1],e[o+2],e[o+3],e[o+4],e[o+5],e[o+6],e[o+7],e[o+8]],j=n+f+x;let t;if(j>0){const s=Math.sqrt(j+1)*2;t=[(u-c)/s,(r-b)/s,(l-a)/s,s/4]}else if(n>f&&n>x){const s=Math.sqrt(1+n-f-x)*2;t=[s/4,(a+l)/s,(r+b)/s,(u-c)/s]}else if(f>x){const s=Math.sqrt(1+f-n-x)*2;t=[(a+l)/s,s/4,(c+u)/s,(r-b)/s]}else{const s=Math.sqrt(1+x-n-f)*2;t=[(r+b)/s,(c+u)/s,s/4,(l-a)/s]}return B(t)}function Ce(e,o,n){const a=e.length,r=e[0].length,l=N(a).map(c=>N(a).map(b=>e[c].reduce((u,x,j)=>u+x*e[b][j],0)+(c===b?n*n:0))),f=Re(l,o.slice());return N(r).map(c=>N(a).reduce((b,u)=>b+e[u][c]*f[u],0))}function Re(e,o){const n=o.length;for(let r=0;r<n;r++){let l=r;for(let f=r+1;f<n;f++)Math.abs(e[f][r])>Math.abs(e[l][r])&&(l=f);[e[r],e[l]]=[e[l],e[r]],[o[r],o[l]]=[o[l],o[r]];for(let f=r+1;f<n;f++){const c=e[f][r]/e[r][r];for(let b=r;b<n;b++)e[f][b]-=c*e[r][b];o[f]-=c*o[r]}}const a=new Array(n).fill(0);for(let r=n-1;r>=0;r--)a[r]=(o[r]-e[r].slice(r+1).reduce((l,f,c)=>l+f*a[r+1+c],0))/e[r][r];return a}const Le="/",Ie="https://cdn.jsdelivr.net/npm/@mujoco/mujoco@3.17.0/mujoco.js",Fe="https://cdn.jsdelivr.net/pyodide/v314.0.7/full/pyodide.mjs",De=Object.assign({"../code/agentic_policies/__init__.py":$,"../code/agentic_policies/arm/__init__.py":Z,"../code/agentic_policies/arm/assets/mujoco/agilex_piper/README.md":ee,"../code/agentic_policies/arm/assets/mujoco/aloha/README.md":ne,"../code/agentic_policies/arm/assets/mujoco/franka_emika_panda/README.md":te,"../code/agentic_policies/arm/assets/mujoco/i2rt_yam/README.md":oe,"../code/agentic_policies/arm/assets/mujoco/stanford_tidybot/README.md":se,"../code/agentic_policies/arm/assets/mujoco/unitree_g1/README.md":ae,"../code/agentic_policies/arm/errors.py":re,"../code/agentic_policies/arm/human.py":ie,"../code/agentic_policies/arm/llm/__init__.py":le,"../code/agentic_policies/arm/llm/client.py":de,"../code/agentic_policies/arm/policies/__init__.py":me,"../code/agentic_policies/arm/policies/agentic.py":fe,"../code/agentic_policies/arm/policies/base.py":pe,"../code/agentic_policies/arm/policies/scripted.py":ce,"../code/agentic_policies/arm/run.py":he,"../code/agentic_policies/arm/session.py":_e,"../code/agentic_policies/arm/sim/__init__.py":ue,"../code/agentic_policies/arm/sim/embodiments.py":ge,"../code/agentic_policies/arm/sim/host.py":be,"../code/agentic_policies/arm/sim/kitchen.py":ye,"../code/agentic_policies/arm/sim/robot_api.py":we,"../code/agentic_policies/arm/sim/robot_doc.py":ke,"../code/agentic_policies/arm/sim/sandbox.py":ve,"../code/agentic_policies/arm/sim/scenes.py":xe,"../code/agentic_policies/arm/sim/tasks.py":je,"../code/agentic_policies/arm/sim/world.py":qe,"../code/agentic_policies/cli.py":Ne,"../code/agentic_policies/models.py":Te,"../code/agentic_policies/policy.py":Ee,"../code/agentic_policies/pusht.py":Ae,"../code/agentic_policies/tools.py":Se});let v=null,G=Promise.resolve(),T=null,k=null,He=0;const R=new Map,L=e=>postMessage({type:"status",state:"thinking",detail:e});self.llm=e=>new Promise((o,n)=>{const a=++He;R.set(a,{resolve:o,reject:n}),postMessage({type:"llm",id:a,body:e})}),self.checkFlags=()=>k?(Atomics.load(k,0)?1:0)|(Atomics.exchange(k,1,0)?2:0):0,self.clearInterrupt=()=>{k&&Atomics.store(k,1,0)};let E=0,I=0;function Je(e){const o=performance.now();if(!E){E=o,I=e;return}const n=E+(e-I)*1e3-o;if(n>0)if(k)Atomics.wait(k,2,0,n);else{const a=o+n;for(;performance.now()<a;);}else n<-500&&(E=o,I=e)}function Be(e){const o=e.toJs({dict_converter:Object.fromEntries,create_pyproxies:!1});e.destroy(),o.type==="frame"?(Je(o.t),postMessage(o,[o.poses.buffer])):(o.type==="scene"&&(E=0),postMessage(o))}const F=new Set;let z=null;async function Ke(e,o){if(F.has(o))return;const n=async r=>{const l=await fetch(`${Le}mujoco/${o}/${r}`);if(!l.ok)throw new Error(`couldn't download ${o}/${r} (${l.status}). Check the connection and reload the page.`);return l},a=await(await n("SOURCE.json")).json();await Promise.all(a.files.map(async r=>{const l=await n(r);r.endsWith(".xml")?(v.FS.mkdirTree(`/mujoco/${o}`),v.FS.writeFile(`/mujoco/${o}/${r}`,await l.text())):/\.(stl|obj|msh|png)$/.test(r)&&e.addFile(`robots/${o}/${r}`,new Uint8Array(await l.arrayBuffer()))})),F.add(o)}async function U(e){const o=z.embodiments.find(n=>n.name===e)||z.embodiments[0];o.robots.some(n=>!F.has(n))&&L(`loading the ${o.label}…`);for(const n of o.robots)await Ke(self.simHost,n)}async function Ge(e){e.flags&&(k=new Int32Array(e.flags)),L("loading the simulator…");const[{default:o},{loadPyodide:n}]=await Promise.all([import(Ie),import(Fe)]),[a,r]=await Promise.all([o(),n()]);v=r,self.simHost=Me(a),L("loading Python…"),await v.loadPackage(["numpy"]);for(const[l,f]of Object.entries(De)){const c="/home/pyodide/"+l.slice(l.lastIndexOf("agentic_policies/"));v.FS.mkdirTree(c.slice(0,c.lastIndexOf("/"))),v.FS.writeFile(c,f)}v.setStdout({batched:l=>console.log(l)}),v.setStderr({batched:l=>console.warn(l)}),self.emitToPage=Be,await v.runPythonAsync(`import sys; sys.path.insert(0, '/home/pyodide')
from agentic_policies.arm.session import Session`),T=v.globals.get("Session")(self.emitToPage),z=T.config().toJs({dict_converter:Object.fromEntries}),await U(e.embodiment||"panda"),postMessage({type:"config",config:z}),T.build(e.embodiment||"panda",e.scene||"cubes")}function Ue(e){const o=String(e.message||e),n=o.trimEnd().split(`
`);return o.startsWith("Traceback")?n.slice(n.findLastIndex(a=>/^\s/.test(a))+1).join(" "):o}onmessage=({data:e})=>{if(e.type==="init"){Ge(e).catch(o=>postMessage({type:"status",state:"error",startup:!0,detail:`could not start: ${Ue(o)}`}));return}if(e.type==="llm_reply"){const o=R.get(e.id);R.delete(e.id),e.error?o==null||o.reject(new Error(e.error)):o==null||o.resolve(e.text);return}T&&(k&&e.type==="stop"&&Atomics.store(k,0,1),k&&e.type==="start"&&Atomics.store(k,0,0),G=G.then(async()=>{e.type==="reset"&&await U(e.embodiment),T.receive(v.toPy(e))}).catch(o=>postMessage({type:"status",state:"error",detail:String(o.message||o)})))}})();
