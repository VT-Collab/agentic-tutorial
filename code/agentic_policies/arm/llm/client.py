"""Model clients for the browser showcase: models on the page, and a mock for tests and offline use."""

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
    return "<tool_call>\n" + json.dumps({"name": tool, "arguments": args}) + "\n</tool_call>"


def _mock_agentic(messages: list[dict]) -> str:
    system = _text(messages[0].get("content"))
    text = "\n".join(_text(m.get("content")) for m in messages[1:])
    tools = re.findall(r'"function": \{"name": "(\w+)"', system)
    task = system.split("\n", 1)[0]
    objects = list(dict.fromkeys(re.findall(r'^- "([^"]+)"', text, flags=re.M)))
    pairs = pick_place_pairs(task, objects)
    for c in re.findall(r"^The human says: (.+)$", text, flags=re.M):    # "no, the green one" retargets
        named = mentions(c, objects)
        if pairs and named:
            tgt = next((n for n in named if n != pairs[-1][0]), None)
            if tgt:
                pairs[-1] = (pairs[-1][0], tgt)
    called = [c for m in messages[1:] if m["role"] == "assistant"
              for c in re.findall(r'"name": "(\w+)"', _text(m.get("content")))]
    units = mentions(task, re.findall(r'^- "([^"]+)" \(articulated\)', text, flags=re.M))
    if units and re.search(r"\bopen\b", task.lower()):      # "open the fridge": by its handle
        if "execute" not in called:
            code = MOCK_HELPERS + "\n" + "\n".join(f"print({u!r}, 'open' if open_unit({u!r}) else 'not fully open')" for u in units)
            return "Open it by the handle.\n" + _call("execute", code=code)
        return _call("done", summary="Opened the " + ", ".join(units))
    if not pairs:
        return _call("ask_human", question="Which object should go where?") if "ask_human" not in called else \
            _call("stop", reason="I could not tell which objects to move.")
    if SKILL in tools and "execute" not in called:       # a skill saved in an earlier task
        if called.count(SKILL) < len(pairs):
            a, b = pairs[called.count(SKILL)]
            return f"I'll reuse my {SKILL} skill.\n" + _call(SKILL, name=a, target=b)
        return _call("done", summary=f"Used {SKILL} for " + ", ".join(f"{a} on {b}" for a, b in pairs))
    if "execute" not in called:
        code = MOCK_HELPERS + "\n" + "\n".join(f"transfer({a!r}, {b!r})\nprint('placed {a} on {b}')" for a, b in pairs)
        return "Pick and place with the robot API.\n" + _call("execute", code=code)
    if "save_skill" in tools and "save_skill" not in called:
        return _call("save_skill", name=SKILL, description="Pick up the object `name` and put it on or in `target`; "
                     "hands it over between arms when needed.",
                     code=MOCK_HELPERS + f"\ndef {SKILL}(name, target):\n    return transfer(name, target)")
    return _call("done", summary=", ".join(f"put the {a} on the {b}" for a, b in pairs))


# what a capable model writes for "put A on B" on any robot (one arm, or a relay between two)
MOCK_HELPERS = """\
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
    return "\n".join(p.get("text", "") for p in content or [] if isinstance(p, dict) and p.get("type") == "text")


def _env_list(name: str) -> list[str]:
    return [m.strip() for m in os.environ.get(name, "").split(",") if m.strip()]


BROWSER_MODELS = ["Qwen3-4B", "LittleLamb-0.3B", "LittleLamb-0.3B-CPU"]


MODEL_NAME = re.compile(r"[\w.:/@+-]{1,160}")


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
