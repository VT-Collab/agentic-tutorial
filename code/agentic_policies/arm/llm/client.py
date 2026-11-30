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
                           "context": 8192})       # showcase prompts (robot API, memory, code) need more than 4096
        text = str(await js.llm(body))
        if on_delta:
            on_delta("text", text)
        return text


class MockLLM(LLM):
    """No model needed. Understands 'put A on B' tasks and object names in corrections.

    Policies tag their prompts with a line `MODE: <decompose|code|curate|classify>` so the mock
    knows what shape of answer to give. Real models ignore the tag.
    """

    name = "mock"

    def __init__(self, delay: float = 0.0):
        self.delay = delay

    async def chat(self, messages, on_delta=None, **kw):
        await asyncio.sleep(self.delay)
        text = "\n".join(_text(m.get("content")) for m in messages)
        mode = re.findall(r"MODE: (\w+)", text)
        mode = mode[-1] if mode else "code"
        objects = list(dict.fromkeys(re.findall(r'^- "([^"]+)"', text, flags=re.M)))   # tables repeat across turns
        task = (re.findall(r"^TASK: (.+)$", text, flags=re.M) or [""])[-1]
        corrections = re.findall(r"^(?:CORRECTION|Human feedback): (.+)$", text, flags=re.M)
        # MEMO's retrieved feedback block counts as corrections too
        for block in re.findall(r"past experience as feedback:\n((?:- .+\n?)+)", text):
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
            return "\n".join(f"{k + 1}. put the {a} on the {b}" for k, (a, b) in enumerate(pairs)) or f"1. {task}"
        if mode == "droc_context":
            return "a"
        if mode == "droc_classify":     # a different target changes the plan; anything else is about the motion
            c = corrections[-1].lower() if corrections else ""
            return "high" if re.search(r"\b(instead|put it|place it|on the|in the|into the)\b", c) else "low"
        if mode == "droc_retrieve":
            return json.dumps(list(range(1, text.count("\n") + 1))[:3])
        if mode == "droc_extract":
            lesson = corrections[-1] if corrections else ""
            human = re.findall(r"human: (.+)$", text, flags=re.M)
            lesson = lesson or next((h for h in reversed(human) if h != "accepted"), "")
            return "Reasoning: the human's preference should carry over.\n" + json.dumps(
                {"task_knowledge": [f"For '{task}': {lesson}"] if lesson else [], "variables": {}, "code": "", "object_state": {}})
        if mode == "trajgen":
            return _mock_trajgen(text, corrections)
        if mode == "next":      # MEMO phase 1: next PLACE(a, b) not yet done
            goal = (re.findall(r'\*\*User Task:\*\* "(.+)"', text) or [task])[-1]
            done = text.split("accomplished the following subtasks:")[-1].split("###")[0]
            for a, b in pick_place_pairs(goal, objects):
                if f"PLACE({a}," not in done:
                    return f"PLACE({a}, {b})"
            return "DONE()"
        if mode == "feedback_json":
            said = re.findall(r"^CORRECTION: (.+)$", text, flags=re.M)
            return json.dumps({task: said[-1]} if said else {})
        if mode == "template":
            return "def place(obj, target):\n    transfer(obj, target)"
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
        opens = [n for n in mentions(task, objects) if re.search(r"\bopen\b", task.lower())]
        if opens and not pairs:
            return "```python\n" + MOCK_HELPERS + "\n" + "\n".join(f"open_unit({n!r})" for n in opens) + "\n```"
        if not pairs:
            return "```python\nprint('I could not tell which objects to move. Objects:', robot.objects())\n```"
        lines = [MOCK_HELPERS]
        for a, b in pairs:
            lines += [f"transfer({a!r}, {b!r})", f"print('placed {a} on {b}')"]
        return "```python\n" + "\n".join(lines) + "\n```"


def _mock_trajgen(text: str, corrections: list[str]) -> str:
    """TrajGen as a capable model would play it: detect first, then waypoint code from the detections."""
    task = (re.findall(r'The user command is "(.+)"', text) or [""])[-1]
    found = re.findall(r"Detected object '([^']+)' at position \[([^\]]+)\].*?dimensions \[([^\]]+)\]", text)
    if not found:
        names = re.findall(r"\bthe ([a-z]+ [a-z]+)", task.lower())
        return "```python\n" + "\n".join(f"detect_object({n!r})" for n in names) + "\n```"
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
    return "Plan: hover, descend, grasp, lift, carry, lower, release.\n```python\n" + "\n".join(lines) + "\n```"


# what a capable model writes for "put A on B" on any robot (one arm, or a relay between two)
MOCK_HELPERS = """\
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
