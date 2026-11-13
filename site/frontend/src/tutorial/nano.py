"""Runtime for the tutorial page (loaded before the first cell).

A toy table world, the plumbing that draws it on the page, a list that draws the context, and
two kinds of model: a scripted stand-in that runs offline, and real LLMs through the site's
backend. You don't need to read this to follow the tutorial.
"""

import ast
import contextlib
import io
import json
import math
import re

import js

BLOCK = 0.05          # blocks are 5 cm cubes
WORKSPACE = {"x": (-0.3, 0.3), "y": (-0.3, 0.3), "z": (0.0, 0.4)}
COLORS = {"red": [0.85, 0.2, 0.2], "green": [0.25, 0.7, 0.35], "blue": [0.2, 0.35, 0.85], "yellow": [0.95, 0.8, 0.2]}
START = {"red block": [0.12, -0.14], "green block": [0.16, 0.1], "blue block": [-0.06, 0.16]}


def _post(kind, **data):
    js.postMessage(json.dumps({"type": kind, **data}))


class Table:
    """Blocks on a table and a gripper that moves in straight lines. Not a physics engine:
    a released block drops onto whatever is under it."""

    def __init__(self):
        self.reset()

    def reset(self, layout=None):
        self.blocks = {n: [x, y, BLOCK / 2] for n, (x, y) in (layout or START).items()}
        self.gripper = [0.0, -0.05, 0.3]
        self.closed = False
        self.holding = None
        self.t = 0                 # control steps (the robot's clock)
        self.finished = None       # set by done()
        _post("scene", blocks={n: COLORS[n.split()[0]] for n in self.blocks})
        self._frame()

    # --- what the tools call -----------------------------------------------------------
    def detect(self):
        return {n: [round(v, 3) for v in p] for n, p in self.blocks.items()}

    def move_to(self, x, y, z):
        target = [float(x), float(y), float(z)]
        start = list(self.gripper)
        dist = math.dist(start, target)
        steps = max(1, int(dist / 0.01))            # 1 cm per control step
        for i in range(1, steps + 1):
            self.gripper = [a + (b - a) * i / steps for a, b in zip(start, target)]
            if self.holding:
                self.blocks[self.holding] = list(self.gripper)
            self._tick()
        return [round(v, 3) for v in self.gripper]

    def grasp(self):
        self.closed = True
        for n, p in self.blocks.items():
            if math.dist(p[:2], self.gripper[:2]) < 0.02 and abs(p[2] - self.gripper[2]) < 0.015:
                self.holding = n
                break
        self._tick(5)
        return self.holding

    def release(self):
        self.closed = False
        if self.holding:
            n, self.holding = self.holding, None
            x, y, _ = self.blocks[n]
            under = [p[2] + BLOCK / 2 for m, p in self.blocks.items()
                     if m != n and abs(p[0] - x) < BLOCK * 0.9 and abs(p[1] - y) < BLOCK * 0.9]
            self.blocks[n] = [x, y, max(under, default=0.0) + BLOCK / 2]
        self._tick(5)

    def on(self, a, b):
        pa, pb = self.blocks[a], self.blocks[b]
        return math.dist(pa[:2], pb[:2]) < 0.02 and abs(pa[2] - pb[2] - BLOCK) < 0.005

    # --- drawing -----------------------------------------------------------------------
    def _tick(self, n=1):
        for _ in range(n):
            self.t += 1
            if self.t % 2 == 0:
                self._frame()

    def _frame(self):
        _post("frame", t=self.t, gripper=self.gripper, closed=self.closed, blocks=self.blocks)


world = Table()


class Context(list):
    """The context h: a list of (action, observation) pairs that also draws itself on the page."""

    def __init__(self, items=()):
        super().__init__()
        _post("context_clear")
        for item in items:
            self.append(item)

    def append(self, item):
        super().append(item)
        a, o = item
        _post("context", k=len(self) - 1, action=str(a), observation=str(o))


def run_code(code, namespace):
    """Run code, return what it printed (and the error, if any)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            exec(code, namespace)
        except Exception as e:
            print(f"Error: {type(e).__name__}: {e}")
    return out.getvalue().strip() or "(no output)"


def code_from(reply):
    """The first ```python block in a reply, or the whole reply."""
    m = re.search(r"```(?:python)?\n(.*?)```", reply, flags=re.S)
    return (m.group(1) if m else reply).strip()


def tool_docs(tools):
    """One line per tool: its signature and docstring. This is how the model learns the tools."""
    import inspect
    return "\n".join(f"- {f.__name__}{inspect.signature(f)}: {inspect.getdoc(f)}" for f in tools)


# --- models ----------------------------------------------------------------------------
def llm(name):
    """A real model, called through the site's backend (the API key stays on the server)."""
    def call(messages):
        req = js.XMLHttpRequest.new()
        req.open("POST", "/api/tutorial/chat", False)        # synchronous: we're in a worker
        req.setRequestHeader("Content-Type", "application/json")
        _post("thinking", model=name)
        req.send(json.dumps({"model": name, "messages": messages}))
        if req.status != 200:
            raise RuntimeError(f"model call failed ({req.status}): {req.responseText[:200]}")
        return json.loads(req.responseText)["content"]
    call.__name__ = name
    return call


def scripted_model(messages):
    """A stand-in for an LLM, so the tutorial runs offline. It is not smart: it reads the task
    with a regular expression and follows a fixed plan. Swap in llm("...") to use a real model."""
    text = "\n".join(m["content"] for m in messages)
    task = next(m["content"] for m in messages if m["role"] == "user")
    m = re.search(r"(\w+) block (?:on|onto) (?:the )?(\w+) block", task)
    if not m:
        return "```python\ndone('I only know how to stack one block on another.')\n```"
    a, b = f"{m.group(1)} block", f"{m.group(2)} block"
    for c in re.findall(r"[Cc]orrection: (.+)", text):      # corrections from memory win
        named = re.findall(r"(\w+) block", c)
        if named and f"{named[-1]} block" != a:
            b = f"{named[-1]} block"
    actions = [m["content"] for m in messages if m["role"] == "assistant"]
    seen = [o for o in re.findall(r"(\{'[a-z]+ block'.*?\})", text)]
    if not actions:
        return "Let me look first.\n```python\nprint(detect())\n```"
    if not seen:
        return "```python\ndone('I can see the block names, but not where they are.')\n```"
    if "def stack(" in text and not any("stack(" in x for x in actions):
        return f"I have a skill for this.\n```python\nstack({a!r}, {b!r})\nprint(detect())\n```"
    if not any("grasp()" in x or "stack(" in x for x in actions):
        try:
            pos = ast.literal_eval(seen[-1])
        except (ValueError, SyntaxError):
            return "```python\ndone('I could not read the detections.')\n```"
        if not isinstance(pos.get(a), list):
            return f"```python\ndone('I cannot tell where the {a} is.')\n```"
        (ax, ay, az), (bx, by, bz) = pos[a], pos[b]
        return (f"Pick up the {a}, then put it on the {b}.\n```python\n"
                f"move_to({ax}, {ay}, 0.15)\nmove_to({ax}, {ay}, {az})\ngrasp()\nmove_to({ax}, {ay}, 0.15)\n"
                f"move_to({bx}, {by}, 0.15)\nmove_to({bx}, {by}, {round(bz + BLOCK, 3)})\nrelease()\n"
                f"move_to({bx}, {by}, 0.15)\nprint(detect())\n```")
    if "save_skill(" in text and "def stack(" not in text and not any("save_skill(" in x for x in actions):
        return ("That worked. I'll save it as a skill for next time.\n```python\nsave_skill('stack', '''"
                "def stack(a, b):\n    p, q = detect()[a], detect()[b]\n    move_to(p[0], p[1], 0.15); move_to(*p); grasp()\n"
                "    move_to(p[0], p[1], 0.15); move_to(q[0], q[1], 0.15)\n    move_to(q[0], q[1], q[2] + 0.05); release()\n"
                "    move_to(q[0], q[1], 0.15)''')\n```")
    return f"```python\ndone('The {a} is on the {b}.')\n```"
