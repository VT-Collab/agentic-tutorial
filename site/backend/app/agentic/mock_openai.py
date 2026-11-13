"""OpenAI-compatible stand-in for opencode when the visitor picks the mock model.

It plays a competent agent with a fixed script: start_task, then per "put A on B" pair
begin_subtask -> execute -> finish_subtask (re-executing with any correction), then task_done.
Code comes from MockLLM, so corrections that name an object retarget the placement.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ..llm.client import MOCK_HELPERS, MockLLM
from ..sim.tasks import mentions, pick_place_pairs


def next_step(messages: list[dict], tool_names: list[str]) -> tuple[str | None, dict | str]:
    """(tool name, arguments) for the next call, or (None, final text).

    Script: start_task -> todo plan -> save skills/transfer.py if the workspace has no skills yet ->
    per subtask begin_subtask -> execute -> finish_subtask (re-execute on a correction) -> task_done."""
    def tool(short):
        return next((t for t in tool_names if t == short or t.endswith("_" + short)), short)

    user = next((m for m in messages if m["role"] == "user"), {})
    task = _text(user.get("content")).strip().strip('"')
    calls = [(tc["function"]["name"], json.loads(tc["function"]["arguments"] or "{}"))
             for m in messages if m["role"] == "assistant" for tc in m.get("tool_calls") or []]
    results = [_text(m.get("content")) for m in messages if m["role"] == "tool"]
    names = [c[0] for c in calls]
    if not calls:
        return tool("start_task"), {"task": task}
    start = results[0] if results else ""
    objects = re.findall(r'^- "([^"]+)"', start, flags=re.M)
    pairs = pick_place_pairs(task, objects)
    subtasks = [f"PLACE({a}, {b})" for a, b in pairs]
    if "todowrite" in tool_names and "todowrite" not in names:
        return "todowrite", {"todos": [{"content": s_, "status": "pending", "priority": "medium"} for s_ in subtasks]}
    have_skill = "transfer" in start
    if "write" in tool_names and not have_skill and "write" not in names:
        return "write", {"filePath": "skills/transfer.py", "content": SKILL_FILE}
    use_skill = have_skill or "write" in names
    last, last_out = names[-1], results[-1] if results else ""
    approved = sum(1 for r in results if r.startswith("Approved"))
    if last.endswith("task_done"):
        return None, "Done."
    if last in ("todowrite", "write") or last.endswith("start_task") or (
            last.endswith("finish_subtask") and last_out.startswith("Approved")):
        if approved >= len(subtasks):
            return tool("task_done"), {"summary": f"completed {len(subtasks)} subtask(s)"}
        return tool("begin_subtask"), {"subtask": subtasks[approved]}
    if last.endswith("begin_subtask") or any(k in last_out for k in ("CORRECTION", "INTERRUPTED", "The human says")):
        corrections = re.findall(r"(?:Correction(?: from the human)?|The human says): (.+)", "\n".join(results), flags=re.I)
        a, b = pairs[approved]
        for c in corrections:
            b = next((n for n in mentions(c, objects) if n != a), b)
        if use_skill:
            code = f"transfer({a!r}, {b!r})\nprint('placed {a} on {b}')"
        else:
            prompt = "\n".join([f'- "{o}"' for o in objects] + [f"TASK: put the {a} on the {b}", "MODE: code"])
            code = MockLLM(delay=0).chat([{"role": "user", "content": prompt}]).split("```python\n")[1].split("```")[0]
        return tool("execute"), {"code": code, "expect": [f"on({a}, {b})"], "confidence": 0.8}
    if last.endswith("execute"):
        return tool("finish_subtask"), {"summary": "placed it", "confidence": 0.8}
    return tool("get_scene"), {}


SKILL_FILE = MOCK_HELPERS.replace("def move(", 'def move(').replace(
    "def transfer(name, target):\n", 'def transfer(name, target):\n    """Put object `name` on `target`; two-armed robots hand over mid-table."""\n', 1)


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(p.get("text", "") for p in content or [] if isinstance(p, dict))


class MockOpenAI:
    def __init__(self, delay: float = 0.4):
        server = self
        self.delay = delay

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                body = json.dumps({"object": "list", "data": [{"id": "mock", "object": "model"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                if os.environ.get("MOCK_TOOLS_DUMP"):    # debugging: what opencode offers the model
                    with open(os.environ["MOCK_TOOLS_DUMP"], "w") as f:
                        json.dump(req.get("tools"), f)
                time.sleep(server.delay)
                names = [t["function"]["name"] for t in req.get("tools") or []]
                name, args = next_step(req["messages"], names) if names else (None, "Done.")
                if name is None:
                    delta, finish = {"role": "assistant", "content": args}, "stop"
                else:
                    delta = {"role": "assistant", "tool_calls": [{"index": 0, "id": f"call_{time.monotonic_ns()}",
                             "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}
                    finish = "tool_calls"
                chunks = [{"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                          {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                           "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for c in chunks:
                    c.update({"id": "mock", "object": "chat.completion.chunk", "created": int(time.time()), "model": "mock"})
                    self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
