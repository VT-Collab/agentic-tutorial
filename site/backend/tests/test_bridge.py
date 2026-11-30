"""Model calls answered by the page: the bridge, the opencode proxy, and a whole episode over the WebSocket."""

import json
import queue
import threading
import urllib.request

import pytest
from fastapi.testclient import TestClient

from app.agentic.proxy import LLMProxy
from app.errors import Stopped
from app.llm.bridge import Bridge
from app.llm.client import BrowserLLM, MockLLM, make_llm
from app.main import app


class FakePage:
    """Answers llm_request like the page: chunks from `answer(body)`, then llm_done (or llm_error)."""

    def __init__(self, answer):
        self.out, self.replies, self.stop = queue.Queue(), queue.Queue(), threading.Event()
        self.answer, self.cancelled, self.bodies = answer, [], []
        self.bridge = Bridge(self.out.put, self.replies, self.stop)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            m = self.out.get()
            if m["type"] == "llm_cancel":
                self.cancelled.append(m["id"])
            if m["type"] != "llm_request":
                continue
            self.bodies.append(m["body"])
            try:
                for c in self.answer(m["body"]):
                    self.replies.put({"type": "llm_chunk", "id": m["id"], "chunk": c})
                self.replies.put({"type": "llm_done", "id": m["id"]})
            except Exception as e:
                self.replies.put({"type": "llm_error", "id": m["id"], "error": str(e)})


def chunk(**delta):
    return {"choices": [{"index": 0, "delta": delta}]}


def test_browser_llm_streams_text_and_thinking():
    page = FakePage(lambda body: [chunk(reasoning="hmm"), chunk(content="hel"), chunk(content="lo")])
    llm = BrowserLLM("openrouter:x/y", page.bridge)
    deltas = []
    assert llm.chat([{"role": "user", "content": "hi"}], on_delta=lambda k, t: deltas.append((k, t))) == "hello"
    assert deltas == [("thinking", "hmm"), ("text", "hel"), ("text", "lo")]
    assert page.bodies[0]["model"] == "openrouter:x/y" and page.bodies[0]["stream"]


def test_page_error_reaches_the_policy():
    def fail(body):
        raise RuntimeError("OpenRouter: 402. Add credits")
        yield
    with pytest.raises(RuntimeError, match="402"):
        BrowserLLM("openrouter:x/y", FakePage(fail).bridge).chat([{"role": "user", "content": "hi"}])


def test_stop_cancels_the_call():
    gate = threading.Event()
    def slow(body):
        gate.wait(5)
        return [chunk(content="late")]
    page = FakePage(slow)
    page.stop.set()
    with pytest.raises(Stopped):
        BrowserLLM("ollama:q", page.bridge).chat([{"role": "user", "content": "hi"}])
    gate.set()
    for _ in range(50):
        if page.cancelled:
            break
        threading.Event().wait(0.02)
    assert page.cancelled


def test_make_llm_rejects_odd_names():
    assert isinstance(make_llm("rm -rf /", bridge=object()), MockLLM)
    assert isinstance(make_llm("openrouter:deepseek/deepseek-v4.1-flash", bridge=object()), BrowserLLM)


def test_proxy_for_opencode_streams_and_merges_tool_calls():
    tool = [chunk(tool_calls=[{"index": 0, "id": "c1", "function": {"name": "robot_look", "arguments": "{\"a\""}}]),
            chunk(tool_calls=[{"index": 0, "function": {"arguments": ": 1}"}}]),
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}]
    page = FakePage(lambda body: tool)
    events = []
    proxy = LLMProxy(page.bridge, "openrouter:x/y", events.append, lambda: "s1")
    try:
        req = lambda stream: urllib.request.Request(proxy.url + "/chat/completions", method="POST", data=json.dumps({
            "model": "browser", "stream": stream, "messages": [{"role": "user", "content": "go"}],
            "tools": [{"type": "function", "function": {"name": "robot_look"}}]}).encode())
        merged = json.load(urllib.request.urlopen(req(False)))
        call = merged["choices"][0]["message"]["tool_calls"][0]
        assert call["function"] == {"name": "robot_look", "arguments": "{\"a\": 1}"}
        assert merged["choices"][0]["finish_reason"] == "tool_calls"
        assert page.bodies[0]["model"] == "openrouter:x/y" and page.bodies[0]["tools"]
        lines = urllib.request.urlopen(req(True)).read().decode().strip().split("\n\n")
        assert lines[-1] == "data: [DONE]" and len(lines) == 4
        assert events[-1]["type"] == "stream_end"
    finally:
        proxy.close()


def test_episode_with_a_page_model():
    """The test plays the page: it answers the server's model calls with the mock's answers."""
    mock = MockLLM(delay=0)
    c = TestClient(app)
    with c.websocket_connect("/ws?embodiment=panda") as ws:
        assert ws.receive_json()["type"] == "scene"
        ws.send_json({"type": "start", "policy": "trajgen", "model": "openrouter:x/y", "task": "put the red cube on the green cube"})
        asked = 0
        for _ in range(20000):
            m = ws.receive_json()
            if m["type"] == "llm_request":
                asked += 1
                text = mock.chat(m["body"]["messages"])
                ws.send_json({"type": "llm_chunk", "id": m["id"], "chunk": chunk(content=text)})
                ws.send_json({"type": "llm_done", "id": m["id"]})
            if m["type"] == "status" and m["state"] in ("done", "error"):
                break
        assert asked and m["state"] == "done"
