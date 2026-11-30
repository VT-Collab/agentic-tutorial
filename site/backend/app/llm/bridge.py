"""Model calls answered by the visitor's browser.

The server holds no model keys and calls no model. A request goes to the page as llm_request with an
OpenAI chat body; the page runs it on the model the visitor picked (on their GPU, on OpenRouter with their
own key, or on their local Ollama) and streams back OpenAI chunks: llm_chunk ... then llm_done or llm_error.
"""

from __future__ import annotations

import itertools
import queue
import threading
import time

from ..errors import Stopped

TIMEOUT_S = 1800


class Bridge:
    def __init__(self, emit, replies, stop):
        """replies: the queue the web process fills with the page's llm_* messages. stop: the episode's event."""
        self.emit, self.replies, self.stop = emit, replies, stop
        self.waiting: dict[str, queue.Queue] = {}
        self.lock = threading.Lock()
        self.ids = itertools.count(1)
        threading.Thread(target=self._route, daemon=True).start()

    def _route(self):
        """One reader for the shared queue; replies go to whichever call is waiting for that id."""
        while True:
            m = self.replies.get()
            if m is None:
                return
            with self.lock:
                q = self.waiting.get(m.get("id"))
            if q:
                q.put(m)

    def stream(self, body: dict):
        """The chunks (dicts) of one request. Raises Stopped if the episode is cancelled while it runs."""
        rid = f"r{next(self.ids)}"
        q: queue.Queue = queue.Queue()
        with self.lock:
            self.waiting[rid] = q
        self.emit({"type": "llm_request", "id": rid, "body": body})
        deadline = time.monotonic() + TIMEOUT_S
        finished = False
        try:
            while True:
                if self.stop.is_set():
                    raise Stopped()
                try:
                    m = q.get(timeout=0.2)
                except queue.Empty:
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"no answer from the model in {TIMEOUT_S // 60} minutes")
                    continue
                kind = m.get("type")
                if kind == "llm_chunk":
                    yield m.get("chunk") or {}
                elif kind == "llm_done":
                    finished = True
                    return
                elif kind == "llm_error":
                    finished = True
                    raise RuntimeError(m.get("error") or "the model call failed")
        finally:
            if not finished:
                self.emit({"type": "llm_cancel", "id": rid})
            with self.lock:
                self.waiting.pop(rid, None)
