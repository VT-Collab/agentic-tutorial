"""The visitor, as seen from inside the worker. Waiting is async: the page keeps delivering messages meanwhile."""

from __future__ import annotations

import asyncio
import queue
import time
from typing import Callable

from .sim.world import World


class Human:
    def __init__(self, world: World, inbox, emit: Callable[[dict], None], side: Callable[[dict], bool] | None = None):
        self.world, self.inbox, self.emit = world, inbox, emit
        self.side = side or (lambda m: False)   # e.g. memory edits, applied at once even mid-episode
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
