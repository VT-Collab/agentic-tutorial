"""LLM endpoint for the tutorial page. Visitors' Python runs in their browser (Pyodide); only model calls
come here, so the API key stays on the server. Rate-limited per client address."""

from __future__ import annotations

import time
from collections import defaultdict, deque

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from .llm.client import available_models, make_llm

router = APIRouter()
WINDOW_S, MAX_CALLS = 600, 60          # per client, per 10 minutes
DAILY_CAP = 3000                       # whole site, per day: bounds what the key can be spent on
MAX_CHARS = 60_000
_calls: dict[str, deque] = defaultdict(deque)
_day = {"date": "", "count": 0}


def client_ip(request: Request) -> str:
    """The proxy (Caddy) appends the real client address last; earlier X-Forwarded-For entries come from
    the client and can be forged, so they are ignored."""
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[-1].strip()
    return request.client.host if request.client else "?"


class ChatRequest(BaseModel):
    model: str
    messages: list[dict]


@router.get("/api/tutorial/models")
def models():
    return {"models": [m for m in available_models() if not m.startswith("mock")]}


@router.post("/api/tutorial/chat")
def chat(req: ChatRequest, request: Request):
    if req.model not in available_models() or req.model.startswith("mock"):
        raise HTTPException(400, f"unknown model {req.model}")
    if sum(len(str(m.get("content", ""))) for m in req.messages) > MAX_CHARS or len(req.messages) > 80:
        raise HTTPException(413, "conversation too long for the tutorial")
    today = time.strftime("%Y-%m-%d")
    if _day["date"] != today:
        _day.update(date=today, count=0)
    if _day["count"] >= DAILY_CAP:
        raise HTTPException(429, "the tutorial's model budget for today is used up; the scripted model still works")
    q, now = _calls[client_ip(request)], time.monotonic()
    while q and now - q[0] > WINDOW_S:
        q.popleft()
    if len(q) >= MAX_CALLS:
        raise HTTPException(429, "rate limit: try again in a few minutes")
    q.append(now)
    _day["count"] += 1
    messages = [{"role": m.get("role", "user"), "content": str(m.get("content", ""))} for m in req.messages]
    try:
        text = make_llm(req.model).chat(messages, max_tokens=2000)
    except Exception as e:  # upstream busy, bad key, etc.
        raise HTTPException(502, f"model error: {type(e).__name__}")
    return {"content": text}
