"""LLM relay: the only process that holds the real API key. Runs in its own container.

Model-written code runs in the backend's worker processes. If it ever escaped the sandbox, anything
in that container (environment, /proc of sibling processes, files) would be exposed. So the key is
never in the backend container: the backend calls this relay with RELAY_TOKEN, which can spend model
calls but can't reveal the key. Same setup in dev and production.

    uvicorn app.llm_relay:app --port 8001     (env: LLM_BASE_URL, LLM_API_KEY, RELAY_TOKEN)
"""

from __future__ import annotations

import os

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask

UPSTREAM = os.environ.get("LLM_BASE_URL", "").rstrip("/")
KEY = os.environ.get("LLM_API_KEY", "none")
TOKEN = os.environ.get("RELAY_TOKEN", "")

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
client = httpx.AsyncClient(timeout=httpx.Timeout(1800, connect=30))


@app.api_route("/v1/{path:path}", methods=["GET", "POST"])
async def relay(path: str, request: Request):
    if not TOKEN or request.headers.get("authorization") != f"Bearer {TOKEN}":
        raise HTTPException(403)
    if path not in ("chat/completions", "models"):
        raise HTTPException(404)
    upstream = client.build_request(request.method, f"{UPSTREAM}/{path}", content=await request.body(),
                                    headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json",
                                             "Accept-Encoding": "identity"})
    r = await client.send(upstream, stream=True)
    # aiter_bytes decodes gzip if upstream compresses anyway; the header below doesn't carry Content-Encoding
    return StreamingResponse(r.aiter_bytes(), status_code=r.status_code,
                             headers={"Content-Type": r.headers.get("content-type", "application/json")},
                             background=BackgroundTask(r.aclose))
