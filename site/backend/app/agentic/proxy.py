"""Local OpenAI-compatible proxy between opencode and the real endpoint.

- the API key stays in this process; opencode (which can read files) never sees it
- streamed reasoning and text are relayed to the site as they arrive (the live view)
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable


class LLMProxy:
    def __init__(self, upstream: str, api_key: str, emit: Callable[[dict], None], stream_start: Callable[[], str]):
        self.upstream, self.key = upstream.rstrip("/"), api_key
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _forward(self, method: str, body: bytes | None):
                path = self.path[len("/v1"):] if self.path.startswith("/v1") else self.path
                req = urllib.request.Request(proxy.upstream + path, data=body, method=method, headers={
                    "Authorization": f"Bearer {proxy.key}", "Content-Type": "application/json",
                    "Accept": self.headers.get("Accept", "*/*")})
                try:
                    return urllib.request.urlopen(req, timeout=1800)
                except urllib.error.HTTPError as e:
                    return e

            def do_GET(self):
                r = self._forward("GET", None)
                data = r.read()
                self.send_response(r.status if hasattr(r, "status") else r.code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                r = self._forward("POST", body)
                code = r.status if hasattr(r, "status") else r.code
                ctype = r.headers.get("Content-Type", "application/json")
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                if "event-stream" not in ctype:
                    data = r.read()
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.end_headers()
                sid, text = stream_start(), []
                for raw in r:                       # SSE lines, relayed unchanged
                    self.wfile.write(raw)
                    self.wfile.flush()
                    line = raw.decode(errors="ignore").strip()
                    if not line.startswith("data:") or line.endswith("[DONE]"):
                        continue
                    try:
                        delta = json.loads(line[5:])["choices"][0]["delta"]
                    except (ValueError, KeyError, IndexError):
                        continue
                    thinking = delta.get("reasoning_content") or delta.get("reasoning")
                    if thinking:
                        emit({"type": "stream", "id": sid, "kind": "thinking", "delta": thinking})
                    if delta.get("content"):
                        text.append(delta["content"])
                        emit({"type": "stream", "id": sid, "kind": "text", "delta": delta["content"]})
                emit({"type": "stream_end", "id": sid, "text": "".join(text)})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
