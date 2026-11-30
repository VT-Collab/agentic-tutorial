"""Local OpenAI-compatible endpoint for opencode, answered by the visitor's browser (llm/bridge.py).

- opencode's request goes to the page unchanged (tools included), with the model the visitor picked
- streamed reasoning and text are relayed to the site as they arrive (the live view)
"""

from __future__ import annotations

import itertools
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

from ..errors import Stopped


def merge(chunks: list[dict]) -> dict:
    """Streamed chunks as one chat.completion, for callers that asked for stream: false."""
    text, reasoning, calls, finish = [], [], {}, None
    for c in chunks:
        for ch in c.get("choices") or []:
            d = ch.get("delta") or {}
            finish = ch.get("finish_reason") or finish
            text.append(d.get("content") or "")
            reasoning.append(d.get("reasoning_content") or d.get("reasoning") or "")
            for tc in d.get("tool_calls") or []:
                cur = calls.setdefault(tc.get("index", 0), {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                cur["id"] = tc.get("id") or cur["id"]
                f = tc.get("function") or {}
                cur["function"]["name"] += f.get("name") or ""
                cur["function"]["arguments"] += f.get("arguments") or ""
    msg = {"role": "assistant", "content": "".join(text)}
    if any(reasoning):
        msg["reasoning_content"] = "".join(reasoning)
    if calls:
        msg["tool_calls"] = [calls[i] for i in sorted(calls)]
    return {"object": "chat.completion", "choices": [{"index": 0, "message": msg, "finish_reason": finish or "stop"}]}


class LLMProxy:
    def __init__(self, bridge, model: str, emit: Callable[[dict], None], stream_start: Callable[[], str]):
        proxy = self
        self.bridge, self.model = bridge, model

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, code: int, obj: dict):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._json(200, {"object": "list", "data": [{"id": "browser", "object": "model"}]})

            def do_POST(self):
                if not self.path.rstrip("/").endswith("/chat/completions"):
                    return self._json(404, {"error": {"message": "not found"}})
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                streaming = bool(body.get("stream"))
                body.update(model=proxy.model, stream=True)
                chunks = proxy.bridge.stream(body)
                try:
                    first = [next(chunks)]      # errors before any output still get a proper HTTP status
                except StopIteration:
                    first = []
                except Stopped:
                    return self._json(499, {"error": {"message": "the episode was cancelled"}})
                except Exception as e:          # the page's error, e.g. a model that can't call tools
                    return self._json(502, {"error": {"message": str(e)}})
                if not streaming:
                    try:
                        return self._json(200, merge(first + list(chunks)))
                    except Exception as e:
                        return self._json(502, {"error": {"message": str(e)}})
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                sid, text = stream_start(), []
                try:
                    for c in itertools.chain(first, chunks):
                        self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
                        self.wfile.flush()
                        for ch in c.get("choices") or []:
                            d = ch.get("delta") or {}
                            thinking = d.get("reasoning_content") or d.get("reasoning")
                            if thinking:
                                emit({"type": "stream", "id": sid, "kind": "thinking", "delta": thinking})
                            if d.get("content"):
                                text.append(d["content"])
                                emit({"type": "stream", "id": sid, "kind": "text", "delta": d["content"]})
                    self.wfile.write(b"data: [DONE]\n\n")
                except Exception as e:          # stopped or failed mid-stream: opencode sees the error and the end
                    self.wfile.write(f"data: {json.dumps({'error': {'message': str(e) or type(e).__name__}})}\n\n".encode())
                finally:
                    emit({"type": "stream_end", "id": sid, "text": "".join(text)})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
