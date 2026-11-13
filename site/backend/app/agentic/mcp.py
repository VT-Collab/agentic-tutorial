"""Minimal MCP server (streamable HTTP, JSON responses) on localhost for one opencode process.

The HTTP thread only parses requests. tools/call is handed to the worker's main thread through
`calls`, because the physics world must only be touched from there.
"""

from __future__ import annotations

import base64
import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")


class PendingCall:
    def __init__(self, name: str, args: dict):
        self.name, self.args = name, args
        self.done = threading.Event()
        self.result: dict | None = None

    def reply(self, text: str, images: list[bytes] = ()) -> None:
        content = [{"type": "text", "text": text}]
        content += [{"type": "image", "data": base64.b64encode(p).decode(), "mimeType": "image/png"} for p in images]
        self.result = {"content": content, "isError": text.startswith("ERROR")}
        self.done.set()


class MCPServer:
    def __init__(self, tools: list[dict], name: str = "robot"):
        self.tools, self.name = tools, name
        self.calls: queue.Queue[PendingCall] = queue.Queue()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):          # no server-initiated stream
                self.send_response(405)
                self.end_headers()

            def do_DELETE(self):
                self.send_response(200)
                self.end_headers()

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"null")
                msgs = body if isinstance(body, list) else [body]
                replies = [r for r in (server.handle(m) for m in msgs) if r is not None]
                if not replies:
                    self.send_response(202)
                    self.end_headers()
                    return
                data = json.dumps(replies if isinstance(body, list) else replies[0]).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/mcp"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def handle(self, msg: dict) -> dict | None:
        method, mid, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
        if mid is None:
            return None
        if method == "initialize":
            asked = params.get("protocolVersion")
            result = {"protocolVersion": asked if asked in VERSIONS else VERSIONS[0],
                      "capabilities": {"tools": {"listChanged": False}},
                      "serverInfo": {"name": self.name, "version": "0.1.0"}}
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": self.tools}
        elif method == "tools/call":
            call = PendingCall(params.get("name", ""), params.get("arguments") or {})
            self.calls.put(call)
            call.done.wait()
            result = call.result
        else:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown method {method}"}}
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
