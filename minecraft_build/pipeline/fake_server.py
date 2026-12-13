#!/usr/bin/env python3
"""Fake local OpenAI-compatible chat server for offline proof (no network, no cost).

Scripted behaviour (state derived from the request itself, so it is stateless):
  * tools present, 0 tool results -> render_build with an INVALID build
  * tools present, 1 tool result  -> render_build with a valid small house
  * tools present, 2 tool results -> render_build with a valid PATCH (chimney)
  * otherwise                     -> final text answer with the valid house in one mcb block
Supports OpenAI chat/completions, streaming SSE and plain JSON. Usage cost is 0.
Every request is appended (summary only) to $FAKE_LOG if set.

    python3 fake_server.py            # serves on 127.0.0.1:<random>, prints FAKE_URL ...
    python3 fake_server.py --port 8765
"""
import argparse, json, os, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

VALID_BUILD = """```mcb
c cobblestone
p oak_planks
d oak_door:front
s oak_stairs:front
b oak_stairs:back
h oak_slab
g glass_pane
fill c 0 0 0 6 0 5
fill p 0 1 0 6 3 5
fill . 1 1 1 5 3 4
fill d 3 1 0 3 2 0
fill g 1 2 0 1 2 0
fill g 5 2 0 5 2 0
fill s 0 4 0 6 4 2
fill b 0 4 3 6 4 5
fill h 0 4 2 6 4 2
```"""

INVALID_BUILD = """```mcb
p oak_planks
fill p 0 0 0 6 3
fill m 1 1 1 2 2 2
```"""

PATCH = "fill c 6 1 6 6 5 6\nset p 6 6 6"


def _script(body):
    msgs = body.get("messages") or []
    n_tool = sum(1 for m in msgs if m.get("role") == "tool")
    has_tools = bool(body.get("tools"))
    usage = {"prompt_tokens": 800 + len(json.dumps(msgs)) // 10,
             "completion_tokens": 150, "total_tokens": 950 + len(json.dumps(msgs)) // 10,
             "cost": 0.0}
    if has_tools and n_tool == 0:
        call = {"index": 0, "id": "call_0", "type": "function",
                "function": {"name": "render_build", "arguments": json.dumps({"build": INVALID_BUILD})}}
        return {"role": "assistant", "content": None, "tool_calls": [call]}, "tool_calls", usage
    if has_tools and n_tool == 1:
        call = {"index": 0, "id": "call_1", "type": "function",
                "function": {"name": "render_build", "arguments": json.dumps({"build": VALID_BUILD})}}
        return {"role": "assistant", "content": "First attempt was invalid; sending a corrected build.",
                "tool_calls": [call]}, "tool_calls", usage
    if has_tools and n_tool == 2:
        call = {"index": 0, "id": "call_2", "type": "function",
                "function": {"name": "render_build", "arguments": json.dumps({"patch": PATCH})}}
        return {"role": "assistant", "content": "Valid. Adding a chimney as a patch.",
                "tool_calls": [call]}, "tool_calls", usage
    return {"role": "assistant", "content": "Here is the final build:\n" + VALID_BUILD}, "stop", usage


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        if not self.path.rstrip("/").endswith("/chat/completions") and "/chat/completions" not in self.path:
            body = b'{"error":{"message":"not a chat completions path"}}'
            self.send_response(404); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            return
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        try:
            body = json.loads(raw or b"{}")
        except Exception:
            body = {}
        log = os.environ.get("FAKE_LOG")
        if log:
            with open(log, "a") as f:
                f.write(json.dumps({"keys": sorted(body), "stream": bool(body.get("stream")), "model": body.get("model"),
                                    "tools": bool(body.get("tools")),
                                    "n_tool": sum(1 for m in (body.get("messages") or []) if m.get("role") == "tool")}) + "\n")
        msg, finish, usage = _script(body)
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            chunks = []
            if msg.get("tool_calls"):
                chunks.append({"id": "gen-fake", "object": "chat.completion.chunk", "created": 0, "model": body.get("model") or "fake",
                               "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]})
            chunks.append({"id": "gen-fake", "object": "chat.completion.chunk", "created": 0, "model": body.get("model") or "fake",
                           "choices": [{"index": 0, "delta": msg, "finish_reason": None}]})
            chunks.append({"id": "gen-fake", "object": "chat.completion.chunk", "created": 0, "model": body.get("model") or "fake",
                           "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
            chunks.append({"id": "gen-fake", "object": "chat.completion.chunk", "created": 0, "model": body.get("model") or "fake",
                           "choices": [], "usage": usage})
            for c in chunks:
                self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            out = json.dumps({"id": "gen-fake", "object": "chat.completion", "created": 0,
                              "model": body.get("model") or "fake",
                              "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                              "usage": usage}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)

    def do_GET(self):
        path = self.path.rstrip("/")
        if path.endswith("/models"):
            out = json.dumps({"object": "list", "data": [{"id": "fake-model", "object": "model", "created": 0,
                                                           "owned_by": "fake"}]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
            return
        self.send_response(404); self.end_headers()


class _Server(ThreadingHTTPServer):
    request_queue_size = 256  # the eval sends --concurrency requests at once


def start_fake(port=0):
    """Start in-process; returns (server, base_url)."""
    srv = _Server(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    srv = _Server((a.host, a.port), Handler)
    print(f"FAKE_URL http://{a.host}:{srv.server_address[1]}/v1", flush=True)
    srv.serve_forever()
