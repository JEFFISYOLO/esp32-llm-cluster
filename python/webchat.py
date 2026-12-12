"""Web chat for uLM-28M on two ESP32-S3 boards.

The page (web/index.html) tokenises in the browser; this program only passes token numbers
between the browser and the coordinator board over USB serial, and streams the answer back.

  python3 -I python/webchat.py <coordinator serial port> [--host 127.0.0.1] [--port 8000]

Needs pyserial. Generate the tokenizer file first:
  python3 -I python/export_tokenizer.py downloads/ulm-28m/tokenizer.json web/tokenizer.json
Use --host 0.0.0.0 to open the page from a phone on the same network (anyone on that network
could then use the boards).
"""
import argparse
import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import serial

WEB = Path(__file__).resolve().parent.parent / "web"
STATIC = {"/": ("index.html", "text/html; charset=utf-8"), "/index.html": ("index.html", "text/html; charset=utf-8"),
          "/tokenizer.js": ("tokenizer.js", "text/javascript; charset=utf-8"),
          "/tokenizer.json": ("tokenizer.json", "application/json")}


class Board:
    def __init__(self, port):
        self.link = serial.Serial(port, 115200, timeout=1, dsrdtr=False, rtscts=False)
        self.link.dtr = self.link.rts = False
        self.lock = threading.Lock()
        self.info, self.vocab, self.prefix = None, 0, None

    def read_line(self):
        return self.link.readline().decode(errors="replace").strip()

    def poll_ready(self, seconds=3):
        """Asks the board whether the pipeline is up."""
        self.link.write(b"STATUS\n")
        end = time.time() + seconds
        while time.time() < end:
            line = self.read_line()
            if line.startswith("READY"):
                self.info = line
                self.vocab = int(re.search(r"vocab=(\d+)", line).group(1))
                return True
        return False

    def set_prefix(self, ids):
        if self.prefix == ids:
            return
        self.link.reset_input_buffer()
        self.link.write(f"PRE {' '.join(map(str, ids))}\n".encode())
        end = time.time() + 120
        while time.time() < end:
            line = self.read_line()
            if line.startswith("OK"):
                self.prefix = list(ids)
                return
            if line.startswith("FAIL"):
                raise RuntimeError(line.split(",", 1)[-1])
        raise RuntimeError("no reply from the boards")

    def chat(self, ids, steps, new, emit):
        """Runs one reply. `emit(dict)` returns False if the browser went away."""
        self.link.reset_input_buffer()
        if new:
            self.link.write(b"NEW\n")
            end = time.time() + 5
            while time.time() < end and not self.read_line().startswith("OK"):
                pass
        self.link.write(f"GEN {steps} 2 2 2 {' '.join(map(str, ids))}\n".encode())
        stopped, deadline = False, time.time() + 900
        while time.time() < deadline:
            line = self.read_line()
            if not line:
                continue
            f = line.split(",")
            if f[0] == "T":
                if not emit({"t": int(f[1])}) and not stopped:
                    self.link.write(b"!")  # the browser left: stop generating
                    stopped = True
            elif f[0] == "END":
                emit({"end": dict(p.split("=") for p in f[1:])})
                return
            elif f[0] == "FAIL":
                self.prefix = None
                emit({"error": f[1] if len(f) > 1 else "board error"})
                return
        emit({"error": "timed out waiting for the boards"})


def make_handler(board):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, fmt, *args):
            pass

        def send_text(self, code, body, ctype="text/plain; charset=utf-8"):
            data = body if isinstance(body, bytes) else body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def same_origin(self):
            origin = self.headers.get("Origin")  # refuse other websites driving the boards
            return origin is None or urlparse(origin).netloc == self.headers.get("Host")

        def body(self):
            n = int(self.headers.get("Content-Length", 0))
            if n > 20000:
                raise ValueError("request too large")
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            path = urlparse(self.path).path
            if path in STATIC:
                name, ctype = STATIC[path]
                try:
                    return self.send_text(200, (WEB / name).read_bytes(), ctype)
                except FileNotFoundError:
                    return self.send_text(404, f"{name} not found; see the instructions in webchat.py")
            if path == "/api/status":
                ready = False
                if board.lock.acquire(blocking=False):
                    try:
                        ready = board.poll_ready()
                    finally:
                        board.lock.release()
                else:
                    ready = board.info is not None  # busy generating, so it must be up
                return self.send_text(200, json.dumps({"ready": ready}), "application/json")
            self.send_text(404, "not found")

        def do_POST(self):
            if not self.same_origin():
                return self.send_text(403, "cross-site request refused")
            path = urlparse(self.path).path
            try:
                req = self.body()
                if path == "/api/stop":
                    board.link.write(b"!")
                    return self.send_text(200, "{}", "application/json")
                if path not in ("/api/prefix", "/api/chat"):
                    return self.send_text(404, "not found")
                ids = req.get("ids")
                if (not isinstance(ids, list) or not 0 < len(ids) <= 480 or
                        not all(isinstance(i, int) and 0 <= i < (board.vocab or 1) for i in ids)):
                    return self.send_text(400, "bad token list")
                if not board.lock.acquire(blocking=False):
                    return self.send_text(409, "the boards are busy with another reply")
            except (ValueError, json.JSONDecodeError) as error:
                return self.send_text(400, str(error))
            try:
                if path == "/api/prefix":
                    board.set_prefix(ids)
                    return self.send_text(200, "{}", "application/json")
                steps = req.get("steps", 60)
                if not isinstance(steps, int) or not 1 <= steps <= 400:
                    return self.send_text(400, "bad length")
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                alive = [True]

                def emit(event):
                    if alive[0]:
                        try:
                            self.wfile.write((json.dumps(event) + "\n").encode())
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError):
                            alive[0] = False
                    return alive[0]

                board.chat(ids, steps, bool(req.get("new")), emit)
            except RuntimeError as error:
                try:
                    self.send_text(502, str(error))
                except OSError:
                    pass
            finally:
                board.lock.release()

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("port")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000, dest="http_port")
    a = ap.parse_args()
    board = Board(a.port)
    print("Waiting for the boards...", flush=True)
    for _ in range(40):
        if board.poll_ready(3):
            break
    else:
        sys.exit("The boards did not report ready.")
    print(f"Boards ready ({board.info[6:]})")
    server = ThreadingHTTPServer((a.host, a.http_port), make_handler(board))
    shown = "localhost" if a.host in ("127.0.0.1", "0.0.0.0") else a.host
    print(f"Open http://{shown}:{a.http_port} in a browser. Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
