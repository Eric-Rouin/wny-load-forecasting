"""python -m wnyload.summary_server  -- runs on the computer with the graphics card and writes short texts on request.

The home server has no graphics card, so it asks this program (see wnyload/ai_summary.py), which
passes the request on to a language model in Ollama (https://ollama.com) on the same computer.
Ollama itself stays closed to the network: it has no password, and could be told to download or
delete models. This program can only write one short text at a time, and only does so when the
card has room, so it never gets in the way of a game. If Ollama isn't running, this program starts
it, without a window, and closes it again when the model has left the card.

By default only this computer can reach it. To let the home server in:
  python -m wnyload.summary_server --listen 0.0.0.0 --allow <the server's address>
and allow that one address in the firewall. Never open this to the internet. Started with pythonw,
it has no window, and writes what it does to reports/summary_server.log instead.

It needs only Python's standard library, and Windows, whose counters it reads.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

OLLAMA = "http://127.0.0.1:11434"
MODEL = "qwen3.8-27b-small"  # Qwen3.8 27B, compressed to 14 GB; the README says how to add it
CARD_GB, SPARE_GB = 15.5, 8  # what has to be free: memory on the graphics card, and Windows' own with its page file
LOG = Path(__file__).resolve().parents[1] / "reports" / "summary_server.log"
LONGEST = 8000  # characters in a request
OPTIONS = {"temperature": 0.7, "num_ctx": 2048, "num_batch": 256, "num_predict": 200, "use_mmap": False}

START_SECONDS = 30  # for Ollama to answer after it is started
CLOSE_SECONDS = 75  # after the last text, by when the model has left the card

_writing = threading.Lock()
_started: subprocess.Popen | None = None  # Ollama, if this program started it
_closing: threading.Timer | None = None


class Busy(Exception):
    """Why there can be no text right now."""


def _ollama(path: str, body: dict | None = None, timeout: float = 5) -> dict:
    request = urllib.request.Request(OLLAMA + path, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as answer:
        return json.load(answer)


def _loaded() -> list[str]:
    """The models on the card now. Raises OSError if Ollama isn't running."""
    return [m["name"].removesuffix(":latest") for m in _ollama("/api/ps")["models"]]


def _start_ollama() -> None:
    global _started
    installed = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
    program = str(installed) if installed.exists() else shutil.which("ollama")
    if not program:
        raise Busy("Ollama isn't installed")
    _started = subprocess.Popen([program, "serve"], env=os.environ | {"OLLAMA_HOST": "127.0.0.1:11434"},  # this computer only
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                creationflags=subprocess.CREATE_NO_WINDOW)
    print("Started Ollama", flush=True)
    end = time.monotonic() + START_SECONDS
    while time.monotonic() < end and _started.poll() is None:
        try:
            _ollama("/api/version")
            return
        except OSError:
            time.sleep(0.5)
    _stop_ollama()
    raise Busy("Ollama didn't start")


def _stop_ollama() -> None:
    """Close the Ollama that this program started, along with the programs it started itself."""
    global _started
    if _started and _started.poll() is None:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(_started.pid)], capture_output=True, timeout=30,
                       creationflags=subprocess.CREATE_NO_WINDOW)
        print("Closed Ollama", flush=True)
    _started = None


def _close_later() -> None:
    global _closing
    if _closing:
        _closing.cancel()
    _closing = None
    if _started:
        _closing = threading.Timer(CLOSE_SECONDS, _close_if_unused)
        _closing.daemon = True
        _closing.start()


def _close_if_unused() -> None:
    if not _writing.acquire(blocking=False):
        return  # a text is being written, which sets a new time to close at its end
    try:
        try:
            in_use = bool(_loaded())  # by now, only somebody else's chat keeps a model there
        except OSError:
            in_use = False
        if in_use:
            _close_later()
        else:
            _stop_ollama()
    finally:
        _writing.release()


def card_free_gb() -> float:
    """Free memory on the graphics card, whichever programs use the rest."""
    script = (r"$size = (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0*' "
              r"-ErrorAction SilentlyContinue).'HardwareInformation.qwMemorySize' | Measure-Object -Maximum; "
              r"$used = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage').CounterSamples.CookedValue | Measure-Object -Maximum; "
              r"[long]($size.Maximum - $used.Maximum)")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True, check=True, timeout=30,
                         creationflags=subprocess.CREATE_NO_WINDOW)
    return int(out.stdout) / 2**30


def windows_free_gb() -> float:
    """Memory that Windows can still give out, page file included."""
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), *(
            (n, ctypes.c_ulonglong) for n in ("ram", "free_ram", "total", "free", "virtual", "free_virtual", "extended"))]

    status = Status(length=ctypes.sizeof(Status))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    return status.free / 2**30


def write(prompt: str, seed: int) -> str:
    """One text from the model, which leaves the card a minute after its last one."""
    if not _writing.acquire(blocking=False):
        raise Busy("another text is being written")
    try:
        try:
            loaded, running = _loaded(), True
        except OSError:
            loaded, running = [], False
        if MODEL not in loaded:
            if (free := card_free_gb()) < CARD_GB:
                raise Busy(f"the graphics card is in use ({free:.1f} GB of its memory is free, and the model needs {CARD_GB})")
            if (free := windows_free_gb()) < SPARE_GB + CARD_GB:
                raise Busy(f"Windows is low on memory ({free:.1f} GB is left, page file included)")
        if not running:
            _start_ollama()
        answer = _ollama("/api/chat", {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "stream": False,
                                       "think": False, "keep_alive": "1m", "options": OPTIONS | {"seed": seed}}, timeout=200)
        return answer["message"]["content"]
    finally:
        _close_later()
        _writing.release()


class Handler(BaseHTTPRequestHandler):
    allowed = {"127.0.0.1"}
    timeout = 30  # seconds to wait for a slow sender

    def do_POST(self) -> None:
        if self.client_address[0] not in self.allowed:
            return self._reply(403, "this address may not ask")
        if self.path != "/write":
            return self._reply(404, "no such page")
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= LONGEST:
                return self._reply(413, "the request is empty or too long")
            asked = json.loads(self.rfile.read(size))
            prompt, seed = str(asked["prompt"]), int(asked["seed"])
        except (ValueError, KeyError, TypeError):
            return self._reply(400, "the request isn't in the expected form")
        try:
            text = write(prompt, seed)
        except Busy as why:
            return self._reply(503, str(why))
        except Exception as exc:
            self.log_message("failed: %r", exc)
            return self._reply(500, "the model couldn't write")
        self._reply(200, json.dumps({"text": text}), "application/json")

    def _reply(self, status: int, body: str, kind: str = "text/plain; charset=utf-8") -> None:
        content = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)
        if status != 200:
            self.log_message("%s", body)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--listen", default="127.0.0.1", help="address to listen on (default: this computer only)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--allow", action="append", default=[], help="another address that may ask; can be repeated")
    args = parser.parse_args()
    if sys.stdout is None:  # pythonw
        sys.stdout = sys.stderr = LOG.open("a", encoding="utf-8", buffering=1)
    Handler.allowed = {"127.0.0.1", *args.allow}
    print(f"Ready on {args.listen}:{args.port}, for {', '.join(sorted(Handler.allowed))}", flush=True)
    ThreadingHTTPServer((args.listen, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
