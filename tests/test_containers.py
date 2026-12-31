"""Tests of the page and the public MCP server in their real containers, with a made-up live file.

Only GitHub runs these (the "containers" job in .github/workflows/ci.yml): they stop and start the
containers of docker-compose.yml and overwrite the live file, so never run them on the home server.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("WNYLOAD_TEST_CONTAINERS") != "yes", reason="only on GitHub")

ROOT = Path(__file__).resolve().parents[1]
SITE = "http://127.0.0.1:8080"
LIVE = {"run_at": "2098-12-31 09:31:03 EST", "scores": [], "forecast": {
    "day": "2099-01-01", "missing": [], "hours": [{"hour": 0, "forecast_mw": {"average": 1500, "nyiso": 1490}}]}}


def _compose(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    done = subprocess.run(["docker", "compose", *args], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0 or not check, done.stderr
    return done


def _status(path: str = "/", ask: str | None = None, visitor: str = "") -> int:
    """The HTTP status of the page, or of a question to an MCP tool."""
    body = ask and json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                               "params": {"name": ask, "arguments": {}}}).encode()
    request = urllib.request.Request(SITE + path, body, {
        "Content-Type": "application/json", "Accept": "application/json, text/event-stream",
        **({"CF-Connecting-IP": visitor} if visitor else {})})
    try:
        with urllib.request.urlopen(request, timeout=40) as answer:
            text = answer.read()
            assert not ask or not json.loads(text)["result"]["isError"], text
            return answer.status
    except urllib.error.HTTPError as exc:
        return exc.code


def _wait_for_mcp() -> None:
    last: int | OSError | None = None
    for _ in range(30):
        try:
            last = _status("/mcp", "get_forecast")
            if last == 200:
                return
        except OSError as exc:  # the containers are still starting
            last = exc
        time.sleep(1)
    pytest.fail(f"The MCP server doesn't answer ({last}).\n" + _compose("logs", check=False).stdout)


@pytest.fixture(scope="module", autouse=True)
def containers() -> Iterator[None]:
    folder = ROOT / "reports" / "live" / "public"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "comparison.json").write_text(json.dumps(LIVE))
    _compose("up", "-d", "web", "mcp")
    _wait_for_mcp()
    yield
    _compose("down", check=False)


def test_the_page_and_every_kind_of_answer_work() -> None:
    assert _status() == 200
    assert _status("/mcp", "get_forecast") == 200    # the live file
    assert _status("/mcp", "get_worst_days") == 200  # the two-year test, inside the image


@pytest.mark.parametrize("visitors", [1, 200], ids=["one visitor", "many visitors"])
def test_a_flood_is_cut_off_and_the_page_stays_up(visitors: int) -> None:
    time.sleep(8)  # let the allowance fill up again
    with ThreadPoolExecutor(10) as pool:
        got = list(pool.map(lambda i: _status("/mcp", "get_forecast", f"192.0.2.{i % visitors}"), range(200)))
    assert set(got) == {200, 429}
    assert got.count(200) >= 25  # an ordinary conversation is far below this
    assert _status() == 200


@pytest.mark.parametrize("attempt", [
    "import urllib.request; urllib.request.urlopen('https://example.com', timeout=5)",
    "import socket; socket.create_connection(('1.1.1.1', 443), timeout=5)",
    "open('/app/new.txt', 'w')",
    "open('/live/comparison.json', 'a')",
    "import os; os.setuid(0)",
], ids=["load a website", "reach an address", "write in the image", "change the live file", "become admin"])
def test_the_mcp_container_is_locked_down(attempt: str) -> None:
    done = _compose("exec", "-T", "mcp", "python", "-c", attempt, check=False)
    assert done.returncode != 0 and "Error" in done.stderr, done.stderr


def test_the_page_doesnt_need_the_mcp_server() -> None:
    _compose("stop", "mcp")
    try:
        assert _status() == 200
        assert _status("/mcp", "get_forecast") in (502, 504)
        _compose("restart", "web")
        time.sleep(5)
        assert _status() == 200
    finally:
        _compose("start", "mcp")
    _wait_for_mcp()  # and the page's server finds it again by itself
