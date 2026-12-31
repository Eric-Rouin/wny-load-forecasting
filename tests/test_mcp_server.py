"""Tests of the MCP server (wnyload/mcp_server.py) as the public one runs: over HTTP, open to anyone."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from mcp import Client

from wnyload import config

LIVE = {
    "run_at": "2098-12-31 09:31:03 EST",
    "scores": [{"day": "2098-12-30", "error_pct": {"average": 2.0, "nyiso": 3.0}}],
    "forecast": {"day": "2099-01-01", "missing": [], "hours": [
        {"hour": h, "forecast_mw": {"average": 1500 + h, "nyiso": 1490}, "low_mw": 1400, "high_mw": 1600} for h in range(24)]},
}


@pytest.fixture(scope="module")
def address(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """The server in a process of its own, with a made-up live file."""
    file: Path = tmp_path_factory.mktemp("live") / "comparison.json"
    file.write_text(json.dumps(LIVE))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    process = subprocess.Popen([sys.executable, "-m", "wnyload.mcp_server", "--web", str(port)],
                               cwd=config.ROOT, env=os.environ | {"WNYLOAD_LIVE_DATA": str(file)})
    try:
        for _ in range(120):
            assert process.poll() is None, "the server stopped"
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                time.sleep(0.25)
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        process.terminate()
        process.wait(10)


def _ask(address: str, tool: str, **arguments: Any) -> tuple[bool, Any]:
    """Call a tool the way an assistant does. Returns whether it failed, and the answer or the reason."""
    async def ask() -> tuple[bool, Any]:
        async with Client(address) as client:
            answer = await client.call_tool(tool, arguments)
            return bool(answer.is_error), answer.content[0].text if answer.is_error else answer.structured_content
    return asyncio.run(ask())


def test_it_offers_four_tools_that_only_read_and_nothing_else(address: str) -> None:
    async def look() -> tuple[list, list, list]:
        async with Client(address) as client:
            return ((await client.list_tools()).tools, (await client.list_resources()).resources,
                    (await client.list_prompts()).prompts)
    tools, resources, prompts = asyncio.run(look())
    assert {t.name for t in tools} == {"list_models", "get_forecast", "compare_models", "get_worst_days"}
    assert all(t.annotations.read_only_hint for t in tools)
    assert resources == prompts == []


def test_it_answers_from_the_live_file(address: str) -> None:
    failed, answer = _ask(address, "get_forecast")
    assert not failed
    assert (answer["source"], answer["day"], answer["peak_mw"]["average"]) == ("live", "2099-01-01", 1523)


def test_it_answers_from_the_two_year_test(address: str) -> None:
    failed, answer = _ask(address, "compare_models", start="2024-11-01", end="2026-10-31")
    assert not failed
    assert answer["past_data"]["days"] == 730
    assert next(iter(answer["past_data"]["error_pct"])) == "average"  # best first


@pytest.mark.parametrize("tool, arguments", [
    ("get_worst_days", {"forecast": "../secrets/tunnel_token.txt"}),
    ("get_worst_days", {"count": 1_000_000}),
    ("get_forecast", {"day": "/etc/passwd"}),
    ("compare_models", {"by": "__class__"}),
    ("read_file", {"path": "/etc/passwd"}),
], ids=["a file as the forecast", "too many days", "a file as the day", "an unknown grouping", "a tool that doesn't exist"])
def test_it_refuses_anything_it_doesnt_offer(address: str, tool: str, arguments: dict) -> None:
    failed, _ = _ask(address, tool, **arguments)
    assert failed


@pytest.mark.parametrize("body, headers, status", [
    (b"{}", {"Origin": "https://example.com"}, 403),
    (b"{}", {"Host": "example.com"}, 421),
    (b"a" * 70_000, {}, 413),
    (b"not json", {}, 400),
    (None, {}, 405),
], ids=["another website's page", "another address", "too long", "not JSON", "a browser's visit"])
def test_it_turns_away_other_requests(address: str, body: bytes | None, headers: dict, status: int) -> None:
    request = urllib.request.Request(address, body, {
        "Content-Type": "application/json", "Accept": "application/json, text/event-stream", **headers})
    with pytest.raises(urllib.error.HTTPError) as refused:
        urllib.request.urlopen(request, timeout=10)
    assert refused.value.code == status
