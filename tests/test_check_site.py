"""Tests of the daily check of the live site (wnyload/check_site.py), against a small local server."""

from __future__ import annotations

import copy
import json
import threading
from collections.abc import Iterator
from datetime import datetime
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from wnyload import check_site, config, dashboard_data

GOOD = {"format": 3, "run_at": "2026-12-23 09:31:03 EST", "ok": True, "forecast": {"day": "2026-12-24", "missing": []}}

PAGE = '<meta name="data-format" content="3" /><title>WNY</title>'


def _at(day: int, hour: int) -> datetime:
    return datetime(2026, 12, day, hour, 23, tzinfo=ZoneInfo(config.LOCAL_TZ))


def _changed(**changes) -> dict:
    data = copy.deepcopy(GOOD)
    data["forecast"].update({k: changes.pop(k) for k in ("day", "missing") if k in changes})
    return data | changes


def test_a_good_day_raises_no_alarm() -> None:
    assert check_site.problems(GOOD, _at(23, 10)) == []


def test_before_the_daily_job_yesterdays_forecast_is_enough() -> None:
    assert check_site.problems(GOOD, _at(24, 8)) == []


@pytest.mark.parametrize("data, day, expected", [
    (GOOD, 24, "newest forecast is for 2026-12-24, but there should be one for 2026-12-25"),
    (_changed(ok=False), 23, "reported an error"),
    (_changed(missing=["transformer"]), 23, "missing from the forecast for 2026-12-24: transformer"),
    (_changed(forecast=None), 23, "no forecast at all"),
], ids=["the job didn't run", "the job failed", "a model is missing", "no forecast"])
def test_each_problem_is_named(data: dict, day: int, expected: str) -> None:
    found = check_site.problems(data, _at(day, 10))
    assert len(found) == 1 and expected in found[0]


@pytest.mark.parametrize("page, data, fits", [
    (PAGE, GOOD, True),
    ("<title>WNY</title>", GOOD, False),
    (PAGE, _changed(format=4), False),
    (PAGE, {k: v for k, v in GOOD.items() if k != "format"}, False),
    ("<title>WNY</title>", {}, True),
], ids=["same", "page from before formats", "older page", "older data", "both from before formats"])
def test_the_page_has_to_match_its_data(page: str, data: dict, fits: bool) -> None:
    found = check_site.page_problems(page, data)
    assert found == [] if fits else "don't match" in found[0]


def test_the_page_in_this_repository_matches_the_daily_job() -> None:
    page = (config.ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert check_site.page_problems(page, {"format": dashboard_data.FORMAT}) == []


class _Quiet(SimpleHTTPRequestHandler):
    mcp_answer: dict | None = {"result": {"isError": False, "structuredContent": {"hours": [{"hour": 0}]}}}

    def log_message(self, *args) -> None:
        pass

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        if self.path != "/mcp" or self.mcp_answer is None:
            self.send_error(502)
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(self.mcp_answer).encode())


@pytest.fixture
def site(tmp_path: Path) -> Iterator[tuple[str, Path]]:
    """A local site whose data file is missing until a test writes it."""
    (tmp_path / "data").mkdir()
    (tmp_path / "index.html").write_text(PAGE)
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(_Quiet, directory=str(tmp_path)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", tmp_path / "data" / "comparison.json"
    server.shutdown()
    server.server_close()


def _run(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    monkeypatch.setattr(check_site, "WAIT", 0)
    monkeypatch.setattr("sys.argv", ["check_site", url])
    check_site.main()


def test_passes_on_a_healthy_site(site, monkeypatch, capsys) -> None:
    url, file = site
    file.write_text(json.dumps(_changed(day="2099-01-01")))
    _run(monkeypatch, url)
    assert "is up" in capsys.readouterr().out


@pytest.mark.parametrize("content, expected", [
    (None, "data file can't be loaded (HTTP Error 404"),
    ("<html>not data</html>", "isn't in the expected form"),
    ("[]", "isn't in the expected form"),
    (json.dumps(_changed(day="2020-01-01")), "newest forecast is for 2020-01-01"),
    (json.dumps(_changed(day="2099-01-01", format=4)), "don't match (page: 3, data: 4)"),
], ids=["no data file", "not JSON", "wrong shape", "stale", "old page"])
def test_fails_and_says_why(site, monkeypatch, capsys, tmp_path, content, expected) -> None:
    url, file = site
    if content is not None:
        file.write_text(content)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    with pytest.raises(SystemExit) as stopped:
        _run(monkeypatch, url)
    assert stopped.value.code == 1
    assert "::error title=Live site::" in capsys.readouterr().out
    assert expected in (tmp_path / "summary.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("answer, expected", [
    (None, "HTTP Error 502"),
    ({"result": {"isError": True, "content": [{"type": "text", "text": "no live results"}]}}, "no live results"),
    ({"error": {"code": -32600}}, "KeyError"),
], ids=["it is down", "it has no forecast", "it refuses"])
def test_notices_when_only_the_mcp_server_fails(site, monkeypatch, capsys, answer, expected) -> None:
    url, file = site
    file.write_text(json.dumps(_changed(day="2099-01-01")))
    monkeypatch.setattr(_Quiet, "mcp_answer", answer)
    with pytest.raises(SystemExit):
        _run(monkeypatch, url)
    told = capsys.readouterr().out
    assert "The page is fine, but the MCP server" in told and expected in told


def test_fails_when_the_server_is_off(site, monkeypatch, capsys) -> None:
    unused = ThreadingHTTPServer(("127.0.0.1", 0), _Quiet)
    port = unused.server_port
    unused.server_close()
    with pytest.raises(SystemExit):
        _run(monkeypatch, f"http://127.0.0.1:{port}")
    assert "page can't be loaded" in capsys.readouterr().out
