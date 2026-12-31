"""python -m wnyload.check_site [url]  -- is the live site up and current, with a fresh forecast from every model?

It also asks the public MCP server (wnyload/mcp_server.py) for that forecast.

GitHub runs this every day (.github/workflows/check-site.yml), an hour or so after the daily job.
It looks from the outside, as a visitor would, so it also notices when the home server is off or
its internet connection is down, which the server couldn't report itself. And it notices when the
page is older than the data it should show. If something is wrong it exits with status 1, and GitHub emails the owner of the repository that the check failed.

It uses only Python's standard library, so there is nothing to install.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.request
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from . import config

SITE = "https://wny-load.ericrouin.com"
DUE_HOUR = 10  # local time by which tomorrow's forecast should be up; the daily job starts at 9:30
TRIES, WAIT = 3, 60  # so that a hiccup of a minute or two raises no alarm


def problems(data: dict, now: datetime) -> list[str]:
    """What is wrong with the site's data file, in plain words. `now` is the time in Buffalo."""
    found = []
    due = now.date() + timedelta(days=now.hour >= DUE_HOUR)
    last_run = data.get("run_at") or "never"
    forecast = data.get("forecast")
    if forecast is None:
        found.append(f"The site has no forecast at all. The daily job last ran: {last_run}.")
    elif date.fromisoformat(forecast["day"]) < due:
        found.append(f"The newest forecast is for {forecast['day']}, but there should be one for {due}. "
                     f"The daily job last ran: {last_run}.")
    if not data.get("ok"):
        found.append(f"The daily job reported an error in its last run ({last_run}). "
                     "The reason is in reports/live/runs.csv on the server.")
    if forecast and forecast["missing"]:
        found.append(f"These models are missing from the forecast for {forecast['day']}: {', '.join(forecast['missing'])}.")
    return found


def page_problems(page: str, data: dict) -> list[str]:
    """The page says which data format it was built for, and has to match the data file."""
    found = re.search(r'<meta name="data-format" content="(\d+)"', page)
    built_for = int(found[1]) if found else None
    if built_for == data.get("format"):
        return []
    return [f"The page and its data don't match (page: {built_for or 'an older version'}, data: {data.get('format') or 'an older version'}). "
            "On the server, run: docker compose up -d --build web"]


def mcp_problems(site: str) -> list[str]:
    """The MCP server at /mcp has to answer with a forecast, as it would for an AI assistant."""
    question = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "get_forecast", "arguments": {}}}
    try:
        answer = json.loads(_get(site + "/mcp", question))["result"]
        if not answer.get("isError") and answer["structuredContent"]["hours"]:
            return []
        reason = answer["content"][0]["text"]
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        reason = f"{type(exc).__name__}: {exc}"
    return [f"The page is fine, but the MCP server at {site}/mcp doesn't answer ({reason}). "
            "On the server, run: docker compose up -d mcp"]


def _get(url: str, question: dict | None = None) -> bytes:
    """Load an address, or send it a question as JSON."""
    headers = {"User-Agent": "wny-load-site-check"}
    if question:
        headers |= {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    request = urllib.request.Request(url, json.dumps(question).encode() if question else None, headers)
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read()


def check(site: str) -> list[str]:
    """Problems found on the site right now; an empty list if all is well."""
    loaded = []
    for name, path in (("page", "/"), ("data file", "/data/comparison.json")):
        try:
            loaded.append(_get(site + path).decode("utf-8", errors="replace"))
        except OSError as exc:  # no connection, a timeout, or an error page
            return [f"The site's {name} can't be loaded ({exc}). The server, Docker or the tunnel may be down."]
    try:
        page, data = loaded[0], json.loads(loaded[1])
        found = page_problems(page, data) + problems(data, datetime.now(ZoneInfo(config.LOCAL_TZ)))
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        return [f"The site's data file isn't in the expected form ({type(exc).__name__}: {exc})."]
    return found or mcp_problems(site)


def main() -> None:
    site = (sys.argv[1] if len(sys.argv) > 1 else SITE).rstrip("/")
    for attempt in range(1, TRIES + 1):
        found = check(site)
        if not found:
            print(f"{site} is up, with a fresh forecast from every model, and the MCP server answers.")
            return
        print(f"Try {attempt} of {TRIES}: {' '.join(found)}", flush=True)
        if attempt < TRIES:
            time.sleep(WAIT)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):  # shown on the run's page on GitHub
        with open(summary, "a", encoding="utf-8") as f:
            f.write("## Something is wrong with the live site\n\n" + "".join(f"- {p}\n" for p in found))
    if os.environ.get("GITHUB_ACTIONS"):
        for p in found:
            print(f"::error title=Live site::{p}")
    sys.exit(1)


if __name__ == "__main__":
    main()
