"""python -m wnyload.ai_summary  -- replace the website's code-written summary with an AI-written one, if possible.

The daily job always writes a summary with code first, so the page never waits for this. Then it
runs this once, and the server's scheduler runs it again every half hour until the evening:
  1. If there is no newer forecast to write about, or its summary is already written by AI, it stops.
  2. It asks the computer in the environment variable SUMMARY_PC (such as http://192.168.1.20:8765,
     where wnyload.summary_server runs a language model) for a text. That computer may be off, or
     busy with a game: then the code's text stays for now.
  3. Code compares the text with the facts (wnyload/summary.py). It has TRIES chances to be right.
     After that, the code's text stays for good.

Every answer, shown or not, is kept in reports/live/ai_summaries.jsonl.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from . import config, dashboard_data, summary

LIVE = config.REPORTS / "live"
SAVED, LOG = "summary.json", "ai_summaries.jsonl"
TRIES = 3
SECONDS = 240  # to load the model, which takes about 40, and write


def _read(folder: Path) -> dict | None:
    path = folder / SAVED
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _write(saved: dict, folder: Path) -> None:
    tmp = folder / f"{SAVED}.tmp"
    tmp.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, folder / SAVED)


def start(facts: dict, folder: Path = LIVE) -> None:
    """Save the code's summary, unless one of the very same facts is there already."""
    old = _read(folder)
    if not old or old["facts"] != facts:
        _write({"by": "code", "text": summary.by_code(facts), "rejected": 0, "facts": facts}, folder)


def for_page(day: str, folder: Path = LIVE) -> dict | None:
    """What the website shows about a day, if there is a summary of it."""
    saved = _read(folder)
    return {"by": saved["by"], "text": saved["text"]} if saved and saved["facts"]["date"] == day else None


def _ask(pc: str, prompt: str, seed: int) -> str:
    body = json.dumps({"prompt": prompt, "seed": seed}).encode()
    request = urllib.request.Request(pc.rstrip("/") + "/write", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=SECONDS) as answer:
        return json.load(answer)["text"].strip()


def update(pc: str | None, folder: Path = LIVE) -> str:
    """Try to get an AI-written summary onto the page. Returns what happened, in a sentence."""
    if not pc:
        return "No computer is set to write AI summaries (SUMMARY_PC)."
    saved = _read(folder)
    if not saved or saved["facts"]["date"] <= str(config.local_today()):
        return "There is no forecast for tomorrow to write about."
    if saved["by"] == "ai":
        return "The summary is already written by AI."
    facts = saved["facts"]
    while saved["rejected"] < TRIES:
        started = time.perf_counter()
        try:
            text = _ask(pc, summary.prompt(facts), seed=saved["rejected"] + 1)
        except urllib.error.HTTPError as exc:  # it is on, but can't write now, and says why
            return f"No AI summary for now: {exc.read(300).decode('utf-8', 'replace') or exc}"
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            return f"No AI summary for now: the computer that writes it is off or didn't answer properly ({exc})."
        found = summary.problems(text, facts)
        with (folder / LOG).open("a", encoding="utf-8") as log:
            log.write(json.dumps({"at": f"{datetime.now(ZoneInfo(config.LOCAL_TZ)):%Y-%m-%d %H:%M:%S}", "day": facts["date"],
                                  "seconds": round(time.perf_counter() - started, 1), "problems": found, "text": text},
                                 ensure_ascii=False) + "\n")
        now = _read(folder)
        if not now or now["facts"] != facts:  # the daily job ran again meanwhile
            return "The forecast changed while the text was being written, so it wasn't used."
        if found:
            saved["rejected"] += 1
            _write(saved, folder)
            continue
        _write(saved | {"by": "ai", "text": text}, folder)
        _show(facts["date"], folder)
        return f"AI summary added: {text}"
    return f"The AI's text was wrong {TRIES} times, so the code's stays."


def _show(day: str, folder: Path) -> None:
    """Put the saved summary in the file that the website reads."""
    public = folder / "public"
    data = json.loads((public / "comparison.json").read_text(encoding="utf-8"))
    if data["forecast"] and data["forecast"]["day"] == day:
        data["forecast"]["summary"] = for_page(day, folder)
        dashboard_data.write(data, public)


if __name__ == "__main__":
    print(update(os.environ.get("SUMMARY_PC")))
