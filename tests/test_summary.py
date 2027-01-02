"""Tests of the short daily text: what it says, the check of AI-written versions, and asking for one."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd
import pytest

from wnyload import ai_summary, config, dashboard_data, summary, summary_server


def _day(day: date, peak: float) -> pd.Series:
    """A day that peaks from 5 to 6 PM."""
    hours = pd.date_range(str(day), str(day + timedelta(days=1)), freq="h", inclusive="left", tz=config.LOCAL_TZ)
    return pd.Series([peak - 20 * abs(t.hour - 17) for t in hours], index=hours.tz_convert("UTC"), dtype=float)


def _facts(day: date = date(2026, 1, 16), peak: float = 2000, nyiso: float = 2010, usual: float = 1700, days: int = 20,
           high: float = 30, **more) -> dict:
    """`usual` is the actual peak on each of the days before."""
    load = pd.concat([_day(day - timedelta(days=n), usual) for n in range(days, 1, -1)])
    temperature = _day(day, 0) / 20 + high
    return summary.facts(day, _day(day, peak), temperature, _day(day, nyiso), load, **more)


FACTS = _facts(high_last_week_f=45.2, last_errors=(date(2026, 1, 14), 6.04, 2.96))


def test_facts_are_the_most_unusual_ones() -> None:
    assert (FACTS["day"], FACTS["peak_mw"], FACTS["peak_time"], FACTS["high_f"]) == ("Friday, January 16", 2000, "5 to 6 PM", 30)
    assert FACTS["notes"] == ["The peak is 300 MW higher than last Friday's actual peak of 1,700 MW",
                              "The high temperature is 15°F cooler than last Friday's"]
    assert FACTS["directions"] == [[300, "higher"], [15, "lower"]]


def test_an_ordinary_day_and_the_first_days() -> None:
    assert _facts(peak=1700, nyiso=1700)["notes"] == ["The peak is close to last Friday's actual peak of 1,700 MW"]
    assert _facts(peak=1800, nyiso=1800, days=8)["notes"] == ["The peak is 100 MW higher than last Friday's actual peak of 1,700 MW"]
    assert _facts(peak=1710, nyiso=1700)["notes"] == ["The peak is higher than on any of the last 14 finished days"]
    first = _facts(days=2, nyiso=float("nan"))  # one earlier day, and no NYISO forecast
    assert first["notes"] == []
    assert summary.problems(summary.by_code(first), first) == []


def test_the_day_a_forecast_is_made_is_not_used() -> None:
    day = date(2026, 1, 16)
    load = pd.concat([_day(day - timedelta(days=n), 1700) for n in range(20, 1, -1)])
    partly = _day(day - timedelta(days=1), 9000)
    plain, more = (summary.facts(day, _day(day, 2000), _day(day, 30), _day(day, 2000), x) for x in (load, pd.concat([load, partly])))
    assert plain == more


@pytest.mark.parametrize("day, name", [
    (date(2026, 12, 25), "Christmas Day"), (date(2026, 11, 27), "the day after Thanksgiving"),
    (date(2026, 4, 3), "Good Friday"), (date(2026, 12, 28), None), (date(2026, 7, 2), None)])
def test_holidays(day: date, name: str | None) -> None:
    x = _facts(day)
    assert x["holiday"] == name
    assert (f"is {name}." in summary.by_code(x)) == bool(name)


def test_the_codes_text_passes_its_own_check_on_every_past_day() -> None:
    f = pd.read_csv(config.REPORTS / "test_forecasts.csv", index_col="hour_utc")
    f.index = pd.to_datetime(f.index, utc=True)
    days = dict(list(f.groupby(f.index.tz_convert(config.LOCAL_TZ).date)))
    for day in sorted(days)[7::5]:  # every fifth, which covers the seasons and both clock changes' weeks
        d, last = days[day], days[day - timedelta(days=2)]
        errors = [((last[n] - last["actual"]).abs() / last["actual"]).mean() * 100 for n in ("average", "nyiso")]
        x = summary.facts(day, d["average"], d["forecast_temp_f"], d["nyiso"], f["actual"][f.index < d.index[0] - pd.Timedelta(hours=15)],
                          days[day - timedelta(days=7)]["temp_f"].max(), (day - timedelta(days=2), *errors))
        assert summary.problems(summary.by_code(x), x) == [], day


GOOD = ("Friday, January 16, should peak at 2,000 MW from 5 to 6 PM, 300 MW higher than last Friday's actual peak of 1,700 MW. "
        "The high of 30°F is 15°F cooler than a week earlier.")


@pytest.mark.parametrize("old, new, expected", [
    ("", "", None),
    ("’", "'", None),
    ("2,000", "2,001", "numbers not in the facts"),
    ("30°F", "-30°F", "numbers not in the facts"),
    ("300 MW higher", "300 MW lower", "direction may be wrong"),
    ("15°F cooler", "15°F warmer", "direction may be wrong"),
    ("5 to 6 PM", "5 to 6 AM", "peak time"),
    ("January 16", "January 17", "date missing"),
    ("last Friday's", "last Monday's", "days not in the facts"),
    ("Friday, January 16,", "Christmas Eve, Friday, January 16,", "holiday not in the facts"),
    ("Friday, January 16,", "Tomorrow, Friday, January 16,", "out of date"),
    ("The high", "Because of the cold, the high", "cause"),
    ("a week earlier.", "a week earlier, twice the usual drop.", "number in words"),
    ("The high", "**Cold** <b>high</b>", "formatting"),
    ("The high", "word " * 60 + "The high", "length"),
])
def test_wrong_texts_are_caught(old: str, new: str, expected: str | None) -> None:
    found = summary.problems(GOOD.replace(old, new) if old else GOOD, FACTS)
    assert found == [] if expected is None else any(expected in p for p in found), found


def test_a_holiday_the_day_before_is_caught() -> None:
    """The model once called July 3 Independence Day."""
    x = _facts(date(2025, 7, 3))
    good = summary.by_code(x)
    assert summary.problems(good, x) == []
    assert "holiday not in the facts: Independence Day" in summary.problems(good.replace("Thursday", "Independence Day, Thursday", 1), x)


def test_whose_error_is_whose() -> None:
    x = _facts(peak=1710, nyiso=1700, last_errors=(date(2026, 1, 14), 9.04, 2.96))
    good = summary.by_code(x)
    assert "our forecast was off by 9.0% on average and NYISO's by 3.0%" in good
    assert summary.problems(good, x) == []
    swapped = good.replace("9.0%", "@").replace("3.0%", "9.0%").replace("@", "3.0%")
    assert "unclear whose error is whose" in summary.problems(swapped, x)
    assert summary.problems(good.replace("our forecast was", "Our forecast was"), x) == []


class _PC(BaseHTTPRequestHandler):
    answers: list = []  # a text, or a reason not to write one
    asked: list = []

    def do_POST(self) -> None:
        self.asked.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        status, text = self.answers.pop(0)
        self.send_response(status)
        self.end_headers()
        self.wfile.write(json.dumps({"text": text}).encode() if status == 200 else text.encode())

    def log_message(self, *args) -> None:
        pass


@pytest.fixture
def pc() -> Iterator[str]:
    _PC.answers, _PC.asked = [], []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _PC)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def live(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A site with a code-written summary of tomorrow, January 16."""
    monkeypatch.setattr(config, "local_today", lambda: date(2026, 1, 15))
    ai_summary.start(FACTS, tmp_path)
    dashboard_data.write({"forecast": {"day": FACTS["date"], "summary": ai_summary.for_page(FACTS["date"], tmp_path)}}, tmp_path / "public")
    return tmp_path


def _shown(live: Path) -> dict:
    return json.loads((live / "public" / "comparison.json").read_text(encoding="utf-8"))["forecast"]["summary"]


CODE = {"by": "code", "text": summary.by_code(FACTS)}


def test_ai_text_replaces_the_codes_after_a_wrong_one(live: Path, pc: str) -> None:
    assert _shown(live) == CODE
    _PC.answers = [(200, GOOD.replace("2,000", "2,100")), (200, GOOD)]
    assert ai_summary.update(pc, live).startswith("AI summary added")
    assert _shown(live) == {"by": "ai", "text": GOOD}
    assert [a["seed"] for a in _PC.asked] == [1, 2]  # not the same answer again
    log = [json.loads(line) for line in (live / ai_summary.LOG).read_text(encoding="utf-8").splitlines()]
    assert [bool(entry["problems"]) for entry in log] == [True, False]

    # Once it's there, it isn't asked for again, and a second run of the daily job keeps it
    assert "already written by AI" in ai_summary.update(pc, live)
    ai_summary.start(FACTS, live)
    assert ai_summary.for_page(FACTS["date"], live)["by"] == "ai"
    ai_summary.start(FACTS | {"peak_mw": 1999}, live)  # unless the forecast changed
    assert ai_summary.for_page(FACTS["date"], live)["by"] == "code"


def test_the_codes_text_stays_if_the_pc_is_busy_or_off(live: Path, pc: str) -> None:
    _PC.answers = [(503, "the graphics card is in use")]
    assert "the graphics card is in use" in ai_summary.update(pc, live)
    assert "is off" in ai_summary.update("http://127.0.0.1:1", live)
    assert "No computer is set" in ai_summary.update("", live)
    assert _shown(live) == CODE

    _PC.answers = [(200, GOOD)]  # it comes on later
    ai_summary.update(pc, live)
    assert _shown(live)["by"] == "ai"


def test_it_gives_up_after_three_wrong_texts(live: Path, pc: str) -> None:
    _PC.answers = [(200, "Buy a generator!")] * 9
    assert "wrong 3 times" in ai_summary.update(pc, live)
    assert "wrong 3 times" in ai_summary.update(pc, live)
    assert len(_PC.asked) == 3
    assert _shown(live) == CODE


def test_nothing_is_written_about_a_day_that_has_begun(live: Path, pc: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "local_today", lambda: date(2026, 1, 16))
    assert "no forecast for tomorrow" in ai_summary.update(pc, live)
    assert _PC.asked == []


@pytest.fixture
def helper(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """The program on the computer with the graphics card, with a stand-in for Ollama."""
    monkeypatch.setattr(summary_server, "_ollama", lambda path, body=None, timeout=0:
                        {"models": []} if path == "/api/ps" else {"message": {"content": f"Seed {body['options']['seed']}"}})
    monkeypatch.setattr(summary_server, "card_free_gb", lambda: 17.0)
    monkeypatch.setattr(summary_server, "windows_free_gb", lambda: 40.0)
    server = ThreadingHTTPServer(("127.0.0.1", 0), summary_server.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_the_helper_writes_only_when_it_may(helper: str, monkeypatch: pytest.MonkeyPatch) -> None:
    assert ai_summary._ask(helper, "Write.", 7) == "Seed 7"

    def refusal(prompt: str = "Write.") -> tuple[int, str]:
        with pytest.raises(ai_summary.urllib.error.HTTPError) as refused:
            ai_summary._ask(helper, prompt, 1)
        return refused.value.code, refused.value.read().decode()

    assert refusal("x" * 9000)[0] == 413
    monkeypatch.setattr(summary_server, "card_free_gb", lambda: 6.0)  # a game is running
    assert refusal() == (503, "the graphics card is in use (6.0 GB of its memory is free, and the model needs 15.5)")
    monkeypatch.setattr(summary_server.Handler, "allowed", {"192.168.1.5"})
    assert refusal()[0] == 403


class _Ollama:
    """Stands in for the program: whether it runs, and which models it has loaded."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, running: bool) -> None:
        self.running, self.models, self.log = running, [], []
        monkeypatch.setattr(summary_server, "_ollama", self.answer)
        monkeypatch.setattr(summary_server.subprocess, "Popen", self.start)
        monkeypatch.setattr(summary_server.subprocess, "run", self.stop)
        monkeypatch.setattr(summary_server.subprocess, "CREATE_NO_WINDOW", 0, raising=False)  # Windows only
        monkeypatch.setattr(summary_server.shutil, "which", lambda name: name)
        monkeypatch.setattr(summary_server, "card_free_gb", lambda: 17.0)
        monkeypatch.setattr(summary_server, "windows_free_gb", lambda: 40.0)
        monkeypatch.setattr(summary_server, "_started", None)
        monkeypatch.setattr(summary_server, "_closing", None)
        monkeypatch.setattr(summary_server, "CLOSE_SECONDS", 3600)  # the tests close it themselves

    def answer(self, path: str, body: dict | None = None, timeout: float = 0) -> dict:
        if not self.running:
            raise ConnectionRefusedError
        return {"models": [{"name": m} for m in self.models], "message": {"content": "A text"}}

    def start(self, command: list[str], **more) -> "_Ollama":
        assert command[1:] == ["serve"] and more["env"]["OLLAMA_HOST"].startswith("127.0.0.1")
        self.running, self.pid = True, 1234
        self.log.append("started")
        return self

    def stop(self, command: list[str], **more) -> None:
        assert command[0] == "taskkill" and command[-1] == "1234"
        self.running = False
        self.log.append("closed")

    def poll(self) -> int | None:
        return None if self.running else 0


def test_the_helper_starts_ollama_and_closes_it_when_unused(monkeypatch: pytest.MonkeyPatch) -> None:
    ollama = _Ollama(monkeypatch, running=False)
    assert summary_server.write("Write.", 1) == summary_server.write("Write.", 2) == "A text"
    assert ollama.log == ["started"]
    ollama.models = ["somebody-elses-chat"]
    summary_server._close_if_unused()
    assert ollama.running
    ollama.models = []
    summary_server._close_if_unused()
    assert ollama.log == ["started", "closed"]
    assert summary_server.write("Write.", 3) == "A text"  # and it can start again
    summary_server._closing.cancel()


def test_the_helper_leaves_ollama_as_it_was(monkeypatch: pytest.MonkeyPatch) -> None:
    ollama = _Ollama(monkeypatch, running=True)  # opened by the user
    summary_server.write("Write.", 1)
    assert summary_server._closing is None
    summary_server._close_if_unused()
    assert ollama.running and ollama.log == []
    ollama.running = False
    monkeypatch.setattr(summary_server, "card_free_gb", lambda: 6.0)  # a game is running
    with pytest.raises(summary_server.Busy, match="graphics card is in use"):
        summary_server.write("Write.", 1)
    assert ollama.log == []


class _Card:
    """Stands in for the graphics card and the programs on it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, free: float, *programs: tuple[str, float]) -> None:
        self.free, self.closed = free, []
        self.programs = [{"name": name, "pid": n, "gb": gb} for n, (name, gb) in enumerate(programs)]
        monkeypatch.setattr(summary_server, "card_free_gb", lambda: self.free)
        monkeypatch.setattr(summary_server, "windows_free_gb", lambda: 40.0)
        monkeypatch.setattr(summary_server, "_programs", lambda: self.programs)
        monkeypatch.setattr(summary_server.subprocess, "run", self.stop)
        monkeypatch.setattr(summary_server.subprocess, "CREATE_NO_WINDOW", 0, raising=False)  # Windows only
        monkeypatch.setattr(summary_server, "SETTLE_SECONDS", 0)
        monkeypatch.setattr(summary_server, "may_close", ["overlay", "Chat", "Editor"])

    def stop(self, command: list[str], **more) -> None:
        assert command[:2] == ["taskkill", "/F"] and set(command[2::2]) == {"/PID"}
        for pid in map(int, command[3::2]):
            self.closed.append(self.programs[pid]["name"])
            self.free += self.programs[pid]["gb"]


APPS = [("Game", 1.0), ("Editor", 0.3), ("OverlayHelper", 0.0), ("Overlay", 0.5), ("Chat", 0.6)]


@pytest.mark.parametrize("free, closed", [
    (15.4, ["OverlayHelper", "Overlay"]),  # the first is enough
    (14.6, ["OverlayHelper", "Overlay", "Chat"]),
    (14.2, ["OverlayHelper", "Overlay", "Chat", "Editor"]),
    (14.0, []),  # all of them wouldn't be enough
])
def test_the_helper_closes_no_more_apps_than_it_needs(monkeypatch: pytest.MonkeyPatch, free: float, closed: list[str]) -> None:
    card = _Card(monkeypatch, free, *APPS)
    room = summary_server._make_room(free)
    assert card.closed == closed
    assert (room >= summary_server.CARD_GB) == bool(closed)


def test_the_helper_leaves_other_apps_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    card = _Card(monkeypatch, 15.0, ("Other", 2.0), ("Overlay", 0.0), ("Chat", 0.6))
    summary_server._make_room(15.0)
    assert card.closed == ["Chat"]  # the other isn't on the list, and the overlay isn't on the card
    card = _Card(monkeypatch, 15.0, *APPS)
    monkeypatch.setattr(summary_server, "windows_free_gb", lambda: 10.0)  # the model couldn't load anyway
    summary_server._make_room(15.0)
    monkeypatch.setattr(summary_server, "windows_free_gb", lambda: 40.0)
    monkeypatch.setattr(summary_server, "may_close", [])  # as it is without --close
    summary_server._make_room(15.0)
    assert card.closed == []


def test_an_empty_app_name_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["summary_server", "--close", " "])
    with pytest.raises(SystemExit):
        summary_server.main()
    assert summary_server.may_close == []


def test_the_helper_says_so_if_ollama_doesnt_start(monkeypatch: pytest.MonkeyPatch) -> None:
    ollama = _Ollama(monkeypatch, running=False)
    monkeypatch.setattr(ollama, "start", None)
    monkeypatch.setattr(summary_server.subprocess, "Popen", lambda *a, **k: ollama)  # it stops at once
    with pytest.raises(summary_server.Busy, match="didn't start"):
        summary_server.write("Write.", 1)
    assert summary_server._started is None
