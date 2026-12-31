"""End-to-end Playwright browser tests for the website.

They make up a few days of forecasts whose errors are known exactly, score them and write
comparison.json with the daily job's own code, build the page, and check it in headless Chromium.
"""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pandas as pd
import pytest

playwright_sync = pytest.importorskip("playwright.sync_api")
sync_playwright, expect = playwright_sync.sync_playwright, playwright_sync.expect

from wnyload import check_site, config, dashboard_data, lineup, live_db  # noqa: E402

WEB = Path(__file__).resolve().parent.parent / "web"
NOW = "2026-12-23T15:00:00Z"  # what the browser thinks the time is
FIRST_DAY, SCORED_DAYS, TOMORROW = "2026-12-19", ["2026-12-20", "2026-12-21", "2026-12-22"], "2026-12-24"

# How far each made-up forecast is from the actual load in every hour. The average of Chronos-2
# and the transformer is then 1% too low.
MISS = {"chronos": -0.04, "transformer": 0.02, "lightgbm": -0.025, "xgboost": 0.03, "neural": 0.05, "forest": 0.06, "linear": 0.07}
NYISO_MISS = 0.045
LIVE_ORDER = ["Chronos-2 + transformer", "Transformer", "LightGBM", "XGBoost", "Chronos-2", "NYISO",
              "Neural network", "Random forest", "Linear regression"]
NAMES = {"average": "Chronos-2 + transformer", "nyiso": "NYISO", "chronos": "Chronos-2",
         "transformer": "Transformer", "lightgbm": "LightGBM",
         "xgboost": "XGBoost", "neural": "Neural network", "forest": "Random forest", "linear": "Linear regression"}


def _load(day: str) -> pd.Series:
    """A simple day: 1,400 MW at midnight, rising to 1,740 MW at 5 PM."""
    hours = pd.date_range(day, periods=24, freq="h", tz=config.LOCAL_TZ).tz_convert("UTC")
    return pd.Series([1740 - 20 * abs(h - 17) for h in range(24)], index=hours, dtype=float)


def _save_forecast(folder: Path, day: str, models: tuple[str, ...]) -> None:
    load = _load(day)
    f = pd.DataFrame({f"{m}_mw": load * (1 + MISS[m]) for m in models})
    headline = [m for m in lineup.IN_AVERAGE if m in models] or models
    f["forecast_mw"] = f[[f"{m}_mw" for m in headline]].mean(axis=1)
    f["low_mw"], f["high_mw"] = f["forecast_mw"] - 50, f["forecast_mw"] + 50
    f["nyiso_forecast_mw"] = load * (1 + NYISO_MISS)
    f["temperature_f"] = [30 + h for h in range(24)]
    f.rename_axis("hour_utc").to_csv(folder / f"forecast_{day}.csv")


def _comparison(folder: Path) -> dict:
    _save_forecast(folder, FIRST_DAY, ("lightgbm",))  # at first, LightGBM was the only model
    for day in [*SCORED_DAYS, TOMORROW]:
        _save_forecast(folder, day, lineup.MODELS)
    load = pd.concat([_load(day) for day in [FIRST_DAY, *SCORED_DAYS]])
    with pytest.MonkeyPatch.context() as m:
        m.setattr(config, "LIVE_SINCE", FIRST_DAY)
        db = live_db.update(folder, load, pd.Series(dtype=float), folder / "live.db")
    with closing(db):
        return dashboard_data.build(live_db.read_days(db), live_db.read_scores(db), run_at="2026-12-23 09:31:03 EST", ok=True)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> dict:
    return _comparison(tmp_path_factory.mktemp("forecasts"))


@pytest.fixture(scope="module")
def live_server(tmp_path_factory: pytest.TempPathFactory, data: dict) -> Iterator[str]:
    npm = shutil.which("npm")
    if not npm or not (WEB / "node_modules").exists():
        pytest.fail("The page can't be built. Install Node, then run `npm ci` in web/.")
    site = tmp_path_factory.mktemp("site")
    built = subprocess.run([npm, "run", "build", "--", "--outDir", str(site), "--emptyOutDir"],
                           cwd=WEB, capture_output=True, text=True, encoding="utf-8")
    assert built.returncode == 0, built.stdout + built.stderr
    dashboard_data.write(data, site / "data")

    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1", "--directory", str(site)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.time() + 15.0
        while True:
            try:
                urllib.request.urlopen(base_url, timeout=1).close()
                break
            except OSError:
                if time.time() > deadline:
                    raise RuntimeError("Test server failed to start within 15s") from None
                time.sleep(0.1)
        yield base_url
    finally:
        proc.terminate()
        proc.wait(timeout=5)


@pytest.fixture(scope="module")
def browser() -> Iterator:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        yield browser
        browser.close()


@pytest.fixture
def page(browser) -> Iterator:
    """A new page, which fails its test if the site's code raises an error."""
    page = browser.new_page(viewport={"width": 1366, "height": 900})
    page.clock.set_fixed_time(NOW)
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    yield page
    page.close()
    assert not errors


def _open_with(page, url: str, data: dict) -> None:
    """Open the site with other data than the server has."""
    page.unroute_all()
    page.route("**/data/comparison.json", lambda route: route.fulfill(json=data))
    page.goto(url)


def _section(page, title: str):
    return page.locator("section").filter(has=page.get_by_role("heading", name=title, exact=True))


def _tab(place, model: str):
    """A model's tab on top of a graph."""
    return place.locator(".tabs button").filter(has=place.page.get_by_text(NAMES[model], exact=True))


def test_scoreboard_ranks_by_past_and_live(live_server: str, page, data: dict) -> None:
    page.goto(live_server)
    board = _section(page, "Scoreboard")
    names, rows = board.locator("tbody th"), board.locator("tbody tr")

    # 1. Starts in order of past error, with the no-model baseline last
    past = data["past_data"]["error_pct"]
    order = sorted(NAMES, key=lambda i: past[i])
    expect(names).to_contain_text([*(NAMES[i] for i in order), "Same hour last week"])
    expect(rows).to_contain_text([f"{past[i]:.2f}%" for i in [*order, "last_week"]])
    expect(board).to_contain_text("from a test on past data, not from live forecasts")

    # 2. Ranking by live results reorders it by the errors made up above
    board.get_by_role("button", name="Rank by live results").click()
    expect(board).not_to_contain_text("not from live forecasts")
    expect(names).to_contain_text([*LIVE_ORDER, "Same hour last week"])
    expect(rows.nth(0)).to_contain_text("1.00%")
    expect(rows.nth(5)).to_contain_text("4.50%")

    # 3. Only days when every model ran count, and the day before that is reported apart
    expect(board.get_by_role("columnheader", name="Live")).to_contain_text("3 days")
    expect(board).to_contain_text("On the day before all seven ran together, LightGBM was off by 2.50% and NYISO by 4.50%")


def test_forecast_numbers(live_server: str, page) -> None:
    page.goto(live_server)

    # 1. Tomorrow's headline numbers
    forecast = _section(page, "Tomorrow’s forecast")
    expect(forecast.locator(".title p")).to_have_text("Thursday, December 24")
    expect(forecast.locator(".summary")).to_have_text(
        "Demand should peak at 1,723 MW in the hour starting at 5 PM. NYISO expects a peak of 1,818 MW in the same "
        "hour. Buffalo’s forecast is 30 to 53°F.")
    expect(_tab(forecast, "transformer")).to_contain_text("1,775 MW")

    # 2. The table under the chart has the same numbers, hour by hour
    forecast.get_by_text("Show as a table").click()
    expect(forecast.locator("tbody tr")).to_have_count(24)
    expect(forecast.locator("tbody tr").nth(17).locator("th, td")).to_have_text(
        ["5 PM", "1,723 MW", "1,818 MW", "1,673–1,773 MW", "47°F"])

    # 3. Pointing at the chart reads out that hour
    forecast.locator(".plot").hover()
    expect(forecast.locator(".tooltip")).to_contain_text("Chronos-2 + transformer")
    expect(forecast.locator(".tooltip")).to_contain_text("likely range")

    expect(page.locator("footer")).to_contain_text("Last updated December 23 at 9:31 AM EST.")
    expect(page.get_by_role("link", name="My portfolio")).to_have_attribute("href", "https://ericrouin.com")


def test_skyline_is_the_forecast(live_server: str, page, data: dict) -> None:
    page.goto(live_server)
    skyline, best = page.locator(".skyline"), min((i for i in NAMES if i != "nyiso"), key=lambda i: data["past_data"]["error_pct"][i])

    # 1. A building for each hour, and the tower stands at the peak
    expect(skyline.locator(".building, .tower")).to_have_count(24)
    expect(skyline.locator(".tower-hour")).to_have_text("5 PM")
    peak = max(h["forecast_mw"][best] for h in data["forecast"]["hours"])
    expect(skyline.locator(".skyline-peak")).to_have_text(f"{peak:,}\u00a0MW")

    # 2. It follows the forecast: here the day is moved so that it peaks at 8 AM
    moved = json.loads(json.dumps(data))
    hours = moved["forecast"]["hours"]
    for hour, source in zip(hours, data["forecast"]["hours"][9:] + data["forecast"]["hours"][:9], strict=True):
        hour["forecast_mw"] = source["forecast_mw"]
    _open_with(page, live_server, moved)
    expect(skyline.locator(".tower-hour")).to_have_text("8 AM")
    roofs = skyline.locator(".building, .tower").evaluate_all("shapes => shapes.map((s) => s.getBBox().y)")
    assert roofs.index(min(roofs)) == 8


def test_summary_says_who_wrote_it(live_server: str, page, data: dict) -> None:
    text = "Christmas Eve should peak at 1,723 MW from 5 to 6 PM, with a high of 53°F."
    for by, label in (("ai", "Written by AI (Qwen, running on my own graphics card) and checked by code."),
                      ("code", "Written by code.")):
        written = {**data, "forecast": {**data["forecast"], "summary": {"by": by, "text": text}}}
        _open_with(page, live_server, written)
        expect(_section(page, "Tomorrow’s forecast").locator(".summary p")).to_have_text([text, label])


def test_history_shows_live_forecasts_and_actual_load(live_server: str, page, data: dict) -> None:
    page.goto(live_server)
    past = _section(page, "Past forecasts and actual demand")
    dates, lines, rows = past.locator(".title p"), past.locator(".recharts-line"), past.locator("tbody tr")

    # 1. Opens with a week, or as much of one as there is, and the actual load beside the two forecasts
    expect(dates).to_have_text("Dec 19 to Dec 22")
    expect(past.locator(".keys")).to_contain_text("Actual")
    expect(lines).to_have_count(3)
    past.get_by_text("Show as a table").click()
    expect(rows).to_have_count(4 * 24)

    # 2. The average hadn't started on the first day, so its line and its range begin on the second
    expect(rows.nth(17).locator("th, td")).to_have_text(["Sat, Dec 19, 5 PM", "1,740 MW", "–", "1,818 MW", "–", "47°F"])
    expect(rows.nth(41).locator("th, td")).to_have_text(
        ["Sun, Dec 20, 5 PM", "1,740 MW", "1,723 MW", "1,818 MW", "1,673–1,773 MW", "47°F"])
    expect(past).to_contain_text("Of the forecasts made on every day shown, the closest was LightGBM, off by 2.50%")

    # 3. One day at a time, going back to the first
    past.get_by_role("button", name="1 day").click()
    expect(dates).to_have_text("Tuesday, December 22")
    expect(past).to_contain_text("The closest that day was the average of Chronos-2 and the transformer, off by 1.00%")
    expect(_tab(past, "nyiso")).to_contain_text("4.50%")
    expect(rows).to_have_count(24)
    earlier, later = past.get_by_role("button", name="Earlier"), past.get_by_role("button", name="Later")
    expect(later).to_be_disabled()
    for _ in range(3):
        earlier.click()
    expect(dates).to_have_text("Saturday, December 19")
    expect(earlier).to_be_disabled()
    expect(past).to_contain_text("The average of Chronos-2 and the transformer made no live forecast for this day.")

    # 4. A day with no forecast, such as when the server was off, leaves a gap instead of a made-up line
    gap = {**data, "history": [d for d in data["history"] if d["day"] != "2026-12-21"],
           "scores": [s for s in data["scores"] if s["day"] != "2026-12-21"]}
    _open_with(page, live_server, gap)
    past.get_by_text("Show as a table").click()
    expect(rows).to_have_count(4 * 24)
    expect(rows.nth(65).locator("td").first).to_have_text("–")
    past.get_by_role("button", name="1 day").click()
    earlier.click()
    expect(past).to_contain_text("No finished forecasts to show here.")


def test_tabs_turn_models_on_and_off(live_server: str, page, data: dict) -> None:
    page.goto(live_server)
    charts = page.locator(".chart")
    expect(charts).to_have_count(4)  # tomorrow, the history, by month, live results
    first = charts.first
    on, lines = first.locator(".tabs button[aria-pressed=true] > span"), first.locator(".recharts-line")

    # 1. Only the most accurate forecast on past data and NYISO are on at first
    past = data["past_data"]["error_pct"]
    best = min((i for i in NAMES if i != "nyiso"), key=lambda i: past[i])
    expect(first.locator(".tabs button")).to_have_count(len(NAMES))
    expect(on).to_have_text([NAMES[best], "NYISO"])
    expect(lines).to_have_count(2)

    # 2. A tab adds its line to its own graph only, and takes it away again
    _tab(first, "xgboost").click()
    expect(lines).to_have_count(3)
    for i in range(1, 4):
        expect(_tab(charts.nth(i), "xgboost")).to_have_attribute("aria-pressed", "false")
    _tab(first, "xgboost").click()
    expect(on).to_have_text([NAMES[best], "NYISO"])

    # 3. Every model fits on one graph, and the scale doesn't move
    scale = first.locator(".recharts-yAxis-tick-labels").text_content()
    for model in NAMES:
        if model not in (best, "nyiso"):
            _tab(first, model).click()
    expect(on).to_have_text(list(NAMES.values()))
    expect(lines).to_have_count(len(NAMES))
    assert first.locator(".recharts-yAxis-tick-labels").text_content() == scale

    # 4. The likely range belongs to the average, so it goes when the average does
    expect(first.locator(".keys")).to_contain_text("Likely range")
    _tab(first, "average").click()
    expect(first.locator(".keys")).not_to_contain_text("Likely range")

    # 5. Reset turns off every line on its own graph. The history keeps the actual load.
    for i, (before, after) in enumerate(((8, 0), (3, 1), (2, 0), (2, 0))):
        chart = charts.nth(i)
        expect(chart.locator(".recharts-line")).to_have_count(before)
        scale = chart.locator(".recharts-yAxis-tick-labels").text_content()
        chart.get_by_role("button", name="Reset").click()
        expect(chart.get_by_text("No models are on.")).to_have_count(0 if after else 1)
        expect(chart.locator(".recharts-yAxis-tick-labels")).to_have_text(scale)
        expect(chart.locator(".tabs button[aria-pressed=true]")).to_have_count(0)
        expect(chart.locator(".recharts-line")).to_have_count(after)
        expect(chart.get_by_role("button", name="Reset")).to_be_disabled()

    # 6. A tab still turns its line back on
    _tab(first, best).click()
    expect(on).to_have_text([NAMES[best]])
    expect(lines).to_have_count(1)


def test_past_data_views(live_server: str, page, data: dict) -> None:
    page.goto(live_server)
    strengths = _section(page, "When each model does well")
    expect(strengths).to_contain_text("from a test on past data, not from live forecasts")

    # 1. By month, then by hour, as charts with a table
    for view, rows in (("By month", len(data["past_data"]["by_month"])), ("By hour of day", 24)):
        strengths.get_by_role("button", name=view).click()
        expect(strengths.locator(".plot svg").first).to_be_visible()
        if not strengths.locator("details[open]").count():
            strengths.get_by_text("Show as a table").click()
        expect(strengths.locator("tbody tr")).to_have_count(rows)

    # 2. By season and by temperature, as tables with the lowest error in each column in bold
    for view, key in (("By season", "by_season"), ("By temperature", "by_temperature")):
        strengths.get_by_role("button", name=view).click()
        groups = data["past_data"][key]
        expect(strengths.locator("thead th")).to_contain_text(["Forecast", *(g["name"] for g in groups)])
        best = strengths.locator("td.best")
        expect(best).to_have_count(len(groups))
        lowest = sorted(f"{min(g['error_pct'][i] for i in NAMES):.2f}%" for g in groups)
        assert sorted(best.all_inner_texts()) == lowest


def test_notices_when_something_is_wrong(live_server: str, page, data: dict) -> None:
    # 1. No data file: the page says so and still explains the models
    page.route("**/data/comparison.json", lambda route: route.fulfill(status=404))
    page.goto(live_server)
    expect(page.get_by_role("alert")).to_contain_text("The forecasts couldn’t be loaded")
    expect(page.get_by_role("heading", name="The seven models")).to_be_visible()

    # 2. A model that didn't run, and a daily job that hit a problem
    broken = json.loads(json.dumps(data))
    broken["ok"] = False
    broken["forecast"]["missing"] = ["transformer"]
    for hour in broken["forecast"]["hours"]:
        del hour["forecast_mw"]["transformer"], hour["forecast_mw"]["average"]
    _open_with(page, live_server, broken)
    notices = _section(page, "Tomorrow’s forecast").locator(".notice")
    expect(notices).to_contain_text(["The latest update hit a problem", "The transformer couldn’t run this time"])
    tomorrow = page.locator(".chart").first
    expect(_tab(tomorrow, "transformer")).to_be_disabled()
    expect(_tab(tomorrow, "chronos")).to_have_attribute("aria-pressed", "true")  # the best of those that ran

    # 3. The first day, before anything can be scored
    first = {**data, "history": [], "scores": [], "live": {"all_models": None, "before": None}}
    _open_with(page, live_server, first)
    expect(_section(page, "Scoreboard").get_by_text("Not yet", exact=True)).to_have_count(len(NAMES))
    expect(_section(page, "Past forecasts and actual demand")).to_contain_text("Nothing to show yet.")

    # 4. Days without a new forecast
    page.clock.set_fixed_time("2026-12-27T15:00:00Z")
    _open_with(page, live_server, data)
    expect(_section(page, "Latest forecast").locator(".notice")).to_contain_text("There’s no newer forecast yet.")


def test_light_by_day_and_dark_by_night(live_server: str, browser) -> None:
    dark, light = "rgb(42, 26, 38)", "rgb(255, 255, 255)"

    def visit(time_utc: str, zone: str = "America/New_York"):
        context = browser.new_context(timezone_id=zone)
        page = context.new_page()
        page.clock.set_fixed_time(time_utc)
        page.goto(live_server)
        return page

    # 1. Light from 7 AM until 6 PM on the visitor's own clock, wherever they are
    for time_utc, zone, color in (
        ("2026-12-23T11:59:00Z", "America/New_York", dark),  # 6:59 AM
        ("2026-12-23T12:00:00Z", "America/New_York", light),  # 7 AM
        ("2026-12-23T22:59:00Z", "America/New_York", light),  # 5:59 PM
        ("2026-12-23T23:00:00Z", "America/New_York", dark),  # 6 PM
        ("2026-12-23T23:00:00Z", "America/Los_Angeles", light),  # 3 PM at the same moment
    ):
        page = visit(time_utc, zone)
        expect(page.locator("body")).to_have_css("background-color", color)
        page.context.close()

    # 2. The button switches modes, but only for this visit
    for time_utc, button, chosen, usual in (
        ("2026-12-23T15:00:00Z", "Dark mode", dark, light),  # by day
        ("2026-12-24T02:00:00Z", "Light mode", light, dark),  # by night
    ):
        page = visit(time_utc)
        page.get_by_role("button", name=button).click()
        expect(page.locator("body")).to_have_css("background-color", chosen)
        page.reload()
        expect(page.locator("body")).to_have_css("background-color", usual)
        page.context.close()

    # 3. A choice saved by an earlier version of the site is ignored
    page = visit("2026-12-23T15:00:00Z")
    page.evaluate("localStorage.setItem('theme', 'dark')")
    page.reload()
    expect(page.locator("body")).to_have_css("background-color", light)
    page.context.close()


def test_copies_the_mcp_address(live_server: str, page) -> None:
    page.context.grant_permissions(["clipboard-read", "clipboard-write"])
    page.goto(live_server)
    section = _section(page, "Ask an AI assistant about this forecast")
    address = section.locator("code").inner_text()
    assert address == check_site.SITE + "/mcp"
    section.get_by_role("button", name="Copy").click()
    expect(section.get_by_role("button", name="Copied")).to_be_visible()
    assert page.evaluate("navigator.clipboard.readText()") == address


def test_fits_a_phone(live_server: str, page) -> None:
    page.set_viewport_size({"width": 375, "height": 812})
    page.goto(live_server)
    expect(page.locator(".plot svg").first).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth") <= 375
