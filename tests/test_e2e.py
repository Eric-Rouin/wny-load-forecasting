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
from pathlib import Path

import pandas as pd
import pytest

playwright_sync = pytest.importorskip("playwright.sync_api")
sync_playwright, expect = playwright_sync.sync_playwright, playwright_sync.expect

from wnyload import config, dashboard_data, lineup  # noqa: E402
from wnyload.daily import score_forecasts  # noqa: E402

WEB = Path(__file__).resolve().parent.parent / "web"
NOW = "2026-12-23T15:00:00Z"  # what the browser thinks the time is
FIRST_DAY, SCORED_DAYS, TOMORROW = "2026-12-19", ["2026-12-20", "2026-12-21", "2026-12-22"], "2026-12-24"

# How far each made-up forecast is from the actual load in every hour. The average of Chronos-2
# and the transformer is then 1% too low.
MISS = {"chronos": -0.04, "transformer": 0.02, "lightgbm": -0.025, "xgboost": 0.03, "neural": 0.05, "forest": 0.06, "linear": 0.07}
NYISO_MISS = 0.045
LIVE_ORDER = ["Average of two", "Transformer", "LightGBM", "XGBoost", "Chronos-2", "NYISO",
              "Neural network", "Random forest", "Linear regression"]
NAMES = {"average": "Average of two", "nyiso": "NYISO", "chronos": "Chronos-2",
         "transformer": "Transformer", "lightgbm": "LightGBM",
         "xgboost": "XGBoost", "neural": "Neural network", "forest": "Random forest", "linear": "Linear regression"}


def _load(day: str) -> pd.Series:
    """A simple day: 1,400 MW at midnight, rising to 1,740 MW at 5 PM."""
    hours = pd.date_range(day, periods=24, freq="h", tz=config.LOCAL_TZ).tz_convert("UTC")
    return pd.Series([1740 - 20 * abs(h - 17) for h in range(24)], index=hours, dtype=float)


def _save_forecast(folder: Path, day: str, models: tuple[str, ...]) -> None:
    load = _load(day)
    f = pd.DataFrame({f"{m}_mw": load * (1 + MISS[m]) for m in models})
    f["forecast_mw"] = f[[f"{m}_mw" for m in lineup.IN_AVERAGE if m in models]].mean(axis=1)
    f["low_mw"], f["high_mw"] = f["forecast_mw"] - 50, f["forecast_mw"] + 50
    f["nyiso_forecast_mw"] = load * (1 + NYISO_MISS)
    f["temperature_f"] = [30 + h for h in range(24)]
    f.rename_axis("hour_utc").to_csv(folder / f"forecast_{day}.csv")


def _comparison(folder: Path) -> dict:
    _save_forecast(folder, FIRST_DAY, ("lightgbm",))  # at first, LightGBM was the only model
    for day in [*SCORED_DAYS, TOMORROW]:
        _save_forecast(folder, day, lineup.MODELS)
    load = pd.concat([_load(day) for day in [FIRST_DAY, *SCORED_DAYS]])
    nyiso_latest = pd.Series(dtype=float)
    scores = score_forecasts(load, nyiso_latest, folder)
    return dashboard_data.build(folder, load, nyiso_latest, scores, run_at="2026-12-23 09:31:03 EST", ok=True)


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


def test_scoreboard_ranks_by_past_and_live(live_server: str, page, data: dict) -> None:
    page.goto(live_server)
    board = _section(page, "Scoreboard")
    names, rows = board.locator("tbody th"), board.locator("tbody tr")

    # 1. Starts in order of past error, with the no-model baseline last
    past = data["past_data"]["error_pct"]
    order = sorted(NAMES, key=lambda i: past[i])
    expect(names).to_contain_text([*(NAMES[i] for i in order), "Same hour last week"])
    expect(rows).to_contain_text([f"{past[i]:.2f}%" for i in [*order, "last_week"]])

    # 2. Ranking by live results reorders it by the errors made up above
    board.get_by_role("button", name="Rank by live results").click()
    expect(names).to_contain_text([*LIVE_ORDER, "Same hour last week"])
    expect(rows.nth(0)).to_contain_text("1.00%")
    expect(rows.nth(5)).to_contain_text("4.50%")

    # 3. Only days when every model ran count, and the day before that is reported apart
    expect(board.get_by_role("columnheader", name="Live")).to_contain_text("3 days")
    expect(board).to_contain_text("On the day before all seven ran together, LightGBM was off by 2.50% and NYISO by 4.50%")


def test_forecast_and_last_day_numbers(live_server: str, page) -> None:
    page.goto(live_server)

    # 1. Tomorrow's headline numbers
    forecast = _section(page, "Tomorrow’s forecast")
    expect(forecast.locator(".date")).to_have_text("Thursday, December 24")
    expect(forecast.locator(".figures .value")).to_have_text(["1,723 MW", "1,670–1,862 MW", "1,818 MW", "30–53°F"])
    expect(forecast.locator(".figures .note").first).to_have_text("starting at 5 PM, average of two")

    # 2. The table under the chart has the same numbers, hour by hour
    forecast.get_by_text("Show as a table").click()
    expect(forecast.locator("tbody tr")).to_have_count(24)
    expect(forecast.locator("tbody tr").nth(17).locator("th, td")).to_have_text(
        ["5 PM", "1,723 MW", "1,818 MW", "1,670 MW", "1,775 MW", "1,673–1,773 MW", "47°F"])

    # 3. Pointing at the chart reads out that hour
    forecast.locator(".plot").hover()
    expect(forecast.locator(".tooltip")).to_contain_text("Average of two")
    expect(forecast.locator(".tooltip")).to_contain_text("likely range")

    # 4. The last finished day names the closest forecast and shows the actual load
    last = _section(page, "How the last finished day went")
    expect(last).to_contain_text("Tuesday, December 22")
    expect(last).to_contain_text("Closest that day: the average of two, off by 1.00%, or 16 MW, in a typical hour.")
    expect(last.locator(".legend li").first).to_have_text("Actual")
    expect(page.locator("footer")).to_contain_text("Last updated December 23 at 9:31 AM EST.")


def test_picker_changes_every_chart(live_server: str, page) -> None:
    page.goto(live_server)
    picker = page.get_by_role("group", name="Forecasts shown in the charts")
    legends = page.locator(".legend")
    expect(legends).to_have_count(4)  # tomorrow, the last day, by month, live results

    # 1. Four forecasts are on at first
    expect(picker.locator("button[aria-pressed=true]")).to_have_text(["Average of two", "NYISO", "Chronos-2", "Transformer"])
    expect(legends.filter(has_text="XGBoost")).to_have_count(0)

    # 2. Turning one on adds it to all four charts
    picker.get_by_role("button", name="XGBoost").click()
    expect(legends.filter(has_text="XGBoost")).to_have_count(4)

    # 3. The likely range belongs to the average, so it goes when the average does
    expect(legends.first).to_contain_text("Likely range")
    picker.get_by_role("button", name="Average of two").click()
    expect(legends.first).not_to_contain_text("Likely range")

    # 4. The last one can't be turned off
    for name in ("NYISO", "Chronos-2", "Transformer", "XGBoost"):
        picker.get_by_role("button", name=name).click()
    expect(picker.locator("button[aria-pressed=true]")).to_have_text(["XGBoost"])


def test_past_data_views(live_server: str, page, data: dict) -> None:
    page.goto(live_server)
    strengths = _section(page, "When each model does well")

    # 1. By month, then by hour, as charts with a table
    for view, rows in (("By month", len(data["past_data"]["by_month"])), ("By hour of day", 24)):
        strengths.get_by_role("button", name=view).click()
        expect(strengths.locator(".plot svg").first).to_be_visible()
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

    # 3. The first day, before anything can be scored
    first = {**data, "last_scored": None, "scores": [], "live": {"all_models": None, "before": None}}
    _open_with(page, live_server, first)
    expect(_section(page, "Scoreboard").get_by_text("Not yet", exact=True)).to_have_count(len(NAMES))
    expect(_section(page, "How the last finished day went")).to_contain_text("Nothing to show yet.")

    # 4. Days without a new forecast
    page.clock.set_fixed_time("2026-12-27T15:00:00Z")
    _open_with(page, live_server, data)
    expect(_section(page, "Latest forecast").locator(".notice")).to_contain_text("There’s no newer forecast yet.")


def test_fits_a_phone(live_server: str, page) -> None:
    page.set_viewport_size({"width": 375, "height": 812})
    page.goto(live_server)
    expect(page.locator(".plot svg").first).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth") <= 375
