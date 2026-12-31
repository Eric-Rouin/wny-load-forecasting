"""python -m wnyload.mcp_server  -- lets an AI assistant look up the forecasts and model scores.

An MCP server (Model Context Protocol, https://modelcontextprotocol.io): an assistant such as Claude
calls the functions marked @server.tool below. They only read. On your own computer the assistant
starts this program itself; with --web it waits for requests over the network instead, which is how
the public one at https://wny-load.ericrouin.com/mcp runs (see mcp.Dockerfile). The numbers come
from two places, which are never averaged together:

  past data  reports/test_forecasts.csv, every hour of the two-year test. In the repository;
             written by experiments/site_comparison.py.
  live       comparison.json, the file the daily job publishes for the website. Set the environment
             variable WNYLOAD_LIVE_DATA to another address or a file path to read that instead.

It needs only requirements-mcp.txt. The README has the setup steps.
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

import pandas as pd
import requests
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import Field

from . import config, lineup
from .features import special_day

PAST = config.REPORTS / "test_forecasts.csv"
LIVE = os.environ.get("WNYLOAD_LIVE_DATA", "https://wny-load.ericrouin.com/data/comparison.json")
KEEP_SECONDS = 300  # how long to reuse the live file before loading it again
FEW_DAYS = 30

FORECASTS = {
    lineup.AVERAGE: "Average of Chronos-2 and the transformer; the site's headline forecast",
    "chronos": "Chronos-2, Amazon's pretrained forecasting model (120 million parameters), fine-tuned on this data on a graphics card about twice a year",
    "transformer": "PyTorch transformer that reads the last three days hour by hour; trained on a graphics card about twice a year",
    "lightgbm": "Boosted decision trees (LightGBM); retrained every morning",
    "xgboost": "Boosted decision trees (XGBoost); retrained every morning",
    "neural": "Feed-forward PyTorch network that sees one hour at a time; retrained every morning",
    "forest": "Random forest; retrained every morning",
    "linear": "Linear regression, one weighted sum for each hour of the day; retrained every morning",
    "nyiso": "The grid operator's own day-ahead forecast; the benchmark to beat",
    "last_week": "Baseline, not a model: the load at the same hour one week earlier (past data only)",
}
Forecast = Literal["average", "chronos", "transformer", "lightgbm", "xgboost", "neural", "forest", "linear", "nyiso", "last_week"]
Start = Annotated[date | None, Field(description="First day to include, YYYY-MM-DD. Leave out for the earliest.")]
End = Annotated[date | None, Field(description="Last day to include, YYYY-MM-DD. Leave out for the latest.")]

SEASONS = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
           6: "summer", 7: "summer", 8: "summer", 9: "fall", 10: "fall", 11: "fall"}
TEMPERATURES = {"below 20 F": 20, "20 to 40 F": 40, "40 to 60 F": 60, "60 to 75 F": 75, "above 75 F": 999}

server = MCPServer(
    "wny-load",
    title="Western New York load forecast",
    instructions=(
        "Hourly day-ahead electricity demand forecasts for NYISO Zone A (West, the Buffalo region) from seven "
        "models, and how well each did against NYISO's own forecast. Loads are in megawatts (MW), times are "
        "local Buffalo time, and 'hour' is the hour's start (17 means 5 to 6 PM). Error is the mean absolute "
        "percentage error, so lower is better. 'past_data' is a two-year test on past data with the weather "
        "forecasts of the time; 'live' is forecasts really made the day before. Say which one a number comes "
        "from, and don't combine them. Call list_models first if unsure what is available."
    ),
    log_level="WARNING",
)
READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)


# ---- The two sources ----

@lru_cache(maxsize=1)
def past() -> pd.DataFrame:
    """Every hour of the two-year test: the load, each forecast and the temperature, with its local day."""
    if not PAST.exists():
        raise ToolError(f"{PAST.name} is missing. Run: python -m experiments.site_comparison")
    p = pd.read_csv(PAST, index_col="hour_utc")
    p.index = pd.to_datetime(p.index, utc=True).tz_convert(config.LOCAL_TZ)
    p["day"] = p.index.date
    return p


def past_errors() -> pd.DataFrame:
    """The percentage error of every forecast in every hour of the test."""
    p = past()
    return p[list(FORECASTS)].sub(p["actual"], axis=0).abs().div(p["actual"], axis=0) * 100


_live: tuple[float, dict] | None = None


def live() -> dict:
    """What the website shows now."""
    global _live
    if _live and time.monotonic() - _live[0] < KEEP_SECONDS:
        return _live[1]
    try:
        if LIVE.startswith(("http://", "https://")):
            answer = requests.get(LIVE, headers={"User-Agent": "wnyload-mcp"}, timeout=15)
            answer.raise_for_status()
            data = answer.json()
        else:
            data = json.loads(Path(LIVE).read_text(encoding="utf-8"))
        data["scores"], data["forecast"]  # the parts used below
    except (requests.RequestException, OSError, ValueError, KeyError, TypeError) as exc:
        raise ToolError(f"The live results can't be loaded from {LIVE} ({exc}). Past data still works.") from exc
    _live = time.monotonic(), data
    return data


def live_errors() -> pd.DataFrame:
    """The percentage error of every live forecast: a row for each finished day."""
    scores = live()["scores"]
    rows = pd.DataFrame([s["error_pct"] for s in scores], index=[date.fromisoformat(s["day"]) for s in scores])
    return rows[[n for n in FORECASTS if n in rows]].astype(float)


# ---- Helpers ----

def number(value, digits: int = 0):
    """A plain number for JSON, or None where the value is missing."""
    if value is None or pd.isna(value):
        return None
    return round(float(value), digits) if digits else round(float(value))


def ranked(errors: pd.Series) -> dict[str, float]:
    return {n: number(v, 2) for n, v in errors.dropna().sort_values().items()}


def between(days, start: date | None, end: date | None):
    if start and end and start > end:
        raise ToolError(f"The start ({start}) is after the end ({end}).")
    days = pd.Series(days)
    return ((days >= (start or date.min)) & (days <= (end or date.max))).to_numpy()


def coverage() -> str:
    days = past()["day"]
    text = f"Past data covers {days.iloc[0]} to {days.iloc[-1]}."
    try:
        now = live()
    except ToolError as exc:
        return f"{text} {exc}"
    if now["scores"]:
        text += f" Live scores cover {now['scores'][0]['day']} to {now['scores'][-1]['day']}."
    if now["forecast"]:
        text += f" The newest live forecast is for {now['forecast']['day']}."
    return text


def describe_day(day: date) -> dict:
    return {"day": str(day), "weekday": f"{day:%A}", "special_day": special_day(day)}


def past_hours(p: pd.DataFrame) -> list[dict]:
    return [{"hour": t.hour, "actual_mw": number(row["actual"]),
             "forecast_mw": {n: number(row[n]) for n in FORECASTS},
             "temp_f": number(row["temp_f"]), "forecast_temp_f": number(row["forecast_temp_f"])}
            for t, row in p.iterrows()]


def finished_hours(d: dict) -> list[dict]:
    """A finished live day as published, one list per line, turned into one entry per hour."""
    return [{"hour": hour, "actual_mw": d["actual_mw"][i],
             "forecast_mw": {n: values[i] for n, values in d["forecast_mw"].items()},
             "low_mw": d["low_mw"][i], "high_mw": d["high_mw"][i], "temp_f": d["temp_f"][i]}
            for i, hour in enumerate(d["hour"])]


# ---- The tools ----

@server.tool(annotations=READ_ONLY)
def list_models() -> dict[str, Any]:
    """List the forecasts that can be compared: what each one is, its average error in the two-year
    test and so far live, and which dates have data."""
    test = past_errors().mean()
    try:
        so_far = compare_live(None, None)
    except ToolError as exc:
        so_far = {"unavailable": str(exc)}
    return {
        "forecasts": [{"id": n, "what": what, "past_data_error_pct": number(test[n], 2)} for n, what in FORECASTS.items()],
        "live": so_far,
        "dates": coverage(),
    }


@server.tool(annotations=READ_ONLY)
def get_forecast(
    day: Annotated[date | None, Field(description="The day that was forecast, YYYY-MM-DD. Leave out for the newest live forecast.")] = None,
) -> dict[str, Any]:
    """Get every model's hourly forecast for one day, with the actual load if the day is over.

    Works for the newest live forecast, the finished live days of the last year, and any day in the
    two-year test. For older live days only the daily errors are published.
    """
    p = past()
    if day is not None and (p["day"] == day).any():
        hours, errors = p[p["day"] == day], past_errors()[p["day"] == day].mean()
        return {"source": "past_data", **describe_day(day), "error_pct": ranked(errors), "hours": past_hours(hours)}

    now = live()
    newest = now["forecast"]
    if newest and (day is None or str(day) == newest["day"]):
        target = date.fromisoformat(newest["day"])
        peaks = {n: max(h["forecast_mw"][n] for h in newest["hours"])
                 for n in newest["hours"][0]["forecast_mw"]}
        out = {"source": "live", **describe_day(target), "last_update": now["run_at"],
               "peak_mw": peaks, "models_that_did_not_run": newest["missing"],
               "range": "low_mw to high_mw is meant to hold the actual load 90% of the time",
               "hours": newest["hours"]}
        if target < config.local_today():
            out["warning"] = "This forecast is for a past day, so the daily job seems to have missed a run."
        return out
    scores = live_errors()
    if day in scores.index:
        out = {"source": "live", **describe_day(day), "error_pct": ranked(scores.loc[day])}
        finished = next((d for d in now.get("history", []) if d["day"] == str(day)), None)
        if finished is None:
            return {**out, "note": "Only the daily errors are published for this day, not the hours."}
        return {**out, "hours": finished_hours(finished)}
    raise ToolError(f"There is no forecast for {day or 'any day yet'}. {coverage()}")


def compare_past(start: date | None, end: date | None, by: str | None) -> dict | None:
    p, errors = past(), past_errors()
    chosen = between(p["day"], start, end)
    if not chosen.any():
        return None
    p, errors = p[chosen], errors[chosen]
    daily = errors.groupby(p["day"]).mean()
    out = {"first_day": str(daily.index[0]), "last_day": str(daily.index[-1]), "days": len(daily),
           "error_pct": ranked(errors.mean()),
           "average_miss_mw": {n: number(p[n].sub(p["actual"]).mean()) for n in FORECASTS},
           "days_better_than_nyiso": {n: int((daily[n] < daily["nyiso"]).sum()) for n in FORECASTS if n != "nyiso"}}
    if by:
        t = p.index
        groups = {
            "month": lambda: t.strftime("%Y-%m"),
            "season": lambda: t.month.map(SEASONS),
            "weekday": lambda: t.day_name(),
            "hour": lambda: t.hour,
            "temperature": lambda: pd.cut(p["temp_f"], [-999, *TEMPERATURES.values()], right=False, labels=list(TEMPERATURES)),
        }[by]()
        out[f"by_{by}"] = [{by: str(name), "hours": len(g), "error_pct": ranked(g.mean())}
                           for name, g in errors.groupby(groups, observed=True, sort=by != "weekday")]
    return out


def compare_live(start: date | None, end: date | None) -> dict | None:
    """Averages over the same days for every forecast: those scored on the last day in the period."""
    errors = live_errors()
    errors = errors[between(errors.index, start, end)] if len(errors) else errors
    if errors.empty:
        return None
    names = errors.columns[errors.iloc[-1].notna()]
    same = errors[names].dropna()
    out = {"first_day": str(same.index[0]), "last_day": str(same.index[-1]), "days": len(same),
           "days_left_out": len(errors) - len(same), "error_pct": ranked(same.mean())}
    if "nyiso" in names:
        out["days_better_than_nyiso"] = {n: int((same[n] < same["nyiso"]).sum()) for n in names if n != "nyiso"}
    if len(same) < FEW_DAYS:
        out["caution"] = f"Only {len(same)} days, so small differences may be luck."
    return out


@server.tool(annotations=READ_ONLY)
def compare_models(
    start: Start = None,
    end: End = None,
    by: Annotated[Literal["month", "season", "weekday", "hour", "temperature"] | None,
                  Field(description="Also split the past-data errors this way.")] = None,
) -> dict[str, Any]:
    """Compare the average error of every forecast over a period, best first.

    Past data and live results come back separately. 'average_miss_mw' is forecast minus actual, so a
    positive number means the forecast ran too high.
    """
    out: dict[str, Any] = {}
    if (tested := compare_past(start, end, by)) is not None:
        out["past_data"] = tested
    try:
        if (scored := compare_live(start, end)) is not None:
            out["live"] = scored
    except ToolError as exc:
        out["live"] = {"unavailable": str(exc)}
    if not out:
        raise ToolError(f"No finished days between {start or 'the start'} and {end or 'today'}. {coverage()}")
    return out


@server.tool(annotations=READ_ONLY)
def get_worst_days(
    forecast: Annotated[Forecast, Field(description="Whose worst days to find.")] = "average",
    count: Annotated[int, Field(ge=1, le=30, description="How many days.")] = 5,
    start: Start = None,
    end: End = None,
    source: Annotated[Literal["past_data", "live"], Field(description="The two-year test or the live forecasts.")] = "past_data",
) -> dict[str, Any]:
    """Find the days a forecast missed by the most, with NYISO's error on the same days.

    For past data it adds the weather, how wrong the temperature forecast was, and holidays, which
    often explain a miss. Those are clues, not proof of the cause.
    """
    if source == "live":
        errors = live_errors()
        if forecast not in errors:
            raise ToolError(f"There are no live scores for {forecast} yet. {coverage()}")
        errors = errors[between(errors.index, start, end)].dropna(subset=[forecast])
        worst = errors.nlargest(count, forecast)
        days = [{**describe_day(d), "error_pct": number(row[forecast], 2), "nyiso_error_pct": number(row.get("nyiso"), 2)}
                for d, row in worst.iterrows()]
    else:
        p = past()
        p = p[between(p["day"], start, end)]
        daily = past_errors().loc[p.index].groupby(p["day"]).mean()
        days = []
        for d, row in daily.nlargest(count, forecast).iterrows():
            h = p[p["day"] == d]
            days.append({
                **describe_day(d), "error_pct": number(row[forecast], 2), "nyiso_error_pct": number(row["nyiso"], 2),
                "average_miss_mw": number((h[forecast] - h["actual"]).mean()),
                "nyiso_average_miss_mw": number((h["nyiso"] - h["actual"]).mean()),
                "actual_peak_mw": number(h["actual"].max()),
                "low_temp_f": number(h["temp_f"].min()), "high_temp_f": number(h["temp_f"].max()),
                "temperature_forecast_miss_f": number((h["forecast_temp_f"] - h["temp_f"]).mean(), 1),
            })
    if not days:
        raise ToolError(f"No finished days in that period. {coverage()}")
    return {"source": source, "forecast": forecast, "misses_are": "forecast minus actual", "days": days}


def serve_web(port: int = 8000) -> None:
    """Answer over HTTP at /mcp. Anyone may ask: there is no sign-in, because everything here is public.

    Each request stands alone, so visitors leave nothing behind in memory. How often they may ask is
    limited in front of this, in web/nginx.conf. Requests from other websites' pages are refused.
    """
    server.run("streamable-http", host="0.0.0.0", port=port, stateless_http=True, json_response=True,
               max_request_body_size=64 * 1024,
               transport_security=TransportSecuritySettings(allowed_hosts=["mcp:*", "localhost:*", "127.0.0.1:*"]))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--web"]:
        serve_web(*map(int, sys.argv[2:3]))
    else:
        server.run()  # over standard input and output, so nothing here may print
