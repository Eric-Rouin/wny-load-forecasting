"""Write the one JSON file the website reads.

The site (web/) is a static page: it has no API and never touches the database, it just loads
reports/live/public/comparison.json. The daily job rewrites that file after each run.
Everything in reports/live/public/ is served to visitors, so nothing else belongs there
(error messages and logs stay in reports/live/).
"""
from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from . import config, lineup

# Raise this, and data-format in web/index.html, when the page must change to read the file.
# wnyload/check_site.py raises the alarm if the live page and its data don't match.
FORMAT = 3
HISTORY_DAYS = 365  # finished days to publish hour by hour; the daily scores go back to the start
FORECASTS = (lineup.AVERAGE, *lineup.MODELS, "nyiso")
PUBLIC = config.REPORTS / "live" / "public"
BACKTEST = config.REPORTS / "site_comparison.json"  # written by experiments.site_comparison


def _number(value, digits: int = 0):
    """A plain int or float for JSON, or None where the value is missing."""
    if pd.isna(value):
        return None
    return round(float(value), digits) if digits else round(float(value))


def _hours(f: pd.DataFrame) -> list[dict]:
    """One entry per hour. Models with no forecast that day are left out of "forecast_mw"."""
    made = [n for n in FORECASTS if f[n].notna().any()]
    local = f.index.tz_convert(config.LOCAL_TZ)
    return [
        {
            "hour": int(t.hour),  # local hour beginning; repeats or skips on DST change days
            "forecast_mw": {n: _number(row[n]) for n in made},
            "low_mw": _number(row["low_mw"]),  # the likely range, around the average
            "high_mw": _number(row["high_mw"]),
            "actual_mw": _number(row["actual_mw"]),
            "temp_f": _number(row["temperature_f"]),
        }
        for t, (_, row) in zip(local, f.iterrows())
    ]


def _finished_day(day: str, f: pd.DataFrame) -> dict:
    """A live forecast whose day is over, as one list per line to keep a year of them small."""
    made = [n for n in FORECASTS if f[n].notna().any()]
    near = f[["low_mw", "high_mw"]].where(f[lineup.AVERAGE].notna())  # the range belongs to today's average
    return {
        "day": day,
        "hour": [int(h) for h in f.index.tz_convert(config.LOCAL_TZ).hour],  # as in _hours
        "actual_mw": [_number(v) for v in f["actual_mw"]],
        "forecast_mw": {n: [_number(v) for v in f[n]] for n in made},
        "low_mw": [_number(v) for v in near["low_mw"]],
        "high_mw": [_number(v) for v in near["high_mw"]],
        "temp_f": [_number(v) for v in f["temperature_f"]],
    }


def _latest(day: str, f: pd.DataFrame) -> dict:
    """The newest forecast, whose headline is the average unless one of its models didn't run."""
    peak = f["forecast_mw"].idxmax()
    return {
        "day": day,
        "peak": {"hour": int(peak.tz_convert(config.LOCAL_TZ).hour), "mw": _number(f["forecast_mw"].max())},
        "missing": [m for m in lineup.MODELS if f[m].isna().any()],
        "hours": _hours(f),
    }


def _errors(row: pd.Series, stat: str, digits: int) -> dict:
    return {n: _number(row[f"{n}_{stat}"], digits) for n in FORECASTS if pd.notna(row[f"{n}_{stat}"])}


def _live(scores: pd.DataFrame) -> dict:
    """Average errors on the days when every forecast has a score, so they can be compared.

    Days from before all the models ran are summed up apart, as LightGBM, the first one, against NYISO.
    """
    mape = scores[[f"{n}_mape_pct" for n in FORECASTS]].set_axis(list(FORECASTS), axis=1).astype(float)
    same = mape.dropna()
    before = (mape.loc[:same.index[0]].iloc[:-1] if len(same) else mape)[["lightgbm", "nyiso"]].dropna()

    def average(m: pd.DataFrame) -> dict | None:
        return {"days": len(m), "error_pct": m.mean().round(2).to_dict()} if len(m) else None

    return {"all_models": average(same), "before": average(before)}


def _backtest() -> dict | None:
    """Every forecast's scores on past data, with day-ahead weather forecasts."""
    return json.loads(BACKTEST.read_text(encoding="utf-8")) if BACKTEST.exists() else None


def build(days: dict[str, pd.DataFrame], scores: pd.DataFrame, run_at: str, ok: bool,
          summary_of: Callable[[str], dict | None] = lambda day: None) -> dict:
    """Everything the page shows, from the tables of wnyload/live_db.py. Missing values become null, never NaN.

    `summary_of` gives the short text about a day, and who wrote it (see wnyload/ai_summary.py).
    """
    scored = [{"day": str(row["day"]), "error_pct": _errors(row, "mape_pct", 2)} for _, row in scores.iterrows()]
    history = [_finished_day(s["day"], days[s["day"]]) for s in scored[-HISTORY_DAYS:]]
    latest = _latest(*list(days.items())[-1]) if days else None
    if latest:
        latest["summary"] = summary_of(latest["day"])
    return {"format": FORMAT, "run_at": run_at, "ok": ok, "forecast": latest,
            "history": history, "scores": scored, "live": _live(scores), "past_data": _backtest()}


def write(data: dict, folder: Path = PUBLIC) -> Path:
    """Replace comparison.json in one step, so a visitor never loads a half-written file."""
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "comparison.json"
    tmp = folder / "comparison.json.tmp"
    tmp.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, out)
    return out
