"""Write the one JSON file the web dashboard reads.

The dashboard (web/) is a static page: it has no database or API, it just loads
reports/live/public/dashboard.json. The daily job rewrites that file after each run.
Everything in reports/live/public/ is served to visitors, so nothing else belongs there
(error messages and logs stay in reports/live/).
"""
from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

import pandas as pd

from . import config

PUBLIC = config.REPORTS / "live" / "public"
BACKTEST = config.REPORTS / "live_model_backtest.json"  # written by experiments.transformer report


def forecast_day_of(path: Path) -> date:
    return date.fromisoformat(path.stem.removeprefix("forecast_"))


def read_forecast(path: Path, load: pd.Series, nyiso_latest: pd.Series) -> pd.DataFrame:
    """One saved live forecast, with the actual load known so far.

    The NYISO column is its forecast as it stood when ours was issued. If it wasn't posted
    by then, fall back to the day-ahead file downloaded since.
    """
    f = pd.read_csv(path, index_col="hour_utc")
    f.index = pd.to_datetime(f.index, utc=True)
    f["nyiso_forecast_mw"] = f["nyiso_forecast_mw"].fillna(nyiso_latest.reindex(f.index))
    f["actual_mw"] = load.reindex(f.index)
    for col in ("transformer_mw", "low_mw", "high_mw"):  # forecasts from before the upgrade lack these
        if col not in f:
            f[col] = float("nan")
    return f


def _number(value, digits: int = 0):
    """A plain int or float for JSON, or None where the value is missing."""
    if pd.isna(value):
        return None
    return round(float(value), digits) if digits else round(float(value))


def _hours(f: pd.DataFrame) -> list[dict]:
    local = f.index.tz_convert(config.LOCAL_TZ)
    return [
        {
            "hour": int(t.hour),  # local hour beginning; repeats or skips on DST change days
            "model": _number(row.forecast_mw),
            "nyiso": _number(row.nyiso_forecast_mw),
            "actual": _number(row.actual_mw),
            "temp_f": _number(row.temperature_f),
            "low": _number(row.low_mw),
            "high": _number(row.high_mw),
        }
        for t, row in zip(local, f.itertuples())
    ]


def _backtest() -> dict | None:
    """The live model's score on past data, with day-ahead weather forecasts."""
    return json.loads(BACKTEST.read_text(encoding="utf-8")) if BACKTEST.exists() else None


def build(folder: Path, load: pd.Series, nyiso_latest: pd.Series, scores: pd.DataFrame,
          run_at: str, ok: bool) -> dict:
    """Everything the page shows. Missing values become null, never NaN."""
    paths = sorted(folder.glob("forecast_*.csv"))
    frames = {str(forecast_day_of(p)): read_forecast(p, load, nyiso_latest) for p in paths}
    latest = None
    if frames:
        day, f = list(frames.items())[-1]
        latest = {"day": day, "hours": _hours(f), "both_models": bool(f["transformer_mw"].notna().all())}

    scored = [
        {
            "day": str(s.day),
            "model_error_pct": _number(s.model_mape_pct, 2),
            "nyiso_error_pct": _number(s.nyiso_mape_pct, 2),
            "model_error_mw": _number(s.model_mae_mw),
            "nyiso_error_mw": _number(s.nyiso_mae_mw),
        }
        for s in scores.itertuples()
    ]
    last_scored = None
    if scored:
        last_scored = {**scored[-1], "hours": _hours(frames[scored[-1]["day"]])}

    # Average only days where both forecasts have a score, so the two are comparable.
    both = scores.dropna(subset=["model_mape_pct", "nyiso_mape_pct"])
    average = None
    if len(both):
        average = {
            "days": len(both),
            "model_error_pct": _number(both["model_mape_pct"].mean(), 2),
            "nyiso_error_pct": _number(both["nyiso_mape_pct"].mean(), 2),
            "model_wins": int((both["model_mape_pct"] < both["nyiso_mape_pct"]).sum()),
        }

    # The transformer joined LightGBM on this day. Earlier forecasts stay in the averages.
    upgraded = next((day for day, f in frames.items() if f["transformer_mw"].notna().all()), None)
    before = sum(s["day"] < upgraded for s in scored) if upgraded else 0

    return {"run_at": run_at, "ok": ok, "upgraded": upgraded if before else None, "forecast": latest, "last_scored": last_scored,
            "scores": scored, "average": average, "backtest": _backtest()}


def write(data: dict, folder: Path = PUBLIC) -> Path:
    """Replace dashboard.json in one step, so a visitor never loads a half-written file."""
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "dashboard.json"
    tmp = folder / "dashboard.json.tmp"
    tmp.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, out)
    return out
