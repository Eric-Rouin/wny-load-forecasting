"""python -m wnyload.daily  -- the once-a-day job: forecast tomorrow, score past forecasts.

Run it every morning shortly after config.ISSUE_HOUR (local time). Each run
  1. downloads new NYISO load and forecasts and new weather (everything, on a first run),
  2. forecasts every hour of tomorrow, with each model, into reports/live/forecasts/,
  3. adds it and the newest actual load to the database, reports/live/live.db (wnyload/live_db.py),
     and takes the scores of every finished day from there, also as reports/live/scores.csv. Days
     missed while the machine was off are scored later,
  4. writes a few sentences about tomorrow (wnyload/summary.py),
  5. rewrites reports/live/public/comparison.json, the file the website reads,
  6. appends one line to reports/live/runs.csv and its full output to reports/live/daily.log,
  7. asks a computer with a graphics card for an AI-written version of 4, if one is set up and on
     (wnyload/ai_summary.py).

Only this job writes to reports/live/. Its forecasts were issued the day before with
weather *forecasts*, so their scores are the model's real accuracy. Backfills made with
`python -m wnyload.forecast --day ...` stay in reports/forecasts/.

Exits with status 1 if any step failed, so a scheduler can flag the run. If only some of
the models failed, the rest still forecast: runs.csv then says "warning" and why.
"""
from __future__ import annotations

import argparse
import csv
import os
import sqlite3
import sys
import traceback
from contextlib import closing, redirect_stderr, redirect_stdout
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from . import ai_summary, config, dashboard_data, data_nyiso, lineup, live_db, summary
from .forecast import LIVE_FORECASTS, forecast_day, report, save

LIVE = config.REPORTS / "live"
SCORES = LIVE / "scores.csv"
RUNS = LIVE / "runs.csv"
LOG = LIVE / "daily.log"

SCORED = (lineup.AVERAGE, *lineup.MODELS, "nyiso")
RUN_FIELDS = ["run_at", "target_day", "status", "load_through", "train_hours",
              "forecast_peak_mw", "days_scored", "error"]


def latest_nyiso_forecast(folder=LIVE_FORECASTS) -> pd.Series:
    """NYISO's day-ahead forecasts from the first live forecast on."""
    days = [live_db.day_of(p) for p in folder.glob("forecast_*.csv")]
    if not days:
        return pd.Series(dtype=float)
    try:
        return data_nyiso.load_nyiso_forecast(days_ahead=1, since=min(days))
    except ValueError:
        return pd.Series(dtype=float)


def live_results(load: pd.Series, nyiso_latest: pd.Series,
                 warnings: list[str]) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Every live forecast's scores and hours, from the database once it is up to date.

    If its file can't be used, from one made in memory, so the site doesn't depend on that file.
    """
    def read(path):
        with closing(live_db.update(LIVE_FORECASTS, load, nyiso_latest, path)) as db:
            return live_db.read_scores(db), live_db.read_days(db)

    try:
        return read(live_db.DB)
    except (sqlite3.Error, pd.errors.DatabaseError) as exc:
        traceback.print_exc()
        warnings.append(f"live.db not used, read the CSV files instead: {exc}")
        return read(":memory:")


def _mapes(row: pd.Series) -> str:
    return ", ".join(f"{n} {row[f'{n}_mape_pct']:.2f}%" for n in SCORED if pd.notna(row[f"{n}_mape_pct"]))


def print_score_summary(scores: pd.DataFrame) -> None:
    if scores.empty:
        print("No completed live forecasts to score yet.")
        return
    last = scores.iloc[-1]
    print(f"Latest scored day {last['day']}, MAPE: {_mapes(last)}")
    for days in (7, 30):
        if days > 7 and len(scores) <= 7:
            break  # the 7-day line already covers every scored day
        recent = scores.tail(days)
        same = recent.dropna(subset=[f"{n}_mape_pct" for n in SCORED])
        if len(same):
            print(f"  Last {len(recent)} scored days, {len(same)} with every forecast: "
                  f"{_mapes(same.select_dtypes('number').mean())}")


def write_summary(day: date, out: pd.DataFrame, load: pd.Series, scores: pd.DataFrame) -> None:
    last = None
    if len(scores) and scores.iloc[-1][["average_mape_pct", "nyiso_mape_pct"]].notna().all():
        day_scored, ours, nyiso = scores.iloc[-1][["day", "average_mape_pct", "nyiso_mape_pct"]]
        last = (date.fromisoformat(day_scored), ours, nyiso)  # the database keeps days as text
    ai_summary.start(summary.facts(day, out["forecast_mw"], out["temperature_f"], out["nyiso_forecast_mw"], load,
                                   out.attrs["high_last_week_f"], last))


def append_run(row: dict) -> None:
    new = not RUNS.exists()
    with RUNS.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=RUN_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in RUN_FIELDS})


def run(refresh: bool = True) -> int:
    now = datetime.now(ZoneInfo(config.LOCAL_TZ))
    target = config.local_today() + timedelta(days=1)
    record = {"run_at": f"{now:%Y-%m-%d %H:%M:%S %Z}", "target_day": target}
    errors, warnings = [], []
    print(f"\n=== Daily run {record['run_at']}: forecasting {target} ===")
    if now.hour < config.ISSUE_HOUR:
        print(f"Warning: running before the {config.ISSUE_HOUR}:00 issue time, so the most recent "
              "load hours aren't available yet.")

    out = load = None
    try:
        out, load = forecast_day(target, refresh=refresh)
        save(target, out, load, LIVE_FORECASTS)
        report(target, out)
        warnings += out.attrs["warnings"]
        record["train_hours"] = out.attrs["train_hours"]
        record["load_through"] = f"{out.attrs['load_through'].tz_convert(config.LOCAL_TZ):%Y-%m-%d %H:%M %Z}"
        record["forecast_peak_mw"] = round(out["forecast_mw"].max())
    except (Exception, SystemExit) as exc:  # forecast_day exits when weather is missing
        traceback.print_exc()
        errors.append(f"forecast: {exc}")

    try:
        if load is None:
            load = data_nyiso.load_actuals()
        scores, days = live_results(load, latest_nyiso_forecast(), warnings)
        scores.round(2).to_csv(SCORES, index=False)
        record["days_scored"] = len(scores)
        print()
        print_score_summary(scores)
    except Exception as exc:
        traceback.print_exc()
        errors.append(f"scoring: {exc}")
    else:
        if out is not None:
            try:
                write_summary(target, out, load, scores)
            except Exception as exc:  # the page has a plainer sentence of its own
                traceback.print_exc()
                warnings.append(f"no summary: {exc}")
        try:
            dashboard_data.write(dashboard_data.build(
                days, scores, run_at=record["run_at"], ok=not errors, summary_of=ai_summary.for_page))
        except Exception as exc:
            traceback.print_exc()
            errors.append(f"dashboard: {exc}")

    record["status"] = "error" if errors else "warning" if warnings else "ok"
    record["error"] = "; ".join(errors + warnings)
    append_run(record)
    print(f"Run {record['status']}" + (f": {record['error']}" if errors else ""))
    try:
        print(ai_summary.update(os.environ.get("SUMMARY_PC")))
    except Exception:  # an extra: whatever happens here, the day's work is done
        traceback.print_exc()
    return 1 if errors else 0


class _Tee:
    """Write to the console and the log file at once."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)
        return len(text)

    def flush(self):
        for s in self.streams:
            s.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-refresh", action="store_true", help="skip downloading new data (for testing)")
    args = parser.parse_args()

    LIVE_FORECASTS.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as log:
        out, err = _Tee(sys.stdout, log), _Tee(sys.stderr, log)
        with redirect_stdout(out), redirect_stderr(err):
            code = run(refresh=not args.no_refresh)
    sys.exit(code)


if __name__ == "__main__":
    main()
