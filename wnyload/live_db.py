"""python -m wnyload.live_db ["SELECT ..."]  -- ask the database of live forecasts a question.

reports/live/live.db is a SQLite file with every live forecast, hour by hour:
  hours      one row per forecast hour: local day and hour, headline forecast, likely range,
             forecast temperature, and the actual load once it is known
  forecasts  one row per hour and model, with NYISO's forecast as model 'nyiso' and the average
             of Chronos-2 and the transformer as 'average'
  scores     each forecast's errors on each finished day. A view: worked out from the other two
             whenever it is read, so it can't disagree with them

The daily job saves each forecast as a CSV file first and then adds it here, and takes the scores
and the website's data from here. The CSV files stay the original copy: a new or deleted database
fills itself from them, and if the file can't be used, the job builds one in memory for that day.
The database starts at config.LIVE_SINCE; files for earlier days are left where they are.
"""
from __future__ import annotations

import argparse
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

import pandas as pd

from . import config, lineup

DB = config.REPORTS / "live" / "live.db"
STATS = ("mape_pct", "mae_mw", "bias_mw", "peak_mw")

SCHEMA = """
CREATE TABLE IF NOT EXISTS hours (
    hour_utc      TEXT PRIMARY KEY,   -- start of the hour, such as 2026-12-29 05:00:00
    day           TEXT NOT NULL,      -- in Buffalo, such as 2026-12-29
    hour          INTEGER NOT NULL,   -- in Buffalo, 0 to 23; repeats or skips when the clocks change
    forecast_mw   REAL NOT NULL,      -- the headline: the average, or the best there was without it
    low_mw        REAL,
    high_mw       REAL,
    temperature_f REAL,
    actual_mw     REAL
) STRICT;
CREATE INDEX IF NOT EXISTS hours_by_day ON hours (day);

CREATE TABLE IF NOT EXISTS forecasts (
    hour_utc TEXT NOT NULL REFERENCES hours ON DELETE CASCADE,
    model    TEXT NOT NULL,
    mw       REAL NOT NULL,           -- a model that didn't run has no row
    PRIMARY KEY (hour_utc, model)
) STRICT, WITHOUT ROWID;

CREATE VIEW IF NOT EXISTS scores AS
SELECT h.day, f.model,
       COUNT(*)                                             AS hours,
       100 * AVG(ABS(f.mw - h.actual_mw) / h.actual_mw)     AS mape_pct,
       AVG(ABS(f.mw - h.actual_mw))                         AS mae_mw,
       AVG(f.mw - h.actual_mw)                              AS bias_mw,
       MAX(f.mw)                                            AS peak_mw,
       MAX(h.actual_mw)                                     AS actual_peak_mw
FROM hours h JOIN forecasts f USING (hour_utc)
GROUP BY h.day, f.model
-- only days that are over, and models with a forecast for all of their hours
HAVING COUNT(h.actual_mw) = (SELECT COUNT(*) FROM hours d WHERE d.day = h.day);
"""

SUMMARY = """
SELECT model, COUNT(*) AS days, ROUND(AVG(mape_pct), 2) AS error_pct,
       ROUND(AVG(mae_mw)) AS error_mw, ROUND(AVG(bias_mw)) AS bias_mw
FROM scores GROUP BY model ORDER BY error_pct
"""


def day_of(path: Path) -> date:
    """The day a forecast file is for."""
    return date.fromisoformat(path.stem.removeprefix("forecast_"))


def live_files(folder: Path) -> list[Path]:
    """The forecast files that belong to the live record, oldest first."""
    return [p for p in sorted(folder.glob("forecast_*.csv")) if str(day_of(p)) >= config.LIVE_SINCE]


def _keys(index: pd.DatetimeIndex) -> list[str]:
    return list(index.tz_convert("UTC").strftime("%Y-%m-%d %H:%M:%S"))


def _values(column: pd.Series) -> list[float | None]:
    return [None if pd.isna(v) else float(v) for v in column]


def _add_file(db: sqlite3.Connection, day: str, path: Path) -> None:
    """Put one day's forecast file in the database, replacing an earlier forecast for that day."""
    f = pd.read_csv(path, index_col="hour_utc")
    f.index = pd.to_datetime(f.index, utc=True)
    if "lightgbm_mw" not in f:
        f["lightgbm_mw"] = f["forecast_mw"]  # at first, LightGBM was the only model
    made = {m: f[f"{m}_mw"] for m in lineup.MODELS if f"{m}_mw" in f}
    if set(lineup.IN_AVERAGE) <= set(made):  # only with all its models, so its scores always mean the same
        made[lineup.AVERAGE] = pd.DataFrame({m: made[m] for m in lineup.IN_AVERAGE}).mean(axis=1, skipna=False)
    made["nyiso"] = f["nyiso_forecast_mw"]

    keys = _keys(f.index)
    db.execute("DELETE FROM hours WHERE day = ?", (day,))
    columns = [_values(f[c]) if c in f else [None] * len(f) for c in ("forecast_mw", "low_mw", "high_mw", "temperature_f")]
    db.executemany("INSERT INTO hours (hour_utc, day, hour, forecast_mw, low_mw, high_mw, temperature_f) "
                   "VALUES (?, ?, ?, ?, ?, ?, ?)",
                   zip(keys, [day] * len(f), map(int, f.index.tz_convert(config.LOCAL_TZ).hour), *columns))
    db.executemany("INSERT INTO forecasts VALUES (?, ?, ?)",
                   [(k, m, v) for m, column in made.items() for k, v in zip(keys, _values(column)) if v is not None])


def update(folder: Path, load: pd.Series, nyiso_latest: pd.Series, path: Path | str = DB) -> sqlite3.Connection:
    """Open the database, with every live forecast in `folder` and the actual load known so far.

    NYISO's forecast is as it stood when ours were issued; if it wasn't posted by then, the
    day-ahead file downloaded since fills in. All changes are made, or none.
    """
    db = sqlite3.connect(path, timeout=30)
    try:
        db.execute("PRAGMA foreign_keys = ON")
        db.executescript(SCHEMA)
        with db:
            db.execute("DELETE FROM hours WHERE day < ?", (config.LIVE_SINCE,))  # still in the files
            known = {day for day, in db.execute("SELECT DISTINCT day FROM hours")}
            files = live_files(folder)
            for file in files:
                day = str(day_of(file))
                if day not in known or file == files[-1]:  # the newest may have been made again
                    _add_file(db, day, file)
            hours = pd.to_datetime([h for h, in db.execute("SELECT hour_utc FROM hours")], utc=True)
            if len(hours):
                actual, late = load.reindex(hours).dropna(), nyiso_latest.reindex(hours).dropna()
                db.executemany("UPDATE hours SET actual_mw = ? WHERE hour_utc = ?", zip(_values(actual), _keys(actual.index)))
                db.executemany("INSERT OR IGNORE INTO forecasts VALUES (?, 'nyiso', ?)", zip(_keys(late.index), _values(late)))
    except BaseException:
        db.close()
        raise
    return db


def read_days(db: sqlite3.Connection) -> dict[str, pd.DataFrame]:
    """Each day's hours, with a column for every forecast. Missing ones are empty."""
    hours = pd.read_sql("SELECT * FROM hours ORDER BY hour_utc", db, index_col="hour_utc")
    made = pd.read_sql("SELECT * FROM forecasts", db).pivot(index="hour_utc", columns="model", values="mw")
    f = hours.join(made.reindex(columns=[lineup.AVERAGE, *lineup.MODELS, "nyiso"]))
    f.index = pd.to_datetime(f.index, utc=True)
    numbers = f.columns.difference(["day", "hour"])
    f[numbers] = f[numbers].astype(float)
    return dict(list(f.groupby("day")))


def read_scores(db: sqlite3.Connection) -> pd.DataFrame:
    """The scores with one row per finished day and columns such as chronos_mape_pct."""
    long = pd.read_sql("SELECT * FROM scores ORDER BY day", db)
    out = long.groupby("day")[["hours", "actual_peak_mw"]].max()
    wide = long.pivot(index="day", columns="model", values=list(STATS))
    for name in (lineup.AVERAGE, *lineup.MODELS, "nyiso"):
        for stat in STATS:
            out[f"{name}_{stat}"] = wide[stat, name] if (stat, name) in wide else float("nan")
    return out.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the database of live forecasts a question, in SQL.")
    parser.add_argument("sql", nargs="?", default=SUMMARY, help="default: each forecast's average error so far")
    args = parser.parse_args()
    if not DB.exists():
        raise SystemExit(f"There is no {DB} yet. The daily job makes it.")
    with closing(sqlite3.connect(f"{DB.as_uri()}?mode=ro", uri=True, timeout=30)) as db:  # read-only
        try:
            print(pd.read_sql(args.sql, db).to_string(index=False))
        except (pd.errors.DatabaseError, sqlite3.Error, TypeError) as exc:
            raise SystemExit(f"That didn't work: {exc}") from None


if __name__ == "__main__":
    main()
