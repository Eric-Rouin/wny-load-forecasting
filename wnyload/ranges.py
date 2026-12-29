"""How sure is the forecast? A range that should hold the actual load about 90% of the time.

The range is the forecast plus the usual spread of its own recent errors at that time of day,
the simplest of the methods in experiments/forecast_ranges.py and the best one there. It learns
from the last DAYS days that have errors. Live forecasts provide them once they can be scored;
until there are enough, the rest come from config.REPLAYED_ERRORS, forecasts of recent days
replayed by wnyload.train_models with only what was known at the time.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config, lineup
from .data_nyiso import excluded

DAYS = 60
MIN_DAYS = 21
EDGES = {"low_mw": 0.05, "high_mw": 0.95}
BLOCK_HOURS = 3  # errors are pooled over 3 hours of the day, or there would be too few


def _local_day(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return index.tz_convert(config.LOCAL_TZ).tz_localize(None).normalize()


def past_errors(load: pd.Series, folder: Path) -> pd.Series:
    """Actual load minus forecast, for replayed days and then for live forecasts in `folder`."""
    parts = []
    if config.REPLAYED_ERRORS.exists():
        replayed = pd.read_csv(config.REPLAYED_ERRORS, index_col="hour_utc")["error_mw"]
        replayed.index = pd.to_datetime(replayed.index, utc=True)
        parts.append(replayed[~excluded(replayed.index)])
    for path in sorted(folder.glob("forecast_*.csv")):
        f = pd.read_csv(path, index_col="hour_utc")
        made_from = [f"{m}_mw" for m in lineup.IN_AVERAGE]
        if not set(made_from) <= set(f) or f[made_from].isna().any(axis=None):
            continue  # not the usual average, so its errors are different
        f.index = pd.to_datetime(f.index, utc=True)
        parts.append(load.reindex(f.index) - f["forecast_mw"])
    if not parts:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
    errors = pd.concat(parts).dropna()
    return errors[~errors.index.duplicated(keep="last")].sort_index()  # a live error replaces a replayed one


def around(forecast: pd.Series, errors: pd.Series) -> pd.DataFrame:
    """The range for one day's forecast, or empty columns if too few errors are known.

    The forecast for day D is issued on the morning of D-1, so D-2 is the last day it can use.
    """
    out = pd.DataFrame(float("nan"), index=forecast.index, columns=list(EDGES))
    day = _local_day(errors.index)
    usable = day <= _local_day(forecast.index)[0] - pd.Timedelta(days=2)
    errors, day = errors[usable], day[usable]
    days = day.unique().sort_values()[-DAYS:]
    if len(days) < MIN_DAYS:
        return out
    errors = errors[day.isin(days)]
    block = errors.index.tz_convert(config.LOCAL_TZ).hour // BLOCK_HOURS
    for name, q in EDGES.items():
        usual = errors.groupby(block).quantile(q)
        out[name] = forecast + usual.reindex(forecast.index.tz_convert(config.LOCAL_TZ).hour // BLOCK_HOURS).to_numpy()
    return out
