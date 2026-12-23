"""Hourly weather for Buffalo from Open-Meteo (free, no API key).

- archive API: historical reanalysis, used for training and backtests
- forecast API: weather forecasts, used by the live daily job
- previous-runs API: what the forecasts said a day or two earlier, for replaying past days

Live forecasts are the average of six weather services, which beat any single one
(experiments/weather_sources.py).

Caveat worth knowing (and mentioning in interviews): training on observed /
reanalysis weather but forecasting with *forecast* weather makes the backtest
slightly optimistic, because real weather forecasts have their own errors.
"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import requests

from . import config

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
# The US, European, German, Canadian, Japanese and French weather services
SERVICES = ["gfs_seamless", "ecmwf_ifs025", "icon_seamless", "gem_seamless", "jma_seamless", "meteofrance_seamless"]


def _request(url: str, params: dict) -> pd.DataFrame:
    base = {
        "latitude": config.WEATHER_LAT,
        "longitude": config.WEATHER_LON,
        "hourly": ",".join(config.WEATHER_VARS),
        "timezone": "GMT",
    }
    r = requests.get(url, params={**base, **params}, timeout=120)
    r.raise_for_status()
    hourly = r.json()["hourly"]
    df = pd.DataFrame(hourly)
    df.index = pd.to_datetime(df.pop("time")).dt.tz_localize("UTC")
    return df


HISTORY = config.DATA_RAW / "weather_history.parquet"
ARCHIVE_LAG_DAYS = 6  # the archive lags real time by a few days


def download_history(start: str = config.START_DATE, end: date | None = None) -> pd.DataFrame:
    """Fetch history year by year and cache to data/raw/weather_history.parquet."""
    end = end or config.local_today() - timedelta(days=ARCHIVE_LAG_DAYS)
    out = HISTORY
    out.parent.mkdir(parents=True, exist_ok=True)

    chunks = []
    year_start = pd.Timestamp(start).date()
    while year_start <= end:
        year_end = min(date(year_start.year, 12, 31), end)
        print(f"  weather {year_start} to {year_end}")
        chunks.append(_request(ARCHIVE_URL, {"start_date": str(year_start), "end_date": str(year_end)}))
        year_start = year_end + timedelta(days=1)

    df = pd.concat(chunks).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df.to_parquet(out)
    return df


def average_services(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Hour by hour mean of the services that have a value (some lack a variable, or start late)."""
    return pd.concat(frames).groupby(level=0).mean()


def _of_service(df: pd.DataFrame, service: str) -> pd.DataFrame:
    """One service's columns from a request for several, under their plain names."""
    names = {f"{v}_{service}": v for v in config.WEATHER_VARS}
    return df.reindex(columns=list(names)).rename(columns=names).astype(float)


def fetch_forecast(past_days: int = 7, forecast_days: int = 3) -> pd.DataFrame:
    """Recent past plus forecast hours, for the live job: the average of SERVICES.

    If they can't be had, or leave gaps, Open-Meteo's own pick of one service fills in.
    """
    period = {"past_days": past_days, "forecast_days": forecast_days}
    try:
        df = _request(FORECAST_URL, {**period, "models": ",".join(SERVICES)})
        parts = {s: _of_service(df, s) for s in SERVICES}
        parts = {s: p for s, p in parts.items() if p["temperature_2m"].notna().any()}
        if len(parts) < len(SERVICES):
            print(f"Warning: weather from only {len(parts)} of {len(SERVICES)} services: {', '.join(parts) or 'none'}")
        average = average_services(list(parts.values()))
        if average.notna().all(axis=None):
            return average
    except (requests.RequestException, KeyError, ValueError) as exc:
        print(f"Warning: no weather from the six services ({type(exc).__name__}); using a single one")
        average = pd.DataFrame(columns=config.WEATHER_VARS, dtype=float)
    return average.combine_first(_request(FORECAST_URL, period).astype(float))


def fetch_day_ahead(start: date, end: date) -> pd.DataFrame:
    """What SERVICES had forecast for each hour by 9 AM the day before, averaged.

    A value stamped "previous day 1" comes from a run about 24 hours before its hour. That is
    early enough only for hours up to 6 AM; later ones need the run from two days before.
    """
    parts = []
    for service in SERVICES:
        names = [f"{v}_previous_day{d}" for v in config.WEATHER_VARS for d in (1, 2)]
        df = _request(PREVIOUS_RUNS_URL, {"start_date": str(start), "end_date": str(end),
                                          "hourly": ",".join(names), "models": service}).astype(float)
        early = df.index.tz_convert(config.LOCAL_TZ).hour <= 6
        parts.append(pd.DataFrame({v: df[f"{v}_previous_day1"].where(early, df[f"{v}_previous_day2"])
                                   for v in config.WEATHER_VARS}))
    return average_services(parts)


def update_history(overlap_days: int = 10) -> pd.DataFrame:
    """Extend the cached history to the archive's latest day (download it all if missing).

    The last `overlap_days` already cached are fetched again, since the archive revises
    its most recent days.
    """
    if not HISTORY.exists():
        return download_history()
    old = load_history()
    end = config.local_today() - timedelta(days=ARCHIVE_LAG_DAYS)
    start = (old.index.max() - pd.Timedelta(days=overlap_days)).date()
    if start > end:
        return old
    print(f"  weather {start} to {end}")
    new = _request(ARCHIVE_URL, {"start_date": str(start), "end_date": str(end)}).dropna(how="all")
    df = pd.concat([old, new]).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df.to_parquet(HISTORY)
    return df


def load_history() -> pd.DataFrame:
    return pd.read_parquet(HISTORY)
