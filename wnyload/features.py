"""Build the modeling table: one row per target hour, features known at issue time.

Leakage rule: the forecast for day D is issued at config.ISSUE_HOUR local time
on day D-1, so every load-based feature must come from hours that had finished
by then. Weather features use the target hour's weather; in production that is
a weather *forecast* (see data_weather.py for the caveat).
"""
from __future__ import annotations

from datetime import date, timedelta

import holidays
import numpy as np
import pandas as pd
from dateutil.easter import easter

from . import config

BASE_TEMP_C = 18.3  # 65 F, the usual heating/cooling degree base

# The public holidays that really lower demand, by 5-11%. On the others, such as Columbus Day and
# Juneteenth, demand is about normal, so they count as ordinary days.
BIG_HOLIDAYS = {"New Year's Day", "Memorial Day", "Independence Day", "Labor Day", "Thanksgiving Day", "Christmas Day"}


def holiday_sizes(years: range) -> dict[date, float]:
    """How much of a holiday each special day is, from 0 (ordinary) to 1.

    Days off for a big holiday, and the day after Thanksgiving, count as 1. Christmas Eve, New
    Year's Eve, Good Friday and Easter lower demand about half as much, and the days between
    Christmas and New Year a little. Measured in experiments/holiday_effects.py.
    """
    sizes = {}
    for y in years:
        sizes |= {date(y, 12, d): 0.25 for d in range(26, 31)}
        sizes |= {d: 0.5 for d in (date(y, 12, 24), date(y, 12, 31), easter(y), easter(y) - timedelta(days=2))}
    for day, names in holidays.country_holidays("US", subdiv="NY", years=years).items():
        names = {n.replace(" (observed)", "") for n in names.split("; ")}
        if names & BIG_HOLIDAYS:
            sizes[day] = 1.0
        if "Thanksgiving Day" in names:
            sizes[day + timedelta(days=1)] = 1.0
    return sizes


def special_day(day: date) -> str | None:
    """The day's holiday, if any, including the unofficial ones that lower demand."""
    official = holidays.country_holidays("US", subdiv="NY", years=[day.year]).get(day)
    if official:
        return official
    before = holidays.country_holidays("US", subdiv="NY", years=[day.year]).get(day - timedelta(days=1), "")
    if "Thanksgiving" in before:
        return "Day after Thanksgiving"
    if day == easter(day.year):
        return "Easter"
    if day == easter(day.year) - timedelta(days=2):
        return "Good Friday"
    if day.month == 12 and day.day >= 24:
        return {24: "Christmas Eve", 31: "New Year's Eve"}.get(day.day, "Between Christmas and New Year")
    return None


HOLIDAY_INPUTS = {"holiday": 0, "holiday_d1": 1, "holiday_d2": 2, "holiday_d7": 7}  # days before the target


def build_table(load: pd.Series, weather: pd.DataFrame) -> pd.DataFrame:
    idx = pd.date_range(load.index.min(), load.index.max(), freq="h", tz="UTC")
    load = load.reindex(idx)
    df = pd.DataFrame(index=idx)
    df["load_mw"] = load

    local = idx.tz_convert(config.LOCAL_TZ)
    wall = local.tz_localize(None)
    day = wall.normalize()

    # Calendar
    df["hour"] = wall.hour
    df["dow"] = wall.dayofweek
    df["month"] = wall.month
    doy = wall.dayofyear.to_numpy()
    # Years since the data starts. Demand drifts (rooftop solar lowers midday load a bit more
    # every year), and without this the model averages old years in with recent ones.
    df["years"] = (day - pd.Timestamp(config.START_DATE)).days / 365.25
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["is_weekend"] = (wall.dayofweek >= 5).astype(int)
    # Also for the days that the load inputs below come from: a load from a holiday is a poor guide
    # to an ordinary day, and the other way around.
    sizes = holiday_sizes(range(wall.year.min() - 1, wall.year.max() + 1))
    for name, back in HOLIDAY_INPUTS.items():
        df[name] = [sizes.get(d, 0.0) for d in (day - pd.Timedelta(days=back)).date]

    # Load lags that are always known at issue time (D-1, ISSUE_HOUR).
    df["load_same_hour_d2"] = load.shift(48)
    df["load_same_hour_d7"] = load.shift(168)

    # Same hour yesterday is only known for hours that finished before issue time. Compared as
    # real moments, not clock hours, so it also holds on the 25-hour day when clocks go back.
    issue = (day - pd.Timedelta(days=1) + pd.Timedelta(hours=config.ISSUE_HOUR)).tz_localize(config.LOCAL_TZ)
    known_yesterday = idx - pd.Timedelta(hours=23) <= issue
    df["load_same_hour_d1"] = load.shift(24).where(known_yesterday)

    # Last observed hour before issue time (D-1 at ISSUE_HOUR-1), and mean of day D-2.
    last_known_wall = day - pd.Timedelta(days=1) + pd.Timedelta(hours=config.ISSUE_HOUR - 1)
    last_known_utc = last_known_wall.tz_localize(config.LOCAL_TZ, nonexistent="shift_forward", ambiguous=True).tz_convert("UTC")
    df["load_last_known"] = load.reindex(last_known_utc).to_numpy()

    by_day = load.groupby(local.tz_localize(None).normalize())
    daily_mean = by_day.mean().where(by_day.count() >= 23)  # the mean of half a day would mislead
    df["load_mean_d2"] = daily_mean.reindex(day - pd.Timedelta(days=2)).to_numpy()

    # Weather for the target hour
    w = weather.reindex(idx)
    for col in config.WEATHER_VARS:
        if col in w:
            df[col] = w[col]
    if "shortwave_radiation" in w:
        # Open-Meteo's sunlight is the average of the hour *before* its timestamp, while load
        # is stamped at the start of its hour, so the target hour's sunlight is one row later.
        next_hour = weather["shortwave_radiation"].reindex(idx + pd.Timedelta(hours=1))
        df["shortwave_radiation"] = next_hour.to_numpy()
    if "temperature_2m" in w:
        t = w["temperature_2m"]
        df["hdd"] = (BASE_TEMP_C - t).clip(lower=0)
        df["cdd"] = (t - BASE_TEMP_C).clip(lower=0)
        df["temp_mean_24h"] = t.rolling(24, min_periods=12).mean()  # buildings respond slowly
        df["temp_x_hour_cdd"] = df["cdd"] * (df["hour"].between(12, 20)).astype(int)

    return df


FEATURES = [
    "hour", "dow", "month", "years", "doy_sin", "doy_cos", "is_weekend",
    "load_same_hour_d1", "load_same_hour_d2", "load_same_hour_d7",
    "load_last_known", "load_mean_d2",
    *config.WEATHER_VARS, "hdd", "cdd", "temp_mean_24h", "temp_x_hour_cdd",
    *HOLIDAY_INPUTS,
]
