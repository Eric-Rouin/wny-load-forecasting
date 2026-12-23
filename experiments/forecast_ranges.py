"""python -m experiments.forecast_ranges fit|choose|test  -- how sure is the forecast?

A single number hides how uncertain it is. This tests ways to give a range that the load
should fall in 90% of the time (and a narrower one for 50%):

  past errors     the forecast plus the usual spread of its own errors at that time of day
  quantile        separate models trained to predict the edges of the range (LightGBM's
                  quantile loss), which can be wider on hard days than on easy ones
  adjusted        the quantile models, widened or narrowed until they would have been right the
                  promised share of the time recently ("conformalized quantile regression")

`fit` trains the models for all months, `choose` compares the methods on the months before the
test period, and `test` scores the chosen one on the 24-month test. A range is judged by two
things: does it hold as often as it promises, and how narrow is it. The interval score combines
them (lower is better): the width, plus a penalty for each miss that grows with its size.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from wnyload import config, data_nyiso, models
from wnyload.features import FEATURES

from .solar_and_trend import MONTHS
from .weather_sources import FOLDER, TABLE_ACTUAL, TABLE_DAY_AHEAD, _table

DEV_MONTHS = pd.period_range("2022-11", "2024-10", freq="M")
LEVELS = {90: (0.05, 0.95), 50: (0.25, 0.75)}
EDGES = [q for pair in LEVELS.values() for q in pair]
WINDOWS = (30, 60, 120, 365)  # days of past errors to learn from
METHOD, WINDOW = "past errors", 60  # chosen with `choose`: best in 3 of its 4 comparisons, and the simplest
WEATHER = {"archive": TABLE_ACTUAL, "day_ahead": TABLE_DAY_AHEAD}


def _fit_month(month) -> pd.DataFrame:
    data = _table(TABLE_ACTUAL).dropna(subset=["load_mw", "temperature_2m"])
    hours = data.index[data.index.tz_convert(config.LOCAL_TZ).tz_localize(None).to_period("M") == month]
    train = data[data.index < hours.min() - pd.Timedelta(days=1)]
    fitted = {"point": models.make("lightgbm", threads=3)}
    for q in EDGES:
        fitted[f"q{q}"] = models.make("lightgbm", threads=3).set_params(objective="quantile", alpha=q)
    out = {}
    for name, m in fitted.items():
        m.fit(train[FEATURES], train["load_mw"])
        for weather, table in WEATHER.items():
            out[f"{name}|{weather}"] = m.predict(_table(table).loc[hours, FEATURES])
    return pd.DataFrame(out, index=hours)


def fit() -> None:
    with ProcessPoolExecutor(3) as pool:
        pred = pd.concat(pool.map(_fit_month, [*DEV_MONTHS, *MONTHS]))
    pred.to_parquet(FOLDER / "ranges.parquet")
    print(f"{len(pred):,} hours")


def _recent_quantile(error: pd.Series, q: float, days: int) -> pd.Series:
    """For each hour, the q-quantile of `error` in the same 3-hour block of the day over the
    last `days` full days known at the issue time (through D-2)."""
    local = error.index.tz_convert(config.LOCAL_TZ).tz_localize(None)
    day, block = local.normalize(), local.hour // 3
    days_all = pd.date_range(day.min(), day.max())
    out = pd.Series(np.nan, error.index)
    for b in range(8):
        mask = block == b
        e = pd.Series(error[mask].to_numpy(), day[mask]).sort_index()
        # Stamping each error at the end of its day keeps "the last N days" to whole days.
        rolled = e.rolling(f"{days}D").quantile(q).groupby(level=0).last()
        counts = e.groupby(level=0).size().rolling(f"{days}D").sum()
        rolled[counts < 3 * 21] = np.nan  # wait for three weeks of errors
        out[mask] = rolled.reindex(days_all).shift(2).reindex(day[mask]).to_numpy()
    return out


def ranges(pred: pd.DataFrame, actual: pd.Series, weather: str, method: str, level: int, days: int) -> pd.DataFrame:
    low_q, high_q = LEVELS[level]
    point = pred[f"point|{weather}"]
    low, high = pred[f"q{low_q}|{weather}"], pred[f"q{high_q}|{weather}"]
    if method == "past errors":
        error = actual - point
        return pd.DataFrame({"low": point + _recent_quantile(error, low_q, days),
                             "high": point + _recent_quantile(error, high_q, days)})
    if method == "adjusted":
        miss = np.maximum(low - actual, actual - high)  # how far outside (or, if negative, inside) the range
        extra = _recent_quantile(miss, level / 100, days)
        low, high = low - extra, high + extra
        middle = (low + high) / 2  # a large narrowing must not turn the range inside out
        low, high = np.minimum(low, middle), np.maximum(high, middle)
    return pd.DataFrame({"low": low, "high": high})


def judge(r: pd.DataFrame, actual: pd.Series, level: int) -> dict:
    share = 1 - level / 100
    below, above = (r["low"] - actual).clip(lower=0), (actual - r["high"]).clip(lower=0)
    return {"held_pct": ((below == 0) & (above == 0)).mean() * 100, "width_mw": (r["high"] - r["low"]).mean(),
            "interval_score": (r["high"] - r["low"] + 2 / share * (below + above)).mean()}


def _load() -> tuple[pd.DataFrame, pd.Series, pd.PeriodIndex]:
    pred = pd.read_parquet(FOLDER / "ranges.parquet")
    actual = data_nyiso.load_actuals().reindex(pred.index)
    return pred, actual, pred.index.tz_convert(config.LOCAL_TZ).tz_localize(None).to_period("M")


def choose() -> None:
    pred, actual, month = _load()
    before = month <= DEV_MONTHS[-1]
    pred, actual, month = pred[before], actual[before], month[before]
    rows = []
    # Day-ahead weather forecasts start in February 2024, and errors need three weeks to build up.
    for weather, first in (("archive", "2023-01"), ("day_ahead", "2024-04")):
        p = pred if weather == "archive" else pred[month >= pd.Period("2024-02", "M")]
        y, m = actual.reindex(p.index), p.index.tz_convert(config.LOCAL_TZ).tz_localize(None).to_period("M")
        scored = m >= pd.Period(first, "M")
        for level in LEVELS:
            for method, windows in (("past errors", WINDOWS), ("quantile", (0,)), ("adjusted", WINDOWS)):
                for days in windows:
                    r = ranges(p, y, weather, method, level, days)
                    rows.append({"weather": weather, "level": level, "method": method, "days": days,
                                 **judge(r[scored], y[scored], level)})
    table = pd.DataFrame(rows).round(1)
    table.to_csv(config.REPORTS / "ranges_methods.csv", index=False)
    print(table.to_string(index=False))


def test() -> None:
    pred, actual, month = _load()
    nyiso = data_nyiso.load_nyiso_forecast(1).reindex(pred.index).to_frame("point|day_ahead")
    in_test = month >= MONTHS[0]
    local = pred.index.tz_convert(config.LOCAL_TZ)
    temperature = _table(TABLE_ACTUAL)["temperature_2m"].reindex(pred.index)
    groups = {"all hours": in_test}
    groups |= {f"{a}:00 to {a + 5}:59": in_test & (local.hour >= a) & (local.hour <= a + 5) for a in (0, 6, 12, 18)}
    groups |= {name: in_test & local.month.isin(m) for name, m in
               (("winter", (12, 1, 2)), ("spring", (3, 4, 5)), ("summer", (6, 7, 8)), ("fall", (9, 10, 11)))}
    groups["above 25 C (77 F)"] = in_test & (temperature > 25).to_numpy()
    rows, saved = [], {"forecast": pred["point|day_ahead"], "actual": actual}
    for level, (low_q, high_q) in LEVELS.items():
        r = ranges(pred, actual, "day_ahead", METHOD, level, WINDOW)
        saved |= {f"low{level}": r["low"], f"high{level}": r["high"]}
        rows += [{"forecast": "model", "level": level, "hours": name, **judge(r[g], actual[g], level)} for name, g in groups.items()]
        error, point = actual - nyiso["point|day_ahead"], nyiso["point|day_ahead"]
        r = pd.DataFrame({"low": point + _recent_quantile(error, low_q, WINDOW), "high": point + _recent_quantile(error, high_q, WINDOW)})
        rows.append({"forecast": "nyiso, same method", "level": level, "hours": "all hours", **judge(r[in_test], actual[in_test], level)})
    table = pd.DataFrame(rows).round(1)
    table.to_csv(config.REPORTS / "ranges_test.csv", index=False)
    print(table.to_string(index=False))
    saved = pd.DataFrame(saved)[in_test]
    held = saved["actual"].between(saved["low90"], saved["high90"])
    print("hours without a range:", int(saved.isna().any(axis=1).sum()))
    print("90% range held, by month:", (held.groupby(month[in_test]).mean() * 100).round(0).astype(int).to_dict())
    saved.to_parquet(FOLDER / "ranges_test.parquet")
    chart(saved)


def chart(saved: pd.DataFrame) -> None:
    """The last full week of August in the test: a fixed choice, not a flattering one."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from wnyload import charts

    local = saved.set_index(saved.index.tz_convert(config.LOCAL_TZ).tz_localize(None))
    week = local["2026-08-24":"2026-08-30"]
    blue = charts.COLORS["gbm"]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    fig.subplots_adjust(top=0.74)
    ax.fill_between(week.index, week["low90"], week["high90"], color=blue, alpha=0.16, linewidth=0, label="90% range")
    ax.fill_between(week.index, week["low50"], week["high50"], color=blue, alpha=0.30, linewidth=0, label="50% range")
    ax.plot(week.index, week["forecast"], color=blue, linewidth=2, label="Model")
    ax.plot(week.index, week["actual"], color=charts.INK, linewidth=2, label="Actual")
    ax.set_ylabel("Load (MW)")
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %b %d"))
    ax.margins(x=0.01)
    left = ax.get_position().x0
    fig.suptitle("How sure is the forecast?", x=left, y=0.99, ha="left", fontsize=13, color=charts.INK)
    fig.text(left, 0.875, "Last full week of August 2026, with day-ahead weather forecasts. Ranges come from the last 60 days' errors.",
             color=charts.INK_2, fontsize=9.5)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=4, frameon=False)
    charts._save(fig, "forecast_ranges.png")


if __name__ == "__main__":
    commands = {"fit": fit, "choose": choose, "test": test}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        raise SystemExit(__doc__)
    commands[sys.argv[1]]()
