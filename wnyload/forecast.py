"""python -m wnyload.forecast [--day YYYY-MM-DD]  -- forecast every hour of one day.

The default target is tomorrow. Every model in wnyload/lineup.py makes its own forecast:
  chronos       Chronos-2, a pretrained model fine-tuned now and then on a graphics card
  transformer   a small one of our own, trained the same way (wnyload.train_models)
  the others    retrained here on everything observed before the issue time (config.ISSUE_HOUR
                local time on the day before the target)
The headline forecast is the average of the two in lineup.IN_AVERAGE. A model that fails is left
out, and if it was one of those two, the headline comes from the other. Those two are also left
out for past days they have already trained on, so the same command can be pointed at a past
day and checked fairly against what actually happened.

Weather for the target day comes from Open-Meteo's forecast API. For a past day the
archive (reanalysis) is used where it exists, which makes that check a bit optimistic.
"""
from __future__ import annotations

import argparse
import os
import time
from datetime import date, timedelta

import pandas as pd

from . import charts, config, data_nyiso, data_weather, lineup, models, ranges
from .features import FEATURES, build_table

FORECASTS = config.REPORTS / "forecasts"
LIVE_FORECASTS = config.REPORTS / "live" / "forecasts"  # written only by wnyload.daily
THREADS = max(1, (os.cpu_count() or 2) // 2)  # one per core on processors that count each core twice


def issue_time(day: date) -> pd.Timestamp:
    """UTC moment the forecast for `day` is issued: ISSUE_HOUR local on the day before."""
    local = pd.Timestamp(day - timedelta(days=1)) + pd.Timedelta(hours=config.ISSUE_HOUR)
    return local.tz_localize(config.LOCAL_TZ).tz_convert("UTC")


def target_hours(day: date) -> pd.DatetimeIndex:
    """UTC hour-beginnings of every local hour of `day` (23 or 25 on DST change days)."""
    start = pd.Timestamp(day).tz_localize(config.LOCAL_TZ)
    end = pd.Timestamp(day + timedelta(days=1)).tz_localize(config.LOCAL_TZ)
    return pd.date_range(start, end, freq="h", inclusive="left").tz_convert("UTC")


def get_weather() -> pd.DataFrame:
    """Archive weather where it exists, Open-Meteo forecast for the recent past and next days."""
    history = data_weather.load_history()
    recent = data_weather.fetch_forecast(past_days=14, forecast_days=3)
    return history.combine_first(recent)


def refresh_data() -> None:
    """Bring the cached data up to date.

    NYISO: download any missing months and re-download the current and previous month
    (older months stay cached). Weather: extend the archive history. On a fresh machine
    this downloads everything.
    """
    print("Refreshing NYISO load and forecasts")
    data_nyiso.download("palIntegrated", refresh_months=2)
    data_nyiso.download("isolf", refresh_months=2)
    print("Refreshing weather history")
    data_weather.update_history()


def transformer_forecast(table: pd.DataFrame, day: date) -> pd.Series:
    """The saved transformer's forecast. Raises if it can't make a complete and fair one."""
    from .transformer import Transformer  # needs PyTorch, which LightGBM's half doesn't

    model = Transformer.load(config.TRANSFORMER)
    if model.trained_through > issue_time(day):
        raise ValueError(f"it was trained on data up to {model.trained_through:%Y-%m-%d}, after this forecast's issue time")
    out = model.predict(table, pd.DatetimeIndex([pd.Timestamp(day)])).reindex(target_hours(day))
    if out.isna().any():
        raise ValueError("it left some hours empty")
    return out


def chronos_forecast(table: pd.DataFrame, day: date) -> pd.Series:
    """The fine-tuned Chronos-2's forecast, on the same terms."""
    from . import pretrained  # needs PyTorch and chronos-forecasting

    if (end := pretrained.trained_through()) > issue_time(day):
        raise ValueError(f"it was trained on data up to {end:%Y-%m-%d}, after this forecast's issue time")
    model = pretrained.load(pretrained.fetch())
    out = pretrained.predict(model, table, pd.DatetimeIndex([pd.Timestamp(day)])).reindex(target_hours(day))
    if out.isna().any():
        raise ValueError("it left some hours empty")
    return out


SAVED_MODELS = {"chronos": chronos_forecast, "transformer": transformer_forecast}


def headline(out: pd.DataFrame) -> pd.Series:
    """The average of lineup.IN_AVERAGE, or of whichever models did run if neither of those did."""
    ran = [m for m in lineup.MODELS if out[f"{m}_mw"].notna().all()]
    chosen = [m for m in lineup.IN_AVERAGE if m in ran] or ran
    return out[[f"{m}_mw" for m in chosen]].mean(axis=1)


def forecast_day(day: date, refresh: bool = True) -> tuple[pd.DataFrame, pd.Series]:
    """Hourly forecast for `day`, plus the full actual-load series it was built from.

    `out.attrs` records how many hours the models trained on, the last load hour they could
    see, the high temperature a week before `day`, and "warnings" about any that didn't work.
    """
    if refresh:
        refresh_data()
    load = data_nyiso.load_actuals()
    issue = issue_time(day)
    hours = target_hours(day)

    # Only load that had finished by the issue time is visible to the model.
    known = load[load.index + pd.Timedelta(hours=1) <= issue]
    if known.index.max() < issue - pd.Timedelta(hours=1):
        print(f"Warning: load data only runs through {known.index.max():%Y-%m-%d %H:%M} UTC; "
              "the most recent-load features will be missing.")

    weather = get_weather()
    missing = weather.reindex(hours)["temperature_2m"].isna().sum()
    if missing:
        raise SystemExit(f"No weather for {missing} of {len(hours)} target hours; "
                         f"Open-Meteo only forecasts a few days ahead.")

    # Two hours past the day's end: the transformer always looks 40 hours ahead (it hides the extra).
    ahead = pd.date_range(issue, hours[-1] + pd.Timedelta(hours=2), freq="h")
    table = build_table(known.reindex(known.index.union(ahead)), weather)
    train = table[table.index < issue].dropna(subset=["load_mw", "temperature_2m"])
    out = pd.DataFrame(index=hours)
    out["forecast_mw"] = float("nan")  # keeps it the first column
    warnings = []
    for name in lineup.MODELS:
        started = time.perf_counter()
        try:
            if name in SAVED_MODELS:
                out[f"{name}_mw"] = SAVED_MODELS[name](table, day)
            else:
                model = models.make(name, threads=THREADS).fit(train[FEATURES], train["load_mw"])
                out[f"{name}_mw"] = model.predict(table.loc[hours, FEATURES])
            print(f"  {name}: {time.perf_counter() - started:.0f} s")
        except Exception as exc:  # whatever went wrong, the other models still have a forecast
            out[f"{name}_mw"] = float("nan")
            warnings.append(f"{name} not used: {exc}")
            print(f"Warning: {warnings[-1]}")
    out["forecast_mw"] = headline(out)
    if out["forecast_mw"].isna().any():
        raise SystemExit("No model could make a forecast. " + "; ".join(warnings))
    out[list(ranges.EDGES)] = ranges.around(out["forecast_mw"], ranges.past_errors(load, LIVE_FORECASTS))
    try:
        out["nyiso_forecast_mw"] = data_nyiso.load_nyiso_forecast(days_ahead=1, since=day).reindex(hours)
    except ValueError:
        out["nyiso_forecast_mw"] = float("nan")
    out["actual_mw"] = load.reindex(hours)
    out["temperature_f"] = weather.reindex(hours)["temperature_2m"] * 9 / 5 + 32
    week_ago = weather["temperature_2m"].reindex(target_hours(day - timedelta(days=7)))
    out.attrs["high_last_week_f"] = None if week_ago.isna().any() else float(week_ago.max() * 9 / 5 + 32)
    out.attrs["train_hours"] = len(train)
    out.attrs["load_through"] = known.index.max()
    out.attrs["warnings"] = warnings
    print(f"Trained on {len(train):,} hours observed before {issue.tz_convert(config.LOCAL_TZ):%Y-%m-%d %H:%M %Z}")
    return out, load


def save(day: date, out: pd.DataFrame, load: pd.Series, folder=FORECASTS) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    table = out.copy()
    table.insert(0, "hour_local", table.index.tz_convert(config.LOCAL_TZ).strftime("%Y-%m-%d %H:%M %Z"))
    table.round(1).to_csv(folder / f"forecast_{day}.csv", index_label="hour_utc")
    recent = load[(load.index >= out.index[0] - pd.Timedelta(days=3)) & (load.index < out.index[0])]
    charts.forecast_chart(out, recent, folder / f"forecast_{day}.png")


def report(day: date, out: pd.DataFrame) -> None:
    local = out.index.tz_convert(config.LOCAL_TZ)
    peak = out["forecast_mw"].idxmax()
    print(f"\nZone A (West) forecast for {day:%A %Y-%m-%d}")
    print(f"  Peak {out['forecast_mw'].max():,.0f} MW at {peak.tz_convert(config.LOCAL_TZ):%H:%M}, "
          f"low {out['forecast_mw'].min():,.0f} MW, total {out['forecast_mw'].sum() / 1000:,.1f} GWh")
    shown = out.set_index(local.strftime("%H:%M")).round(0)
    print(shown.to_string(na_rep="-"))
    for col, name in [("forecast_mw", "Headline forecast"), *((f"{m}_mw", m) for m in lineup.MODELS),
                      ("nyiso_forecast_mw", "NYISO")]:
        both = out[["actual_mw", col]].dropna()
        if len(both):
            mape = ((both[col] - both["actual_mw"]).abs() / both["actual_mw"]).mean() * 100
            print(f"  {name} error so far: {mape:.2f}% MAPE over {len(both)} hours")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--day", type=date.fromisoformat, default=config.local_today() + timedelta(days=1),
                        help="target day, YYYY-MM-DD (default: tomorrow)")
    parser.add_argument("--no-refresh", action="store_true", help="skip downloading new NYISO and weather data")
    args = parser.parse_args()

    out, load = forecast_day(args.day, refresh=not args.no_refresh)
    save(args.day, out, load)
    report(args.day, out)
    print(f"\nSaved to {FORECASTS}")


if __name__ == "__main__":
    main()
