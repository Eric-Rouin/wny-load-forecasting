"""python -m wnyload.train_transformer [--force]  -- make the transformer file the live job uses.

Run it about twice a year on a computer with a graphics card, in the environment from
requirements-gpu.txt (experiments/transformer.py showed that it ages slowly). It
  1. downloads the newest load and weather data,
  2. checks the recipe: trains on everything up to CHECK_DAYS days ago, forecasts the days since
     with the weather forecasts of the time, and compares that with the current file, LightGBM
     alone and NYISO,
  3. trains again on everything up to the issue time of tomorrow's forecast, so the file can be
     used right away, and writes models/transformer.pt,
  4. writes the errors from step 2 to models/replayed_errors.csv, for the forecast's range.
If the new one does clearly worse than the current file in step 2, nothing is written, unless
--force is given. Commit both files; the server gets them with `git pull` and a rebuild.
"""
from __future__ import annotations

import argparse
import time
from datetime import timedelta

import pandas as pd
import torch

from . import config, data_nyiso, data_weather, models
from .features import FEATURES, build_table
from .forecast import THREADS, get_weather, issue_time, refresh_data
from .transformer import PARAMS, Transformer

CHECK_DAYS = 60
CLEARLY_WORSE = 1.05  # times the current file's error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="write the new files even if the check goes badly")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("No usable graphics card. Use the environment from requirements-gpu.txt.")
    print(f"Training on {torch.cuda.get_device_name(0)}")

    refresh_data()
    load, weather = data_nyiso.load_actuals(), get_weather()
    table = build_table(load, weather)

    # The check: the last CHECK_DAYS finished days, as they would have been forecast
    last = config.local_today() - timedelta(days=1)
    days = pd.date_range(end=pd.Timestamp(last), periods=CHECK_DAYS)
    first_hour = days[0].tz_localize(config.LOCAL_TZ)
    past = table[table.index < first_hour - pd.Timedelta(days=1)]
    ahead = data_weather.fetch_day_ahead((days[0] - pd.Timedelta(days=6)).date(), last + timedelta(days=1))
    then = build_table(load, ahead.combine_first(weather))

    fresh = Transformer(**PARAMS).fit(past).predict(then, days)
    rows = past.dropna(subset=["load_mw", "temperature_2m"])
    lightgbm = models.make("lightgbm", threads=THREADS).fit(rows[FEATURES], rows["load_mw"])
    pred = pd.DataFrame({"LightGBM alone": lightgbm.predict(then.loc[fresh.index, FEATURES])}, index=fresh.index)
    pred["new recipe + LightGBM"] = (fresh + pred["LightGBM alone"]) / 2
    if config.TRANSFORMER.exists():
        try:
            current = Transformer.load(config.TRANSFORMER, device="cuda")
        except ValueError as exc:  # the model inputs have changed since
            print(f"The current file isn't compared: {exc}")
        else:
            if current.trained_through <= past.index[-1] + pd.Timedelta(days=1):
                pred["current file + LightGBM"] = (current.predict(then, days) + pred["LightGBM alone"]) / 2
            else:
                print("The current file has already trained on some of the check days, so it isn't compared.")
    pred["NYISO"] = data_nyiso.load_nyiso_forecast(1).reindex(pred.index)
    both = pred.assign(actual=load.reindex(pred.index)).dropna()
    actual = both.pop("actual")
    mape = both.sub(actual, axis=0).abs().div(actual, axis=0).mean() * 100
    print(f"\nAverage error, {days[0]:%b %d} to {days[-1]:%b %d, %Y} ({len(both):,} hours)")
    print(mape.sort_values().map("{:.2f}%".format).to_string())
    old = mape.get("current file + LightGBM")
    if old is not None and mape["new recipe + LightGBM"] > old * CLEARLY_WORSE and not args.force:
        raise SystemExit("\nThe new one is clearly worse, so nothing was saved. Use --force to save it anyway.")

    started = time.perf_counter()
    end = min(load.last_valid_index() + pd.Timedelta(hours=1), issue_time(config.local_today() + timedelta(days=1)))
    finished = table[table.index < end]
    model = Transformer(**PARAMS).fit(finished)
    model.save(config.TRANSFORMER, trained_through=end)
    errors = (actual - both["new recipe + LightGBM"]).rename("error_mw").round(1)
    errors.to_csv(config.REPLAYED_ERRORS, index_label="hour_utc")
    print(f"\nTrained on {len(finished):,} hours in {time.perf_counter() - started:.0f} s")
    print(f"Saved {config.TRANSFORMER} and {config.REPLAYED_ERRORS.name}. Commit both.")


if __name__ == "__main__":
    main()
