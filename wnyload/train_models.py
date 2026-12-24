"""python -m wnyload.train_models [--only transformer|chronos] [--force]  -- make the files the live job uses.

Two of the models are too slow to train every morning. Run this about twice a year on a computer
with a graphics card, in the environment from requirements-gpu.txt. It
  1. downloads the newest load and weather data,
  2. checks both recipes: trains on everything up to CHECK_DAYS days ago, forecasts the days since
     with the weather forecasts of the time, and compares that with the current files, LightGBM
     and NYISO,
  3. trains again on everything up to the issue time of tomorrow's forecast, so the files can be
     used right away: models/transformer.pt, and for Chronos-2 models/chronos-2.json and a large
     file to publish as a GitHub release (this prints the steps),
  4. writes the headline forecast's errors from step 2 to models/replayed_errors.csv, for its range.
If a new model does clearly worse than its current file in step 2, nothing is written, unless
--force is given. Commit the files in models/; the server gets them with `git pull` and a rebuild,
and downloads the release by itself.
"""
from __future__ import annotations

import argparse
import time
from datetime import timedelta

import pandas as pd
import torch

from . import config, data_nyiso, data_weather, gpu_memory, lineup, models, pretrained
from .features import FEATURES, build_table
from .forecast import THREADS, get_weather, issue_time, refresh_data
from .transformer import PARAMS, Transformer

CHECK_DAYS = 60
CLEARLY_WORSE = 1.05  # times the current file's error
SCRATCH = config.DATA_PROCESSED / "training"


def _current(name: str, then: pd.DataFrame, days: pd.DatetimeIndex, before: pd.Timestamp) -> pd.Series | None:
    """The current file's forecast of the check days, unless it has already trained on some of them."""
    if not (config.TRANSFORMER if name == "transformer" else config.CHRONOS).exists():
        return None
    try:
        if name == "transformer":
            model = Transformer.load(config.TRANSFORMER, device="cuda")
            end = model.trained_through
        else:
            end = pretrained.trained_through()
        if end > before + pd.Timedelta(days=1):
            print(f"The current {name} file has already trained on some of the check days, so it isn't compared.")
            return None
        if name == "transformer":
            return model.predict(then, days)
        return pretrained.predict(pretrained.load(pretrained.fetch(), "cuda"), then, days)
    except (ValueError, OSError) as exc:  # the model inputs have changed since, or the file is gone
        print(f"The current {name} file isn't compared: {exc}")
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=("transformer", "chronos"), help="check both, but write only this one")
    parser.add_argument("--force", action="store_true", help="write the new files even if the check goes badly")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("No usable graphics card. Use the environment from requirements-gpu.txt.")
    if not config.CHRONOS_ORIGINAL.exists():
        raise SystemExit(f"Chronos-2 is missing. Put the files of huggingface.co/amazon/chronos-2 in {config.CHRONOS_ORIGINAL}.")
    print(f"Training on {torch.cuda.get_device_name(0)}", flush=True)
    gpu_memory.guard()
    chosen = [args.only] if args.only else ["transformer", "chronos"]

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

    started = time.perf_counter()
    pred = pretrained.predict(pretrained.fine_tune(past, SCRATCH), then, days).to_frame("chronos")
    torch.cuda.empty_cache()
    print(f"Chronos-2 checked in {time.perf_counter() - started:.0f} s", flush=True)
    pred["transformer"] = Transformer(**PARAMS).fit(past).predict(then, days)
    torch.cuda.empty_cache()
    rows = past.dropna(subset=["load_mw", "temperature_2m"])
    lightgbm = models.make("lightgbm", threads=THREADS).fit(rows[FEATURES], rows["load_mw"])
    pred["lightgbm"] = lightgbm.predict(then.loc[pred.index, FEATURES])
    pred[lineup.AVERAGE] = pred[list(lineup.IN_AVERAGE)].mean(axis=1)
    for name in chosen:
        if (made := _current(name, then, days, past.index[-1])) is not None:
            pred[f"current {name} file"] = made
    pred["nyiso"] = data_nyiso.load_nyiso_forecast(1).reindex(pred.index)
    both = pred.assign(actual=load.reindex(pred.index)).dropna()
    actual = both.pop("actual")
    mape = both.sub(actual, axis=0).abs().div(actual, axis=0).mean() * 100
    print(f"\nAverage error, {days[0]:%b %d} to {days[-1]:%b %d, %Y} ({len(both):,} hours)")
    print(mape.sort_values().map("{:.2f}%".format).to_string(), flush=True)
    worse = [m for m in chosen if mape[m] > mape.get(f"current {m} file", float("inf")) * CLEARLY_WORSE]
    if worse and not args.force:
        raise SystemExit(f"\nClearly worse than the current file: {', '.join(worse)}. Nothing was saved. Use --force to save anyway.")

    end = min(load.last_valid_index() + pd.Timedelta(hours=1), issue_time(config.local_today() + timedelta(days=1)))
    finished = table[table.index < end]
    print(f"\nTraining on {len(finished):,} hours", flush=True)
    if "transformer" in chosen:
        Transformer(**PARAMS).fit(finished).save(config.TRANSFORMER, trained_through=end)
        torch.cuda.empty_cache()
        print(f"Saved {config.TRANSFORMER}")
    if "chronos" in chosen:
        file = pretrained.save(pretrained.fine_tune(finished, SCRATCH), end, config.local_today())
        tag = pretrained.about()["url"].split("/")[-2]
        print(f"Saved {config.CHRONOS}\nTo publish it: make a GitHub release with the tag {tag} and attach\n  {file}\n"
              f"renamed to {pretrained.WEIGHTS}. Until then, only this computer can use it.")
    (actual - both[lineup.AVERAGE]).rename("error_mw").round(1).to_csv(config.REPLAYED_ERRORS, index_label="hour_utc")
    print(f"Saved {config.REPLAYED_ERRORS}. Commit the changed files in models/.")


if __name__ == "__main__":
    main()
