"""python -m experiments.pretrained choose|tune|test|report|speed  -- can a model that never saw Buffalo compete?

Chronos-2 (Amazon, 120 million parameters, October 2025) was trained on many thousands of other
time series. It forecasts by reading the recent past, here three months of hourly load with the
weather and calendar beside it, and needs no training on this data, though it can be fine-tuned.
The code that runs it is wnyload/pretrained.py, which the live job uses too.

  choose  as downloaded: which inputs, and how much history? Scored on the 8 months used to tune
          the other models, all before the test period, with the weather that happened
  tune    the 24 months before the test, as downloaded and after fine-tuning on the load up to
          October 2022: tune "as downloaded", tune "full, faster" and so on. Then `tune` alone
          compares them. The choices are copied into CHOICE and TUNED by hand
  test    the choices, once, on the 24-month test the other models had, with day-ahead weather from
          six services: test "as downloaded", then test 2024-11, 2025-05, 2025-11 and 2026-05, which
          fine-tune the original again every six months
  report  compares the saved test forecasts with the other models
  speed   how long one day's forecast takes on the processor

Everything is saved as it finishes. Run it after experiments.holiday_effects, in the environment from
requirements-gpu.txt (`tune` also needs peft), and with the files of huggingface.co/amazon/chronos-2
(revision 915ec43) in data/raw/experiments/chronos-2.
"""
from __future__ import annotations

import sys
import time

import pandas as pd

from wnyload import config, data_nyiso, gpu_memory, pretrained
from wnyload.pretrained import INPUTS as EVERYTHING, fine_tune, predict

from .demand_drift import DEV_MONTHS
from .holiday_effects import CHOICE as HOLIDAYS, MODELS, PAIR, local_days, saved, version_table
from .model_comparison import TUNE_MONTHS, range_of_difference
from .solar_and_trend import CACHE, MONTHS
from .weather_sources import TABLE_ACTUAL, TABLE_DAY_AHEAD

SAVED = CACHE / "pretrained"
WEATHER = [*config.WEATHER_VARS, "temp_mean_24h"]
CALENDAR = ["is_weekend", "holiday"]
INPUTS = {"load only": [], "weather": WEATHER, "weather and calendar": WEATHER + CALENDAR,
          "temperature and calendar": ["temperature_2m", "temp_mean_24h", *CALENDAR],
          "everything": EVERYTHING}
YEAR = 8192  # hours: the most it can read, about 11 months
# inputs and hours of history
CHOOSE = {**{f"{name}, 11 months": (name, YEAR) for name in INPUTS},
          "everything, 3 months": ("everything", 2048),
          "weather and calendar, 3 months": ("weather and calendar", 2048),
          "weather and calendar, 3 weeks": ("weather and calendar", 512)}


CHOICE = ("everything", 2048)  # 11 months did no better for four times the work
TUNE = {"light": {"finetune_mode": "lora", "learning_rate": 1e-5, "num_steps": 500},
        "light, faster": {"finetune_mode": "lora", "learning_rate": 1e-4, "num_steps": 500},
        "full": {"learning_rate": 1e-5, "num_steps": 500},
        "full, faster": {"learning_rate": 3e-5, "num_steps": 500}}
TUNED = "full, faster"  # and wnyload.pretrained.SETTINGS


def original(device: str = "cuda"):
    return pretrained.load(config.CHRONOS_ORIGINAL, device)


def days_of(months) -> pd.DatetimeIndex:
    every = pd.date_range(months[0].start_time, months[-1].end_time.normalize())
    return every[every.to_period("M").isin(months)]


def score(p: pd.DataFrame) -> pd.DataFrame:
    y = version_table(TABLE_ACTUAL, HOLIDAYS)[0]["load_mw"]
    p = p.dropna()
    y = y.reindex(p.index)
    ape = p.sub(y, axis=0).abs().div(y, axis=0) * 100
    return pd.DataFrame({"error_pct": ape.mean().round(3), "bias_mw": p.sub(y, axis=0).mean().round(1)})


def others(stage: str) -> pd.DataFrame:
    names = MODELS if stage == "test" else ("lightgbm", "transformer")
    files = {"lightgbm": "choose", "transformer": "confirm"}
    p = pd.DataFrame({m: saved("test" if stage == "test" else files[m], m, HOLIDAYS) for m in names})
    p["average"] = p[list(PAIR)].mean(axis=1, skipna=False)
    return p


def run(stage: str, name: str, make) -> pd.Series:
    """A saved run, or make it now, so an interrupted command can go on where it stopped."""
    path = SAVED / f"{stage}_{name}.parquet"
    if not path.exists():
        started = time.perf_counter()
        make().to_frame("mw").to_parquet(path)
        print(f"{name}: {time.perf_counter() - started:.0f} s", flush=True)
    return pd.read_parquet(path)["mw"]


def with_mixes(p: pd.DataFrame, names) -> pd.DataFrame:
    """Also averaged with the models in the site's headline forecast."""
    for name in names:
        p[f"{name} + transformer"] = p[[name, "transformer"]].mean(axis=1, skipna=False)
        p[f"{name} + LightGBM"] = p[[name, "lightgbm"]].mean(axis=1, skipna=False)
        p[f"{name} + LightGBM + transformer"] = p[[name, "lightgbm", "transformer"]].mean(axis=1, skipna=False)
    return p


def choose() -> None:
    table, model = version_table(TABLE_ACTUAL, HOLIDAYS)[0], original()
    runs = {name: run("choose", name, lambda: predict(model, table, days_of(TUNE_MONTHS), INPUTS[inputs], context))
            for name, (inputs, context) in CHOOSE.items()}
    result = score(pd.DataFrame(runs).join(others("choose")))
    result.to_csv(config.REPORTS / "pretrained_choose.csv", index_label="version")
    print(result.to_string())


def before(table: pd.DataFrame, month: pd.Period) -> pd.DataFrame:
    """What was known when the first forecast of the month was made, less a few hours."""
    return table[table.index < month.start_time.tz_localize(config.LOCAL_TZ) - pd.Timedelta(days=1)]


def tune(names: list[str]) -> None:
    table, (inputs, context) = version_table(TABLE_ACTUAL, HOLIDAYS)[0], CHOICE
    past, days = before(table, DEV_MONTHS[0]), days_of(DEV_MONTHS)
    for name in names:
        run("tune", name, lambda: predict(fine_tune(past, SAVED, INPUTS[inputs], TUNE[name]) if name in TUNE else original(),
                                           table, days, INPUTS[inputs], context))
    if names:
        return
    runs = {name: pd.read_parquet(SAVED / f"tune_{name}.parquet")["mw"] for name in ("as downloaded", *TUNE)}
    result = score(with_mixes(pd.DataFrame(runs).join(others("tune")), runs))
    result.to_csv(config.REPORTS / "pretrained_tune.csv", index_label="version")
    print(result.to_string())


def test(names: list[str]) -> None:
    """As downloaded, or, for a month like 2024-11, fine-tuned on what was known then and used for six months."""
    learned, ahead = (version_table(t, HOLIDAYS)[0] for t in (TABLE_ACTUAL, TABLE_DAY_AHEAD))
    inputs, context = INPUTS[CHOICE[0]], CHOICE[1]
    for name in names:
        if name == "as downloaded":
            run("test", name, lambda: predict(original(), ahead, days_of(MONTHS), inputs, context))
            continue
        half = pd.period_range(name, periods=6, freq="M")
        run("test", f"{TUNED} {name}", lambda: predict(fine_tune(before(learned, half[0]), SAVED, inputs, TUNE[TUNED]),
                                                        ahead, days_of(half), inputs, context))


def speed() -> None:
    """One day's forecast on the processor, as a server without a graphics card would make it."""
    table = version_table(TABLE_DAY_AHEAD, HOLIDAYS)[0]
    started = time.perf_counter()
    model = original("cpu")
    print(f"loading: {time.perf_counter() - started:.1f} s")
    for day in pd.date_range("2026-10-01", periods=3):
        started = time.perf_counter()
        made = predict(model, table, pd.DatetimeIndex([day]), INPUTS[CHOICE[0]], CHOICE[1])
        print(f"{day:%b %d}: {time.perf_counter() - started:.1f} s, {len(made)} hours")
    same = pd.read_parquet(SAVED / "test_as downloaded.parquet")["mw"].reindex(made.index)
    print(f"largest difference from the graphics card: {(made - same).abs().max():.2f} MW")


def tested() -> pd.Series:
    """The fine-tuned version's forecasts for the whole test."""
    return pd.concat([pd.read_parquet(SAVED / f"test_{TUNED} {m}.parquet")["mw"] for m in MONTHS[::6]])


def report() -> None:
    p = pd.DataFrame({"as downloaded": pd.read_parquet(SAVED / "test_as downloaded.parquet")["mw"], "fine-tuned": tested()})
    p = with_mixes(p.join(others("test")), list(p))
    p["nyiso"] = data_nyiso.load_nyiso_forecast(1, since=MONTHS[0].start_time.date()).reindex(p.index)
    p = p.dropna()
    y = version_table(TABLE_ACTUAL, HOLIDAYS)[0]["load_mw"].reindex(p.index)
    ape = p.sub(y, axis=0).abs().div(y, axis=0) * 100
    month = local_days(p.index).to_period("M")
    out = score(p)
    for against in ("nyiso", "average"):
        out[f"vs_{against}"] = ["%+.2f [%+.2f, %+.2f]" % range_of_difference(ape[m], ape[against]) if m != against else "" for m in p]
    monthly = ape.groupby(month).mean()
    out["months_beating_nyiso"] = monthly.lt(monthly["nyiso"], axis=0).sum()
    # Chronos-2 came out in October 2025, so it can't have seen anything from these months
    out["after_release"] = ape[month >= "2025-11"].mean().round(3)
    out = out.sort_values("error_pct")
    out.to_csv(config.REPORTS / "pretrained_test.csv", index_label="forecast")
    print(f"{len(p):,} hours\n{out.to_string()}")


if __name__ == "__main__":
    command, names = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if command not in ("choose", "tune", "test", "report", "speed"):
        raise SystemExit(__doc__)
    if command == "choose" or (names and command != "speed"):
        gpu_memory.guard()
    if command in ("tune", "test"):
        {"tune": tune, "test": test}[command](names)
    else:
        {"choose": choose, "report": report, "speed": speed}[command]()
