"""python -m experiments.pretrained choose|tune|test|report|speed  -- can a model that never saw Buffalo compete?

Chronos-2 (Amazon, 120 million parameters, October 2025) was trained on many thousands of other
time series. It forecasts by reading the recent past, here three months of hourly load with the
weather and calendar beside it, and needs no training on this data, though it can be fine-tuned.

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
requirements-gpu.txt with `pip install chronos-forecasting==3.0.0 peft`, and with the files of
huggingface.co/amazon/chronos-2 (revision 915ec43) in data/raw/experiments/chronos-2.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
import pandas as pd

from wnyload import config, data_nyiso, lineup
from wnyload.transformer import issue_times

from .demand_drift import DEV_MONTHS
from .holiday_effects import CHOICE as HOLIDAYS, local_days, saved, version_table
from .model_comparison import TUNE_MONTHS, range_of_difference
from .solar_and_trend import CACHE, MONTHS
from .weather_sources import TABLE_ACTUAL, TABLE_DAY_AHEAD

MODEL, SAVED = CACHE / "chronos-2", CACHE / "pretrained"
AHEAD = 40
WEATHER = [*config.WEATHER_VARS, "temp_mean_24h"]
CALENDAR = ["is_weekend", "holiday"]
INPUTS = {"load only": [], "weather": WEATHER, "weather and calendar": WEATHER + CALENDAR,
          "temperature and calendar": ["temperature_2m", "temp_mean_24h", *CALENDAR],
          "everything": [*WEATHER, *CALENDAR, "hdd", "cdd", "doy_sin", "doy_cos", "hour", "dow"]}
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
TUNED = "full, faster"
# One window at a time, 8 to a step: all at once needs more memory than a 20 GB card has to spare.
# tf32 is for NVIDIA cards only.
TRAINING = {"context_length": 2048, "batch_size": 16, "gradient_accumulation_steps": 8, "tf32": False}
CARD_GB, SPARE_CARD_GB, SPARE_GB = 5, 2, 6


def guard_memory(spare_gb: float = SPARE_GB) -> None:
    """Stop this program, not the computer, if memory runs low.

    When the graphics card is full, Windows moves its data to ordinary memory, and once that is
    full too, everything on the computer fails. So this takes no more of the card than is free, and
    a watcher ends the program if Windows gets down to `spare_gb` of memory (page file included).
    """
    import torch

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), *(
            (n, ctypes.c_ulonglong) for n in ("ram", "free_ram", "total", "free", "virtual", "free_virtual", "extended"))]

    def free_gb() -> float:
        status = Status(length=ctypes.sizeof(Status))
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError()
        return status.free / 2**30

    def stop_if_low() -> None:
        if (free := free_gb()) < spare_gb:
            print(f"Stopped: only {free:.1f} GB of memory left on this computer.", flush=True)
            os._exit(3)

    def watch() -> None:
        while True:
            stop_if_low()
            time.sleep(0.25)

    stop_if_low()
    threading.Thread(target=watch, daemon=True).start()
    if torch.cuda.is_available():
        # PyTorch's own count of free memory leaves out what other programs use, so ask Windows
        used = subprocess.run(["powershell", "-NoProfile", "-Command", "((Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage')"
                               ".CounterSamples.CookedValue | Measure-Object -Maximum).Maximum"], capture_output=True, text=True, check=True)
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        free = total - float(used.stdout) / 2**30
        allowed = min(CARD_GB, free - SPARE_CARD_GB)
        print(f"{free:.1f} of {total:.0f} GB is free on the graphics card. Using at most {allowed:.1f} GB.", flush=True)
        if allowed < 4:
            raise SystemExit(f"Only {free:.1f} GB is free on the graphics card. Close something that uses it first.")
        torch.cuda.set_per_process_memory_fraction(allowed / total)  # beyond this, an error instead of spilling over


def load_model(device: str | None = None):
    """The original, on the graphics card if there is one. Forecasting works without; fine-tuning would be very slow."""
    import torch
    from chronos import Chronos2Pipeline
    return Chronos2Pipeline.from_pretrained(str(MODEL), device_map=device or ("cuda" if torch.cuda.is_available() else "cpu"))


def forecast(model, table: pd.DataFrame, days: pd.DatetimeIndex, inputs: list[str], context: int) -> pd.Series:
    """The median forecast for every hour of the given local days, each issued at 9 AM the day before."""
    load = table["load_mw"].to_numpy(np.float32)
    beside = {c: table[c].to_numpy(np.float32) for c in inputs}
    first = table.index.get_indexer(issue_times(days))
    # The end of the day is 38, 39 or 40 hours after the issue time: clocks change on some days
    end = table.index.searchsorted((days + pd.Timedelta(days=1)).tz_localize(config.LOCAL_TZ).tz_convert("UTC"))
    out = []
    for ahead in np.unique(end - first):
        chosen = np.flatnonzero(end - first == ahead)
        for part in np.array_split(chosen, max(1, len(chosen) // 32)):
            jobs = []
            for i in first[part]:
                past, future = slice(max(0, i - context), i), slice(i, i + ahead)
                job = {"target": load[past]}
                if inputs:
                    job["past_covariates"] = {c: v[past] for c, v in beside.items()}
                    job["future_covariates"] = {c: v[future] for c, v in beside.items()}
                jobs.append(job)
            _, median = model.predict_quantiles(jobs, prediction_length=int(ahead), quantile_levels=[0.5], batch_size=128)
            for i, day, values in zip(first[part], days[part], median):
                hours = table.index[i:i + ahead]
                wanted = local_days(hours) == day
                out.append(pd.Series(values[0].numpy()[wanted].astype(float), hours[wanted]))
    return pd.concat(out).sort_index()


def fine_tuned(table: pd.DataFrame, inputs: list[str], settings: dict):
    """A copy of the original that has also trained on this table, on windows that start at any hour."""
    import torch
    from chronos.chronos2.preprocess import from_list_of_dicts
    from transformers import TrainerCallback

    np.random.seed(0)
    torch.manual_seed(0)
    known = table[table[["load_mw", *inputs]].notna().all(axis=1).idxmax():]  # the first hours lack a 24-hour mean
    if known[["load_mw", *inputs]].isna().any(axis=None):
        raise ValueError("the training table has gaps")
    series = from_list_of_dicts([{"target": known["load_mw"].to_numpy(np.float32),
                                  "past_covariates": {c: known[c].to_numpy(np.float32) for c in inputs},
                                  "future_covariates": {c: None for c in inputs}}], prediction_length=AHEAD)
    original = load_model()

    class FreeMemory(TrainerCallback):
        def on_train_begin(self, *args, **kwargs):
            original.model.to("meta")  # training has its own copy

        def on_train_end(self, *args, model, optimizer, **kwargs):
            optimizer.state.clear()
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()

    with tempfile.TemporaryDirectory(dir=SAVED) as folder:  # it insists on saving a copy
        tuned = original.fit(series, prediction_length=AHEAD, min_past=512, output_dir=folder, callbacks=[FreeMemory()],
                             remove_printer_callback=True, disable_tqdm=True, **TRAINING, **settings)
    tuned.model.eval()
    return tuned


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
    names = lineup.MODELS if stage == "test" else ("lightgbm", "transformer")
    files = {"lightgbm": "choose", "transformer": "confirm"}
    p = pd.DataFrame({m: saved("test" if stage == "test" else files[m], m, HOLIDAYS) for m in names})
    p[lineup.AVERAGE] = p[list(lineup.IN_AVERAGE)].mean(axis=1, skipna=False)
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
    table, model = version_table(TABLE_ACTUAL, HOLIDAYS)[0], load_model()
    runs = {name: run("choose", name, lambda: forecast(model, table, days_of(TUNE_MONTHS), INPUTS[inputs], context))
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
        run("tune", name, lambda: forecast(fine_tuned(past, INPUTS[inputs], TUNE[name]) if name in TUNE else load_model(),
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
            run("test", name, lambda: forecast(load_model(), ahead, days_of(MONTHS), inputs, context))
            continue
        half = pd.period_range(name, periods=6, freq="M")
        run("test", f"{TUNED} {name}", lambda: forecast(fine_tuned(before(learned, half[0]), inputs, TUNE[TUNED]),
                                                        ahead, days_of(half), inputs, context))


def speed() -> None:
    """One day's forecast on the processor, as a server without a graphics card would make it."""
    table = version_table(TABLE_DAY_AHEAD, HOLIDAYS)[0]
    started = time.perf_counter()
    model = load_model(device="cpu")
    print(f"loading: {time.perf_counter() - started:.1f} s")
    for day in pd.date_range("2026-10-01", periods=3):
        started = time.perf_counter()
        made = forecast(model, table, pd.DatetimeIndex([day]), INPUTS[CHOICE[0]], CHOICE[1])
        print(f"{day:%b %d}: {time.perf_counter() - started:.1f} s, {len(made)} hours")
    same = pd.read_parquet(SAVED / "test_as downloaded.parquet")["mw"].reindex(made.index)
    print(f"largest difference from the graphics card: {(made - same).abs().max():.2f} MW")


def report() -> None:
    tuned = [pd.read_parquet(SAVED / f"test_{TUNED} {m}.parquet")["mw"] for m in MONTHS[::6]]
    p = pd.DataFrame({"as downloaded": pd.read_parquet(SAVED / "test_as downloaded.parquet")["mw"], "fine-tuned": pd.concat(tuned)})
    p = with_mixes(p.join(others("test")), list(p))
    p["nyiso"] = data_nyiso.load_nyiso_forecast(1, since=MONTHS[0].start_time.date()).reindex(p.index)
    p = p.dropna()
    y = version_table(TABLE_ACTUAL, HOLIDAYS)[0]["load_mw"].reindex(p.index)
    ape = p.sub(y, axis=0).abs().div(y, axis=0) * 100
    month = local_days(p.index).to_period("M")
    out = score(p)
    for against in ("nyiso", lineup.AVERAGE):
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
        guard_memory()
    if command in ("tune", "test"):
        {"tune": tune, "test": test}[command](names)
    else:
        {"choose": choose, "report": report, "speed": speed}[command]()
