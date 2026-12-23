"""python -m experiments.weather_sources download|choose|test  -- does better weather input make better load forecasts?

The model saw one place (Buffalo airport) and, live, one weather forecast. This downloads
  places     actual weather since 2018 at five points across NYISO Zone A
  services   day-ahead forecasts from seven weather services at each point, since February 2024
             (Open-Meteo has only temperature before that)
Everything is cached in data/raw/experiments/weather, so an interrupted download carries on.

  choose     compares, on months before the test period and with the live model (LightGBM):
             places     Buffalo alone, or the average of five places (24 months, actual weather)
             services   each service alone, or their average (March to October 2024, day-ahead)
             training   learning from actual weather only, correcting each forecast's usual
                        error, or learning from past forecasts too (May to October 2024)
  test       runs the choice (Buffalo, the average of six services, learning from actual
             weather) through the 24-month test, for LightGBM and the neural network
"""
from __future__ import annotations

import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
import requests

from wnyload import config, data_nyiso, data_weather, models
from wnyload.features import FEATURES, build_table

from .model_comparison import WORKERS, range_of_difference
from .solar_and_trend import CACHE, MONTHS, PREVIOUS_RUNS_URL

FOLDER = CACHE / "weather"
# name: (latitude, longitude, people nearby in thousands: the counties each point stands for)
PLACES = {
    "buffalo": (config.WEATHER_LAT, config.WEATHER_LON, 950),   # Erie
    "niagara_falls": (43.10, -78.95, 210),                      # Niagara
    "jamestown": (42.15, -79.25, 125),                          # Chautauqua
    "olean": (42.08, -78.43, 120),                              # Cattaraugus, Allegany
    "batavia": (43.00, -78.18, 135),                            # Genesee, Orleans, Wyoming
}
SERVICES = ["best_match", "gfs_seamless", "ecmwf_ifs025", "icon_seamless", "gem_seamless", "jma_seamless",
            "meteofrance_seamless"]
FORECASTS_FROM = pd.Timestamp("2024-02-01")
LAST_DAY = MONTHS[-1].end_time.normalize() + pd.Timedelta(days=2)

# The choice, as names of saved tables; "one" is the single forecast the live job started with.
TABLE_ACTUAL, TABLE_ONE, TABLE_DAY_AHEAD = "actual_buffalo", "one_buffalo", "several_buffalo"

# Open-Meteo's free service counts long or wide requests as several and allows 600 a minute.
_clock, _next_free = threading.Lock(), [0.0]


def _get(url: str, params: dict, cost: float) -> pd.DataFrame:
    for attempt in range(6):
        with _clock:
            start = max(time.monotonic(), _next_free[0])
            _next_free[0] = start + cost / 450 * 60
        time.sleep(max(0.0, start - time.monotonic()))
        r = requests.get(url, params=params, timeout=180)
        if r.status_code != 429:
            break
        time.sleep(65)
    r.raise_for_status()
    df = pd.DataFrame(r.json()["hourly"])
    df.index = pd.to_datetime(df.pop("time")).dt.tz_localize("UTC")
    return df.astype(float)


def _download_one(job) -> None:
    kind, place, service, start, end = job
    path = FOLDER / f"{kind}_{place}_{service}_{start:%Y%m}.parquet"
    if path.exists():
        return
    lat, lon, _ = PLACES[place]
    params = {"latitude": lat, "longitude": lon, "timezone": "GMT", "start_date": f"{start:%Y-%m-%d}", "end_date": f"{end:%Y-%m-%d}"}
    weeks = ((end - start).days + 1) / 14
    if kind == "actual":
        df = _get(data_weather.ARCHIVE_URL, params | {"hourly": ",".join(config.WEATHER_VARS)}, weeks)
    else:
        names = [f"{v}_previous_day{d}" for v in config.WEATHER_VARS for d in (1, 2)]
        df = _get(PREVIOUS_RUNS_URL, params | {"hourly": ",".join(names), "models": service}, weeks * 1.2)
    df.to_parquet(path)


def download() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    jobs = [("actual", p, "archive", max(y.start_time, pd.Timestamp(config.START_DATE)), min(y.end_time.normalize(), LAST_DAY))
            for p in PLACES if p != "buffalo" for y in pd.period_range(config.START_DATE, LAST_DAY, freq="Y")]
    jobs += [("forecast", p, s, max(q.start_time, FORECASTS_FROM), min(q.end_time.normalize(), LAST_DAY))
             for s in SERVICES for p in PLACES for q in pd.period_range(FORECASTS_FROM, LAST_DAY, freq="Q")]
    with ThreadPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(_download_one, jobs), 1):
            if i % 50 == 0 or i == len(jobs):
                print(f"{i} of {len(jobs)}", flush=True)


def _load(kind: str, place: str, service: str) -> pd.DataFrame:
    return pd.concat(pd.read_parquet(p) for p in sorted(FOLDER.glob(f"{kind}_{place}_{service}_*.parquet"))).sort_index()


def actual(place: str) -> pd.DataFrame:
    return data_weather.load_history() if place == "buffalo" else _load("actual", place, "archive")


def day_ahead(place: str, service: str) -> pd.DataFrame:
    """What `service` had forecast by 9 AM the day before (see solar_and_trend.day_ahead_weather)."""
    df = _load("forecast", place, service)
    early = df.index.tz_convert(config.LOCAL_TZ).hour <= 6
    return pd.DataFrame({v: df[f"{v}_previous_day1"].where(early, df[f"{v}_previous_day2"]) for v in config.WEATHER_VARS})


def over_places(parts: dict[str, pd.DataFrame], how: str) -> pd.DataFrame:
    """One weather series from several places: "buffalo", "average", or "people" (weighted by population)."""
    if how == "buffalo":
        return parts["buffalo"]
    weight = {p: PLACES[p][2] if how == "people" else 1 for p in PLACES}
    index = parts["buffalo"].index
    return sum(parts[p].reindex(index) * weight[p] for p in PLACES) / sum(weight.values())


def average_services(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Hour by hour mean of the services that have a value (some lack a variable, or start late)."""
    return pd.concat(frames).groupby(level=0).mean()


def corrected(forecast: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Remove each variable's usual error: a straight line from forecast to actual, one per
    3-hour block of the day, refitted each month on what was known a week before it."""
    out = forecast.copy()
    local = forecast.index.tz_convert(config.LOCAL_TZ)
    month, block = local.tz_localize(None).to_period("M"), local.hour // 3
    for m in month.unique():
        known = forecast.index < (m.start_time - pd.Timedelta(days=7)).tz_localize(config.LOCAL_TZ)
        if known.sum() < 24 * 21:
            continue  # nothing to learn from yet
        for b in range(8):
            fit, use = known & (block == b), (month == m) & (block == b)
            for v in forecast:
                pair = pd.concat([forecast.loc[fit, v], truth[v].reindex(forecast.index[fit])], axis=1).dropna()
                slope, start = np.polyfit(pair.iloc[:, 0], pair.iloc[:, 1], 1) if pair.iloc[:, 0].std() > 0 else (1.0, 0.0)
                out.loc[use, v] = slope * forecast.loc[use, v] + start
    for v, top in {"relative_humidity_2m": 100, "cloud_cover": 100, "wind_speed_10m": None, "shortwave_radiation": None}.items():
        out[v] = out[v].clip(lower=0, upper=top)
    return out


def save_table(name: str, weather: pd.DataFrame) -> str:
    path = FOLDER / "tables" / f"{name}.parquet"
    path.parent.mkdir(exist_ok=True)
    build_table(data_nyiso.load_actuals(), weather).to_parquet(path)
    return name


@lru_cache(maxsize=16)
def _table(name: str) -> pd.DataFrame:
    return pd.read_parquet(FOLDER / "tables" / f"{name}.parquet")


def _one_month(job) -> pd.DataFrame:
    model, threads, train_table, month, test_tables = job
    data = _table(train_table).dropna(subset=["load_mw", "temperature_2m"])
    test_hours = data.index[data.index.tz_convert(config.LOCAL_TZ).tz_localize(None).to_period("M") == month]
    train = data[data.index < test_hours.min() - pd.Timedelta(days=1)]
    fitted = models.make(model, threads=threads).fit(train[FEATURES], train["load_mw"])
    out = {}
    for name in test_tables:
        rows = _table(name).reindex(test_hours).dropna(subset=["temperature_2m"])
        out[name] = pd.Series(fitted.predict(rows[FEATURES]), rows.index)
    return pd.DataFrame(out)


def predict(train_table: str, test_tables: list[str], months, model: str = "lightgbm") -> pd.DataFrame:
    processes, threads = WORKERS[model]
    with ProcessPoolExecutor(processes) as pool:
        return pd.concat(pool.map(_one_month, [(model, threads, train_table, m, test_tables) for m in months]))


def score(title: str, preds: dict[str, pd.Series], file: str) -> pd.DataFrame:
    """MAPE of each version on the hours all of them have, compared with the first one."""
    p = pd.DataFrame(preds).dropna()
    actual_load = data_nyiso.load_actuals().reindex(p.index)
    ape = p.sub(actual_load, axis=0).abs().div(actual_load, axis=0) * 100
    rows = {}
    for name in p:
        diff, low, high = range_of_difference(ape[name], ape.iloc[:, 0])
        rows[name] = {"mape": ape[name].mean(), "vs_first": diff, "low": low, "high": high,
                      "bias_mw": (p[name] - actual_load).mean()}
    table = pd.DataFrame(rows).T.round(3)
    table.to_csv(config.REPORTS / f"{file}.csv", index_label="version")
    print(f"\n{title} ({len(p):,} hours)\n{table.to_string()}", flush=True)
    return table


def choose() -> None:
    truth = {p: actual(p) for p in PLACES}
    for how in ("buffalo", "average", "people"):
        save_table(f"actual_{how}", over_places(truth, how))
    dev = pd.period_range("2022-11", "2024-10", freq="M")
    score("Places, actual weather", {how: predict(f"actual_{how}", [f"actual_{how}"], dev)[f"actual_{how}"]
                                     for how in ("buffalo", "average", "people")}, "weather_places")

    raw = {s: {p: day_ahead(p, s) for p in PLACES} for s in SERVICES}
    services = {}
    for how in ("buffalo", "average", "people"):
        by_service = {s: over_places(raw[s], how) for s in SERVICES}
        if how == "buffalo":
            services = by_service
        several = average_services([by_service[s] for s in SERVICES if s != "best_match"])  # it repeats one of the others
        history = over_places(truth, how)
        for name, w in {"one": by_service["best_match"], "several": several,
                        "several_corrected": corrected(several, history)}.items():
            save_table(f"{name}_{how}", w.combine_first(history))
    for s, w in services.items():
        save_table(f"service_{s}", w.combine_first(truth["buffalo"]))

    late = pd.period_range("2024-03", "2024-10", freq="M")
    names = [f"service_{s}" for s in SERVICES] + ["several_buffalo"]
    p = predict("actual_buffalo", names, late)
    score("Services, Buffalo, day-ahead", {n: p[n] for n in names}, "weather_services")

    last = pd.period_range("2024-05", "2024-10", freq="M")
    preds = {}
    for how in ("buffalo", "average", "people"):
        p = predict(f"actual_{how}", [f"one_{how}", f"several_{how}", f"several_corrected_{how}"], last)
        preds |= {c: p[c] for c in p}
        # that table has past forecasts where they exist, and actual weather before that
        preds[f"several_trained_on_forecasts_{how}"] = predict(f"several_{how}", [f"several_{how}"], last)[f"several_{how}"]
    preds["nyiso"] = data_nyiso.load_nyiso_forecast(1)
    score("Places, services and training together, day-ahead", preds, "weather_choice")


def test() -> None:
    from .demand_drift import follow_recent_errors

    actual_load = data_nyiso.load_actuals()
    names = {TABLE_ONE: "one service", TABLE_DAY_AHEAD: "six services", TABLE_ACTUAL: "actual weather"}
    preds = {}
    for model in ("lightgbm", "neural"):
        p = predict(TABLE_ACTUAL, list(names), MONTHS, model)
        p.to_parquet(FOLDER / f"test_{model}.parquet")
        preds |= {f"{model}, {label}": p[t] for t, label in names.items()}
    for label in names.values():
        pair = (preds[f"lightgbm, {label}"] + preds[f"neural, {label}"]) / 2
        preds[f"lightgbm + recent errors, {label}"] = follow_recent_errors(preds[f"lightgbm, {label}"], actual_load)
        preds[f"lightgbm + neural + recent errors, {label}"] = follow_recent_errors(pair, actual_load)
    preds["nyiso"] = data_nyiso.load_nyiso_forecast(1)
    score("Test", preds, "weather_test")
    chart()
    p = pd.DataFrame(preds).dropna()
    y = actual_load.reindex(p.index)
    ape = p.sub(y, axis=0).abs().div(y, axis=0) * 100
    for name in p:
        if "six" in name:
            print(f"{name} minus NYISO: %+.2f [%+.2f, %+.2f]" % range_of_difference(ape[name], ape["nyiso"]))


def chart() -> None:
    """How each improvement moved the error, all with day-ahead weather forecasts."""
    import matplotlib.pyplot as plt
    from wnyload import charts

    t = pd.read_csv(config.REPORTS / "weather_test.csv", index_col=0)["mape"]
    steps = {"First model": pd.read_csv(config.REPORTS / "solar_experiment.csv", index_col=0).loc["before", "mape_day_ahead"],
             "+ yearly trend": t["lightgbm, one service"],
             "+ six weather services": t["lightgbm, six services"],
             "+ learning from recent errors": t["lightgbm + recent errors, six services"],
             "+ neural network, averaged": t["lightgbm + neural + recent errors, six services"],
             "NYISO's own forecast": t["nyiso"]}
    y = np.arange(len(steps))[::-1]
    color = [charts.COLORS["nyiso"] if "NYISO" in k else charts.COLORS["gbm"] for k in steps]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    fig.subplots_adjust(left=0.28, top=0.8)
    ax.barh(y, list(steps.values()), height=0.55, color=color)
    for yi, v in zip(y, steps.values()):
        ax.text(v + 0.05, yi, f"{v:.2f}%", va="center", color=charts.INK)
    ax.set_xticks([])
    ax.grid(visible=False)
    ax.spines["bottom"].set_visible(False)
    ax.set_yticks(y, list(steps))
    fig.suptitle("Four steps closed the gap to NYISO", x=0.28, y=0.99, ha="left", fontsize=13, color=charts.INK)
    fig.text(0.28, 0.85, "Average error (MAPE, lower is better) with day-ahead weather forecasts, Nov 2024 to Oct 2026",
             color=charts.INK_2, fontsize=9.5)
    charts._save(fig, "progress.png")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command not in ("download", "choose", "test"):
        raise SystemExit(__doc__)
    {"download": download, "choose": choose, "test": test}[command]()
