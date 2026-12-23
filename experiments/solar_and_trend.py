"""python -m experiments.solar_and_trend  -- does telling the model about rooftop solar help?

Compares versions of the model on the same 24-month walk-forward backtest, each scored twice:
  archive weather   the weather that actually happened (what wnyload.run_backtest uses)
  day-ahead weather archived weather forecasts from before the 9 AM issue time, as the live
                    job has to use

Versions (each adds to the one named):
  before         the first model: no trend, sunlight one hour late
  trend          the model now in wnyload/features.py: a years column, sunlight aligned
  solar_nyiso    before + aligned sunlight + NYISO's day-ahead rooftop solar forecast
  trend_growth   trend + solar capacity from the state's list of projects x sunlight
  trend_all      trend_growth + NYISO's solar forecast

Needs the data from `python -m wnyload.download`; the rest is downloaded and cached on the
first run. Writes reports/solar_experiment.csv and reports/figures/solar_experiment.png.
Takes a few minutes: 5 versions x 24 months = 120 models.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

from wnyload import charts, config, data_nyiso, data_weather
from wnyload.backtest import make_model
from wnyload.features import FEATURES, build_table

PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
SOLAR_PROJECTS_URL = "https://data.ny.gov/resource/wgsj-jt5f.json"
COUNTIES = ["Erie", "Niagara", "Chautauqua", "Cattaraugus", "Genesee", "Wyoming", "Orleans", "Allegany"]
CAPACITY_LAG_DAYS = 90  # projects show up in the state's list a couple of months late
LAST_MONTH = pd.Period("2026-10", "M")
MONTHS = pd.period_range(end=LAST_MONTH, periods=24, freq="M")

NYISO_SOLAR = ["solar_forecast", "solar_est_d2", "solar_est_d7"]
GROWTH = ["solar_capacity", "solar_growth", "solar_growth_d2", "solar_growth_d7"]
NO_TREND = [f for f in FEATURES if f != "years"]
VERSIONS = {
    "before": [f if f != "shortwave_radiation" else "sunlight_unaligned" for f in NO_TREND],
    "solar_nyiso": NO_TREND + NYISO_SOLAR,
    "trend": FEATURES,
    "trend_growth": FEATURES + GROWTH,
    "trend_all": FEATURES + GROWTH + NYISO_SOLAR,
}
LABELS = {
    "before": "Before", "solar_nyiso": "NYISO solar forecast, no trend", "trend": "Trend (now used)",
    "trend_growth": "Trend + solar growth", "trend_all": "Trend + growth + NYISO solar", "nyiso": "NYISO's own load forecast",
}
CACHE = config.DATA_RAW / "experiments"


def _get_json(url: str, params: dict):
    r = requests.get(url, params=params, timeout=120)
    r.raise_for_status()
    return r.json()


def day_ahead_weather() -> pd.DataFrame:
    """For each hour, a weather forecast that existed at 9 AM the day before.

    Open-Meteo archives what was forecast 24 and 48 hours ahead of each hour. The 24-hour one
    is only old enough for hours up to 6 AM; later hours use the 48-hour one, which is staler
    than what the live job gets, so these results lean pessimistic.
    """
    path = CACHE / "day_ahead_weather.parquet"
    if path.exists():
        return pd.read_parquet(path)
    start, end = MONTHS[0].start_time - pd.Timedelta(days=7), LAST_MONTH.end_time + pd.Timedelta(days=2)
    parts = []
    for q in pd.period_range(start, end, freq="Q"):
        hourly = _get_json(PREVIOUS_RUNS_URL, {
            "latitude": config.WEATHER_LAT, "longitude": config.WEATHER_LON, "timezone": "GMT",
            "start_date": f"{max(q.start_time, start):%Y-%m-%d}", "end_date": f"{min(q.end_time, end):%Y-%m-%d}",
            "hourly": ",".join(f"{v}_previous_day{d}" for v in config.WEATHER_VARS for d in (1, 2)),
        })["hourly"]
        parts.append(pd.DataFrame(hourly))
    df = pd.concat(parts)
    df.index = pd.to_datetime(df.pop("time")).dt.tz_localize("UTC")
    early = df.index.tz_convert(config.LOCAL_TZ).hour <= 6
    out = pd.DataFrame({v: df[f"{v}_previous_day1"].where(early, df[f"{v}_previous_day2"]) for v in config.WEATHER_VARS})
    out.to_parquet(path)
    return out


def solar_capacity(idx: pd.DatetimeIndex) -> np.ndarray:
    """MW of distributed solar in Western New York that the state's list would have shown at each hour.

    Uses today's copy of the list, so projects added to it later than CAPACITY_LAG_DAYS are a
    small advantage the live job wouldn't have.
    """
    path = CACHE / "solar_projects.parquet"
    if path.exists():
        monthly = pd.read_parquet(path)
    else:
        names = ",".join(f"'{c}'" for c in COUNTIES)
        monthly = pd.DataFrame(_get_json(SOLAR_PROJECTS_URL, {
            "$select": "date_trunc_ym(interconnection_date) as month, sum(pv_system_size_kwac) as kw",
            "$where": f"county in({names})", "$group": "month", "$order": "month", "$limit": 5000}))
        monthly["month"], monthly["kw"] = pd.to_datetime(monthly["month"]), monthly["kw"].astype(float)
        monthly.to_parquet(path)
    total = monthly.set_index("month")["kw"].cumsum() / 1000
    known_from = total.index + pd.offsets.MonthBegin(1) + pd.Timedelta(days=CAPACITY_LAG_DAYS)
    seconds = lambda i: (i - pd.Timestamp("2000-01-01")) / pd.Timedelta(seconds=1)
    return np.interp(seconds(idx.tz_localize(None)), seconds(known_from), total)


def make_table(load: pd.Series, weather: pd.DataFrame) -> pd.DataFrame:
    t = build_table(load, weather)
    t["sunlight_unaligned"] = weather["shortwave_radiation"].reindex(t.index)
    issue = (t.index.tz_convert(config.LOCAL_TZ).tz_localize(None).normalize() - pd.Timedelta(days=1)
             + pd.Timedelta(hours=config.ISSUE_HOUR)).tz_localize(config.LOCAL_TZ).tz_convert("UTC")
    forecast = data_nyiso.load_solar("btmdaforecast").reindex(t.index)
    t["solar_forecast"] = forecast["mw"].where(forecast["posted"] <= issue)  # drop files posted too late
    estimate = data_nyiso.load_solar("btmactualforecast")["mw"].reindex(t.index)
    t["solar_capacity"] = solar_capacity(t.index)
    t["solar_growth"] = t["solar_capacity"] * t["shortwave_radiation"] / 1000
    for days in (2, 7):
        t[f"solar_est_d{days}"] = estimate.shift(24 * days)
        t[f"solar_growth_d{days}"] = t["solar_growth"].shift(24 * days)
    return t


_tables = None


def _load_tables(paths):
    global _tables
    _tables = [pd.read_parquet(p) for p in paths]


def _one_month(job):
    version, month = job
    archive, day_ahead = _tables
    data = archive.dropna(subset=["load_mw"])
    local_month = data.index.tz_convert(config.LOCAL_TZ).tz_localize(None).to_period("M")
    test = data[local_month == month].dropna(subset=["temperature_2m"])
    train = data[data.index < test.index.min() - pd.Timedelta(days=1)]
    model = make_model().set_params(n_jobs=1)
    model.fit(train[VERSIONS[version]], train["load_mw"])
    return version, pd.DataFrame({
        "archive": model.predict(test[VERSIONS[version]]),
        "day_ahead": model.predict(day_ahead.loc[test.index, VERSIONS[version]]),
    }, index=test.index)


def run() -> pd.DataFrame:
    CACHE.mkdir(parents=True, exist_ok=True)
    for dataset in ("btmdaforecast", "btmactualforecast"):
        data_nyiso.download(dataset, start=data_nyiso.SOLAR_START, refresh_months=0)
    load, history = data_nyiso.load_actuals(), data_weather.load_history()
    paths = [CACHE / "table_archive.parquet", CACHE / "table_day_ahead.parquet"]
    make_table(load, history).to_parquet(paths[0])
    make_table(load, day_ahead_weather().combine_first(history)).to_parquet(paths[1])

    parts: dict[str, list] = {v: [] for v in VERSIONS}
    workers = max(1, (os.cpu_count() or 2) - 2)
    with ProcessPoolExecutor(workers, initializer=_load_tables, initargs=(paths,)) as pool:
        for version, pred in pool.map(_one_month, [(v, m) for v in VERSIONS for m in MONTHS]):
            parts[version].append(pred)
    pred = pd.concat({v: pd.concat(p) for v, p in parts.items()}, axis=1)
    pred.columns = [f"{v}|{w}" for v, w in pred.columns]
    pred["nyiso|archive"] = pred["nyiso|day_ahead"] = data_nyiso.load_nyiso_forecast(1).reindex(pred.index)
    pred["actual"] = load.reindex(pred.index)
    return pred.dropna()


def summarize(pred: pd.DataFrame) -> pd.DataFrame:
    hour = pred.index.tz_convert(config.LOCAL_TZ).hour
    midday = (hour >= 10) & (hour <= 15)
    rows = {}
    for version in [*VERSIONS, "nyiso"]:
        row = {}
        for weather in ("archive", "day_ahead"):
            err = pred[f"{version}|{weather}"] - pred["actual"]
            ape = err.abs() / pred["actual"] * 100
            row |= {f"mape_{weather}": ape.mean(), f"midday_mape_{weather}": ape[midday].mean(),
                    f"midday_bias_mw_{weather}": err[midday].mean()}
        rows[version] = row
    return pd.DataFrame(rows).T.round(2)


def chart(table: pd.DataFrame, hours: int) -> None:
    t = table.sort_values("mape_day_ahead", ascending=False)
    color = [charts.COLORS["nyiso"] if v == "nyiso" else charts.COLORS["gbm"] for v in t.index]
    y = np.arange(len(t))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    fig.subplots_adjust(wspace=0.08, top=0.74)
    for ax, col, title in zip(axes, ["mape_day_ahead", "mape_archive"],
                              ["With day-ahead weather forecasts (like the live site)", "With the weather that happened"]):
        ax.barh(y, t[col], height=0.55, color=color)
        for yi, v in zip(y, t[col]):
            ax.text(v + 0.06, yi, f"{v:.2f}%", va="center", color=charts.INK)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlim(0, t["mape_day_ahead"].max() * 1.18)
        ax.set_xticks([])
        ax.grid(visible=False)
        ax.spines["bottom"].set_visible(False)
        ax.set_yticks(y, [LABELS[v] for v in t.index])
    fig.suptitle("A calendar trend did most of the work; solar data added little", x=0.125, y=1.0, ha="left",
                 fontsize=13, color=charts.INK)
    fig.text(0.125, 0.885, f"Average error (MAPE, lower is better), {MONTHS[0]:%b %Y} to {MONTHS[-1]:%b %Y}, {hours:,} hours",
             color=charts.INK_2, fontsize=9.5)
    charts._save(fig, "solar_experiment.png")


def main() -> None:
    pred = run()
    table = summarize(pred)
    table.to_csv(config.REPORTS / "solar_experiment.csv", index_label="version")
    chart(table, len(pred))
    print(f"{len(pred):,} hours\n{table.to_string()}")


if __name__ == "__main__":
    main()
