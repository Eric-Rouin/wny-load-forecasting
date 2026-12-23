"""python -m experiments.model_comparison tune|summary|test|report|drift

Which kind of model forecasts best?

Every model in wnyload/models.py gets the same features, training data and test hours.

  tune     scores a few settings for each model on 8 months between November 2022 and August
           2024, all before the test period. The best ones are copied into models.PARAMS by
           hand.
  summary  scores averages of the tuned models on those same months.
  test     runs the final settings once through the 24-month walk-forward backtest, with the
           weather that happened and with day-ahead weather forecasts.
  report   turns the saved test predictions into reports/model_comparison.csv and a chart.
  drift    shows how strongly each model reacts to the passing of time.

Needs `pip install -r requirements-models.txt` and the data from `python -m wnyload.download`.
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np
import pandas as pd

from wnyload import config, data_nyiso, data_weather, models
from wnyload.features import FEATURES, build_table

from .solar_and_trend import CACHE, MONTHS, day_ahead_weather

TUNE_MONTHS = pd.period_range("2022-11", "2024-10", freq="M")[::3]  # two of each season

# learning rate, leaves per tree, smallest leaf
TREE_SETTINGS = [(0.03, 63, 40), (0.03, 31, 40), (0.05, 31, 40), (0.05, 15, 40), (0.03, 63, 100), (0.03, 127, 100)]
CANDIDATES: dict[str, list[dict]] = {
    "linear": [{"alpha": a} for a in (1.0, 10.0, 100.0, 1000.0)],
    "forest": [{"max_features": f, "min_samples_leaf": n} for f, n in ((0.33, 3), (0.5, 3), (0.5, 8), (0.8, 3))],
    "xgboost": [{"learning_rate": r, "max_leaves": n, "min_child_weight": w}
                for r, n, w in TREE_SETTINGS],
    "lightgbm": [{"learning_rate": r, "num_leaves": n, "min_child_samples": m}
                 for r, n, m in TREE_SETTINGS],
    "neural": [{"width": w, "epochs": e, "dropout": d}
               for w, e, d in ((256, 30, 0.1), (128, 30, 0.1), (256, 15, 0.1), (256, 30, 0.25))],
}
# (processes, threads each): a forest is big in memory, so only one is grown at a time
WORKERS = {"linear": (3, 1), "forest": (1, 8), "xgboost": (3, 3), "lightgbm": (3, 3), "neural": (4, 2)}

WEATHER = ("archive", "day_ahead")
# Averages to test, chosen on the tuning months (see `summary`)
AVERAGES: dict[str, list[str]] = {
    "average_two": ["lightgbm", "neural"],  # the best of all 26 combinations there
    "average_all": list(CANDIDATES),  # for reference: no choosing at all
}
LABELS = {
    "linear": "Linear regression", "forest": "Random forest", "xgboost": "XGBoost",
    "lightgbm": "LightGBM (live model)", "neural": "Neural network",
    "average_two": "Average: LightGBM + neural network", "average_all": "Average: all five models",
    "nyiso": "NYISO's own forecast",
}

_tables = None


def _load_tables(paths):
    global _tables
    _tables = [pd.read_parquet(p) for p in paths]


def _one_month(job):
    name, params, month, threads = job
    archive, *rest = _tables
    data = archive.dropna(subset=["load_mw"])
    local_month = data.index.tz_convert(config.LOCAL_TZ).tz_localize(None).to_period("M")
    test = data[local_month == month].dropna(subset=["temperature_2m"])
    train = data[data.index < test.index.min() - pd.Timedelta(days=1)]
    started = time.perf_counter()
    model = models.make(name, threads=threads, **params).fit(train[FEATURES], train["load_mw"])
    out = pd.DataFrame({"archive": model.predict(test[FEATURES])}, index=test.index)
    if rest:
        out["day_ahead"] = model.predict(rest[0].loc[test.index, FEATURES])
    return out, time.perf_counter() - started


def _run(name: str, settings: list[dict], months, paths) -> list[tuple[pd.DataFrame, float]]:
    """Predictions and fitting seconds per month for each of one model's settings."""
    processes, threads = WORKERS[name]
    jobs = [(name, p, m, threads) for p in settings for m in months]
    with ProcessPoolExecutor(processes, initializer=_load_tables, initargs=(paths,)) as pool:
        done = list(pool.map(_one_month, jobs))
    n = len(months)
    return [(pd.concat(d[0] for d in done[i:i + n]), float(np.mean([d[1] for d in done[i:i + n]])))
            for i in range(0, len(done), n)]


def _tables_on_disk(day_ahead: bool) -> list:
    folder = CACHE / "models"
    folder.mkdir(parents=True, exist_ok=True)
    load, history = data_nyiso.load_actuals(), data_weather.load_history()
    weather = {"archive": history} | ({"day_ahead": day_ahead_weather().combine_first(history)} if day_ahead else {})
    paths = []
    for name, w in weather.items():
        paths.append(folder / f"table_{name}.parquet")
        build_table(load, w).to_parquet(paths[-1])
    return paths


def mape(pred: pd.Series, actual: pd.Series) -> float:
    return float(((pred - actual).abs() / actual).mean() * 100)


def tune(names: list[str]) -> None:
    paths = _tables_on_disk(day_ahead=False)
    actual = data_nyiso.load_actuals()
    for name in names:
        rows, best = [], None
        for params, (pred, seconds) in zip(CANDIDATES[name], _run(name, CANDIDATES[name], TUNE_MONTHS, paths)):
            score = mape(pred["archive"], actual.reindex(pred.index))
            rows.append({"model": name, "settings": str(params), "mape": round(score, 3), "fit_seconds": round(seconds, 1)})
            if best is None or score < best[0]:
                best = (score, pred["archive"])
        table = pd.DataFrame(rows)
        table.to_csv(CACHE / "models" / f"tune_{name}.csv", index=False)
        best[1].to_frame(name).to_parquet(CACHE / "models" / f"tune_{name}.parquet")
        print(table.to_string(index=False), flush=True)


def tune_summary() -> None:
    """Write reports/model_tuning.csv and score every average of the tuned models."""
    folder = CACHE / "models"
    pd.concat(pd.read_csv(folder / f"tune_{n}.csv") for n in CANDIDATES).to_csv(
        config.REPORTS / "model_tuning.csv", index=False)
    pred = pd.concat([pd.read_parquet(folder / f"tune_{n}.parquet") for n in CANDIDATES], axis=1)
    actual = data_nyiso.load_actuals().reindex(pred.index)
    scores = {" + ".join(c): mape(pred[list(c)].mean(axis=1), actual)
              for k in range(1, len(CANDIDATES) + 1) for c in combinations(CANDIDATES, k)}
    print("NYISO", round(mape(data_nyiso.load_nyiso_forecast(1).reindex(pred.index), actual), 3))
    print(pd.Series(scores).sort_values().round(3).to_string())
    print("correlation of errors\n", pred.sub(actual, axis=0).corr().round(2).to_string())


def test(names: list[str]) -> None:
    paths = _tables_on_disk(day_ahead=True)
    for name in names:
        [(pred, seconds)] = _run(name, [{}], MONTHS, paths)
        pred.attrs = {}
        pred.assign(fit_seconds=seconds).to_parquet(CACHE / "models" / f"test_{name}.parquet")
        print(f"{name}: {len(pred):,} hours, {seconds:.0f} s per fit", flush=True)


def test_predictions() -> pd.DataFrame:
    """Every forecast on the same hours: columns like "linear|archive", plus "actual"."""
    pred = {}
    for name in CANDIDATES:
        p = pd.read_parquet(CACHE / "models" / f"test_{name}.parquet")
        for weather in WEATHER:
            pred[f"{name}|{weather}"] = p[weather]
    pred = pd.DataFrame(pred)
    for label, members in AVERAGES.items():
        for weather in WEATHER:
            pred[f"{label}|{weather}"] = pred[[f"{m}|{weather}" for m in members]].mean(axis=1)
    for weather in WEATHER:
        pred[f"nyiso|{weather}"] = data_nyiso.load_nyiso_forecast(1).reindex(pred.index)
    pred["actual"] = data_nyiso.load_actuals().reindex(pred.index)
    return pred.dropna()


def range_of_difference(a: pd.Series, b: pd.Series) -> tuple[float, float, float]:
    """Mean of a - b with a 95% range from resampling whole weeks (nearby hours are alike)."""
    d = a - b
    week = ((d.index - d.index[0]) // pd.Timedelta(days=7)).to_numpy()
    sums = d.groupby(week).agg(["sum", "size"]).to_numpy()
    picks = np.random.default_rng(0).integers(0, len(sums), (4000, len(sums)))
    means = sums[picks, 0].sum(axis=1) / sums[picks, 1].sum(axis=1)
    return float(d.mean()), *(float(q) for q in np.quantile(means, [0.025, 0.975]))


def drift() -> None:
    """How much does each model's forecast move when only the `years` feature does?

    Demand fell during the test period. A model that hardly reacts to `years` can't follow it.
    """
    data = pd.read_parquet(CACHE / "models" / "table_archive.parquet").dropna(subset=["load_mw", "temperature_2m"])
    local_month = data.index.tz_convert(config.LOCAL_TZ).tz_localize(None).to_period("M")
    rows = {}
    for month in MONTHS[[12, 15, 18, 21]]:  # one per season in the second test year
        test = data[local_month == month]
        train = data[data.index < test.index.min() - pd.Timedelta(days=1)]
        for name in CANDIDATES:
            model = models.make(name, threads=6).fit(train[FEATURES], train["load_mw"])
            earlier = test[FEATURES].assign(years=test["years"] - 1)
            rows[month, name] = model.predict(test[FEATURES]).mean() - model.predict(earlier).mean()
    table = pd.Series(rows).unstack()[list(CANDIDATES)]
    print("MW change in the average forecast from one more year\n", table.round(0).to_string())
    print(table.mean().round(0).to_string())


def report() -> None:
    pred = test_predictions()
    local = pred.index.tz_convert(config.LOCAL_TZ)
    midday, month = (local.hour >= 10) & (local.hour <= 15), local.tz_localize(None).to_period("M")
    names = [*CANDIDATES, *AVERAGES, "nyiso"]
    ape = {w: pd.DataFrame({n: (pred[f"{n}|{w}"] - pred["actual"]).abs() / pred["actual"] * 100 for n in names})
           for w in WEATHER}
    rows = {}
    for n in names:
        row = {}
        for w in WEATHER:
            err = pred[f"{n}|{w}"] - pred["actual"]
            monthly = ape[w].groupby(month).mean()
            diff, low, high = range_of_difference(ape[w][n], ape[w]["lightgbm"])
            row |= {f"mape_{w}": ape[w][n].mean(), f"bias_mw_{w}": err.mean(), f"mae_mw_{w}": err.abs().mean(),
                    f"rmse_mw_{w}": np.sqrt((err ** 2).mean()), f"midday_mape_{w}": ape[w][n][midday].mean(),
                    f"months_beating_nyiso_{w}": (monthly[n] < monthly["nyiso"]).sum(),
                    f"vs_lightgbm_{w}": diff, f"vs_lightgbm_low_{w}": low, f"vs_lightgbm_high_{w}": high}
        if n in CANDIDATES:
            row["fit_seconds"] = pd.read_parquet(CACHE / "models" / f"test_{n}.parquet")["fit_seconds"].iloc[0]
        rows[n] = row
    table = pd.DataFrame(rows).T.round(2)
    table.to_csv(config.REPORTS / "model_comparison.csv", index_label="model")
    chart(table, len(pred))
    print(f"{len(pred):,} hours\n{table.T.to_string()}")


def chart(table: pd.DataFrame, hours: int) -> None:
    import matplotlib.pyplot as plt
    from wnyload import charts

    t = table.sort_values("mape_day_ahead", ascending=False)
    color = [charts.COLORS["nyiso"] if n == "nyiso" else charts.COLORS["gbm"] for n in t.index]
    y = np.arange(len(t))
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.42 * len(t) + 1.3), sharey=True)
    fig.subplots_adjust(wspace=0.08, top=0.76)
    for ax, w, title in zip(axes, ["day_ahead", "archive"],
                            ["With day-ahead weather forecasts (like the live site)", "With the weather that happened"]):
        ax.barh(y, t[f"mape_{w}"], height=0.55, color=color)
        for yi, v in zip(y, t[f"mape_{w}"]):
            ax.text(v + 0.06, yi, f"{v:.2f}%", va="center", color=charts.INK)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlim(0, t[["mape_day_ahead", "mape_archive"]].max().max() * 1.18)
        ax.set_xticks([])
        ax.grid(visible=False)
        ax.spines["bottom"].set_visible(False)
        ax.set_yticks(y, [LABELS[n] for n in t.index])
    fig.suptitle("LightGBM and XGBoost lead the five models; NYISO is still ahead", x=0.125, y=1.0, ha="left", fontsize=13, color=charts.INK)
    fig.text(0.125, 0.89, f"Average error (MAPE, lower is better), {MONTHS[0]:%b %Y} to {MONTHS[-1]:%b %Y}, {hours:,} hours",
             color=charts.INK_2, fontsize=9.5)
    charts._save(fig, "model_comparison.png")


def main() -> None:
    command, names = sys.argv[1], sys.argv[2:] or list(CANDIDATES)
    if command == "tune":
        tune(names)
        if set(names) == set(CANDIDATES):
            tune_summary()
    elif command == "summary":
        tune_summary()
    elif command == "test":
        test(names)
    elif command == "report":
        report()
    elif command == "drift":
        drift()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
