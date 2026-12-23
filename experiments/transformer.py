"""python -m experiments.transformer tune|confirm|test|report|aging  -- does a transformer forecast better?

The model is wnyload/transformer.py. It trains on a graphics card, on the same months and with
the same cut-off as the other models, but sees more: every hour of the last week or two, where
the others get a few chosen past loads.

  tune    scores a few settings on the 8 months used to tune the other models, all before the
          test period, alone and averaged with those models. The choice is copied into
          transformer.PARAMS by hand. Finished runs are saved, so it can be interrupted.
  confirm scores that choice on the other 16 months before the test, which played no part in it.
          The recent-error correction from demand_drift.py made the transformer worse there, so
          the versions to look at in the test are without it: alone and averaged with LightGBM.
  test    runs it once through the 24-month walk-forward test, with day-ahead weather from one
          service and from six, and with the weather that happened.
  report  compares the saved test predictions with LightGBM, the neural network and NYISO.
  aging   trains it once and keeps using it for a year or two, from five starting months, to see
          how often it needs retraining. Compares with the monthly retraining in the test.

Run it in the environment from requirements-gpu.txt, after experiments.model_comparison and
experiments.weather_sources, whose saved tables and predictions it uses.
"""
from __future__ import annotations

import json
import sys
import time

import pandas as pd

from wnyload import config, dashboard_data, data_nyiso, ranges

from .demand_drift import DEV_MONTHS, follow_recent_errors
from .forecast_ranges import _recent_quantile
from .model_comparison import TUNE_MONTHS, mape, range_of_difference
from .solar_and_trend import CACHE, MONTHS
from .weather_sources import FOLDER, TABLE_ACTUAL, TABLE_DAY_AHEAD, TABLE_ONE

BASE = {"context": 168, "width": 128, "layers": 3, "dropout": 0.1, "steps": 2000}
# Setting and number of random starts. In the first round, one start each, more training and
# bigger models did worse, and the start alone moved the error by 0.15 points. So the second
# round tried shorter and smaller ones, with three starts each. Three days of context stood out
# there, so the third round looked around that.
CHOICE = "3 days of context"  # with the average of three starts
CANDIDATES = {
    "base": ({}, 2),
    "2x training": ({"steps": 4000}, 1),
    "2 weeks of context": ({"context": 336}, 1),
    "2x width": ({"width": 256}, 1),
    "more dropout": ({"dropout": 0.25}, 1),
    "half training": ({"steps": 1000}, 3),
    "quarter training": ({"steps": 500}, 3),
    "eighth training": ({"steps": 250}, 3),
    "half training, half width": ({"steps": 1000, "width": 64}, 3),
    "half training, 3 days of context": ({"steps": 1000, "context": 72}, 3),
    "half training, 2 days of context": ({"steps": 1000, "context": 48}, 3),
    "half training, 1 day of context": ({"steps": 1000, "context": 24}, 3),
    "3 days of context": ({"context": 72}, 3),
    "quarter training, 3 days of context": ({"steps": 500, "context": 72}, 3),
}
WEATHER = {TABLE_ONE: "one service", TABLE_DAY_AHEAD: "six services", TABLE_ACTUAL: "actual weather"}
LIVE_WEATHER = TABLE_DAY_AHEAD


def _table(name: str) -> pd.DataFrame:
    return pd.read_parquet(FOLDER / "tables" / f"{name}.parquet")


def walk_forward(params: dict, months, tables: list[str]) -> tuple[pd.DataFrame, float]:
    """Like weather_sources.predict: retrain before each month, learning from actual weather."""
    from wnyload.transformer import Transformer

    data = {name: _table(name) for name in {TABLE_ACTUAL, *tables}}
    history, parts, seconds = data[TABLE_ACTUAL], [], 0.0
    for m in months:
        days = pd.date_range(m.start_time, m.end_time.normalize())
        first_hour = days[0].tz_localize(config.LOCAL_TZ)
        started = time.perf_counter()
        model = Transformer(**params).fit(history[history.index < first_hour - pd.Timedelta(days=1)])
        seconds += time.perf_counter() - started
        parts.append(pd.DataFrame({name: model.predict(data[name], days) for name in tables}))
    return pd.concat(parts), seconds / len(months)


def tune(names: list[str]) -> None:
    folder = CACHE / "models"
    actual = data_nyiso.load_actuals()
    others = pd.concat([pd.read_parquet(folder / f"tune_{n}.parquet") for n in ("lightgbm", "neural")], axis=1)
    y, rows = actual.reindex(others.index), []
    for name in names or CANDIDATES:
        params, starts = CANDIDATES[name]
        runs = []
        for seed in range(starts):
            path = folder / f"transformer_{name}_{seed}.parquet"
            if not path.exists():
                pred, seconds = walk_forward(BASE | params | {"seed": seed}, TUNE_MONTHS, [TABLE_ACTUAL])
                pred.set_axis(["mw"], axis=1).assign(fit_seconds=seconds).to_parquet(path)
            runs.append(pd.read_parquet(path))
        each = pd.concat([r["mw"] for r in runs], axis=1).reindex(others.index)
        if each.isna().any(axis=None):
            raise ValueError("the transformer has no forecast for some tuning hours")
        scores, mean = [mape(each.iloc[:, i], y) for i in range(starts)], each.mean(axis=1)
        rows.append({
            "setting": name, "starts": starts, "one_start": sum(scores) / starts, "best_start": min(scores),
            "worst_start": max(scores), "starts_averaged": mape(mean, y), "bias_mw": float((mean - y).mean()),
            "with_lightgbm": mape((mean + others["lightgbm"]) / 2, y), "with_neural": mape((mean + others["neural"]) / 2, y),
            "with_both": mape((mean + others["lightgbm"] + others["neural"]) / 3, y),
            "fit_seconds": float(sum(r["fit_seconds"].iloc[0] for r in runs)) / starts})
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
    if not names:
        pd.DataFrame(rows).round(3).to_csv(config.REPORTS / "transformer_tuning.csv", index=False)


def _mixes(p: pd.DataFrame, actual: pd.Series) -> pd.DataFrame:
    """The models alone and averaged with the transformer, each also with the recent-error correction."""
    out = p[["lightgbm", "neural", "transformer"]].copy()
    out["transformer + lightgbm"] = p[["transformer", "lightgbm"]].mean(axis=1)
    out["transformer + neural"] = p[["transformer", "neural"]].mean(axis=1)
    out["all three"] = out[["lightgbm", "neural", "transformer"]].mean(axis=1)
    for name in list(out):
        out[f"{name}, recent errors"] = follow_recent_errors(out[name], actual)
    out["nyiso"] = data_nyiso.load_nyiso_forecast(1).reindex(p.index)
    return out


def _score(p: pd.DataFrame, actual: pd.Series, against: str) -> pd.DataFrame:
    p = p.dropna()
    y = actual.reindex(p.index)
    ape = p.sub(y, axis=0).abs().div(y, axis=0) * 100
    rows = {}
    for name in p:
        diff, low, high = range_of_difference(ape[name], ape[against])
        rows[name] = {"mape": ape[name].mean(), f"vs_{against}": diff, "low": low, "high": high,
                      "bias_mw": (p[name] - y).mean()}
    return pd.DataFrame(rows).T


def confirm() -> None:
    from wnyload.transformer import PARAMS

    folder, actual = CACHE / "models", data_nyiso.load_actuals()
    unseen = DEV_MONTHS.difference(TUNE_MONTHS)
    path = folder / "transformer_confirm.parquet"
    if not path.exists():
        walk_forward(PARAMS, unseen, [TABLE_ACTUAL])[0].set_axis(["mw"], axis=1).to_parquet(path)
    tuned = pd.concat([pd.read_parquet(folder / f"transformer_{CHOICE}_{i}.parquet")["mw"] for i in range(3)], axis=1).mean(axis=1)
    p = pd.DataFrame({"lightgbm": pd.read_parquet(folder / "drift" / "lightgbm.parquet")["lightgbm"],
                      "neural": pd.read_parquet(folder / "drift" / "first version.parquet")["first version"],
                      "transformer": pd.concat([tuned, pd.read_parquet(path)["mw"]]).sort_index()})
    p = _mixes(p, actual)  # on all 24 months, since the correction needs the days before
    month = p.index.tz_convert(config.LOCAL_TZ).tz_localize(None).to_period("M")
    table = _score(p[month.isin(unseen)], actual, "lightgbm").round(3)
    table.to_csv(config.REPORTS / "transformer_confirm.csv", index_label="version")
    print(table.to_string())


def test() -> None:
    from wnyload.transformer import PARAMS

    pred, seconds = walk_forward(PARAMS, MONTHS, list(WEATHER))
    pred.assign(fit_seconds=seconds).to_parquet(FOLDER / "test_transformer.parquet")
    print(f"{len(pred):,} hours, {seconds:.0f} s per fit")


def report() -> None:
    actual = data_nyiso.load_actuals()
    saved = {m: pd.read_parquet(FOLDER / f"test_{m}.parquet") for m in ("lightgbm", "neural", "transformer")}
    tables = {}
    for table, label in WEATHER.items():
        p = _mixes(pd.DataFrame({m: d[table] for m, d in saved.items()}).dropna(), actual).dropna()
        p["earlier best"] = p[["lightgbm", "neural"]].mean(axis=1)
        p["earlier best"] = follow_recent_errors(p["earlier best"], actual)
        t = _score(p, actual, "lightgbm")
        to_nyiso = _score(p, actual, "nyiso")
        t[["vs_nyiso", "nyiso_low", "nyiso_high"]] = to_nyiso[["vs_nyiso", "low", "high"]]
        y = actual.reindex(p.index)
        month = p.index.tz_convert(config.LOCAL_TZ).tz_localize(None).to_period("M")
        monthly = (p.sub(y, axis=0).abs().div(y, axis=0) * 100).groupby(month).mean()
        t["months_beating_nyiso"] = monthly.lt(monthly["nyiso"], axis=0).sum()
        tables[label] = t.round(3)
        print(f"\n{label} ({len(p):,} hours)\n{t.round(3).to_string()}")
    pd.concat(tables, names=["weather", "version"]).to_csv(config.REPORTS / "transformer_test.csv")
    chart(tables)
    live_model(saved, actual)


def live_model(saved: dict[str, pd.DataFrame], actual: pd.Series) -> None:
    """The past-data numbers on the dashboard: the live forecast's recipe, with day-ahead weather."""
    p = pd.DataFrame({"model": (saved["lightgbm"][LIVE_WEATHER] + saved["transformer"][LIVE_WEATHER]) / 2,
                      "nyiso": data_nyiso.load_nyiso_forecast(1), "last_week": actual.shift(7 * 24)}).dropna()
    y = actual.reindex(p.index)
    mape = p.sub(y, axis=0).abs().div(y, axis=0).mean() * 100
    error = y - p["model"]
    low, high = (p["model"] + _recent_quantile(error, q, ranges.DAYS) for q in ranges.EDGES.values())
    known = low.notna()
    held = y[known].between(low[known], high[known]).mean() * 100
    local = p.index.tz_convert(config.LOCAL_TZ)
    out = {"first_month": f"{local[0]:%Y-%m}", "last_month": f"{local[-1]:%Y-%m}", "hours": len(p),
           "model_error_pct": round(mape["model"], 2), "nyiso_error_pct": round(mape["nyiso"], 2),
           "last_week_error_pct": round(mape["last_week"], 2), "range_held_pct": round(held)}
    dashboard_data.BACKTEST.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nFor the dashboard: {out}")


def chart(tables: dict[str, pd.DataFrame]) -> None:
    import matplotlib.pyplot as plt
    from wnyload import charts

    names = {"neural": "First neural network", "lightgbm": "LightGBM (live model)", "nyiso": "NYISO's own forecast",
             "earlier best": "Best earlier mix*", "transformer": "Transformer",
             "transformer + lightgbm": "Average: transformer + LightGBM"}
    order = tables["six services"].loc[list(names), "mape"].sort_values(ascending=False).index
    color = [charts.COLORS["nyiso"] if n == "nyiso" else charts.COLORS["gbm"] for n in order]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
    fig.subplots_adjust(left=0.25, wspace=0.08, top=0.74, bottom=0.12)
    for ax, weather, title in zip(axes, ["six services", "actual weather"],
                                  ["With day-ahead weather from six services", "With the weather that happened"]):
        values = tables[weather].loc[order, "mape"]
        ax.barh(range(len(order)), values, height=0.55, color=color)
        for i, v in enumerate(values):
            ax.text(v + 0.06, i, f"{v:.2f}%", va="center", color=charts.INK)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlim(0, 4.8)
        ax.set_xticks([])
        ax.grid(visible=False)
        ax.spines["bottom"].set_visible(False)
        ax.set_yticks(range(len(order)), [names[n] for n in order])
    fig.suptitle("The transformer is the first model here to clearly beat NYISO's forecast", x=0.25, y=0.99, ha="left",
                 fontsize=13, color=charts.INK)
    fig.text(0.25, 0.86, f"Average error (MAPE, lower is better), {MONTHS[0]:%b %Y} to {MONTHS[-1]:%b %Y}", color=charts.INK_2, fontsize=9.5)
    fig.text(0.25, 0.03, "* LightGBM and the first neural network averaged, then corrected with recent errors", color=charts.INK_2, fontsize=9)
    charts._save(fig, "transformer.png")


def aging() -> None:
    from wnyload.transformer import PARAMS, Transformer

    path = FOLDER / "aging_transformer.parquet"
    if not path.exists():
        history, live = _table(TABLE_ACTUAL), _table(TABLE_DAY_AHEAD)
        parts = []
        for first in MONTHS[[0, 3, 6, 9, 12]]:
            days = pd.date_range(first.start_time, MONTHS[-1].end_time.normalize())
            start = days[0].tz_localize(config.LOCAL_TZ)
            model = Transformer(**PARAMS).fit(history[history.index < start - pd.Timedelta(days=1)])
            parts.append(model.predict(live, days).to_frame("aged").assign(trained=str(first)))
            print(f"trained for {first}", flush=True)
        pd.concat(parts).to_parquet(path)

    d = pd.read_parquet(path)
    actual = data_nyiso.load_actuals()
    for name in ("transformer", "lightgbm"):
        d[name] = pd.read_parquet(FOLDER / f"test_{name}.parquet")[TABLE_DAY_AHEAD].reindex(d.index)
    d["nyiso"] = data_nyiso.load_nyiso_forecast(1).reindex(d.index)
    d["actual"] = actual.reindex(d.index)
    d = d.dropna()
    month = d.index.tz_convert(config.LOCAL_TZ).tz_localize(None).to_period("M")
    d["age"] = month.year * 12 + month.month - [p.year * 12 + p.month for p in pd.PeriodIndex(d["trained"], freq="M")]
    versions = {"aged": d["aged"], "monthly": d["transformer"], "aged + lightgbm": (d["aged"] + d["lightgbm"]) / 2,
                "monthly + lightgbm": (d["transformer"] + d["lightgbm"]) / 2, "nyiso": d["nyiso"]}
    ape = pd.DataFrame({k: ((v - d["actual"]).abs() / d["actual"] * 100).to_numpy() for k, v in versions.items()})
    ape["bias_aged_mw"] = (d["aged"] - d["actual"]).to_numpy()
    ape["age"] = pd.cut(d["age"], [-1, 0, 2, 5, 8, 11, 17, 23],
                        labels=["first month", "months 2-3", "4-6", "7-9", "10-12", "13-18", "19-24"]).to_numpy()
    ape["trained"] = d["trained"].to_numpy()
    table = ape.drop(columns="trained").groupby("age", observed=True, sort=False).mean()
    table["models"] = ape.groupby("age", observed=True, sort=False)["trained"].nunique()
    table.round(3).to_csv(config.REPORTS / "transformer_aging.csv")
    print(table.round(2).to_string())
    year = (d["age"] < 12).to_numpy()
    print("\nfirst 12 months, by model\n", ape[year].drop(columns="age").groupby("trained").mean().round(2).to_string())


if __name__ == "__main__":
    command, names = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if command == "tune":
        tune(names)
    elif command == "confirm":
        confirm()
    elif command == "test":
        test()
    elif command == "report":
        report()
    elif command == "aging":
        aging()
    else:
        raise SystemExit(__doc__)
