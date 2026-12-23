"""python -m experiments.demand_drift versions|correction|test  -- how can a model follow slow changes in demand?

In experiments/model_comparison.py the neural network matched LightGBM on the tuning months,
then fell behind in the test because it didn't follow falling demand.

  versions    retrains the network with three possible fixes, on all 24 months before the test
              period. (Demand rose during them, so they do test following a shift.)
  correction  tries a fix that needs no retraining, on the same months: move each day's
              forecast by part of its average error over the last few days.
  test        applies the correction chosen there (DAYS, SHARE) to the test predictions saved
              by model_comparison, for every model. The test results without it were already
              known by then, so only the choice of correction is untouched by them.
"""
from __future__ import annotations

import sys

import pandas as pd

from wnyload import config, data_nyiso

from .model_comparison import (AVERAGES, CACHE, CANDIDATES, LABELS, WEATHER, _run, _tables_on_disk, mape,
                               range_of_difference, test_predictions)

DEV_MONTHS = pd.period_range("2022-11", "2024-10", freq="M")
FIRST = {"change": False, "half_life": None, "extra_epochs": 0}  # the network in the first comparison
VERSIONS = {
    "first version": {},
    "predict the change": {"change": True},
    "recent years count more": {"half_life": 2.0},
    "extra training on last year": {"extra_epochs": 5},
    "change + recent years": {"change": True, "half_life": 2.0},
    "change + extra training": {"change": True, "extra_epochs": 5},
}
DAYS, SHARE = 3, 0.5  # chosen with `correction`


def follow_recent_errors(forecast: pd.Series, actual: pd.Series, days: int = DAYS, share: float = SHARE) -> pd.Series:
    """Subtract `share` of the forecast's own average error over the last `days` full days.

    The forecast for day D is issued on the morning of D-1, so D-2 is the last full day it can
    learn from. The first few days have no errors to learn from and stay as they are.
    """
    day = forecast.index.tz_convert(config.LOCAL_TZ).tz_localize(None).normalize()
    daily = (forecast - actual.reindex(forecast.index)).groupby(day).mean()
    daily = daily.reindex(pd.date_range(day.min(), day.max()))  # so that two rows are always two days
    recent = daily.rolling(days, min_periods=min(days, 3)).mean().shift(2).fillna(0)
    return forecast - share * recent.reindex(day).to_numpy()


def versions(names: list[str]) -> None:
    folder, paths = CACHE / "models" / "drift", _tables_on_disk(day_ahead=False)
    folder.mkdir(exist_ok=True)
    wanted = {"lightgbm": ("lightgbm", {})} | {v: ("neural", FIRST | p) for v, p in VERSIONS.items()}
    for version in names or wanted:
        model, params = wanted[version]
        [(pred, _)] = _run(model, [params], DEV_MONTHS, paths)
        pred["archive"].to_frame(version).to_parquet(folder / f"{version}.parquet")

    pred = pd.concat([pd.read_parquet(folder / f"{v}.parquet") for v in wanted], axis=1)
    y = data_nyiso.load_actuals().reindex(pred.index)
    month = pred.index.tz_convert(config.LOCAL_TZ).tz_localize(None).to_period("M")
    err = pred.sub(y, axis=0)
    table = pd.DataFrame({
        "mape": [mape(pred[v], y) for v in wanted],
        "bias_mw": err.mean(),
        "typical_monthly_bias_mw": err.groupby(month).mean().abs().mean(),
        "mape_averaged_with_lightgbm": [mape((pred[v] + pred["lightgbm"]) / 2, y) for v in wanted],
    }, index=list(wanted)).round(2)
    table.to_csv(config.REPORTS / "drift_network_versions.csv", index_label="version")
    print(table.to_string())


def correction() -> None:
    folder = CACHE / "models" / "drift"
    pred = pd.DataFrame({"lightgbm": pd.read_parquet(folder / "lightgbm.parquet")["lightgbm"],
                         "neural": pd.read_parquet(folder / "first version.parquet")["first version"]})
    pred["average_two"] = pred.mean(axis=1)
    y = data_nyiso.load_actuals()
    rows = {("none", 0.0): {c: mape(pred[c], y.reindex(pred.index)) for c in pred}}
    for days in (1, 2, 3, 5, 7, 14, 28):
        for share in (0.25, 0.5, 0.75, 1.0):
            rows[f"{days}", share] = {c: mape(follow_recent_errors(pred[c], y, days, share), y.reindex(pred.index)) for c in pred}
    table = pd.DataFrame(rows).T.rename_axis(["days", "share"]).round(3)
    table.to_csv(config.REPORTS / "drift_correction.csv")
    print(table.to_string())


def test() -> None:
    pred = test_predictions()
    actual = pred["actual"]
    ape = lambda p: (p - actual).abs() / actual * 100
    rows = {}
    for name in [*CANDIDATES, *AVERAGES, "nyiso"]:
        row = {}
        for w in WEATHER:
            before, after = pred[f"{name}|{w}"], follow_recent_errors(pred[f"{name}|{w}"], actual)
            _, low, high = range_of_difference(ape(after), ape(before))
            row |= {f"before_{w}": ape(before).mean(), f"after_{w}": ape(after).mean(), f"change_low_{w}": low,
                    f"change_high_{w}": high, f"bias_mw_before_{w}": (before - actual).mean(),
                    f"bias_mw_after_{w}": (after - actual).mean()}
        rows[name] = row
    table = pd.DataFrame(rows).T.round(2)
    table.to_csv(config.REPORTS / "drift_test.csv", index_label="model")
    chart(table, len(pred))
    print(f"{len(pred):,} hours\n{table.T.to_string()}")
    best = {w: follow_recent_errors(pred[f"average_two|{w}"], actual) for w in WEATHER}
    for w in WEATHER:
        for other in ("nyiso", "lightgbm"):
            for label, p in {"": pred[f"{other}|{w}"], " corrected": follow_recent_errors(pred[f"{other}|{w}"], actual)}.items():
                diff, low, high = range_of_difference(ape(best[w]), ape(p))
                print(f"{w}: corrected {LABELS['average_two']} minus {other}{label}: {diff:+.2f} [{low:+.2f}, {high:+.2f}]")


def chart(table: pd.DataFrame, hours: int) -> None:
    import matplotlib.pyplot as plt
    from wnyload import charts

    t = table.sort_values("after_day_ahead", ascending=False)
    color = [charts.COLORS["nyiso"] if n == "nyiso" else charts.COLORS["gbm"] for n in t.index]
    y = range(len(t))
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.42 * len(t) + 1.6), sharey=True, sharex=True)
    fig.subplots_adjust(wspace=0.08, top=0.72)
    for ax, w, title in zip(axes, ["day_ahead", "archive"],
                            ["With day-ahead weather forecasts (like the live site)", "With the weather that happened"]):
        before, after = t[f"before_{w}"], t[f"after_{w}"]
        ax.hlines(y, after, before, color=charts.AXIS, linewidth=2, zorder=1)
        ax.scatter(before, y, s=48, color=charts.SURFACE, edgecolor=charts.MUTED, linewidth=1.6, zorder=2)
        ax.scatter(after, y, s=56, color=color, zorder=3)
        for yi, v in zip(y, after):
            ax.text(v - 0.05, yi, f"{v:.2f}%", va="center", ha="right", color=charts.INK)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlim(2.6, 4.25)
        ax.set_xticks([3.0, 3.5, 4.0])
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.1f}%")
        ax.grid(visible=False, axis="y")
        ax.grid(visible=True, axis="x")
        ax.set_yticks(list(y), [LABELS[n] for n in t.index])
    left = axes[0].get_position().x0
    fig.suptitle("Learning from recent errors helps every model, and the neural network most", x=left, y=1.0,
                 ha="left", fontsize=13, color=charts.INK)
    fig.text(left, 0.895, f"Average error (MAPE, lower is better) before (open circle) and after (filled), "
             f"{hours:,} hours. The scale doesn't start at zero.", color=charts.INK_2, fontsize=9.5)
    charts._save(fig, "demand_drift.png")


def main() -> None:
    command, names = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if command == "versions":
        versions(names)
    elif command == "correction":
        correction()
    elif command == "test":
        test()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
