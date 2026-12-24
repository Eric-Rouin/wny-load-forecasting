"""python -m experiments.holiday_effects effect|choose|confirm|test|report  -- how should the models see holidays?

They used to get one yes/no flag for all of New York's public holidays, so Christmas looked the
same as Lincoln's Birthday, and Christmas Eve looked like any other day. The choice made here is
in features.holiday_sizes.

  effect   measures how far demand really drops on each special day, 2018 to October 2024, with a
           model that knows of no holidays and hasn't trained on that year
  choose   scores ways to describe holidays on the 48 months before the test period, with two
           quick models (November 2020 to October 2024)
  confirm  tries the choice on another model, on the last 24 of those months: confirm neural, or
           confirm transformer (graphics card)
  test     runs all six models, with it and with the one flag, through the 24-month test, with
           day-ahead weather from six services. Use `test transformer` on the graphics card
  report   compares the test with the earlier flag, on special days and on all days
"""
from __future__ import annotations

import datetime as dt
import sys
from concurrent.futures import ProcessPoolExecutor

import holidays
import numpy as np
import pandas as pd
from dateutil.easter import easter

from wnyload import config, data_nyiso, models
from wnyload.features import FEATURES, HOLIDAY_INPUTS

from .demand_drift import DEV_MONTHS
from .model_comparison import WORKERS, range_of_difference
from .solar_and_trend import CACHE, MONTHS
from .weather_sources import FOLDER, TABLE_ACTUAL, TABLE_DAY_AHEAD

SAVED = CACHE / "holidays"
# The live models at the time, and the two averaged in the headline forecast
MODELS, PAIR = ("transformer", "lightgbm", "xgboost", "neural", "forest", "linear"), ("lightgbm", "transformer")
CHOOSE_MONTHS = pd.period_range("2020-11", "2024-10", freq="M")
QUICK = ("lightgbm", "linear")
YEARS = range(2017, 2029)
PUBLIC = holidays.country_holidays("US", subdiv="NY", years=YEARS)
BIG = {"New Year's Day", "Memorial Day", "Independence Day", "Labor Day", "Thanksgiving Day", "Christmas Day"}
OTHERS = [f for f in FEATURES if f not in HOLIDAY_INPUTS]


def _names(day: dt.date) -> set[str]:
    return {n.replace(" (observed)", "") for n in PUBLIC.get(day, "").split("; ")} - {""}


def _sizes(big: float, half: float, christmas_week: float) -> dict[dt.date, float]:
    out = {}
    for y in YEARS:
        out |= {dt.date(y, 12, d): christmas_week for d in range(26, 31)}
        out |= {d: half for d in (dt.date(y, 12, 24), dt.date(y, 12, 31), easter(y), easter(y) - dt.timedelta(2))}
    for d in PUBLIC:
        if _names(d) & BIG:
            out[d] = big
        if "Thanksgiving Day" in _names(d):
            out[d + dt.timedelta(1)] = big
    return out


# How each version describes a day, and whether it also describes the days the load inputs come from
VERSIONS = {
    "one flag": ({d: 1.0 for d in PUBLIC}, False),
    "big holidays only": (_sizes(1, 0, 0), False),
    "big and half": (_sizes(1, 0.5, 0), False),
    "big, half and Christmas week": (_sizes(1, 0.5, 0.25), False),
    "big and half, recent days too": (_sizes(1, 0.5, 0), True),
    "big, half and Christmas week, recent days too": (_sizes(1, 0.5, 0.25), True),
}


CHOICE = "big, half and Christmas week, recent days too"  # best for both models in `choose`


def local_days(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return index.tz_convert(config.LOCAL_TZ).tz_localize(None).normalize()


def version_table(table: str, version: str) -> tuple[pd.DataFrame, list[str]]:
    """The saved table with holidays described this way, and the model inputs to use."""
    size, recent = VERSIONS[version]
    t = pd.read_parquet(FOLDER / "tables" / f"{table}.parquet")
    days, inputs = local_days(t.index), [*OTHERS]
    for back in (0, 1, 2, 7) if recent else (0,):
        name = f"holiday_d{back}" if back else "holiday"
        t[name] = pd.Index((days - pd.Timedelta(days=back)).date).map(size).to_numpy(dtype=float, na_value=np.nan)
        t[name] = t[name].fillna(0.0)
        inputs.append(name)
    return t, inputs


def _one_month(job) -> pd.DataFrame:
    model, version, month, test_table = job
    t, inputs = version_table(TABLE_ACTUAL, version)
    t = t.dropna(subset=["load_mw", "temperature_2m"])
    hours = t.index[local_days(t.index).to_period("M") == month]
    past = t[t.index < hours.min() - pd.Timedelta(days=1)]
    rows = t.loc[hours] if test_table == TABLE_ACTUAL else version_table(test_table, version)[0].reindex(hours).dropna(subset=["temperature_2m"])
    models.NUMERIC = [f for f in inputs if f not in models.CATEGORIES]  # this process has one version at a time
    fitted = models.make(model, threads=WORKERS[model][1]).fit(past[inputs], past["load_mw"])
    return pd.DataFrame({"mw": fitted.predict(rows[inputs])}, index=rows.index)


def walk_forward(model: str, version: str, months, test_table: str) -> pd.DataFrame:
    if model == "transformer":
        return _transformer(version, months, test_table)
    with ProcessPoolExecutor(WORKERS[model][0]) as pool:
        return pd.concat(pool.map(_one_month, [(model, version, m, test_table) for m in months]))


def _transformer(version: str, months, test_table: str) -> pd.DataFrame:
    from wnyload import transformer

    past, inputs = version_table(TABLE_ACTUAL, version)
    ahead = past if test_table == TABLE_ACTUAL else version_table(test_table, version)[0]
    transformer.NUMERIC = [f for f in inputs if f not in ("hour", "dow", "month") and not f.startswith("load_")]
    folder = SAVED / "transformer months"  # so an interrupted run can go on where it stopped
    folder.mkdir(parents=True, exist_ok=True)
    parts = []
    for m in months:
        path = folder / f"{test_table}_{version}_{m}.parquet"
        if not path.exists():
            days = pd.date_range(m.start_time, m.end_time.normalize())
            before = past[past.index < days[0].tz_localize(config.LOCAL_TZ) - pd.Timedelta(days=1)]
            model = transformer.Transformer(**transformer.PARAMS).fit(before)
            model.predict(ahead, days).to_frame("mw").to_parquet(path)
            print(m, flush=True)
        parts.append(pd.read_parquet(path))
    return pd.concat(parts)


def saved(stage: str, model: str, version: str, months=None, table: str = TABLE_ACTUAL) -> pd.Series:
    """A finished run, or run it now if `months` is given."""
    path = SAVED / f"{stage}_{model}_{version}.parquet"
    if months is not None and not path.exists():
        SAVED.mkdir(exist_ok=True)
        walk_forward(model, version, months, table).to_parquet(path)
    return pd.read_parquet(path)["mw"]


def kind_of_day(index: pd.DatetimeIndex) -> pd.Series:
    """What each hour's day is, for scoring; 'after' means a special day is among the load inputs."""
    size = _sizes(1, 0.5, 0.25)
    out = []
    for d in local_days(index).date:
        minor = d in PUBLIC and d not in size
        near = any(size.get(d - dt.timedelta(k), 0) >= 0.5 for k in (1, 2, 7))
        out.append({1: "big holiday", 0.5: "half holiday", 0.25: "Dec 26-30"}.get(size.get(d), "minor holiday" if minor else "soon after one" if near else "other days"))
    return pd.Series(out, index)


def compare(p: pd.DataFrame, against: str) -> pd.DataFrame:
    load = pd.read_parquet(FOLDER / "tables" / f"{TABLE_ACTUAL}.parquet")["load_mw"]
    p = p.dropna()
    y = load.reindex(p.index)
    p, y = p[y.notna()], y.dropna()
    ape = p.sub(y, axis=0).abs().div(y, axis=0) * 100
    kind = kind_of_day(p.index)
    out = ape.groupby(kind).mean().T
    out["days"] = ""
    out.loc["days"] = [*(kind.value_counts().reindex(out.columns[:-1]) / 24).round().astype(int), ""]
    out.insert(0, "all", [*ape.mean(), len(p) // 24])
    for v in p.columns.drop(against):
        out.loc[v, "vs"] = "%+.3f [%+.3f, %+.3f]" % range_of_difference(ape[v], ape[against])
    return out.drop(columns="days").round(3)


def choose() -> None:
    each = {m: pd.DataFrame({v: saved("choose", m, v, CHOOSE_MONTHS) for v in VERSIONS}) for m in QUICK}
    tables = {}
    for m, p in each.items():
        tables[m] = compare(p, "one flag")
        print(f"\n{m}\n{tables[m].to_string()}", flush=True)
    pd.concat(tables, names=["model", "version"]).to_csv(config.REPORTS / "holidays_choose.csv")


def effect() -> None:
    """Each special day's difference from what a model that knows of no holidays expects."""
    t = pd.read_parquet(FOLDER / "tables" / f"{TABLE_ACTUAL}.parquet")
    t = t[t.index < MONTHS[0].start_time.tz_localize(config.LOCAL_TZ)]
    days = local_days(t.index)
    names = {}
    for y in YEARS:
        names |= {dt.date(y, 12, 24): "Christmas Eve", dt.date(y, 12, 31): "New Year's Eve", dt.date(y, 7, 3): "July 3",
                  easter(y): "Easter", easter(y) - dt.timedelta(2): "Good Friday", easter(y) + dt.timedelta(1): "Easter Monday"}
        names |= {dt.date(y, 12, d): "December 26-30" for d in range(26, 31)}
    names |= {d + dt.timedelta(1): "Day after Thanksgiving" for d in PUBLIC if "Thanksgiving Day" in _names(d)}
    names |= {d: " / ".join(sorted(_names(d))) for d in PUBLIC}

    # Leave special days out of the training, and hide load inputs that come from them
    X, special = t[OTHERS].copy(), set(names)
    for back, inputs in {1: ["load_same_hour_d1", "load_last_known"], 2: ["load_same_hour_d2", "load_mean_d2"], 7: ["load_same_hour_d7"]}.items():
        X.loc[pd.Index((days - pd.Timedelta(days=back)).date).isin(special), inputs] = np.nan
    ordinary = ~pd.Index(days.date).isin(special)
    known = (t["load_mw"].notna() & t["temperature_2m"].notna()).to_numpy()
    year = days.year + (days.month >= 11)
    parts = []
    for y in sorted(set(year)):
        train, held_out = known & ordinary & (year != y), known & (year == y)
        expected = models.make("lightgbm", threads=6).fit(X[train], t["load_mw"][train]).predict(X[held_out])
        parts.append((t["load_mw"][held_out] / expected - 1) * 100)
    daily = pd.concat(parts).groupby(days[known].sort_values()).mean()
    out = daily.groupby([names.get(d, "ordinary day") for d in daily.index.date]).agg(["mean", "min", "max", "std", "count"])
    weekdays = daily[daily.index.dayofweek < 5]
    out["weekdays_only"] = weekdays.groupby([names.get(d, "ordinary day") for d in weekdays.index.date]).mean()
    out = out.sort_values("mean").round(1)
    out.to_csv(config.REPORTS / "holidays_effect.csv", index_label="day")
    print(out.to_string())


def confirm(model: str) -> None:
    pred = {v: saved("confirm", model, v, DEV_MONTHS) for v in ("one flag", CHOICE)}
    table = compare(pd.DataFrame(pred), "one flag")
    table.to_csv(config.REPORTS / f"holidays_confirm_{model}.csv", index_label="version")
    print(f"{model}\n{table.to_string()}")


def test(names: list[str]) -> None:
    for model in names or [m for m in MODELS if m != "transformer"]:
        for version in ("one flag", CHOICE):
            saved("test", model, version, MONTHS, TABLE_DAY_AHEAD)
        print(model, "done", flush=True)


def report() -> None:
    old, new = (pd.DataFrame({m: saved("test", m, v) for m in MODELS}) for v in ("one flag", CHOICE))
    nyiso = data_nyiso.load_nyiso_forecast(1, since=MONTHS[0].start_time.date()).reindex(old.index)
    load = data_nyiso.load_actuals().reindex(old.index)
    tables = {}
    for m in ("average", *MODELS):
        pair = [d[list(PAIR)].mean(axis=1, skipna=False) if m == "average" else d[m] for d in (old, new)]
        p = pd.DataFrame({"one flag": pair[0], CHOICE: pair[1], "nyiso": nyiso})
        tables[m] = compare(p, "one flag")
        print(f"\n{m}\n{tables[m].to_string()}")
        if m == "average":
            daily = p.sub(load, axis=0).groupby(local_days(p.index)).mean()
            print("\nAverage of two, forecast minus actual (MW)")
            print(daily[[VERSIONS[CHOICE][0].get(d, 0) > 0 or d in PUBLIC for d in daily.index.date]].round().to_string())
    pd.concat(tables, names=["model", "version"]).to_csv(config.REPORTS / "holidays_test.csv")


if __name__ == "__main__":
    command, names = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if command == "effect":
        effect()
    elif command == "choose":
        choose()
    elif command == "confirm" and len(names) == 1:
        confirm(names[0])
    elif command == "test":
        test(names)
    elif command == "report":
        report()
    else:
        raise SystemExit(__doc__)
