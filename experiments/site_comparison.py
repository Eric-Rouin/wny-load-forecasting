"""python -m experiments.site_comparison  -- the past-data numbers on the website.

Scores every model the daily job runs on the same 24 months, overall and by month, hour of day,
season and temperature, into reports/site_comparison.json, which the daily job passes to the page.
Also saves every hour of the test to reports/test_forecasts.csv, for wnyload/mcp_server.py.
The predictions come from `python -m experiments.holiday_effects test`, and for Chronos-2 from
`python -m experiments.pretrained test`: a walk-forward test with the six-service weather forecasts
that were available the day before.
"""
from __future__ import annotations

import json

import pandas as pd

from wnyload import config, dashboard_data, data_nyiso, lineup, ranges

from .forecast_ranges import _recent_quantile
from .holiday_effects import CHOICE, saved
from .model_comparison import range_of_difference
from .pretrained import tested
from .weather_sources import TABLE_ACTUAL, TABLE_DAY_AHEAD, _table

HOURS = config.REPORTS / "test_forecasts.csv"
SEASONS = {"Winter": (12, 1, 2), "Spring": (3, 4, 5), "Summer": (6, 7, 8), "Fall": (9, 10, 11)}
# Degrees Fahrenheit, from the weather that happened
TEMPERATURES = {"Below 20°F": (-99, 20), "20 to 40°F": (20, 40), "40 to 60°F": (40, 60),
                "60 to 75°F": (60, 75), "Above 75°F": (75, 199)}


def predictions() -> tuple[pd.DataFrame, pd.Series]:
    """Every forecast on the hours that all of them have, and the actual load."""
    p = pd.DataFrame({m: tested() if m == "chronos" else saved("test", m, CHOICE) for m in lineup.MODELS})
    p[lineup.AVERAGE] = p[list(lineup.IN_AVERAGE)].mean(axis=1)
    load = data_nyiso.load_actuals()
    p["nyiso"] = data_nyiso.load_nyiso_forecast(1, since=p.index[0].date())
    p["last_week"] = load.shift(7 * 24)
    p = p.dropna()
    return p, load.reindex(p.index)


def report() -> None:
    p, y = predictions()
    ape = p.sub(y, axis=0).abs().div(y, axis=0) * 100
    local = p.index.tz_convert(config.LOCAL_TZ)
    month = local.tz_localize(None).to_period("M")
    fahrenheit, expected = (_table(t)["temperature_2m"].reindex(p.index) * 9 / 5 + 32
                            for t in (TABLE_ACTUAL, TABLE_DAY_AHEAD))
    hours = p.assign(actual=y, temp_f=fahrenheit, forecast_temp_f=expected).round(1)
    hours.rename_axis("hour_utc").to_csv(HOURS, date_format="%Y-%m-%dT%H:%MZ", lineterminator="\n")

    def by(groups: dict[str, pd.Series]) -> list[dict]:
        return [{"name": name, "share_pct": round(float(g.mean() * 100)), "error_pct": ape[g].mean().round(2).to_dict()}
                for name, g in groups.items()]

    monthly = ape.groupby(month).mean()
    error = y - p[lineup.AVERAGE]
    low, high = (p[lineup.AVERAGE] + _recent_quantile(error, q, ranges.DAYS) for q in ranges.EDGES.values())
    known = low.notna()
    out = {
        "first_month": str(month[0]), "last_month": str(month[-1]), "hours": len(p),
        "error_pct": ape.mean().round(2).to_dict(),
        "error_mw": p.sub(y, axis=0).abs().mean().round().astype(int).to_dict(),
        "bias_mw": p.sub(y, axis=0).mean().round().astype(int).to_dict(),
        "months_beating_nyiso": monthly.lt(monthly["nyiso"], axis=0).sum().astype(int).to_dict(),
        "range_held_pct": round(float(y[known].between(low[known], high[known]).mean() * 100)),
        "by_month": [{"month": str(m), "error_pct": row.round(2).to_dict()} for m, row in monthly.iterrows()],
        "by_hour": [{"hour": int(h), "error_pct": row.round(2).to_dict()} for h, row in ape.groupby(local.hour).mean().iterrows()],
        "by_season": by({name: pd.Series(local.month.isin(m), p.index) for name, m in SEASONS.items()}),
        "by_temperature": by({name: (fahrenheit >= a) & (fahrenheit < b) for name, (a, b) in TEMPERATURES.items()}),
    }
    dashboard_data.BACKTEST.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(pd.DataFrame({k: out[k] for k in ("error_pct", "error_mw", "bias_mw", "months_beating_nyiso")}).sort_values("error_pct").to_string())
    print("minus NYISO, with a 95% range:")
    for m in ape.columns.drop("nyiso"):
        print(f"  {m:12s} %+.2f [%+.2f, %+.2f]" % range_of_difference(ape[m], ape["nyiso"]))
    for key in ("by_season", "by_temperature"):
        print(pd.DataFrame({g["name"]: g["error_pct"] | {"share": g["share_pct"]} for g in out[key]}).to_string())


if __name__ == "__main__":
    report()
