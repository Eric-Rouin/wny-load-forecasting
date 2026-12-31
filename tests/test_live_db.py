"""Tests for the database of live forecasts: what goes in, what comes out, and what happens when it breaks."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from wnyload import config, daily, dashboard_data, lineup, live_db, ranges

NONE = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))


@pytest.fixture(autouse=True)
def _long_record(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "LIVE_SINCE", "2026-01-01")  # before all the days made up here


def _hours(day: str) -> pd.DatetimeIndex:
    start = pd.Timestamp(day, tz=config.LOCAL_TZ)
    return pd.date_range(start, start + pd.DateOffset(days=1), freq="h", inclusive="left").tz_convert("UTC")


def _load(*days: str) -> pd.Series:
    return pd.concat([pd.Series(1000.0, index=_hours(day)) for day in days])


def _save(folder: Path, day: str, nyiso: float | None = 1100, **mw: float | None) -> None:
    """A forecast file as wnyload.forecast.save writes it, with the same number in every hour."""
    f = pd.DataFrame(index=_hours(day))
    f["forecast_mw"] = mw.get("headline", 1010)
    for m in lineup.MODELS:
        f[f"{m}_mw"] = mw.get(m, 1010)
    f["low_mw"], f["high_mw"], f["nyiso_forecast_mw"], f["temperature_f"] = 950, 1070, nyiso, 30
    f.rename_axis("hour_utc").to_csv(folder / f"forecast_{day}.csv")


def _open(folder: Path, load: pd.Series = NONE, nyiso: pd.Series = NONE):
    return closing(live_db.update(folder, load, nyiso, folder / "live.db"))


def test_scores_finished_days_only(tmp_path: Path) -> None:
    _save(tmp_path, "2026-12-26", chronos=980, transformer=1040)
    _save(tmp_path, "2026-12-27")
    _save(tmp_path, "2026-12-28")
    with _open(tmp_path, pd.concat([_load("2026-12-26"), _load("2026-12-27")[:-1]])) as db:  # the 27th lacks an hour
        scores = live_db.read_scores(db)
    assert list(scores["day"]) == ["2026-12-26"]
    day = scores.iloc[0]
    assert (day["hours"], day["actual_peak_mw"]) == (24, 1000)
    # The average is 1010: the misses of its two models, -2% and +4%, partly cancel out
    assert day[["chronos_mape_pct", "transformer_mape_pct", "average_mape_pct", "nyiso_mape_pct"]].tolist() == pytest.approx([2, 4, 1, 10])
    assert day[["chronos_bias_mw", "average_mae_mw", "nyiso_peak_mw"]].tolist() == pytest.approx([-20, 10, 1100])


def test_later_runs_add_days_and_actual_load(tmp_path: Path) -> None:
    _save(tmp_path, "2026-12-26")
    with _open(tmp_path) as db:
        assert live_db.read_scores(db).empty
    _save(tmp_path, "2026-12-27", lightgbm=900)
    with _open(tmp_path, _load("2026-12-26")) as db:
        assert list(live_db.read_scores(db)["day"]) == ["2026-12-26"]
        assert list(live_db.read_days(db)) == ["2026-12-26", "2026-12-27"]

    # The job ran again for the newest day: its new forecast replaces the first
    _save(tmp_path, "2026-12-27", lightgbm=950)
    with _open(tmp_path, _load("2026-12-26", "2026-12-27")) as db:
        assert db.execute("SELECT DISTINCT mw FROM forecasts JOIN hours USING (hour_utc) "
                          "WHERE day = '2026-12-27' AND model = 'lightgbm'").fetchall() == [(950,)]
        assert db.execute("SELECT COUNT(*) FROM hours").fetchone() == (48,)
        assert len(live_db.read_scores(db)) == 2


def test_the_record_can_start_afresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    days, load = ["2026-12-26", "2026-12-27", "2026-12-28"], _load("2026-12-26", "2026-12-27", "2026-12-28")
    for day in days[:2]:
        _save(tmp_path, day)
    with _open(tmp_path, load) as db:
        assert list(live_db.read_scores(db)["day"]) == days[:2]

    # Before the first counted day has a forecast, the record is empty and the page can still be written
    monkeypatch.setattr(config, "LIVE_SINCE", days[2])
    with _open(tmp_path, load) as db:
        page = dashboard_data.build(live_db.read_days(db), live_db.read_scores(db), run_at="", ok=True)
    assert (page["forecast"], page["history"], page["scores"]) == (None, [], [])
    assert page["live"] == {"all_models": None, "before": None}

    # Then it starts, in the database and for the likely range, and the older files are left alone
    _save(tmp_path, days[2])
    with _open(tmp_path, load) as db:
        assert list(live_db.read_days(db)) == list(live_db.read_scores(db)["day"]) == days[2:]
        assert db.execute("SELECT COUNT(DISTINCT hour_utc) FROM forecasts").fetchone() == (24,)
    monkeypatch.setattr(config, "REPLAYED_ERRORS", tmp_path / "none.csv")
    assert len(ranges.past_errors(load, tmp_path)) == 24
    assert len(list(tmp_path.glob("forecast_*.csv"))) == 3


def test_missing_models(tmp_path: Path) -> None:
    _save(tmp_path, "2026-12-26", transformer=None, headline=1010)
    with _open(tmp_path, _load("2026-12-26")) as db:
        day, hours = live_db.read_scores(db).iloc[0], live_db.read_days(db)["2026-12-26"]
    assert day["chronos_mape_pct"] == pytest.approx(1)
    assert pd.isna(day["transformer_mape_pct"]) and pd.isna(day["average_mape_pct"])
    assert hours["average"].isna().all() and (hours["forecast_mw"] == 1010).all()


def test_first_files_had_only_lightgbm(tmp_path: Path) -> None:
    f = pd.DataFrame({"forecast_mw": 1020.0, "nyiso_forecast_mw": 1100.0, "temperature_f": 30.0}, index=_hours("2026-11-15"))
    f.rename_axis("hour_utc").to_csv(tmp_path / "forecast_2026-11-15.csv")
    with _open(tmp_path, _load("2026-11-15")) as db:
        models = {m for m, in db.execute("SELECT model FROM scores")}
        assert live_db.read_scores(db).iloc[0]["lightgbm_mape_pct"] == pytest.approx(2)
    assert models == {"lightgbm", "nyiso"}


def test_nyiso_posted_late_fills_in_but_changes_nothing(tmp_path: Path) -> None:
    _save(tmp_path, "2026-12-26", nyiso=None)
    _save(tmp_path, "2026-12-27", nyiso=1100)
    late = _load("2026-12-26", "2026-12-27") * 1.05
    with _open(tmp_path, _load("2026-12-26", "2026-12-27"), late) as db:
        assert live_db.read_scores(db)["nyiso_mape_pct"].tolist() == pytest.approx([5, 10])


@pytest.mark.parametrize("day, count", [("2026-03-08", 23), ("2026-11-01", 25)])
def test_days_when_the_clocks_change(tmp_path: Path, day: str, count: int) -> None:
    _save(tmp_path, day)
    with _open(tmp_path, _load(day)) as db:
        assert live_db.read_scores(db).iloc[0]["hours"] == count


def test_a_failed_update_changes_nothing(tmp_path: Path) -> None:
    _save(tmp_path, "2026-12-26")
    _open(tmp_path).thing.close()
    _save(tmp_path, "2026-12-27")
    _save(tmp_path, "2026-12-28", headline=None)  # a headline is required
    with pytest.raises(sqlite3.IntegrityError):
        _open(tmp_path)
    with closing(sqlite3.connect(tmp_path / "live.db")) as db:
        assert db.execute("SELECT DISTINCT day FROM hours").fetchall() == [("2026-12-26",)]


def test_the_job_goes_on_without_the_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _save(tmp_path, "2026-12-26")
    broken = tmp_path / "live.db"
    broken.write_bytes(b"not a database" * 100)
    monkeypatch.setattr(daily, "LIVE_FORECASTS", tmp_path)
    monkeypatch.setattr(live_db, "DB", broken)
    warnings: list[str] = []
    scores, days = daily.live_results(_load("2026-12-26"), NONE, warnings)
    assert list(scores["day"]) == list(days) == ["2026-12-26"]
    assert len(warnings) == 1 and "live.db not used" in warnings[0]
    assert broken.read_bytes().startswith(b"not a database")  # left as it was, to look into


def test_questions_can_only_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    _save(tmp_path, "2026-12-26")
    _open(tmp_path, _load("2026-12-26")).thing.close()
    monkeypatch.setattr(live_db, "DB", tmp_path / "live.db")
    monkeypatch.setattr("sys.argv", ["live_db"])
    live_db.main()
    assert "average" in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ["live_db", "DELETE FROM hours"])
    with pytest.raises(SystemExit):
        live_db.main()
    with _open(tmp_path) as db:
        assert db.execute("SELECT COUNT(*) FROM hours").fetchone() == (24,)


def test_summary_of_tomorrow_can_use_the_scores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _save(tmp_path, "2026-12-26")
    _save(tmp_path, "2026-12-28")
    load = _load("2026-12-26")
    with _open(tmp_path, load) as db:
        scores = live_db.read_scores(db)
    out = pd.read_csv(tmp_path / "forecast_2026-12-28.csv", index_col="hour_utc", parse_dates=True)
    out.attrs["high_last_week_f"] = 30.0
    saved = []
    monkeypatch.setattr(daily.ai_summary, "start", saved.append)
    daily.write_summary(date(2026, 12, 28), out, load, scores)
    assert "On Saturday, the last finished day, our forecast was off by 1.0% on average and NYISO's by 10.0%" in saved[0]["notes"]
