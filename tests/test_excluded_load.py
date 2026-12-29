"""Tests for the hours of load that are left out (config.EXCLUDED_LOAD): only those, and everywhere."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wnyload import config, data_nyiso, ranges
from wnyload.features import build_table

HOURS = pd.date_range("2026-11-25", "2026-12-20", freq="h", inclusive="left", tz=config.LOCAL_TZ)
LEFT_OUT = pd.date_range("2026-12-08 15:00", "2026-12-09 18:00", freq="h", tz=config.LOCAL_TZ)


@pytest.fixture
def load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> pd.Series:
    """Load read from files like NYISO's, with a different number in every hour."""
    (tmp_path / "palIntegrated").mkdir()
    for month, hours in HOURS.to_series().groupby(HOURS.strftime("%Y%m")):
        with zipfile.ZipFile(tmp_path / "palIntegrated" / f"{month}.zip", "w") as zf:
            for day, h in hours.groupby(hours.dt.strftime("%Y%m%d")):
                rows = pd.DataFrame({"Time Stamp": h.dt.strftime("%m/%d/%Y %H:%M:%S"), "Time Zone": "EST", "Name": "WEST",
                                     "PTID": 61752, "Integrated Load": 1000.0 + HOURS.get_indexer(h.index)})
                zf.writestr(f"{day}palIntegrated.csv", rows.to_csv(index=False))
    monkeypatch.setattr(config, "DATA_RAW", tmp_path)
    return data_nyiso.load_actuals()


def test_only_those_28_hours_are_empty(load: pd.Series) -> None:
    assert len(LEFT_OUT) == 28
    assert list(load.index) == list(HOURS.tz_convert("UTC"))  # the hours are still there, without a value
    assert list(load.index[load.isna()]) == list(LEFT_OUT.tz_convert("UTC"))
    assert load.dropna().tolist() == [1000.0 + i for i, h in enumerate(HOURS) if h not in LEFT_OUT]


def test_no_input_is_made_from_them(load: pd.Series) -> None:
    weather = pd.DataFrame(10.0, index=load.index, columns=config.WEATHER_VARS)
    table = build_table(load, weather)
    # The same inputs, if the left-out hours had held a number that stands out
    spoiled = build_table(load.fillna(1e9), weather)
    inputs = [c for c in table if c.startswith("load_")]
    assert (spoiled[inputs] > 1e6).any().all()  # each of them would have used these hours...
    assert not (table[inputs] > 1e6).any(axis=None)
    pd.testing.assert_frame_equal(table[inputs], spoiled[inputs].mask(spoiled[inputs] > 1e6))  # ...and is empty instead


def test_range_does_not_learn_from_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    errors = pd.Series(1.0, index=HOURS.tz_convert("UTC"), name="error_mw")
    errors[errors.index.isin(LEFT_OUT)] = -400
    errors.to_csv(tmp_path / "errors.csv", index_label="hour_utc")
    monkeypatch.setattr(config, "REPLAYED_ERRORS", tmp_path / "errors.csv")
    used = ranges.past_errors(pd.Series(dtype=float), tmp_path)
    assert len(used) == len(HOURS) - 28 and (used == 1).all()


def test_no_exclusion_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "EXCLUDED_LOAD", [])
    assert not np.any(data_nyiso.excluded(HOURS))
