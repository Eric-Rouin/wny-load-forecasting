"""Project-wide settings."""
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
TRANSFORMER = ROOT / "models" / "transformer.pt"  # made by wnyload.train_models
CHRONOS = ROOT / "models" / "chronos-2.json"  # likewise; where to get the fine-tuned Chronos-2
CHRONOS_FILES = ROOT / "data" / "models"  # and where it is kept
CHRONOS_ORIGINAL = DATA_RAW / "experiments" / "chronos-2"  # as Amazon published it, for training
REPLAYED_ERRORS = ROOT / "models" / "replayed_errors.csv"  # likewise; see wnyload/ranges.py

# NYISO load zone A ("West"): Buffalo / Western New York.
ZONE_NAME_LOAD = "WEST"      # value in the "Name" column of palIntegrated files
ZONE_NAME_FORECAST = "West"  # column name in isolf files

# Weather point: Buffalo Niagara International Airport (KBUF).
WEATHER_LAT = 42.94
WEATHER_LON = -78.73
LOCAL_TZ = "America/New_York"

WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "cloud_cover",
    "wind_speed_10m",
    "shortwave_radiation",
]

# History to download and use.
START_DATE = "2018-01-01"

# Load that NYISO published but that is treated as missing, in UTC: first hour, and the hour after
# the last. Nothing learns from these hours, uses them as an input or is scored on them.
#   December 8, 3 PM to December 9, 7 PM, 2026: within 5 minutes, 300 to 500 MW moved from zone A to
#   its neighbor, zone B (Genesee), and 28 hours later back again, while their sum hardly changed.
#   Probably a wrong meter between the two. Real extremes, such as heat waves, are never left out.
EXCLUDED_LOAD = [("2026-12-08 20:00", "2026-12-10 00:00")]

# First day of the live record, in Buffalo. Forecasts for earlier days came from models that had
# learned from the hours above. Their files are kept, but nothing is scored or shown from them.
LIVE_SINCE = "2026-12-30"

# Forecast setup: the forecast for every hour of day D is issued at
# ISSUE_HOUR (local time) on day D-1. Features may only use load observed
# at or before that moment. This is what keeps the backtest honest.
ISSUE_HOUR = 9


def local_today() -> date:
    """Today's date in Buffalo, whatever the machine's (or container's) clock zone is."""
    return datetime.now(ZoneInfo(LOCAL_TZ)).date()
