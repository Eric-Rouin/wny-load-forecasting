# Western New York Day-Ahead Load Forecast

**Live dashboard: [wny-load.ericrouin.com](https://wny-load.ericrouin.com)**

Forecasting hourly electricity demand for **NYISO Zone A (West)**, the Buffalo region,
one day ahead, and comparing the model honestly against simple baselines and NYISO's
own published forecast. A self-updating dashboard, hosted on a home server, publishes a
forecast every day and tracks its accuracy over time.

## The problem

Grid operators have to match electricity supply to demand every hour. Day-ahead load
forecasts drive which power plants are scheduled, so better forecasts mean lower costs and
fewer reliability problems, especially during heat waves and cold snaps.

## Setup

**Forecast time.** The forecast for every hour of day D is issued at 9:00 AM local time on
day D-1 (`ISSUE_HOUR` in `wnyload/config.py`). Every load-based feature uses only hours that
had finished by then, so the backtest never sees information the model wouldn't have had.

**Data (all public, free)**
| Source | What | Used for |
|---|---|---|
| NYISO `palIntegrated` | Hourly actual load by zone | Target and lag features |
| NYISO `isolf` | NYISO's own load forecast | Benchmark to beat |
| Open-Meteo archive / forecast | Hourly Buffalo (KBUF) weather | Weather features |

**Features:** hour, day of week, season, holidays; load from the same hour 1 day (when
known), 2 days and 7 days earlier, last observed load, mean load two days earlier;
temperature, humidity, dew point, cloud cover, wind, solar radiation, heating and cooling
degree hours, 24-hour mean temperature.

**Validation:** walk-forward. Each month, the model is retrained on everything observed
before that month's first forecast, then forecasts the whole month. Results are reported
over the last 24 months on hours where every model has a forecast.

**Baselines**
- *Seasonal naive:* the same hour one week earlier
- *NYISO:* NYISO's day-ahead forecast for Zone A

## Running it

```bash
pip install -r requirements.txt
python -m wnyload.download        # NYISO load + forecasts + weather, cached in data/raw
python -m wnyload.run_backtest    # features, walk-forward backtest, report and charts in reports/
python -m wnyload.forecast        # forecast tomorrow, saved to reports/forecasts/
```

`python -m wnyload.forecast --day 2026-10-22` forecasts a past day exactly as it would have
been forecast at the time (trained only on data before 9 AM the day before), so it can be
checked against the actual load. `python -m wnyload.charts` redraws the backtest charts
without re-running the backtest.

### Daily job

`python -m wnyload.daily` is the once-a-day job, meant to run shortly after 9 AM:

1. downloads new NYISO data and weather (on a fresh machine, the whole history),
2. forecasts tomorrow into `reports/live/forecasts/`,
3. scores every live forecast whose day is over against the actual load
   (`reports/live/scores.csv`: MAPE, MAE and bias for the model and NYISO, per day),
4. writes `reports/live/public/dashboard.json`, the file the dashboard reads,
5. logs the run to `reports/live/runs.csv` and `reports/live/daily.log`.

Days missed while the machine was off are scored on the next run. It exits with status 1
if any step failed. Only this job writes to `reports/live/`, so those scores measure the
real live accuracy, with weather forecasts rather than the historical weather the
backtest uses.

### Running in Docker

The job also runs in a container, which is how the home server runs it:

```bash
docker compose build daily
docker compose run --rm daily
```

`data/` and `reports/` are mounted from the host, so downloaded data and the live
forecast history survive rebuilds. The image installs the exact package versions in
`requirements-lock.txt`. After `git pull`, run `docker compose build daily` again.

To run it every morning on Windows, create a Task Scheduler task that runs at 9:30 AM
with arguments `compose run --rm daily` and *Start in* set to this folder. For the program,
use the full path to `docker.exe` (`(Get-Command docker).Source` in PowerShell prints it):
Task Scheduler can't find plain `docker` when Docker Desktop is installed for one user.

### Dashboard

`web/` is a React and TypeScript page (built with Vite, charts by Recharts) that shows the
newest forecast, how the last finished day went, and the average error so far, all next to
NYISO's forecast. There is no API or database: the page loads the one JSON file the daily job
writes, so all a visitor can reach is static files.

```bash
cd web
npm install
npm run dev                       # needs one run of the daily job for its data
```

With Docker, `docker compose up -d --build web` serves it at http://localhost:8080 through
nginx. Only `reports/live/public/` is shared with that container, read-only.

To put it on the internet, create a tunnel in the Cloudflare dashboard, route a hostname to
`http://web:80`, save the tunnel's token in `secrets/tunnel_token.txt` (ignored by Git) and run
`docker compose up -d tunnel`. The tunnel only makes outgoing connections, so no router ports
need to be opened.

![Example forecast](reports/figures/example_forecast.png)

## Results

Walk-forward backtest, November 2024 to October 2026, 17,204 hours where every model has a
forecast:

| Forecast | MAPE | MAE | RMSE |
|---|---|---|---|
| NYISO day-ahead forecast | **3.05%** | 52 MW | 67 MW |
| This model (LightGBM) | 3.87% | 64 MW | 87 MW |
| Same hour last week | 7.95% | 135 MW | 185 MW |

![Forecast error by model](reports/figures/accuracy.png)

The model cuts the naive baseline's error in half but does not yet beat NYISO. It stays within
about half a point of NYISO overnight and in the evening; roughly three quarters of the gap
comes from the hours between 9 AM and 5 PM. The model did better than NYISO in 5 of the 24
months, all between November and February.

![Forecast error by hour of day](reports/figures/error_by_hour.png)

**Why: rooftop solar.** Solar panels behind customers' meters lower the load the grid sees
on sunny days, and there are more of them every year. The model learns from past years, so
it expects more midday load than there now is. Its midday (10 AM to 3 PM) bias grows over
time and with sunshine, while NYISO's has stayed within about 20 MW since 2025 and is zero on
average in full sun:

| Midday hours | Model bias | NYISO bias |
|---|---|---|
| Second half of 2024 | −27 MW | −57 MW |
| First half of 2026 | +78 MW | −20 MW |
| Second half of 2026 | +130 MW | −20 MW |
| Cloudy (under 100 W/m² of sunlight) | −25 MW | −66 MW |
| Full sun (over 700 W/m²) | +121 MW | 0 MW |

The model's worst days are all sunny spring and summer days, when actual load dropped
sharply around midday and the model expected a normal day:

![The model's worst days](reports/figures/worst_days.png)

The same pattern shows up month by month (the gap widens from spring 2026) and by
temperature (the model falls behind on warm, usually sunny, days):

![Forecast error by month](reports/figures/monthly_error.png)
![Forecast error by temperature](reports/figures/error_by_temperature.png)
![Most recent backtest week](reports/figures/sample_week.png)

Full numbers: `reports/backtest_metrics.json`, `reports/backtest_monthly_mape.csv` and the
ten worst days in `reports/worst_days.csv`.

## Known limitations

- **Weather forecast vs. actual weather.** The backtest uses historical (reanalysis)
  weather, but the live system must use weather *forecasts*, which have their own errors.
  Backtest accuracy is therefore somewhat optimistic; the live dashboard measures the
  real number.
- **Issue time vs. NYISO.** The comparison uses the NYISO file whose first forecast day is D
  (NYISO names files for that day, not the day they are posted). It is normally posted
  around 7 to 8 AM on day D-1, shortly before this model's 9 AM issue time. On a handful of
  backtest days (under 1%) the archived file is stamped early on day D itself, which slightly
  favors NYISO.
- **One weather point.** Zone A is large; Buffalo airport weather is a simplification.

## Roadmap

1. ~~First backtest and error analysis~~ (done; see Results)
2. Feature and model improvements: account for growing rooftop solar first (a time trend,
   weighting recent data more, or NYISO's rooftop solar estimates by zone), then
   hyperparameter tuning and more weather points
3. ~~Daily job: fetch data, forecast tomorrow, score yesterday~~ (done: `wnyload.daily`,
   in Docker, scheduled on a home server)
4. ~~Dashboard~~ (done: `web/`, published from the home server through Cloudflare Tunnel)
