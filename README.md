# Western New York Day-Ahead Load Forecast

**Live dashboard: [wny-load.ericrouin.com](https://wny-load.ericrouin.com)**

Which kind of model best forecasts hourly electricity demand for **NYISO Zone A (West)**, the
Buffalo region, one day ahead? Seven of them, from linear regression to a
[PyTorch transformer](#a-transformer) and a [large pretrained model](#a-pretrained-model) fine-tuned on
a graphics card, forecast every day and are scored
against each other, simple baselines and NYISO's own published forecast. A self-updating site,
hosted on a home server, shows them side by side: on two years of past data, and live. The average
of the best two beat NYISO's forecast in the two-year test: 2.47% average error against 3.06%.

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
| Open-Meteo archive / forecast | Hourly Buffalo (KBUF) weather; forecasts are the average of six weather services | Weather features |

**Features:** hour, day of week, season, how much of a holiday it is, years since 2018; load from the same hour 1 day (when
known), 2 days and 7 days earlier, last observed load, mean load two days earlier;
temperature, humidity, dew point, cloud cover, wind, solar radiation, heating and cooling
degree hours, 24-hour mean temperature.

**Validation:** walk-forward. Each month, the model is retrained on everything observed
before that month's first forecast, then forecasts the whole month. Results are reported
over the last 24 complete months on hours where every model has a forecast.

**Live forecasts.** All seven models forecast every day (`wnyload/lineup.py`). Five are retrained every
morning. Chronos-2 and the transformer are trained on a PC with a graphics card about twice a year and
only run on the server. The headline forecast is the average of those two, and its likely
range comes from its own errors over the last 60 days. If a model can't run, the others carry on and
the site says which one is missing.

**Baselines**
- *Seasonal naive:* the same hour one week earlier
- *NYISO:* NYISO's day-ahead forecast for Zone A

## Running it

```bash
pip install -r requirements-models.txt
python -m wnyload.download        # NYISO load + forecasts + weather, cached in data/raw
python -m wnyload.run_backtest    # features, walk-forward backtest, report and charts in reports/
python -m wnyload.forecast        # forecast tomorrow, saved to reports/forecasts/
```

`python -m wnyload.forecast --day 2026-10-22` forecasts a past day with models trained only on
data before 9 AM the day before, so it can be checked against the actual load. The saved
transformer and Chronos-2 are left out of days they have already trained on. `python -m wnyload.charts` redraws the backtest charts
without re-running the backtest.

The model comparison:

```bash
python -m experiments.model_comparison test     # about 10 minutes
python -m experiments.model_comparison report
python -m experiments.demand_drift test        # uses the predictions saved by the first command
```

The transformer needs a graphics card, and its own environment (`requirements-gpu.txt` has the
steps). It uses the tables and predictions saved by the commands above and by the weather
experiment:

```bash
python -m experiments.weather_sources download  # then: choose, test
python -m experiments.transformer test          # about 30 minutes on a Radeon RX 7900 XT
python -m experiments.transformer report
```

The past-data numbers on the site come from the holiday experiment, which tests six models with the
final inputs, and from the one with the pretrained model, whose steps are at the top of
`experiments/pretrained.py`:

```bash
python -m experiments.holiday_effects test              # five models, about half an hour
python -m experiments.holiday_effects test transformer  # on the graphics card, about 50 minutes
python -m experiments.holiday_effects report
python -m experiments.pretrained report
python -m experiments.site_comparison
```

### Retraining the two large models

Nothing needs training to run the forecast. `models/transformer.pt` is in the repository. The
fine-tuned Chronos-2 is too large for that (239 MB), so it is attached to a
[release](https://github.com/Eric-Rouin/wny-load-forecasting/releases), and the first forecast downloads
it and checks it against the checksum in `models/chronos-2.json`. To make new ones, about twice a year,
on a PC with a graphics card:

```bash
python -m wnyload.train_models                  # about 15 minutes on a Radeon RX 7900 XT
```

It first replays the last 60 days with the weather forecasts of the time. If a new version does
clearly worse than the current file, it saves nothing. Publish the release it describes, commit the
files it writes to `models/`, then pull and rebuild on the server. On Windows it stops itself if the
computer runs low on memory.

### Daily job

`python -m wnyload.daily` is the once-a-day job, meant to run shortly after 9 AM:

1. downloads new NYISO data and weather (on a fresh machine, the whole history),
2. forecasts tomorrow with every model, plus a likely range, into `reports/live/forecasts/`,
3. adds the new forecast and the newest actual load to a [SQLite database](#the-live-record), and
   scores every live forecast whose day is over (MAPE, MAE and bias for each model and NYISO, per day),
4. writes a few sentences about tomorrow for the page (see [below](#the-daily-summary)),
5. writes `reports/live/public/comparison.json`, the file the site reads,
6. logs the run to `reports/live/runs.csv` and `reports/live/daily.log`.

Days missed while the machine was off are scored on the next run. It exits with status 1
if any step failed. If only some models failed, `runs.csv` says `warning` and why. Only this job writes to `reports/live/`, so those scores measure the
real live accuracy, with weather forecasts rather than the historical weather the
backtest uses.

### The live record

Every live forecast is kept twice. The original is a CSV file per day in `reports/live/forecasts/`,
saved before anything else happens. The daily job then adds it to `reports/live/live.db`, a SQLite
database (`wnyload/live_db.py`), and takes the scores and the website's data from there. If the database
is deleted, the next run fills a new one from the CSV files. If it can't be used, the run builds one in
memory instead, so the site still updates, and `runs.csv` says `warning`.

The record starts on December 30, 2026 (`LIVE_SINCE` in `wnyload/config.py`). Forecasts for a few earlier days
came from models that had learned from 28 hours of load that NYISO seems to have counted in the wrong zone
(`EXCLUDED_LOAD` there). Their files are kept, but they aren't scored or shown.

| Table | One row for each | What it holds |
|---|---|---|
| `hours` | forecast hour | Headline forecast, likely range, forecast temperature, actual load |
| `forecasts` | hour and model | That model's forecast; NYISO's is `nyiso`, the average of the best two `average` |
| `scores` | finished day and model | The day's errors. A view, calculated from the other two when it is read |

To ask it something, in read-only mode (on the server, put `docker compose run --rm daily` in front):

```bash
python -m wnyload.live_db         # each forecast's average error so far
python -m wnyload.live_db "SELECT model, ROUND(AVG(mape_pct), 2) AS error_pct FROM scores WHERE strftime('%w', day) IN ('0', '6') GROUP BY model ORDER BY error_pct"
```

The second one ranks the forecasts on weekends. This one shows how often the likely range held:

```sql
SELECT ROUND(100.0 * AVG(actual_mw BETWEEN low_mw AND high_mw), 1) AS held_pct
FROM hours WHERE actual_mw IS NOT NULL AND low_mw IS NOT NULL
```

### Running in Docker

The job also runs in a container, which is how the home server runs it:

```bash
docker compose build daily
docker compose run --rm daily
```

`data/` and `reports/` are mounted from the host, so downloaded data and the live
forecast history survive rebuilds. The image installs the exact package versions in
the `requirements-lock*.txt` files, and includes the trained transformer. The whole job takes about a
minute and 1.2 GB of memory. After `git pull`, run `docker compose build daily` again.

To run it every morning on Windows, create a Task Scheduler task that runs at 9:30 AM
with arguments `compose run --rm daily` and *Start in* set to this folder. For the program,
use the full path to `docker.exe` (`(Get-Command docker).Source` in PowerShell prints it):
Task Scheduler can't find plain `docker` when Docker Desktop is installed for one user.

### Dashboard

`web/` is a React and TypeScript page (built with Vite, charts by Recharts) that compares
the models: tomorrow's forecasts, past live forecasts against the actual demand (up to a year), a scoreboard, and when each model
does well (by month, hour, season and temperature). Tabs on top of each graph turn models on and off;
it opens with the most accurate forecast and NYISO's. The skyline at the top is drawn from the day's forecast,
one building per hour (`web/src/Skyline.tsx`), and the page opens in light or dark mode by the visitor's own clock.
There is no API, and the page never touches the database: it loads the one JSON file the daily job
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

### The daily summary

A few sentences above the first graph say what tomorrow should look like. Code writes them every day.
When my own PC is on, a language model running on its graphics card (Qwen3.8 27B) writes them instead,
and the page says which of the two you are reading.

The model only does the wording. Code (`wnyload/summary.py`) picks what stands out, such as a holiday, a
jump from last week or a big gap with NYISO, and works out every number. It then checks the model's text
against those facts: each number, whether differences go up or down, the date, and any holiday. A text
that fails is never shown. After three failures the code's own text stays. The check was built after the
first trial of 60 days, in which every number was right but the model called July 3 Independence Day.
It can't catch every possible mistake, so all answers are kept in `reports/live/ai_summaries.jsonl`.

The home server has no graphics card, so it asks the PC over the home network:

1. On the PC, install [Ollama](https://ollama.com) and add a model named `qwen3.8-27b-small`
   (I use Unsloth's 14 GB version, `UD-IQ4_XS`). It needs 15.5 GB free on the graphics card.
2. Run `python -m wnyload.summary_server --listen 0.0.0.0 --allow <the server's address>` there, and allow
   only that address in the firewall. This small program keeps Ollama itself closed to the network, and
   refuses while something else, such as a game, is using the card. It starts Ollama if it isn't running,
   and closes it again about a minute after the text is written. If everyday apps take up a little too much
   of the card, it can close them: add `--close <app>` for each one, in the order they may go. It closes no
   more than it needs, and none at all if that still wouldn't make enough room. It doesn't wait for them
   to save, even with a window open, so name only apps that can go at any time.
3. On the server, put `SUMMARY_PC=http://<the PC's address>:8765` in a file named `.env`. The daily job
   then asks once. To keep trying until the PC is on, schedule this every half hour until the evening:
   `docker compose run --rm daily python -m wnyload.ai_summary`.

### Testing the page

`tests/test_e2e.py` checks the site in a real browser with [Playwright](https://playwright.dev). It makes
up a few days of forecasts whose errors are known exactly, scores them and writes the page's data with
the daily job's own code, builds the page, and then clicks through it in headless Chromium: the rankings,
tomorrow's numbers, the skyline, the model buttons, the past-data views, every warning message, and the layout on a
phone. GitHub Actions runs the tests on every push (`.github/workflows/ci.yml`).

```bash
pip install -r requirements-test.txt
playwright install chromium
npm ci --prefix web
pytest                            # about half a minute
```

### Knowing when it breaks

Every morning at 10:23, GitHub Actions visits the public site (`.github/workflows/check-site.yml`) and
runs `python -m wnyload.check_site`, which fails if the site doesn't load, the page is older than its
data, tomorrow's forecast isn't there, the daily job reported an error, a model is missing or the public
MCP server doesn't answer. GitHub then emails me. It runs on GitHub
because a home server that is off, or offline, can't report that itself. The same command works on any
computer.

### Asking an AI assistant

`wnyload/mcp_server.py` is an [MCP](https://modelcontextprotocol.io) server: it lets an assistant such
as Claude look up this project's real numbers to answer questions like "Which model does best on hot
days?" or "What went wrong on Good Friday 2026?".

| Tool | What it returns |
|---|---|
| `list_models` | Each forecast, its error so far, and which dates have data |
| `get_forecast` | One day's hourly forecasts from every model, with the actual load once it's known |
| `compare_models` | Average errors over any period, also by month, season, weekday, hour or temperature |
| `get_worst_days` | The biggest misses, with the weather, holidays and NYISO's error on the same days |

The tools only read. Past-data answers come from `reports/test_forecasts.csv`, every hour of the
two-year test, and live ones from the file the website loads, so it works on any computer. The two are
always labeled and never averaged together.

**The public one** is at `https://wny-load.ericrouin.com/mcp`. It needs no account, key or download:

- **Claude (web, desktop or phone):** add a custom connector with that address in the settings.
- **Claude Code:** `claude mcp add --transport http wny-load https://wny-load.ericrouin.com/mcp`
- **Other assistants:** add it as a remote (streamable HTTP) MCP server without sign-in.

It runs on the home server next to the page: `docker compose up -d --build web mcp`. There is no AI in it,
so questions cost the server only a moment of processor time. Since anyone can send it anything:

- It can only be asked the four questions above, and each input is checked against a fixed list or a type.
- Its container holds public results and nothing else, can't write anything, has no administrator
  rights, and is on a network of its own without a route to the internet or the home network.
- `web/nginx.conf` limits how often each visitor and everyone together may ask, and Docker caps its
  processor time and RAM, so a flood can't slow down the page or the daily job.

`tests/test_mcp_server.py` checks what it answers and refuses, and `tests/test_containers.py` tries on
GitHub to flood the real containers and to break out of them.

**Your own copy** runs on your computer, started by the assistant:

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements-mcp.txt
```

- **Claude Code:** open this folder. `.mcp.json` is picked up in a new session, which asks before
  using it. Outside Windows, set `WNYLOAD_PYTHON` to `.venv/bin/python` first.
- **Claude Desktop:** add this under `mcpServers` in `claude_desktop_config.json` (Settings >
  Developer > Edit Config), with this folder's full path in both places, and restart the app:

```json
"wny-load": {
  "command": "C:\\path\\to\\wny-load-forecasting\\.venv\\Scripts\\python.exe",
  "args": ["-m", "wnyload.mcp_server"],
  "env": {"PYTHONPATH": "C:\\path\\to\\wny-load-forecasting"}
}
```

## Results

Test on November 2024 to October 2026, 17,520 hours, with the weather forecasts available the day
before:

| Forecast | MAPE | Compared with NYISO (95% range) | Months better than NYISO |
|---|---|---|---|
| Average of Chronos-2 and the transformer | **2.47%** | −0.75 to −0.43 | 22 of 24 |
| Chronos-2, fine-tuned | 2.66% | −0.57 to −0.23 | 18 |
| Transformer | 2.75% | −0.48 to −0.15 | 16 |
| NYISO day-ahead forecast | 3.06% | | |
| XGBoost | 3.24% | −0.02 to +0.39 | 8 |
| LightGBM | 3.26% | 0.00 to +0.40 | 8 |
| Linear regression | 3.52% | +0.25 to +0.67 | 5 |
| Random forest | 3.85% | +0.57 to +1.02 | 5 |
| Neural network (feed-forward) | 3.89% | +0.53 to +1.13 | 4 |
| Same hour last week | 7.89% | +4.10 to +5.61 | 0 |

The average of two is best in every season, though below 20 °F Chronos-2 alone is slightly better.
Recent weeks have been harder for every forecast: from October 25 to December 23, 2026, with models
trained on data up to that point, the average of two was still first (3.27%), but LightGBM (3.52%) was
level with Chronos-2 (3.56%) and the transformer (3.57%), and NYISO was last (3.81%). That is why the
site keeps a live score next to the past-data one.

The rest of this section is how it got there. In short: a
[calendar trend](#what-fixed-the-first-version-solar-or-just-time),
[six weather services instead of one](#better-weather-forecasts), a [transformer](#a-transformer), a
better [description of holidays](#holidays-arent-all-alike) and a
[pretrained model](#a-pretrained-model). The sections before the holidays used a simpler description of
them, so some of their numbers differ slightly from the table above.

### LightGBM alone

With the weather that actually happened:

| Forecast | MAPE | MAE | RMSE |
|---|---|---|---|
| NYISO day-ahead forecast | **3.06%** | 52 MW | 67 MW |
| LightGBM | 3.14% | 53 MW | 70 MW |
| Same hour last week | 7.89% | 134 MW | 183 MW |

![Forecast error by model](reports/figures/accuracy.png)

LightGBM comes within a tenth of a point of NYISO, and did better in 10 of the 24 months. With one
service's weather forecasts from the day before, though, its error is **3.49%** (see below).

### What fixed the first version: solar, or just time?

The first version scored 3.86%. Its forecasts were too high around midday, and by more every
year: +130 MW from 10 AM to 3 PM in the second half of 2026. The likely cause was rooftop
solar, which lowers the load the grid sees on sunny days and keeps growing. So I tested ways
to tell the model about it (`python -m experiments.solar_and_trend`):

![Results of the solar experiment](reports/figures/solar_experiment.png)

- **A calendar trend did most of the work.** The first version had no feature that told 2019
  apart from 2026, so it averaged old years in with recent ones. Adding the number of years
  since the data starts removed most of the midday error.
- **Solar data added little on top.** Growth in installed capacity, from the state's list of
  projects, made no measurable difference. Adding NYISO's rooftop solar forecast as well
  gained less than 0.1 points. That isn't worth two more data sources in the daily job, so
  the model uses only the trend.
- **Two small errors turned up on the way.** Open-Meteo's sunlight is the average of the hour
  *before* its timestamp, so the model had been seeing the sun an hour late. And on the
  25-hour day each fall, one feature used an hour that hadn't finished by the issue time.
  Both are fixed; neither changed the overall score much.

| Midday bias (10 AM to 3 PM) | First version | Now | NYISO |
|---|---|---|---|
| First half of 2026 | +78 MW | +30 MW | −20 MW |
| Second half of 2026 | +130 MW | +29 MW | −25 MW |
| Full sun (over 700 W/m²) | +121 MW | +31 MW | +2 MW |

### Where it still falls short

What's left of the gap to NYISO comes from the hours between 9 AM and 4 PM:

![Forecast error by hour of day](reports/figures/error_by_hour.png)

It also falls behind in very cold and warm weather, most of all on the hottest days. Its worst days include sharp
midday drops that it only partly expects:

![Forecast error by temperature](reports/figures/error_by_temperature.png)
![The model's worst days](reports/figures/worst_days.png)
![Forecast error by month](reports/figures/monthly_error.png)
![Most recent backtest week](reports/figures/sample_week.png)

### Which kind of model works best?

Five kinds of model, given exactly the same features, training data and test hours
(`experiments/model_comparison.py`, models in `wnyload/models.py`). I chose each one's
settings on months from before the test period, then ran the test once:

![Error of five kinds of model](reports/figures/model_comparison.png)

| Model | Tuning months (2022 to 2024) | Test, day-ahead weather | Test, actual weather | Time to train |
|---|---|---|---|---|
| LightGBM | 2.66% | 3.49% | **3.14%** | 4 s |
| XGBoost | 2.67% | 3.49% | 3.18% | 12 s |
| Linear regression (ridge, one per hour) | 3.47% | 3.82% | 3.51% | under 1 s |
| Random forest | 3.05% | 4.12% | 3.96% | 7 s |
| Neural network (PyTorch) | 2.68% | 4.12% | 4.01% | 27 s |
| Average of LightGBM and the neural network | **2.50%** | 3.54% | 3.31% | |
| Average of all five | 2.61% | **3.47%** | 3.22% | |

- **LightGBM stays.** XGBoost ties with it. So does the average of all five: its 0.02-point
  lead with day-ahead weather is well within chance (95% range −0.11 to +0.07), and it would
  mean training five models a day.
- **The neural network looked as good as LightGBM until the test.** Demand fell during the
  test period, and it didn't follow: its forecasts averaged 41 MW too high. Moving the
  calendar forward a year lowers LightGBM's and XGBoost's forecasts by about 45 MW on
  average, and the other three models' by 10 MW or less. With each month's average miss taken
  out, the network's error is 3.0%, close to LightGBM's 2.9%, so it learned the daily and
  weather patterns well and the overall level badly.
  (`python -m experiments.model_comparison drift` repeats the calendar check.)
- **That also undid the averaging.** Combining LightGBM with the neural network was the best
  of all 26 combinations on the tuning months, and worse than LightGBM alone in the test.
- **Linear regression did better than expected,** ahead of the random forest and the neural
  network, helped by a few hand-made columns for the curves in the weather response.

### Helping the models follow demand

The neural network's problem was the level of demand, so I tried four ways to fix that
(`experiments/demand_drift.py`), choosing between them on the two years before the test:

- **Three changes to its training didn't help.** Predicting the change from recent demand was
  clearly worse (3.21% against 2.67%), because recent days carry their own weather with them.
  Counting recent years more, or finishing with extra training on the last year, did no better
  than leaving it alone.
- **Learning from recent errors did.** Each morning, move the forecast by half of its average
  miss over the last three full days known by then. It needs no retraining, and works for any
  model.

![Error before and after learning from recent errors](reports/figures/demand_drift.png)

| Test error, before → after | Day-ahead weather | Actual weather |
|---|---|---|
| Neural network | 4.12% → 3.56% | 4.01% → 3.29% |
| LightGBM | 3.49% → 3.36% | 3.14% → 2.99% |
| Average of the two | 3.54% → **3.28%** | 3.31% → **2.96%** |
| NYISO | 3.06% → 2.90% | 3.06% → 2.90% |

With the correction on both, averaging LightGBM with the network now beats LightGBM alone by
0.07 points with day-ahead weather; with actual weather the two are too close to call. There,
the average's error is below NYISO's published 3.06%, but that is a tie (95% range of the
difference −0.29 to +0.08), and NYISO's forecast would gain from the same correction. With
day-ahead weather, NYISO is still ahead.

The live forecast doesn't use this. It made the transformer below worse, and LightGBM retrains every
day, which already does part of the same job: in a separate run with weekly instead of monthly
retraining, the correction improved LightGBM by only 0.06 to 0.07 points, which could be chance. One more caution: the test results
without the correction were already known when I looked for a fix, though its settings were
chosen without them.

### Better weather forecasts

Weather forecast errors cost LightGBM 0.35 points (3.49% against 3.14%). So I tested
better weather input (`experiments/weather_sources.py`), choosing on months before the test:

- **Averaging several weather services was the biggest gain.** The live job used to have one forecast,
  for Buffalo the US GFS model. On the 2024 months before the test, its day-ahead temperature
  was off by 1.5 °C on average, against 1.0 °C for the European ECMWF model. Averaging six
  services cut the load error on those months from 3.03% to 2.73%, more than any one service.
- **More places didn't help.** Averaging the weather at five places across the zone helped
  slightly with actual weather, but not with day-ahead forecasts.
- **Neither did training on past weather forecasts,** or correcting each forecast's usual
  error first. Archived forecasts only start in February 2024, so there was little to learn from.

In the test, six services cut LightGBM's error from 3.49% to **3.26%**. Together with the steps
above, it reaches 3.04%, level with NYISO's 3.06% on day-ahead weather (95% range of the
difference −0.20 to +0.16):

![How each step closed the gap to NYISO](reports/figures/progress.png)

The live job now uses the six services. The newest weeks are
a reminder that a two-year average hides hard stretches: from November 1 to December 22, 2026,
which played no part in any choice, six services again beat one (4.82% against 4.96%), but
NYISO's error was 3.89%.

### A transformer

The models above see one row per hour, with a few past loads picked by hand. A transformer, the
design behind today's language models, can read the recent past hour by hour and learn for itself
which hours matter. This one is small (about 600,000 parameters), written in PyTorch
(`wnyload/transformer.py`) and trained on a graphics card. It reads three days of load, weather
and calendar, plus the weather forecast, and predicts every hour up to the end of the next day at
once. Each hour also comes with the load 2 and 7 days before it. Loads are given relative to the last week's average, so it can follow demand up or down.

![Error of the transformer and earlier models](reports/figures/transformer.png)

| | LightGBM | Transformer | Average of the two | NYISO |
|---|---|---|---|---|
| 16 earlier months, not used to choose settings | 2.70% | 2.46% | **2.34%** | 3.48% |
| Test, day-ahead weather from six services | 3.26% | 2.82% | **2.73%** | 3.06% |
| Test, actual weather | 3.14% | 2.65% | **2.60%** | 3.06% |
| Nov 1 to Dec 22, 2026, day-ahead weather | 4.83% | 3.95% | 3.95% | **3.89%** |

- **It is the first model here to clearly beat NYISO.** With day-ahead weather, the average of the
  transformer and LightGBM is 0.33 points better (95% range 0.16 to 0.51), and better in 16 of
  the 24 months. With weather from one service, the two are level (3.00% against 3.06%).
- **Less history worked better.** Three days of context beat one and two weeks, and longer training
  or a wider network didn't help. With only a few years of data, a bigger model learns the past
  too closely.
- **The random start matters,** by up to 0.15 points on the tuning months. So the forecast is the
  average of three networks trained from different starts.
- **It doesn't need the correction from recent errors.** That made it worse, on the earlier months
  and in the test.

Three cautions. It gets more to work with than the other models: every recent hour, not a chosen
few. Its settings came from months before the test, but the idea of working relative to last
week's average came from seeing the first neural network fail in the test. And on the newest
weeks, which played no part in any choice, it is only level with NYISO, though well ahead of
LightGBM.

**It doesn't need frequent retraining.** I trained it once, at five different points in the test
period, and kept using each version (`python -m experiments.transformer aging`). Averaged with a
LightGBM that is still retrained monthly, a transformer 10 to 12 months old scored 2.78%, against
2.73% with one retrained every month. So it can be trained now and then on a PC with a graphics
card, while the home server, which has none, only runs it.

### Holidays aren't all alike

The models used to get one yes/no flag for New York's public holidays. Christmas looked the same to
them as Lincoln's Birthday, and Christmas Eve looked like any other day: the average forecast ran 83 MW
too high on it in 2024 and 129 MW in 2025. So I measured how far demand really dropped on each special
day from 2018 to October 2024 (`experiments/holiday_effects.py`), against a model that knew of no
holidays:

| Days | Average change in demand | Now counts as |
|---|---|---|
| Thanksgiving and the day after, Christmas, New Year's Day, Memorial Day, July 4, Labor Day | −5 to −11% | 1 |
| Christmas Eve, New Year's Eve, Good Friday, Easter | −3 to −4% | 0.5 |
| December 26 to 30 | −1%, −2% on weekdays | 0.25 |
| Juneteenth, Columbus Day, Veterans Day, Election Day and the other public holidays | −2 to +1% | 0 |

The models also get this number for 1, 2 and 7 days earlier, since the load on a holiday is a poor
guide to an ordinary day. LightGBM and linear regression both did best with this version, out of six,
on the four years before the test. On the last two of those, the transformer went from 2.41% to 2.35%
and the average of it and LightGBM from 2.30% to 2.23%. Then the test, by kind of day:

| | Half holidays (8 days) | Big holidays (15) | Other public holidays (16) | All 730 days |
|---|---|---|---|---|
| Transformer | 6.14% → 3.97% | 4.05% → 3.46% | 3.70% → 2.59% | 2.82% → **2.75%** |
| LightGBM | 5.66% → 5.45% | 3.94% → 3.21% | 3.87% → 3.91% | 3.26% → 3.26% |
| Average of the two | 5.64% → 4.39% | 3.13% → 2.97% | 3.03% → 2.95% | 2.73% → **2.73%** |

It fixed what it was meant to: the average forecast was 7 MW too low on Christmas Eve 2024, and 72 MW
too high in 2025. The headline number didn't move, though, because special days are few and the
average had already evened out part of the two models' holiday errors. And not every day got better:
New Year's Eve went from about right to 40 to 60 MW too low, and Good Friday 2026 was still 171 MW too
high.

### A pretrained model

Every model above learned only from Buffalo. [Chronos-2](https://huggingface.co/amazon/chronos-2)
(Amazon, 120 million parameters) learned from many thousands of other time series, and forecasts a new
one by reading its recent past. I gave it three months of hourly load, weather and calendar
(`experiments/pretrained.py`), first as downloaded, then fine-tuned on this data on the graphics card,
again every six months. Inputs and settings were chosen on months before the test:

| | Two years before the test, actual weather | Test, day-ahead weather | Test months better than NYISO |
|---|---|---|---|
| Fine-tuned Chronos-2 and the transformer, averaged | **2.05%** | **2.47%** | 22 of 24 |
| Fine-tuned Chronos-2, LightGBM and the transformer | 2.06% | 2.53% | 20 |
| Chronos-2 as downloaded, LightGBM and the transformer | 2.13% | 2.56% | 21 |
| Fine-tuned Chronos-2 | 2.16% | 2.66% | 18 |
| LightGBM and the transformer (the headline forecast before) | 2.23% | 2.73% | 16 |
| Transformer | 2.35% | 2.75% | 16 |
| Chronos-2 as downloaded | 2.55% | 2.99% | 13 |
| NYISO | | 3.06% | |
| LightGBM | 2.57% | 3.26% | 8 |

- **Without any training on Buffalo, it beat LightGBM** and was level with NYISO (95% range of the
  difference −0.25 to +0.12).
- **Fine-tuning made it the best single model,** though its lead over the transformer is small.
- **Averaged with the transformer, it is the best forecast here:** 0.26 points better than the headline
  forecast before it (95% range 0.18 to 0.34). That pair also came first on the earlier months.
- **It hadn't seen the answers.** Chronos-2 came out in October 2025. From November 2025 on, the pair
  still leads by as much: 2.56%, against 2.89% for the forecast before it and 3.19% for NYISO.

Forecasting a day takes a few seconds on an ordinary processor, so the server runs it without a graphics
card. The published file stores the weights at half precision, which halves its size and moved a day's
forecast by at most 0.14 MW.

### How sure is the forecast?

A single number hides the uncertainty, so I tested ways to add a range that should hold 90% of
the time (`experiments/forecast_ranges.py`):

![A week of forecasts with their ranges](reports/figures/forecast_ranges.png)

- **The simple method won.** It takes the spread of the forecast's own errors over the last 60
  days, by time of day. On the months before the test it matched or beat models trained to predict
  the edges of the range in 3 of 4 comparisons, with nothing extra to train.
- **Those models were far too confident** on their own: their 90% ranges held 76 to 78% of the
  time, until they were adjusted using recent errors.
- **In the test, the 90% range held 86% of the time,** and the 50% range 48%, so both are slightly
  too narrow. By month, the 90% range held between 71% (June 2025) and 97% (October 2026) of the
  time. It was weakest in summer and winter, and held 81% of the time above 25 °C.

Those tests used LightGBM. Around the live forecast, the average of two models, the same 90% range
held 87% of the time and is narrower: 170 MW wide on average, against 218 MW. Until the live job
has 60 days of errors of its own, the rest come from replaying recent days
(`models/replayed_errors.csv`).

Full numbers: `reports/backtest_metrics.json`, `reports/backtest_monthly_mape.csv` and the
ten worst days in `reports/worst_days.csv`. The experiment's are in
`reports/solar_experiment.csv`, and the model comparison's in `reports/model_comparison.csv`
and `reports/model_tuning.csv`. The other experiments' are in
`reports/site_comparison.json` (what the site shows), `reports/test_forecasts.csv` (every hour of it),
`reports/drift_*.csv`, `reports/holidays_*.csv`, `reports/weather_*.csv`, `reports/transformer_*.csv`,
`reports/pretrained_*.csv` and `reports/ranges_*.csv`.

## Known limitations

- **Archived weather forecasts.** The headline test uses archived day-ahead weather forecasts, most of
  them a few hours older than the ones the live job gets. The live dashboard measures the real number.
- **Issue time vs. NYISO.** The comparison uses the NYISO file whose first forecast day is D
  (NYISO names files for that day, not the day they are posted). It is normally posted
  around 7 to 8 AM on day D-1, shortly before this model's 9 AM issue time. On a handful of
  backtest days (under 1%) the archived file is stamped early on day D itself, which slightly
  favors NYISO.
- **One weather point.** Zone A is large and the model only sees Buffalo airport, though
  averaging five places didn't help when tested.

## Roadmap

1. ~~First backtest and error analysis~~ (done; see Results)
2. Feature and model improvements: ~~account for growing rooftop solar~~ (done; see Results),
   ~~better weather input~~, ~~a transformer and forecast ranges in the live job~~,
   ~~a better description of holidays~~ and ~~a pretrained model~~ (done)
3. ~~Daily job: fetch data, forecast tomorrow, score yesterday~~ (done: `wnyload.daily`,
   in Docker, scheduled on a home server)
4. ~~Compare kinds of model, help them follow changes in demand, and try a transformer~~ (done;
   see Results)
5. ~~Dashboard~~ (done: `web/`, published from the home server through Cloudflare Tunnel)
6. ~~Let an AI assistant look up forecasts and scores~~ (done: `wnyload/mcp_server.py`, open to anyone at
   [/mcp](#asking-an-ai-assistant))
7. ~~A daily summary, written by AI when my PC is on~~ (done: `wnyload/ai_summary.py`)
