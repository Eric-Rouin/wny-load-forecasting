import { useEffect, useState, type CSSProperties } from "react";
import { ErrorChart, HourlyChart, LineKey, type Selection } from "./charts";
import { hoursOf, loadComparison, lowest, peak, type ByForecast, type Comparison, type Group, type Score, type Summary } from "./data";
import { addDays, clock, longDay, mw, pct, relativeDay, runTime, shortDay, shortMonth } from "./format";
import { color, FORECASTS, IDS, isDashed, type Id } from "./models";

const GITHUB = "https://github.com/Eric-Rouin/wny-load-forecasting";
const PORTFOLIO = "https://ericrouin.com";
const CHART_DAYS = 60; // most recent scored days to plot
const MODELS = IDS.filter((id) => id !== "average" && id !== "nyiso");
const OURS = IDS.filter((id) => id !== "nyiso");

export function App() {
  const [data, setData] = useState<Comparison | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    loadComparison().then(setData, () => setFailed(true));
  }, []);

  return (
    <main>
      <header>
        <div className="top">
          <h1>Western New York electricity forecast</h1>
          <div className="top-links">
            <a href={PORTFOLIO}>My portfolio</a>
            <ThemeButton />
          </div>
        </div>
        <p>
          Seven models each predict how much electricity the Buffalo region will use tomorrow, hour by hour. {data && <Finding data={data} />}
        </p>
      </header>
      {failed && <p className="notice" role="alert">The forecasts couldn’t be loaded. Please try again in a few minutes.</p>}
      {data && <Results data={data} />}
      <Models />
      <About />
      <footer>
        {data && <p>Last updated {runTime(data.run_at)}.</p>}
        <p>Load data and the comparison forecast come from NYISO, and weather from Open-Meteo. This is a personal project, not affiliated with NYISO.</p>
      </footer>
    </main>
  );
}

/** Switches between dark, the default, and light. public/theme.js applies the choice on the next visit. */
function ThemeButton() {
  const [light, setLight] = useState(document.documentElement.dataset.theme === "light");
  const toggle = () => {
    const theme = light ? "dark" : "light";
    document.documentElement.dataset.theme = theme;
    setLight(!light);
    try {
      localStorage.setItem("theme", theme);
    } catch {
      // Storage can be blocked. The choice then lasts until the page is closed.
    }
  };
  return <button className="plain" onClick={toggle}>{light ? "Dark mode" : "Light mode"}</button>;
}

/** The main result, in a sentence. */
function Finding({ data }: { data: Comparison }) {
  const past = data.past_data;
  const best = past && lowest(past.error_pct, OURS);
  if (!past || !best) return null;
  return (
    <>
      Over two years of past data, the best was {withArticle(best)}, off by {pct(past.error_pct[best]!)} in a typical
      hour. NYISO, which runs the state’s power grid, was off by {pct(past.error_pct.nyiso!)}.
    </>
  );
}

/** What the graphs open with: the most accurate forecast that ran for tomorrow, and NYISO's. */
function startingPair({ past_data: past, forecast }: Comparison): Id[] {
  const ran = forecast ? OURS.filter((id) => forecast.hours.some((h) => typeof h.forecast_mw[id] === "number")) : OURS;
  const best = (past && lowest(past.error_pct, ran)) ?? ran[0] ?? "average";
  return [best, "nyiso"];
}

function Results({ data }: { data: Comparison }) {
  const [start] = useState(() => startingPair(data));
  const [shown, set] = useState(start);
  const selection: Selection = { shown, start, set };
  return (
    <>
      <Forecast data={data} selection={selection} />
      <History data={data} selection={selection} />
      <Scoreboard data={data} />
      <Strengths data={data} selection={selection} />
      <LiveRecord data={data} selection={selection} />
    </>
  );
}

const days = (n: number) => `${n}\u00a0${n === 1 ? "day" : "days"}`;

function Scoreboard({ data }: { data: Comparison }) {
  const { past_data: past, live } = data;
  const [byLive, setByLive] = useState(false);
  if (!past) return null;
  const liveErrors = live.all_models?.error_pct;
  const errors = byLive && liveErrors ? liveErrors : past.error_pct;
  const ranked = [...IDS].sort((a, b) => (errors[a] ?? Infinity) - (errors[b] ?? Infinity));
  const months = past.by_month.length;
  const known = IDS.flatMap((id) => errors[id] ?? []);
  const low = Math.floor(Math.min(...known) * 2) / 2;
  const high = Math.ceil(Math.max(...known) * 2) / 2;
  const at = (value: number) => `${((value - low) / (high - low || 1)) * 100}%`;

  return (
    <section>
      <h2>Scoreboard</h2>
      <p>
        How far off each forecast is in a typical hour, as a share of the electricity really used. Lower is better.
        The dashed line marks NYISO, so a dot to its left beat the grid operator.
      </p>
      {liveErrors && (
        <div className="views" role="group" aria-label="Rank by">
          <button aria-pressed={!byLive} onClick={() => setByLive(false)}>Rank by past data</button>
          <button aria-pressed={byLive} onClick={() => setByLive(true)}>Rank by live results</button>
        </div>
      )}
      <div className="table-scroll">
        <table className="scoreboard" style={{ "--nyiso-at": at(errors.nyiso ?? low) } as CSSProperties}>
          <thead>
            <tr>
              <th scope="col">Forecast</th>
              <td className="scale" aria-hidden="true"><div><span>{low}%</span><span>{high}%</span></div></td>
              <th scope="col">Past data<small>{shortMonth(past.first_month)} to {shortMonth(past.last_month)}</small></th>
              <th scope="col">Live{live.all_models && <small>{days(live.all_models.days)}</small>}</th>
              <th scope="col" className="wide-only">Beat NYISO<small>months of {months}</small></th>
            </tr>
          </thead>
          <tbody>
            {ranked.map((id) => (
              <tr key={id}>
                <th scope="row">{FORECASTS[id].name}<small>{FORECASTS[id].kind}</small></th>
                <td className="strip" aria-hidden="true">
                  {typeof errors[id] === "number" && <div><i style={{ left: at(errors[id]), background: color(id) }} /></div>}
                </td>
                <td className={byLive ? undefined : "ranked"}>{pct(past.error_pct[id]!)}</td>
                <td className={byLive ? "ranked" : undefined}>{typeof liveErrors?.[id] === "number" ? pct(liveErrors[id]) : "Not yet"}</td>
                <td className="wide-only">{id === "nyiso" ? "–" : past.months_beating_nyiso[id]}</td>
              </tr>
            ))}
            <tr className="reference">
              <th scope="row">Same hour last week<small>No model at all, for scale</small></th>
              <td className="off-scale" aria-hidden="true">off the scale</td>
              <td>{pct(past.error_pct.last_week)}</td>
              <td>–</td>
              <td className="wide-only">{past.months_beating_nyiso.last_week}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p className="small">
        The past-data test covers {past.hours.toLocaleString("en-US")} hours. As in a live forecast, each model was
        trained only on earlier data and given weather forecasts from the day before.{" "}
        {live.all_models
          ? "The live column counts only days when every forecast ran, so the comparison is fair."
          : "Live scores appear once a day that every model forecast is over, about two days after the first one."}
        {live.before && ` ${live.before.days === 1 ? "On the day" : `Over the ${live.before.days} days`} before all seven ran together, LightGBM was off by ${pct(live.before.error_pct.lightgbm!)} and NYISO by ${pct(live.before.error_pct.nyiso!)}.`}
      </p>
    </section>
  );
}

function Forecast({ data, selection }: { data: Comparison; selection: Selection }) {
  if (!data.forecast) return null;
  const { day, hours, peak: headline, missing, summary } = data.forecast;
  const when = relativeDay(day);
  const theirs = peak(hours, "nyiso");
  const temps = hours.flatMap((h) => (h.temp_f === null ? [] : [h.temp_f]));
  const hasRange = selection.shown.includes("average") && hours.some((h) => h.low_mw !== null && typeof h.forecast_mw.average === "number");

  return (
    <section>
      <div className="title">
        <h2>{when === "past" ? "Latest forecast" : when === "today" ? "Today’s forecast" : "Tomorrow’s forecast"}</h2>
        <p>{longDay(day)}</p>
      </div>
      {summary ? <SummaryText {...summary} /> : (
        <p className="summary">
          Demand should peak at <strong>{mw(headline.mw)}</strong> in the hour starting at {clock(headline.hour)}.
          {theirs && <> NYISO expects a peak of {mw(theirs.mw)}{theirs.hour === headline.hour ? " in the same hour" : ` at ${clock(theirs.hour)}`}.</>}
          {temps.length > 0 && <> Buffalo’s forecast is {Math.min(...temps)} to {Math.max(...temps)}°F.</>}
        </p>
      )}
      {(when === "past" || !data.ok) && (
        <p className="notice">
          {when === "past"
            ? "There’s no newer forecast yet. The computer that makes it may be offline."
            : "The latest update hit a problem, so some numbers may be out of date."}
        </p>
      )}
      {missing.length > 0 && (
        <p className="notice">
          {capitalized(listOf(missing.map(withArticle)))} couldn’t run this time, so {missing.length === 1 ? "it’s" : "they’re"} missing from this forecast.
        </p>
      )}
      <HourlyChart hours={hours} selection={selection} format={mw} meaning="The number is its highest hour."
        values={Object.fromEntries(IDS.map((id) => [id, peak(hours, id)?.mw]))}
        caption={`Forecast electricity use on ${longDay(day)}, in megawatts`} />
      {hasRange && (
        <p className="small after-chart">
          The shaded range shows where the actual load is likely to land, going by the average of Chronos-2 and the transformer. It comes from how
          far off that forecast has been lately at the same time of day, and aims to be right 90% of the time.
          {data.past_data && ` On past data, it was right ${data.past_data.range_held_pct}% of the time.`}
        </p>
      )}
    </section>
  );
}

function SummaryText({ by, text }: Summary) {
  return (
    <div className="summary">
      <p>{text}</p>
      <p className="small">
        {by === "ai"
          ? "Written by AI (Qwen, running on my own graphics card) and checked by code."
          : "Written by code."}
      </p>
    </div>
  );
}

/** Average error of each forecast over some scored days. */
function averages(scores: Score[]): ByForecast {
  return Object.fromEntries(IDS.map((id) => {
    const known = scores.flatMap((s) => s.error_pct[id] ?? []);
    return [id, known.length ? known.reduce((a, b) => a + b) / known.length : null];
  }));
}

const SPANS = [1, 7, 30];

/** Why the record is younger than the site. The date is LIVE_SINCE in wnyload/config.py. */
function RecordStart() {
  return (
    <p className="small after-chart">
      The live record starts on December 30, 2026. A few earlier days aren’t counted, because the models had learned
      from 28 hours of load data that looked wrong. They have since been trained again without those hours.
    </p>
  );
}

/** The live forecasts of finished days against what was really used, for a day, a week or a month at a time. */
function History({ data, selection }: { data: Comparison; selection: Selection }) {
  const { history, scores } = data;
  const first = history[0]?.day;
  const last = history.at(-1)?.day;
  const [span, setSpan] = useState(history.length > 1 ? 7 : 1);
  const [end, setEnd] = useState(last);
  if (!first || !last || !end) {
    return (
      <section>
        <h2>Past forecasts and actual demand</h2>
        <p className="empty">
          Nothing to show yet. A day can be scored once it’s over and NYISO has published the actual numbers,
          so the first result appears about two days after the first forecast.
        </p>
        <RecordStart />
      </section>
    );
  }

  const chosen = Array.from({ length: span }, (_, i) => addDays(end, i - span + 1)).filter((day) => day >= first);
  const start = chosen[0]!;
  const scored = scores.filter((s) => s.day >= start && s.day <= end);
  const errors = averages(scored);
  // Only forecasts made on every one of these days can be compared fairly
  const best = lowest(errors, IDS.filter((id) => scored.length > 0 && scored.every((s) => typeof s.error_pct[id] === "number")));
  const absent = selection.shown.filter((id) => typeof errors[id] !== "number");
  const dates = start === end ? longDay(end) : `${shortDay(start)} to ${shortDay(end)}`;
  const earlier = addDays(end, -span);
  const later = addDays(end, span);

  return (
    <section>
      <div className="title">
        <h2>Past forecasts and actual demand</h2>
        <p>{dates}</p>
      </div>
      <p>
        Every forecast here is a real one, made the morning before. “Actual” is what the region went on to use.
        {best && ` ${start === end ? "The closest that day" : "Of the forecasts made on every day shown, the closest"} was ${withArticle(best)}, off by ${pct(errors[best]!)} in a typical hour.`}
      </p>
      <div className="views history">
        <div role="group" aria-label="Days on the graph">
          {SPANS.map((n) => (
            <button key={n} aria-pressed={span === n} onClick={() => setSpan(n)}>{days(n)}</button>
          ))}
        </div>
        <div>
          <button className="plain" disabled={earlier < first} onClick={() => setEnd(earlier)}>Earlier</button>
          <button className="plain" disabled={end >= last} onClick={() => setEnd(later > last ? last : later)}>Later</button>
        </div>
      </div>
      <HourlyChart hours={hoursOf(history, chosen)} selection={selection} withActual values={errors} format={pct}
        meaning={start === end ? "The number is its average error that day." : "The number is its average error on these days."}
        caption={`Actual and forecast electricity use, ${dates}, in megawatts`} />
      {absent.length > 0 && scored.length > 0 && (
        <p className="small after-chart">
          {capitalized(listOf(absent.map(withArticle)))} made no live forecast for {start === end ? "this day" : "these days"}.
        </p>
      )}
      <RecordStart />
    </section>
  );
}

const VIEWS = { month: "By month", hour: "By hour of day", season: "By season", temperature: "By temperature" } as const;

const TWO_YEARS = "The number is its average error over the two-year test.";

function Strengths({ data, selection }: { data: Comparison; selection: Selection }) {
  const [view, setView] = useState<keyof typeof VIEWS>("month");
  const past = data.past_data;
  if (!past) return null;
  return (
    <section>
      <h2>When each model does well</h2>
      <p>
        <strong>The models’ results here are from a test on past data, not from live forecasts.</strong> Each model forecast days that
        were already over, using only what was known the day before. NYISO’s are the forecasts it published at the time.
      </p>
      <p>The average error is split four ways. No single forecast wins every time.</p>
      <div className="views" role="group" aria-label="Split by">
        {(Object.keys(VIEWS) as (keyof typeof VIEWS)[]).map((v) => (
          <button key={v} aria-pressed={view === v} onClick={() => setView(v)}>{VIEWS[v]}</button>
        ))}
      </div>
      {view === "month" && (
        <ErrorChart selection={selection} values={past.error_pct} meaning={TWO_YEARS} points={past.by_month.map((m) => ({ label: shortMonth(m.month), error_pct: m.error_pct }))}
          caption="Average error in each month of the past-data test" firstColumn="Month" />
      )}
      {view === "hour" && (
        <ErrorChart selection={selection} values={past.error_pct} meaning={TWO_YEARS} points={past.by_hour.map((h) => ({ label: clock(h.hour), error_pct: h.error_pct }))} labels={8}
          caption="Average error at each hour of the day in the past-data test" firstColumn="Hour starting" />
      )}
      {view === "season" && <Groups groups={past.by_season} />}
      {view === "temperature" && <Groups groups={past.by_temperature} />}
    </section>
  );
}

/** Every forecast's error in a few situations, with the best model in each marked. */
function Groups({ groups }: { groups: Group[] }) {
  const best = groups.map((g) => lowest(g.error_pct, IDS));
  return (
    <>
      <div className="table-scroll">
        <table className="groups">
          <thead>
            <tr>
              <th scope="col">Forecast</th>
              {groups.map((g) => <th scope="col" key={g.name}>{g.name}<small>{g.share_pct}% of hours</small></th>)}
            </tr>
          </thead>
          <tbody>
            {IDS.map((id) => (
              <tr key={id}>
                <th scope="row"><LineKey color={color(id)} dashed={isDashed(id)} />{FORECASTS[id].name}</th>
                {groups.map((g, i) => (
                  <td key={g.name} className={best[i] === id ? "best" : undefined}>{pct(g.error_pct[id]!)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="small after-chart">The lowest error in each column is in bold.</p>
    </>
  );
}

function LiveRecord({ data, selection }: { data: Comparison; selection: Selection }) {
  const recent = data.scores.slice(-CHART_DAYS);
  if (recent.length < 2) return null;
  return (
    <section>
      <h2>Live results, day by day</h2>
      <p>The average error of each forecast on every finished day of the live record{data.scores.length > CHART_DAYS && `, for the last ${CHART_DAYS} days`}.</p>
      <ErrorChart selection={selection} values={averages(recent)} meaning="The number is its average error on the days it ran." points={recent.map((s) => ({ label: shortDay(s.day), error_pct: s.error_pct }))}
        caption="Average error for each finished day" firstColumn="Day" />
    </section>
  );
}

function Models() {
  return (
    <section>
      <h2>The seven models</h2>
      <p>
        They get the same electricity, calendar and weather data. Chronos-2 and the transformer also see every recent
        hour, where the others get a few chosen ones, such as the same hour a week ago.
      </p>
      <dl>
        {MODELS.map((id) => (
          <div key={id}>
            <dt>{FORECASTS[id].name}</dt>
            <dd>{FORECASTS[id].about}</dd>
          </div>
        ))}
      </dl>
    </section>
  );
}

function About() {
  return (
    <section>
      <h2>How it works</h2>
      <p>
        Grid operators need to know tomorrow’s demand today, so they can line up enough power plants to meet
        it. This project makes that forecast for NYISO’s West zone, which includes Buffalo and Niagara Falls.
      </p>
      <p>
        At 9:30 each morning, a small home server downloads the latest electricity data and the forecasts of six
        weather services. It retrains five of the models on every hour since 2018, and all seven forecast the next
        day. Chronos-2 and the transformer are trained about twice a year instead, on a graphics card. The best
        forecast is the average of those two. That pair was chosen on earlier data, not on the two years scored here.
      </p>
      <p>
        The hardest hours are in the middle of the day, especially in warm weather. Rooftop solar panels lower
        the demand the grid sees when the sun is out, and there are more of them every year, so the past is
        only a partial guide.
      </p>
      <p><a href={GITHUB}>See the code and full results on GitHub</a></p>
    </section>
  );
}

/** Names as they read inside a sentence. */
function withArticle(id: Id): string {
  const inSentence: Partial<Record<Id, string>> = {
    average: "the average of Chronos-2 and the transformer", transformer: "the transformer", neural: "the neural network",
    forest: "the random forest", linear: "linear regression",
  };
  return inSentence[id] ?? FORECASTS[id].name;
}

const capitalized = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

function listOf(names: string[]): string {
  return names.length < 2 ? names.join("") : `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`;
}
