import { useEffect, useState, type Dispatch, type SetStateAction } from "react";
import { ErrorChart, HourlyChart, LineKey } from "./charts";
import { loadComparison, lowest, peak, type Comparison, type Group } from "./data";
import { clock, longDay, longMonth, mw, pct, relativeDay, runTime, shortDay, shortMonth } from "./format";
import { color, DEFAULT, FORECASTS, IDS, isDashed, type Id } from "./models";

const GITHUB = "https://github.com/Eric-Rouin/wny-load-forecasting";
const CHART_DAYS = 60; // most recent scored days to plot
const MODELS = IDS.filter((id) => id !== "average" && id !== "nyiso");

export function App() {
  const [data, setData] = useState<Comparison | null>(null);
  const [failed, setFailed] = useState(false);
  const [shown, setShown] = useState<Id[]>(DEFAULT);

  useEffect(() => {
    loadComparison().then(setData, () => setFailed(true));
  }, []);

  return (
    <main>
      <header>
        <h1>Which model best predicts Western New York’s electricity use?</h1>
        <p className="lede">
          Every morning, seven machine learning models predict how much electricity the Buffalo region will use
          in each hour of the next day. This page scores them against each other, against what really happened, and
          against the forecast from NYISO, the operator of New York’s power grid.
        </p>
      </header>
      {failed && <p className="notice" role="alert">The forecasts couldn’t be loaded. Please try again in a few minutes.</p>}
      {data && (
        <>
          <Scoreboard data={data} />
          <div>
            <Picker shown={shown} setShown={setShown} />
            <Forecast data={data} shown={shown} />
            <LastDay data={data} shown={shown} />
            <Strengths data={data} shown={shown} />
            <LiveRecord data={data} shown={shown} />
          </div>
        </>
      )}
      <Models />
      <About />
      <footer>
        {data && <p>Last updated {runTime(data.run_at)}.</p>}
        <p>Load data and the comparison forecast come from NYISO, and weather from Open-Meteo. This is a personal project, not affiliated with NYISO.</p>
      </footer>
    </main>
  );
}

const days = (n: number) => `${n} ${n === 1 ? "day" : "days"}`;

function Scoreboard({ data }: { data: Comparison }) {
  const { past_data: past, live } = data;
  const [byLive, setByLive] = useState(false);
  if (!past) return null;
  const liveErrors = live.all_models?.error_pct;
  const errors = byLive && liveErrors ? liveErrors : past.error_pct;
  const ranked = [...IDS].sort((a, b) => (errors[a] ?? Infinity) - (errors[b] ?? Infinity));
  const longest = past.error_pct.last_week;
  const months = past.by_month.length;
  const best = lowest(past.error_pct, MODELS);

  return (
    <section>
      <h2>Scoreboard</h2>
      <p>
        How far off each forecast is in a typical hour, as a share of the electricity really used. Lower is better.
        {best && ` The best single model on past data is ${withArticle(best)}, at ${pct(past.error_pct[best]!)}.`}
      </p>
      {liveErrors && (
        <div className="buttons views" role="group" aria-label="Rank by">
          <button aria-pressed={!byLive} onClick={() => setByLive(false)}>Rank by past data</button>
          <button aria-pressed={byLive} onClick={() => setByLive(true)}>Rank by live results</button>
        </div>
      )}
      <div className="table-scroll">
        <table className="scoreboard">
          <thead>
            <tr>
              <th scope="col">Forecast</th>
              <th scope="col" className="bar-head">Past data<small>{longMonth(past.first_month)} to {longMonth(past.last_month)}</small></th>
              <th scope="col">Live{live.all_models && <small>{days(live.all_models.days)}</small>}</th>
              <th scope="col" className="wide-only">Beat NYISO<small>months of {months}</small></th>
            </tr>
          </thead>
          <tbody>
            {ranked.map((id) => (
              <tr key={id}>
                <th scope="row"><LineKey color={color(id)} dashed={isDashed(id)} />{FORECASTS[id].name}<small>{FORECASTS[id].kind}</small></th>
                <td><Bar value={past.error_pct[id]!} longest={longest} fill={color(id)} /></td>
                <td>{typeof liveErrors?.[id] === "number" ? pct(liveErrors[id]) : "Not yet"}</td>
                <td className="wide-only">{id === "nyiso" ? "–" : past.months_beating_nyiso[id]}</td>
              </tr>
            ))}
            <tr className="reference">
              <th scope="row"><LineKey color="transparent" />Same hour last week<small>No model at all, for scale</small></th>
              <td><Bar value={longest} longest={longest} fill="var(--grid)" /></td>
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

function Bar({ value, longest, fill }: { value: number; longest: number; fill: string }) {
  return (
    <div className="bar">
      <i style={{ width: `${(value / longest) * 60}%`, background: fill }} />
      {pct(value)}
    </div>
  );
}

/** Chooses the forecasts in every chart below it, and stays in view while scrolling. */
function Picker({ shown, setShown }: { shown: Id[]; setShown: Dispatch<SetStateAction<Id[]>> }) {
  const toggle = (id: Id) =>
    setShown((now) => {
      const next = IDS.filter((i) => (i === id) !== now.includes(i));
      return next.length ? next : now; // at least one stays on
    });
  return (
    <div className="picker" role="group" aria-label="Forecasts shown in the charts">
      <p>Show in the charts</p>
      <div className="buttons">
        {IDS.map((id) => (
          <button key={id} aria-pressed={shown.includes(id)} onClick={() => toggle(id)}>
            <LineKey color={color(id)} dashed={isDashed(id)} />{FORECASTS[id].name}
          </button>
        ))}
      </div>
    </div>
  );
}

function Forecast({ data, shown }: { data: Comparison; shown: Id[] }) {
  if (!data.forecast) return null;
  const { day, hours, peak: headline, missing } = data.forecast;
  const when = relativeDay(day);
  const theirs = peak(hours, "nyiso");
  const peaks = MODELS.flatMap((id) => peak(hours, id)?.mw ?? []);
  const temps = hours.flatMap((h) => (h.temp_f === null ? [] : [h.temp_f]));
  const hasRange = shown.includes("average") && hours.some((h) => h.low_mw !== null && typeof h.forecast_mw.average === "number");

  return (
    <section>
      <h2>{when === "past" ? "Latest forecast" : when === "today" ? "Today’s forecast" : "Tomorrow’s forecast"}</h2>
      <p className="date">{longDay(day)}</p>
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
      <div className="figures">
        <Figure label="Highest hour" value={mw(headline.mw)} note={`starting at ${clock(headline.hour)}${peak(hours, "average") ? ", average of two" : ""}`} />
        {peaks.length > 1 && (
          <Figure label="Across the models" value={`${Math.min(...peaks).toLocaleString("en-US")}–${mw(Math.max(...peaks))}`} note="lowest and highest peak" />
        )}
        {theirs && <Figure label="NYISO’s highest hour" value={mw(theirs.mw)} note={`starting at ${clock(theirs.hour)}`} />}
        {temps.length > 0 && (
          <Figure label="Buffalo temperature" value={`${Math.min(...temps)}–${Math.max(...temps)}°F`} note="forecast low and high" />
        )}
      </div>
      <HourlyChart hours={hours} shown={shown} caption={`Forecast electricity use on ${longDay(day)}, in megawatts`} />
      {hasRange && (
        <p className="small after-chart">
          The shaded range shows where the actual load is likely to land, going by the average of two. It comes from how
          far off that forecast has been lately at the same time of day, and aims to be right 90% of the time.
          {data.past_data && ` On past data, it was right ${data.past_data.range_held_pct}% of the time.`}
        </p>
      )}
    </section>
  );
}

function LastDay({ data, shown }: { data: Comparison; shown: Id[] }) {
  const last = data.last_scored;
  const best = last && lowest(last.error_pct, IDS);
  return (
    <section>
      <h2>How the last finished day went</h2>
      {last ? (
        <>
          <p className="date">{longDay(last.day)}</p>
          {best && (
            <p>
              Closest that day: {withArticle(best)}, off by {pct(last.error_pct[best]!)}
              {typeof last.error_mw[best] === "number" && `, or ${mw(last.error_mw[best])}, in a typical hour`}.
            </p>
          )}
          <HourlyChart hours={last.hours} shown={shown} withActual notes={last.error_pct}
            caption={`Actual and forecast electricity use on ${longDay(last.day)}, in megawatts`} />
        </>
      ) : (
        <p className="empty">
          Nothing to show yet. A day can be scored once it’s over and NYISO has published the actual numbers,
          so the first result appears about two days after the first forecast.
        </p>
      )}
    </section>
  );
}

const VIEWS = { month: "By month", hour: "By hour of day", season: "By season", temperature: "By temperature" } as const;

function Strengths({ data, shown }: { data: Comparison; shown: Id[] }) {
  const [view, setView] = useState<keyof typeof VIEWS>("month");
  const past = data.past_data;
  if (!past) return null;
  return (
    <section>
      <h2>When each model does well</h2>
      <p>Average error on past data, split four ways. No single forecast wins every time.</p>
      <div className="buttons views" role="group" aria-label="Split by">
        {(Object.keys(VIEWS) as (keyof typeof VIEWS)[]).map((v) => (
          <button key={v} aria-pressed={view === v} onClick={() => setView(v)}>{VIEWS[v]}</button>
        ))}
      </div>
      {view === "month" && (
        <ErrorChart shown={shown} points={past.by_month.map((m) => ({ label: shortMonth(m.month), error_pct: m.error_pct }))}
          caption="Average error in each month of the past-data test" firstColumn="Month" />
      )}
      {view === "hour" && (
        <ErrorChart shown={shown} points={past.by_hour.map((h) => ({ label: clock(h.hour), error_pct: h.error_pct }))} labels={4}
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

function LiveRecord({ data, shown }: { data: Comparison; shown: Id[] }) {
  const recent = data.scores.slice(-CHART_DAYS);
  if (recent.length < 2) return null;
  return (
    <section>
      <h2>Live results, day by day</h2>
      <p>The average error of each forecast on every finished day since the site went live{data.scores.length > CHART_DAYS && `, for the last ${CHART_DAYS} days`}.</p>
      <ErrorChart shown={shown} points={recent.map((s) => ({ label: shortDay(s.day), error_pct: s.error_pct }))}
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
          <div key={id} style={{ display: "contents" }}>
            <dt><LineKey color={color(id)} />{FORECASTS[id].name}</dt>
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
        day. Chronos-2 and the transformer are trained about twice a year instead, on a graphics card. The “average
        of two” combines those two. That pair was chosen on earlier data, not on the two years scored here.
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

function Figure({ label, value, note }: { label: string; value: string; note: string }) {
  return (
    <div>
      <span className="label">{label}</span>
      <span className="value">{value}</span>
      <span className="note">{note}</span>
    </div>
  );
}

/** Names as they read inside a sentence. */
function withArticle(id: Id): string {
  const inSentence: Partial<Record<Id, string>> = {
    average: "the average of two", transformer: "the transformer", neural: "the neural network",
    forest: "the random forest", linear: "linear regression",
  };
  return inSentence[id] ?? FORECASTS[id].name;
}

const capitalized = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

function listOf(names: string[]): string {
  return names.length < 2 ? names.join("") : `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`;
}
