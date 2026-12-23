import { useEffect, useState } from "react";
import { DailyErrorChart, HourlyChart, LineKey } from "./charts";
import { averageGap, loadDashboard, peak, type Dashboard } from "./data";
import { clock, longDay, longMonth, mw, pct, relativeDay, runTime } from "./format";

const GITHUB = "https://github.com/Eric-Rouin/wny-load-forecasting";
const CHART_DAYS = 60; // most recent scored days to plot

export function App() {
  const [data, setData] = useState<Dashboard | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    loadDashboard().then(setData, () => setFailed(true));
  }, []);

  return (
    <main>
      <header>
        <h1>Western New York electricity forecast</h1>
        <p className="lede">
          Every morning, a machine learning model predicts how much electricity the Buffalo region will use in
          each hour of the next day. This page checks it against what really happened, and against the forecast
          from NYISO, the operator of New York’s power grid.
        </p>
      </header>
      {failed && <p className="notice" role="alert">The forecast couldn’t be loaded. Please try again in a few minutes.</p>}
      {data && (
        <>
          <Forecast data={data} />
          <LastDay data={data} />
          <Accuracy data={data} />
        </>
      )}
      <About />
      <footer>
        {data && <p>Last updated {runTime(data.run_at)}.</p>}
        <p>Load data and the comparison forecast come from NYISO, and weather from Open-Meteo. This is a personal project, not affiliated with NYISO.</p>
      </footer>
    </main>
  );
}

function Forecast({ data }: { data: Dashboard }) {
  if (!data.forecast) return null;
  const { day, hours, both_models: bothModels } = data.forecast;
  const when = relativeDay(day);
  const ours = peak(hours, "model");
  const theirs = peak(hours, "nyiso");
  const gap = averageGap(hours);
  const temps = hours.flatMap((h) => (h.temp_f === null ? [] : [h.temp_f]));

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
      {bothModels === false && (
        <p className="notice">One of the two models couldn’t run, so this forecast comes from the other one alone.</p>
      )}
      <div className="figures">
        {ours && (
          <div className="hero">
            <span className="label">Highest hour</span>
            <span className="value">{mw(ours.mw)}</span>
            <span className="note">in the hour starting at {clock(ours.hour)}</span>
          </div>
        )}
        {theirs && <Figure label="NYISO’s highest hour" value={mw(theirs.mw)} note={`starting at ${clock(theirs.hour)}`} />}
        {gap !== null && (
          <Figure label="Compared with NYISO" value={gap === 0 ? "Even" : mw(Math.abs(gap))}
            note={gap === 0 ? "on average" : `${gap > 0 ? "higher" : "lower"}, on average`} />
        )}
        {temps.length > 0 && (
          <Figure label="Buffalo temperature" value={`${Math.min(...temps)}–${Math.max(...temps)}°F`} note="forecast low and high" />
        )}
      </div>
      <HourlyChart hours={hours} withActual={false} caption={`Forecast electricity use on ${longDay(day)}, in megawatts`} />
      {hours.some((h) => typeof h.low === "number") && (
        <p className="small after-chart">
          The shaded range shows where the actual load is likely to land. It comes from how far off recent forecasts were
          at the same time of day, and aims to be right 90% of the time.
          {data.backtest?.range_held_pct && ` On past data, it was right ${data.backtest.range_held_pct}% of the time.`}
        </p>
      )}
    </section>
  );
}

function LastDay({ data }: { data: Dashboard }) {
  const last = data.last_scored;
  return (
    <section>
      <h2>How the last finished day went</h2>
      {last ? (
        <>
          <p className="date">{longDay(last.day)}</p>
          <div className="figures">
            <ErrorFigure name="This model" color="var(--model)" error={last.model_error_pct} off={last.model_error_mw} />
            <ErrorFigure name="NYISO" color="var(--nyiso)" error={last.nyiso_error_pct} off={last.nyiso_error_mw} />
          </div>
          <HourlyChart hours={last.hours} withActual caption={`Actual and forecast electricity use on ${longDay(last.day)}, in megawatts`} />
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

function Accuracy({ data }: { data: Dashboard }) {
  const { average, backtest, scores } = data;
  if (!average && !backtest) return null;
  const recent = scores.slice(-CHART_DAYS);
  return (
    <section>
      <h2>Average error</h2>
      <p>
        How far off each forecast is in a typical hour, as a share of the actual load. Lower is better.
        {average && ` Since going live, this model has beaten NYISO on ${average.model_wins} of ${average.days} ${average.days === 1 ? "day" : "days"}.`}
      </p>
      <div className="table-scroll">
        <table className="summary">
          <thead>
            <tr>
              <th scope="col">Forecast</th>
              <th scope="col">Live{average && <small>{average.days} {average.days === 1 ? "day" : "days"}</small>}</th>
              {backtest && <th scope="col">Past data<small>{longMonth(backtest.first_month)} to {longMonth(backtest.last_month)}</small></th>}
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row"><LineKey color="var(--model)" />This model</th>
              <td>{average ? pct(average.model_error_pct) : "Not yet"}</td>
              {backtest && <td>{pct(backtest.model_error_pct)}</td>}
            </tr>
            <tr>
              <th scope="row"><LineKey color="var(--nyiso)" />NYISO</th>
              <td>{average ? pct(average.nyiso_error_pct) : "Not yet"}</td>
              {backtest && <td>{pct(backtest.nyiso_error_pct)}</td>}
            </tr>
            {backtest && (
              <tr>
                <th scope="row"><LineKey color="transparent" />Same hour last week</th>
                <td>–</td>
                <td>{pct(backtest.last_week_error_pct)}</td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      {backtest && (
        <p className="small">
          The past-data test covers {backtest.hours.toLocaleString("en-US")} hours. As in a live forecast, the model
          was trained only on earlier data and given weather forecasts from the day before.
          {data.upgraded && ` The live number includes days before ${longDay(data.upgraded)}, when a simpler version of the model was running.`}
        </p>
      )}
      {recent.length > 1 && (
        <>
          <h3>Error by day</h3>
          <DailyErrorChart scores={recent} />
        </>
      )}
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
        weather services, and forecasts the next day. The result is the average of two models. Both look at
        recent demand, the time of day and year, holidays, and the weather.
      </p>
      <p>
        The first is LightGBM, which combines many small decision trees and is retrained every morning on every hour
        since 2018. The second is a small transformer, the kind of neural network behind today’s AI chatbots. It
        reads the last three days hour by hour, and was trained on a graphics card.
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

function ErrorFigure({ name, color, error, off }: { name: string; color: string; error: number | null; off: number | null }) {
  return (
    <div>
      <span className="label"><LineKey color={color} />{name}</span>
      <span className="value">{error === null ? "–" : pct(error)}</span>
      <span className="note">{off === null ? "not available" : `off by ${mw(off)} on average`}</span>
    </div>
  );
}
