import { useState, type ReactNode } from "react";
import { Area, CartesianGrid, ComposedChart, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { ByForecast, Hour } from "./data";
import { clock, mw, pct, shortDay, weekday } from "./format";
import { color, FORECASTS, IDS, isDashed, type Id } from "./models";

/** Which forecasts are on, shared by every graph. `start` is what the page opens with. */
export type Selection = { shown: Id[]; start: Id[]; set: (ids: Id[]) => void };

type Series = { key: string; name: string; color: string; dashed?: boolean };
const RANGE = { name: "Likely range", color: "var(--average-range)", low: "low_mw", high: "high_mw" };
const ACTUAL = { key: "actual_mw", name: "Actual", color: "var(--ink)" };

const seriesOf = (ids: Id[]): Series[] =>
  ids.map((id) => ({ key: id, name: FORECASTS[id].name, color: color(id), dashed: isDashed(id) }));

const AXIS = { tickLine: false, tick: { fill: "var(--ink-2)", fontSize: 12 } } as const;

type Row = Record<string, number | string | null>;

/** A shaded band between two values of each row. */
type Band = { name: string; color: string; low: string; high: string };

/** One tab per forecast, on top of a graph. Each turns its own line on or off, and doubles as the legend. */
function ModelTabs({ selection, values, format, meaning }: {
  selection: Selection;
  values: ByForecast; // the number under each name; a forecast without one has no line to show
  format: (value: number) => string;
  meaning: string;
}) {
  const { shown, start, set } = selection;
  const same = (ids: Id[]) => ids.length === shown.length && ids.every((id) => shown.includes(id));
  return (
    <>
      <div className="tabs-head">
        <p>Click a model to turn its line on or off. {meaning}</p>
        <div>
          <button className="plain" disabled={same(IDS)} onClick={() => set(IDS)}>All on</button>
          <button className="plain" disabled={same(start)} onClick={() => set(start)}>Reset</button>
        </div>
      </div>
      <div className="tabs" role="group" aria-label="Models on this graph">
        {IDS.map((id) => {
          const value = values[id];
          const on = shown.includes(id);
          return (
            <button key={id} aria-pressed={on} disabled={typeof value !== "number"}
              onClick={() => set(IDS.filter((i) => (i === id) !== shown.includes(i)))}>
              <LineKey color={on ? color(id) : "var(--off)"} dashed={isDashed(id)} />
              <span>{FORECASTS[id].name}</span>
              <small>{typeof value === "number" ? format(value) : "–"}</small>
            </button>
          );
        })}
      </div>
    </>
  );
}

/** Lines over time with model tabs, a tooltip that reads out every line, and a table of the same numbers. */
function TimeChart({ tabs, unit, actual, rows, series, ticks, yTicks, label, tickLabel = label, format, axisFormat, caption, firstColumn, band, extra }: {
  tabs: ReactNode;
  unit: string;
  actual?: Series; // what really happened, which has no tab
  rows: Row[];
  series: Series[];
  ticks: number[];
  yTicks: number[];
  label: (row: Row) => string;
  tickLabel?: (row: Row) => string; // if the axis needs a shorter one
  format: (value: number) => string;
  axisFormat: (value: number) => string;
  caption: string;
  firstColumn: string;
  band?: Band;
  extra?: { key: string; name: string; format: (value: number) => string };
}) {
  const cell = (row: Row, key: string, show: (v: number) => string) => {
    const value = row[key];
    return typeof value === "number" ? show(value) : "–";
  };
  const edges = (row: Row): [number, number] | null => {
    const low = band && row[band.low];
    const high = band && row[band.high];
    return typeof low === "number" && typeof high === "number" ? [low, high] : null;
  };
  const bandCell = (row: Row) => {
    const e = edges(row);
    return e ? `${e[0].toLocaleString("en-US")}–${format(e[1])}` : "–";
  };
  const labelAt = (i: number) => {
    const row = rows[i];
    return row ? tickLabel(row) : "";
  };

  const [open, setOpen] = useState(false); // a month has hundreds of rows, so they wait until asked for
  const lines = actual ? [actual, ...series] : series;
  const half = (yTicks[1]! - yTicks[0]!) / 2;

  return (
    <figure className="chart">
      {tabs}
      <div className="paper">
        <ul className="keys">
          <li>{unit}</li>
          {actual && <li><LineKey color={actual.color} />{actual.name}</li>}
          {band && <li><BandKey color={band.color} />{band.name}</li>}
        </ul>
        {series.length === 0 && <p className="none-on">No models are on. Pick one above.</p>}
        <div className="plot" role="img" aria-label={`${caption}. The same numbers are in the table below.`}>
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={rows} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
              <CartesianGrid stroke="var(--rule-minor)" horizontalValues={yTicks.slice(0, -1).map((v) => v + half)}
                verticalValues={rows.length > 31 ? ticks : rows.map((_, i) => i)} />
              <CartesianGrid stroke="var(--rule)" horizontalValues={yTicks} verticalValues={ticks} />
              <XAxis {...AXIS} dataKey="i" type="number" domain={[0, rows.length - 1]} ticks={ticks}
                tickFormatter={labelAt} axisLine={false} tickMargin={8} interval="equidistantPreserveStart" />
              <YAxis {...AXIS} domain={[yTicks[0]!, yTicks.at(-1)!]} ticks={yTicks} interval={0} axisLine={false} width={52}
                tickFormatter={axisFormat} />
              <Tooltip isAnimationActive={false} cursor={{ stroke: "var(--ink-2)", strokeWidth: 1 }}
                content={({ active, payload }) => {
                  const row = payload?.[0]?.payload as Row | undefined;
                  if (!active || !row) return null;
                  return (
                    <div className="tooltip">
                      <p>{label(row)}</p>
                      {lines.map((s) => (
                        <div key={s.key}><LineKey color={s.color} dashed={s.dashed} /><strong>{cell(row, s.key, format)}</strong> {s.name}</div>
                      ))}
                      {band && edges(row) && <div><BandKey color={band.color} /><strong>{bandCell(row)}</strong> {band.name.toLowerCase()}</div>}
                      {extra && <div className="tooltip-extra">{cell(row, extra.key, extra.format)}</div>}
                    </div>
                  );
                }} />
              {band && (
                <Area dataKey={edges} name={band.name} fill={band.color} fillOpacity={1} stroke="none" type="linear"
                  isAnimationActive={false} dot={false} activeDot={false} />
              )}
              {[...series, ...(actual ? [actual] : [])].map((s) => ( // what happened goes on top
                <Line key={s.key} dataKey={s.key} name={s.name} stroke={s.color} strokeWidth={2.25} type="linear"
                  strokeDasharray={s.dashed ? "6 5" : undefined} strokeLinecap={s.dashed ? "butt" : "round"} strokeLinejoin="round" isAnimationActive={false}
                  dot={false} activeDot={{ r: 5, fill: s.color, stroke: "var(--paper)", strokeWidth: 2 }} />
              ))}
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </div>
      <details onToggle={(e) => setOpen(e.currentTarget.open)}>
        <summary>Show as a table</summary>
        {open && <div className="table-scroll">
          <table>
            <caption>{caption}</caption>
            <thead>
              <tr>
                <th scope="col">{firstColumn}</th>
                {lines.map((s) => <th scope="col" key={s.key}>{s.name}</th>)}
                {band && <th scope="col">{band.name}</th>}
                {extra && <th scope="col">{extra.name}</th>}
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.i}>
                  <th scope="row">{label(row)}</th>
                  {lines.map((s) => <td key={s.key}>{cell(row, s.key, format)}</td>)}
                  {band && <td>{bandCell(row)}</td>}
                  {extra && <td>{cell(row, extra.key, extra.format)}</td>}
                </tr>
              ))}
            </tbody>
          </table>
        </div>}
      </details>
    </figure>
  );
}

export function LineKey({ color, dashed }: { color: string; dashed?: boolean }): ReactNode {
  const background = dashed ? `repeating-linear-gradient(90deg, ${color} 0 6px, transparent 6px 10px)` : color;
  return <span className="line-key" style={{ background }} aria-hidden="true" />;
}

function BandKey({ color }: { color: string }): ReactNode {
  return <span className="band-key" style={{ background: color }} aria-hidden="true" />;
}

/** Four to seven round axis values that cover low to high. */
function niceTicks(low: number, high: number, steps: number[]): number[] {
  const step = steps.find((s) => Math.ceil(high / s) - Math.floor(low / s) <= 6) ?? steps.at(-1)!;
  const first = Math.floor(low / step);
  const count = Math.ceil(high / step) - first + 1;
  return Array.from({ length: count }, (_, i) => (first + i) * step);
}

/** Hourly load for a day, or for several in a row. The axis starts near the data, not at zero, so the lines can be told apart,
 *  and covers every model, so it stays put as they're turned on and off. */
export function HourlyChart({ hours, selection, values, format, meaning, withActual = false, caption }: {
  hours: Hour[];
  selection: Selection;
  values: ByForecast; // the number to show on each model's tab
  format: (value: number) => string;
  meaning: string;
  withActual?: boolean;
  caption: string;
}) {
  const made = IDS.filter((id) => hours.some((h) => typeof h.forecast_mw[id] === "number"));
  const shown = made.filter((id) => selection.shown.includes(id));
  const hasRange = shown.includes("average") && hours.some((h) => h.low_mw !== null);
  const all = hours
    .flatMap((h) => [...made.map((id) => h.forecast_mw[id]), withActual ? h.actual_mw : null, h.low_mw, h.high_mw])
    .filter((v) => typeof v === "number");
  if (!all.length) return <p className="empty">No finished forecasts to show here.</p>;
  const midnights = hours.flatMap((h, i) => (h.day && h.day !== hours[i - 1]?.day ? [i] : []));
  const several = midnights.length > 1;
  const every = Math.ceil(midnights.length / 7);
  return (
    <TimeChart
      tabs={<ModelTabs selection={selection} values={values} format={format} meaning={meaning} />}
      unit="Megawatts (MW)"
      actual={withActual ? ACTUAL : undefined}
      rows={hours.map(({ forecast_mw, ...h }, i) => ({ ...h, ...forecast_mw, i }))}
      series={seriesOf(shown)}
      ticks={several ? midnights.filter((_, i) => i % every === 0) : hours.flatMap((h, i) => (h.hour % 3 === 0 ? [i] : []))}
      yTicks={niceTicks(Math.min(...all), Math.max(...all), [50, 100, 200, 250, 500])}
      label={(row) => (several ? `${weekday(row.day as string)}, ${clock(row.hour as number)}` : clock(row.hour as number))}
      tickLabel={several ? (row) => shortDay(row.day as string) : undefined}
      format={mw}
      axisFormat={(v) => v.toLocaleString("en-US")}
      caption={caption}
      firstColumn="Hour starting"
      band={hasRange ? RANGE : undefined}
      extra={{ key: "temp_f", name: "Temperature", format: (v) => `${v}°F` }}
    />
  );
}

/** Average error of each forecast, over days, months or hours of the day. */
export function ErrorChart({ points, selection, values, meaning, caption, firstColumn, labels = 6 }: {
  points: { label: string; error_pct: ByForecast }[];
  selection: Selection;
  values: ByForecast;
  meaning: string;
  caption: string;
  firstColumn: string;
  labels?: number; // about how many to write under the chart
}) {
  const all = points.flatMap((p) => IDS.map((id) => p.error_pct[id])).filter((v) => typeof v === "number");
  const every = Math.max(1, Math.ceil(points.length / labels));
  return (
    <TimeChart
      tabs={<ModelTabs selection={selection} values={values} format={pct} meaning={meaning} />}
      unit="Average error, lower is better"
      rows={points.map((p, i) => ({ label: p.label, ...p.error_pct, i }))}
      series={seriesOf(selection.shown)}
      ticks={points.flatMap((_, i) => (i % every === 0 ? [i] : []))}
      yTicks={niceTicks(0, Math.max(4, ...all), [1, 2, 5, 10, 20])}
      label={(row) => row.label as string}
      format={pct}
      axisFormat={(v) => `${v}%`}
      caption={caption}
      firstColumn={firstColumn}
    />
  );
}
