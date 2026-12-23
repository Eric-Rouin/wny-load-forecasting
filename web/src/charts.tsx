import type { ReactNode } from "react";
import { Area, CartesianGrid, ComposedChart, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { Hour, Score } from "./data";
import { clock, mw, pct, shortDay } from "./format";

// Each forecast keeps its color everywhere on the page.
type Series = { key: string; name: string; color: string };
const MODEL = { name: "This model", color: "var(--model)" };
const RANGE = { name: "Likely range", color: "var(--model-range)", low: "low", high: "high" };
const NYISO = { name: "NYISO", color: "var(--nyiso)" };
const ACTUAL = { name: "Actual", color: "var(--ink)" };

const AXIS = { tickLine: false, tick: { fill: "var(--ink-2)", fontSize: 12 } } as const;

type Row = Record<string, number | string | null>;

/** A shaded band between two values of each row. */
type Band = { name: string; color: string; low: string; high: string };

/** Lines over time with a legend, a tooltip that reads out every line, and a table of the same numbers. */
function TimeChart({ title, rows, series, ticks, yTicks, label, format, axisFormat, caption, firstColumn, band, extra }: {
  title?: string;
  rows: Row[];
  series: Series[];
  ticks: number[];
  yTicks: number[];
  label: (row: Row) => string;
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
    return row ? label(row) : "";
  };

  return (
    <figure className="chart">
      {title && <figcaption>{title}</figcaption>}
      <ul className="legend">
        {series.map((s) => (
          <li key={s.key}><LineKey color={s.color} />{s.name}</li>
        ))}
        {band && <li><BandKey color={band.color} />{band.name}</li>}
      </ul>
      <div className="plot" role="img" aria-label={`${caption}. The same numbers are in the table below.`}>
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={rows} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
            <CartesianGrid vertical={false} stroke="var(--grid)" />
            <XAxis {...AXIS} dataKey="i" type="number" domain={[0, rows.length - 1]} ticks={ticks}
              tickFormatter={labelAt} axisLine={{ stroke: "var(--grid)" }} tickMargin={8} interval="preserveStartEnd" />
            <YAxis {...AXIS} domain={[yTicks[0]!, yTicks.at(-1)!]} ticks={yTicks} interval={0} axisLine={false} width={52}
              tickFormatter={axisFormat} />
            <Tooltip isAnimationActive={false} cursor={{ stroke: "var(--ink-2)", strokeWidth: 1 }}
              content={({ active, payload }) => {
                const row = payload?.[0]?.payload as Row | undefined;
                if (!active || !row) return null;
                return (
                  <div className="tooltip">
                    <p>{label(row)}</p>
                    {series.map((s) => (
                      <div key={s.key}><LineKey color={s.color} /><strong>{cell(row, s.key, format)}</strong> {s.name}</div>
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
            {series.map((s) => (
              <Line key={s.key} dataKey={s.key} name={s.name} stroke={s.color} strokeWidth={2} type="linear"
                strokeLinecap="round" strokeLinejoin="round" isAnimationActive={false}
                dot={false} activeDot={{ r: 5, fill: s.color, stroke: "var(--surface)", strokeWidth: 2 }} />
            ))}
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      <details>
        <summary>Show as a table</summary>
        <div className="table-scroll">
          <table>
            <caption>{caption}</caption>
            <thead>
              <tr>
                <th scope="col">{firstColumn}</th>
                {series.map((s) => <th scope="col" key={s.key}>{s.name}</th>)}
                {band && <th scope="col">{band.name}</th>}
                {extra && <th scope="col">{extra.name}</th>}
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.i}>
                  <th scope="row">{label(row)}</th>
                  {series.map((s) => <td key={s.key}>{cell(row, s.key, format)}</td>)}
                  {band && <td>{bandCell(row)}</td>}
                  {extra && <td>{cell(row, extra.key, extra.format)}</td>}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </figure>
  );
}

export function LineKey({ color }: { color: string }): ReactNode {
  return <span className="line-key" style={{ background: color }} aria-hidden="true" />;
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

/** Hourly load for one day. The axis starts near the data, not at zero, so the lines can be told apart. */
export function HourlyChart({ hours, withActual, caption }: { hours: Hour[]; withActual: boolean; caption: string }) {
  const series = [
    ...(withActual ? [{ key: "actual", ...ACTUAL }] : []),
    { key: "model", ...MODEL },
    { key: "nyiso", ...NYISO },
  ];
  const hasRange = hours.some((h) => typeof h.low === "number"); // days before ranges were added have none
  const values = hours.flatMap((h) => [h.model, h.nyiso, withActual ? h.actual : null, h.low, h.high])
    .filter((v) => typeof v === "number");
  return (
    <TimeChart
      title="Electricity use by hour, in megawatts (MW)"
      rows={hours.map((h, i) => ({ ...h, i }))}
      series={series}
      ticks={hours.flatMap((h, i) => (h.hour % 6 === 0 ? [i] : []))}
      yTicks={niceTicks(Math.min(...values), Math.max(...values), [50, 100, 200, 250, 500])}
      label={(row) => clock(row.hour as number)}
      format={mw}
      axisFormat={(v) => v.toLocaleString("en-US")}
      caption={caption}
      firstColumn="Hour starting"
      band={hasRange ? RANGE : undefined}
      extra={{ key: "temp_f", name: "Temperature", format: (v) => `${v}°F` }}
    />
  );
}

/** Average error of each scored day. */
export function DailyErrorChart({ scores }: { scores: Score[] }) {
  const values = scores.flatMap((s) => [s.model_error_pct, s.nyiso_error_pct]).filter((v) => v !== null);
  const every = Math.max(1, Math.ceil(scores.length / 5));
  return (
    <TimeChart
      rows={scores.map((s, i) => ({ ...s, i }))}
      series={[{ key: "model_error_pct", ...MODEL }, { key: "nyiso_error_pct", ...NYISO }]}
      ticks={scores.flatMap((_, i) => (i % every === 0 ? [i] : []))}
      yTicks={niceTicks(0, Math.max(4, ...values), [1, 2, 5, 10, 20])}
      label={(row) => shortDay(row.day as string)}
      format={pct}
      axisFormat={(v) => `${v}%`}
      caption="Average error for each finished day"
      firstColumn="Day"
    />
  );
}
