import type { ReactNode } from "react";
import { Area, CartesianGrid, ComposedChart, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { ByForecast, Hour } from "./data";
import { clock, mw, pct } from "./format";
import { color, FORECASTS, isDashed, type Id } from "./models";

type Series = { key: string; name: string; color: string; dashed?: boolean; note?: string };
const RANGE = { name: "Likely range", color: "var(--average-range)", low: "low_mw", high: "high_mw" };
const ACTUAL = { key: "actual_mw", name: "Actual", color: "var(--ink)" };

const seriesOf = (ids: Id[], notes?: ByForecast): Series[] =>
  ids.map((id) => {
    const note = notes?.[id];
    return { key: id, name: FORECASTS[id].name, color: color(id), dashed: isDashed(id), note: typeof note === "number" ? pct(note) : undefined };
  });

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
          <li key={s.key}><LineKey color={s.color} dashed={s.dashed} />{s.name}{s.note && <strong>{s.note}</strong>}</li>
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
            {series.map((s) => (
              <Line key={s.key} dataKey={s.key} name={s.name} stroke={s.color} strokeWidth={2} type="linear"
                strokeDasharray={s.dashed ? "6 5" : undefined} strokeLinecap={s.dashed ? "butt" : "round"} strokeLinejoin="round" isAnimationActive={false}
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

/** Hourly load for one day. The axis starts near the data, not at zero, so the lines can be told apart. */
export function HourlyChart({ hours, shown, withActual = false, notes, caption }: {
  hours: Hour[];
  shown: Id[];
  withActual?: boolean;
  notes?: ByForecast; // each forecast's error, to show beside its name
  caption: string;
}) {
  const made = shown.filter((id) => hours.some((h) => typeof h.forecast_mw[id] === "number"));
  const hasRange = made.includes("average") && hours.some((h) => h.low_mw !== null);
  const values = hours
    .flatMap((h) => [...made.map((id) => h.forecast_mw[id]), withActual ? h.actual_mw : null, ...(hasRange ? [h.low_mw, h.high_mw] : [])])
    .filter((v) => typeof v === "number");
  if (!values.length) return <p className="empty">None of the chosen models made this forecast.</p>;
  return (
    <TimeChart
      title="Electricity use by hour, in megawatts (MW)"
      rows={hours.map(({ forecast_mw, ...h }, i) => ({ ...h, ...forecast_mw, i }))}
      series={[...(withActual ? [ACTUAL] : []), ...seriesOf(made, notes)]}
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

/** Average error of each chosen forecast, over days, months or hours of the day. */
export function ErrorChart({ points, shown, title, caption, firstColumn, labels = 5 }: {
  points: { label: string; error_pct: ByForecast }[];
  shown: Id[];
  title?: string;
  caption: string;
  firstColumn: string;
  labels?: number; // about how many to write under the chart
}) {
  const values = points.flatMap((p) => shown.map((id) => p.error_pct[id])).filter((v) => typeof v === "number");
  const every = Math.max(1, Math.ceil(points.length / labels));
  return (
    <TimeChart
      title={title}
      rows={points.map((p, i) => ({ label: p.label, ...p.error_pct, i }))}
      series={seriesOf(shown)}
      ticks={points.flatMap((_, i) => (i % every === 0 ? [i] : []))}
      yTicks={niceTicks(0, Math.max(4, ...values), [1, 2, 5, 10, 20])}
      label={(row) => row.label as string}
      format={pct}
      axisFormat={(v) => `${v}%`}
      caption={caption}
      firstColumn={firstColumn}
    />
  );
}
