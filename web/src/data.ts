// The shape of comparison.json, written by wnyload/dashboard_data.py after each daily run.
import type { Id } from "./models";

/** One number per forecast. A model that didn't run has none. */
export type ByForecast = Partial<Record<Id, number | null>>;
/** Past data also has the simplest possible forecast, for scale. */
type WithLastWeek = ByForecast & { last_week: number };

export type Hour = {
  day?: string; // when several days are shown together
  hour: number; // local hour beginning, 0-23; repeats or skips on clock-change days
  forecast_mw: ByForecast;
  low_mw: number | null; // the likely range around the average
  high_mw: number | null;
  actual_mw: number | null;
  temp_f: number | null;
};

/** A few sentences about the day, checked against the numbers if a language model wrote them. */
export type Summary = { by: "code" | "ai"; text: string };

export type Score = { day: string; error_pct: ByForecast };
export type Group = { name: string; share_pct: number; error_pct: WithLastWeek };
/** A finished day: one list per line, with a value for each hour. */
type FinishedDay = {
  day: string;
  hour: number[];
  actual_mw: (number | null)[];
  forecast_mw: Partial<Record<Id, (number | null)[]>>;
  low_mw: (number | null)[];
  high_mw: (number | null)[];
  temp_f: (number | null)[];
};
type Average = { days: number; error_pct: ByForecast };

export type Comparison = {
  run_at: string;
  ok: boolean;
  forecast: { day: string; peak: { hour: number; mw: number }; missing: Id[]; hours: Hour[]; summary?: Summary | null } | null;
  history: FinishedDay[]; // forecasts really made the day before, oldest first; up to a year
  scores: Score[];
  live: { all_models: Average | null; before: Average | null };
  past_data: {
    first_month: string;
    last_month: string;
    hours: number;
    error_pct: WithLastWeek;
    months_beating_nyiso: WithLastWeek;
    range_held_pct: number;
    by_month: { month: string; error_pct: WithLastWeek }[];
    by_hour: { hour: number; error_pct: WithLastWeek }[];
    by_season: Group[];
    by_temperature: Group[];
  } | null;
};

export async function loadComparison(): Promise<Comparison> {
  const response = await fetch("/data/comparison.json");
  if (!response.ok) throw new Error(`comparison.json: HTTP ${response.status}`);
  return response.json();
}

/** Every hour of the given days. A day that was never forecast or scored is left blank. */
export function hoursOf(history: FinishedDay[], days: string[]): Hour[] {
  const known = new Map(history.map((d) => [d.day, d]));
  return days.flatMap((day): Hour[] => {
    const d = known.get(day);
    if (!d) return Array.from({ length: 24 }, (_, hour) => ({ day, hour, forecast_mw: {}, low_mw: null, high_mw: null, actual_mw: null, temp_f: null }));
    return d.hour.map((hour, i) => ({
      day,
      hour,
      forecast_mw: Object.fromEntries(Object.entries(d.forecast_mw).map(([id, values]) => [id, values[i]])),
      low_mw: d.low_mw[i]!,
      high_mw: d.high_mw[i]!,
      actual_mw: d.actual_mw[i]!,
      temp_f: d.temp_f[i]!,
    }));
  });
}

/** The hour with one forecast's highest value, or null if it has none. */
export function peak(hours: Hour[], id: Id) {
  let best: { hour: number; mw: number } | null = null;
  for (const h of hours) {
    const mw = h.forecast_mw[id];
    if (typeof mw === "number" && (best === null || mw > best.mw)) best = { hour: h.hour, mw };
  }
  return best;
}

/** The forecast with the lowest value, among those given. */
export function lowest(values: ByForecast, ids: Id[]): Id | null {
  const known = ids.filter((id) => typeof values[id] === "number");
  return known.length ? known.reduce((a, b) => (values[b]! < values[a]! ? b : a)) : null;
}
