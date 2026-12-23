// The shape of comparison.json, written by wnyload/dashboard_data.py after each daily run.
import type { Id } from "./models";

/** One number per forecast. A model that didn't run has none. */
export type ByForecast = Partial<Record<Id, number | null>>;
/** Past data also has the simplest possible forecast, for scale. */
type WithLastWeek = ByForecast & { last_week: number };

export type Hour = {
  hour: number; // local hour beginning, 0-23; repeats or skips on clock-change days
  forecast_mw: ByForecast;
  low_mw: number | null; // the likely range around the average
  high_mw: number | null;
  actual_mw: number | null;
  temp_f: number | null;
};

export type Score = { day: string; error_pct: ByForecast };
export type Group = { name: string; share_pct: number; error_pct: WithLastWeek };
type Average = { days: number; error_pct: ByForecast };

export type Comparison = {
  run_at: string;
  ok: boolean;
  forecast: { day: string; peak: { hour: number; mw: number }; missing: Id[]; hours: Hour[] } | null;
  last_scored: (Score & { error_mw: ByForecast; hours: Hour[] }) | null;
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
