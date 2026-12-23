// The shape of dashboard.json, written by wnyload/dashboard_data.py after each daily run.

export type Hour = {
  hour: number; // local hour beginning, 0-23; repeats or skips on clock-change days
  model: number | null;
  nyiso: number | null;
  actual: number | null;
  temp_f: number | null;
  low: number | null; // the likely range around the model's forecast
  high: number | null;
};

export type Score = {
  day: string;
  model_error_pct: number | null;
  nyiso_error_pct: number | null;
  model_error_mw: number | null;
  nyiso_error_mw: number | null;
};

export type Dashboard = {
  run_at: string;
  ok: boolean;
  upgraded: string | null; // first day forecast by both models, if earlier days are in the averages
  forecast: { day: string; hours: Hour[]; both_models: boolean } | null;
  last_scored: (Score & { hours: Hour[] }) | null;
  scores: Score[];
  average: { days: number; model_error_pct: number; nyiso_error_pct: number; model_wins: number } | null;
  backtest: {
    first_month: string;
    last_month: string;
    hours: number;
    model_error_pct: number;
    nyiso_error_pct: number;
    last_week_error_pct: number;
    range_held_pct: number;
  } | null;
};

export async function loadDashboard(): Promise<Dashboard> {
  const response = await fetch("/data/dashboard.json");
  if (!response.ok) throw new Error(`dashboard.json: HTTP ${response.status}`);
  return response.json();
}

/** The hour with the highest value, or null if the series is empty. */
export function peak(hours: Hour[], key: "model" | "nyiso" | "actual") {
  let best: { hour: number; mw: number } | null = null;
  for (const h of hours) {
    const mw = h[key];
    if (mw !== null && (best === null || mw > best.mw)) best = { hour: h.hour, mw };
  }
  return best;
}

/** Average of model minus NYISO over the hours that have both. */
export function averageGap(hours: Hour[]): number | null {
  const gaps = hours.flatMap((h) => (h.model !== null && h.nyiso !== null ? [h.model - h.nyiso] : []));
  return gaps.length ? Math.round(gaps.reduce((a, b) => a + b, 0) / gaps.length) : null;
}
