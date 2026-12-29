import type { ReactNode } from "react";
import type { Hour } from "./data";
import { clock, mw } from "./format";
import type { Id } from "./models";

const W = 1280, H = 540; // the drawing's own units
const TALLEST = 144, SHORTEST = 384; // how far down the roofs of the highest and lowest hours are
const WINDOW_ROWS = 21;

/** Tomorrow as a city: one building for each hour, as tall as its forecast. The highest hour is the tower. */
export function Skyline({ hours, id }: { hours: Hour[]; id: Id }) {
  const loads = hours.map((h) => h.forecast_mw[id]);
  const known = loads.filter((v) => typeof v === "number");
  if (!known.length) return null;
  const low = Math.min(...known), high = Math.max(...known);
  const share = (v: number) => (v - low) / (high - low || 1);
  const width = W / hours.length;
  const tower = loads.indexOf(high);

  const building = (load: number, i: number) => {
    const x = i * width + 2, w = width - 4, roof = SHORTEST - share(load) * (SHORTEST - TALLEST);
    const isTower = i === tower;
    const shape = isTower
      ? `M${x - 6} ${H}V${roof + 70}h10v-26h9v-26h9v-18h${w - 44}v18h9v26h9v26h10V${H}Z`
      : [
          `M${x} ${H}V${roof}h${w}V${H}Z`,
          `M${x} ${H}V${roof + 10}h${w / 4}v-10h${w / 2}v10h${w / 4}V${H}Z`,
          `M${x} ${H}V${roof + 12}l${w / 2} -12l${w / 2} 12V${H}Z`,
        ][i % 3];
    const windows: ReactNode[] = [];
    for (let y = roof + (isTower ? 78 : 22), row = 0; y < H - 14; y += WINDOW_ROWS, row++) {
      for (let k = 0; k < 3; k++) {
        const lit = (i * 7 + row * 5 + k * 11) % 10 < 1.5 + share(load) * 8.4;
        windows.push(<rect key={`${row}-${k}`} x={x + w * (0.165 + k * 0.253)} y={y} width={w * 0.163} height={10} className={lit ? "lit" : "unlit"} />);
      }
    }
    return (
      <g key={i}>
        <path d={shape} className={isTower ? "tower" : i % 2 ? "building odd" : "building"} />
        {isTower && <><path d={`M${x + w / 2} ${roof}v-46`} className="mast" /><circle cx={x + w / 2} cy={roof - 48} r={5} className="lit" /></>}
        {windows}
      </g>
    );
  };

  // The city further away carries on past both ends, for screens wider than the drawing
  const far = Array.from({ length: 60 }, (_, i) => `V${370 - ((i * 37) % 5) * 17}H${(i + 1) * 64 - W}`).join("");
  return (
    <figure className="skyline">
      <div className="skyline-picture" role="img"
        aria-label={`A skyline where each building is one hour of the forecast. The tallest is ${mw(high)}, in the hour starting at ${clock(hours[tower]!.hour)}.`}>
        <svg viewBox={`0 0 ${W} ${H}`} aria-hidden="true">
          <rect x={-W} width={W * 3} height={131} className="sky-1" />
          <rect x={-W} y={130} width={W * 3} height={H - 130} className="sky-2" />
          <rect x={-W} y={270} width={W * 3} height={H - 270} className="sky-3" />
          <circle cx={206} cy={312} r={92} className="sun" />
          <path d={`M${-W} 410${far}V${H}H${-W}Z`} className="far" />
          {loads.map((load, i) => (typeof load === "number" ? building(load, i) : null))}
        </svg>
        <p className="skyline-peak" style={{ left: `clamp(3em, ${((tower + 0.5) / hours.length) * 100}%, 100% - 3em)`, top: `${((TALLEST - 62) / H) * 100}%` }}>{mw(high)}</p>
      </div>
      <ol className="skyline-hours" aria-hidden="true">
        {hours.map((h, i) => <li key={i} className={i === tower ? "tower-hour" : undefined}>{clock(h.hour)}</li>)}
      </ol>
      <figcaption>Each building is one hour of the forecast. The taller it is, the more electricity the region should use.</figcaption>
    </figure>
  );
}
