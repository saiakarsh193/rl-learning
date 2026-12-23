// Shared helpers: palette and number formatting.

// ---------------------------------------------------------------- palette
// The dataviz reference palette, dark-mode steps (surface #191919).
// Categorical slots go to open projects in the order they're opened and are
// never cycled or re-ranked, so a project keeps its color everywhere.
export const SERIES = [
  "#338ced", // blue
  "#e76624", // orange
  "#00a888", // aqua
  "#d28e05", // yellow
  "#e24d8b", // magenta
  "#0aac23", // green
  "#9887ef", // violet
  "#eb6263", // red
];
export const seriesColor = (slot: number) => SERIES[slot % SERIES.length];

export const INK = {
  primary: "#efefef",
  secondary: "#9c9c9c",
  grid: "#303030",
  axis: "#474747",
  surface: "#191919",
  page: "#0b0b0b",
};

export const STATUS = { good: "#0aac23", warning: "#fbb315", serious: "#f18a59", critical: "#dc3c3d" };

// Sequential ramps: low values recede toward the dark surface, high values
// are bright. Blue = value (magnitude), orange = the second context (visits).
const hex = (h: string): [number, number, number] => {
  const n = parseInt(h.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
};
const BLUE = ["#14243a", "#0f4a96", "#1b64be", "#338ced", "#84b9f3", "#cce3fd"].map(hex);
const ORANGE = ["#2a1a10", "#6e300e", "#b44c17", "#e76624", "#f4a274", "#fde0cc"].map(hex);

function ramp(stops: [number, number, number][], t: number): string {
  const x = Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const f = x - i;
  const c = stops[i].map((v, k) => Math.round(v + (stops[i + 1][k] - v) * f));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}
export const seqBlue = (t: number) => ramp(BLUE, t);
export const seqOrange = (t: number) => ramp(ORANGE, t);

export function withAlpha(color: string, a: number): string {
  const [r, g, b] = hex(color);
  return `rgba(${r},${g},${b},${a})`;
}

// ---------------------------------------------------------------- numbers
export function fmt(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "–";
  const a = Math.abs(v);
  if (a >= 10000) return v.toLocaleString(undefined, { maximumFractionDigits: 0 });
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(Math.min(1, digits));
  return v.toFixed(digits);
}

/** A duration in the world's time unit: "1:23.4" or "23.4 s" for seconds, "34 steps" otherwise. */
export function fmtTime(v: number | null | undefined, unit = "s"): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "–";
  if (unit !== "s") return `${Math.round(v)} ${unit}`;
  if (v < 60) return `${v.toFixed(1)} s`;
  const m = Math.floor(v / 60);
  const s = v - m * 60;
  return `${m}:${s < 10 ? "0" : ""}${s.toFixed(1)}`;
}

export function signed(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return "–";
  return (v > 0 ? "+" : v < 0 ? "−" : "±") + fmt(Math.abs(v), digits);
}

export function compact(n: number): string {
  if (n >= 1e6) return (n / 1e6).toFixed(n >= 1e7 ? 0 : 1) + "M";
  if (n >= 1e3) return (n / 1e3).toFixed(n >= 1e4 ? 0 : 1) + "k";
  return String(n);
}

export const pct = (v: number | null | undefined) =>
  v === null || v === undefined ? "–" : `${Math.round(v * 100)}%`;

export function ago(ts: number): string {
  const s = Date.now() / 1000 - ts;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return new Date(ts * 1000).toLocaleDateString();
}

// Trailing moving average.
export function movingAverage(values: number[], window: number): number[] {
  const out = new Array<number>(values.length);
  let sum = 0;
  for (let i = 0; i < values.length; i++) {
    sum += values[i];
    if (i >= window) sum -= values[i - window];
    out[i] = sum / Math.min(i + 1, window);
  }
  return out;
}

// At most `max` points, averaging buckets (x = bucket centre).
export function downsample(xs: number[], ys: number[], max = 400): [number, number][] {
  const n = xs.length;
  if (n <= max) return xs.map((x, i) => [x, ys[i]]);
  const out: [number, number][] = [];
  const size = n / max;
  for (let b = 0; b < max; b++) {
    const lo = Math.floor(b * size);
    const hi = Math.max(lo + 1, Math.floor((b + 1) * size));
    let sx = 0;
    let sy = 0;
    for (let i = lo; i < hi; i++) {
      sx += xs[i];
      sy += ys[i];
    }
    out.push([sx / (hi - lo), sy / (hi - lo)]);
  }
  return out;
}

/** 12.3 s · 4 min 12 s · 1 h 5 min */
export function fmtDuration(s: number): string {
  if (s < 60) return `${s < 10 ? s.toFixed(1) : Math.round(s)} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
  return `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min`;
}
