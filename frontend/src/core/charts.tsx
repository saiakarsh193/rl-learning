// Hand-rolled SVG charts. One y-axis, hairline grid, 2px lines, crosshair
// tooltip on hover, legend for 2+ series, direct labels at line ends.

import { useLayoutEffect, useMemo, useRef, useState } from "react";
import { fmt, INK } from "./lib";

export type Series = {
  id: string;
  label: string;
  color: string;
  points: [number, number][]; // sorted by x
  width?: number;
  opacity?: number;
  dots?: boolean; // markers instead of a line (e.g. evaluation runs)
  hoverable?: boolean; // default true; faint context lines set false
  missed?: number[]; // sorted x values with no value (e.g. a track not finished that round):
                     // the line across them is dashed, each gets a hollow ring, hover says so
};

/** Where a series' missed x values fall on its line: across a gap, on the straight line
 *  between its neighbours; after its last point, level with it. Before its first, nowhere. */
function missedMarks(s: Series): { gaps: [number, number][][]; rings: [number, number][] } {
  const gaps: [number, number][][] = [], rings: [number, number][] = [];
  const pts = s.points, miss = s.missed ?? [];
  if (!pts.length || !miss.length) return { gaps, rings };
  let k = 0;
  for (const x of miss) {
    if (x < pts[0][0]) continue;
    while (k < pts.length - 1 && pts[k + 1][0] < x) k++;
    const a = pts[k], b = pts[k + 1];
    if (b && x < b[0]) {
      rings.push([x, a[1] + ((x - a[0]) / (b[0] - a[0])) * (b[1] - a[1])]);
      const last = gaps[gaps.length - 1];
      if (!last || last[0] !== a) gaps.push([a, b]);
    } else if (!b && x > a[0]) {
      rings.push([x, a[1]]);
    }
  }
  const tail = rings.filter(([x]) => x > pts[pts.length - 1][0]);
  if (tail.length) gaps.push([pts[pts.length - 1], [tail[tail.length - 1][0], pts[pts.length - 1][1]]]);
  return { gaps, rings };
}

function useWidth<T extends HTMLElement>(initial = 400) {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(initial);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(el.clientWidth));
    ro.observe(el);
    setWidth(el.clientWidth);
    return () => ro.disconnect();
  }, []);
  return [ref, width] as const;
}

function niceTicks(min: number, max: number, count = 5): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [0, 1];
  if (min === max) {
    min -= 1;
    max += 1;
  }
  const step0 = (max - min) / count;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const err = step0 / mag;
  const step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag;
  const ticks: number[] = [];
  for (let v = Math.floor(min / step) * step; v <= Math.ceil(max / step) * step + step / 2; v += step) {
    ticks.push(Math.abs(v) < step / 1e6 ? 0 : v);
  }
  return ticks;
}

function nearest(points: [number, number][], x: number): [number, number] | null {
  if (!points.length) return null;
  let lo = 0;
  let hi = points.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (points[mid][0] < x) lo = mid;
    else hi = mid;
  }
  return Math.abs(points[lo][0] - x) <= Math.abs(points[hi][0] - x) ? points[lo] : points[hi];
}

type LineChartProps = {
  series: Series[];
  height?: number;
  xLabel?: string;
  yLabel?: string;
  legend?: boolean;
  directLabels?: boolean;
  domainFrom?: string[]; // only these series set the y-range (ignore noisy raw lines)
  empty?: string;
  markers?: { x: number; label: string; title?: string }[]; // vertical lines, e.g. where a new stage starts
};

export function LineChart({
  series, height = 220, xLabel, yLabel, legend, directLabels, domainFrom, empty = "No episodes yet", markers,
}: LineChartProps) {
  const [wrap, width] = useWidth<HTMLDivElement>();
  const [hoverX, setHoverX] = useState<number | null>(null);
  const [clipId] = useState(() => `clip-${Math.random().toString(36).slice(2, 8)}`);

  const hoverable = series.filter((s) => s.hoverable !== false);
  const lines = hoverable.filter((s) => !s.dots);
  const labelled = directLabels && lines.length <= 4;
  const m = { top: 10, right: labelled ? 120 : 14, bottom: xLabel ? 34 : 22, left: 52 };
  const iw = Math.max(10, width - m.left - m.right);
  const ih = Math.max(10, height - m.top - m.bottom);

  const geo = useMemo(() => {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const s of series) {
      for (const [x, y] of s.points) {
        x0 = Math.min(x0, x);
        x1 = Math.max(x1, x);
        if (!domainFrom || domainFrom.includes(s.id)) {
          y0 = Math.min(y0, y);
          y1 = Math.max(y1, y);
        }
      }
    }
    if (!Number.isFinite(x0) || !Number.isFinite(y0)) return null;
    if (x0 === x1) x1 = x0 + 1;
    const yt = niceTicks(y0, y1, Math.max(2, Math.round(ih / 45)));
    // Rounds are whole numbers: no 0.5 ticks (they'd print as duplicate labels)
    const whole = series.every((s) => s.points.every(([x]) => Number.isInteger(x)));
    const xt = niceTicks(x0, x1, Math.max(2, Math.round(iw / 90)))
      .filter((v) => v >= x0 && v <= x1 && (!whole || Number.isInteger(v)));
    return { x0, x1, ylo: yt[0], yhi: yt[yt.length - 1], yt, xt };
  }, [series, domainFrom, ih, iw]);

  if (!geo) {
    return <div ref={wrap} className="chart-empty" style={{ height }}>{empty}</div>;
  }

  const sx = (x: number) => m.left + ((x - geo.x0) / (geo.x1 - geo.x0)) * iw;
  const sy = (y: number) => m.top + ih - ((y - geo.ylo) / (geo.yhi - geo.ylo || 1)) * ih;
  const path = (pts: [number, number][]) =>
    pts.map(([x, y], i) => `${i ? "L" : "M"}${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join("");

  // Direct labels at the line ends, nudged apart so they don't collide.
  const ends = labelled
    ? lines.filter((s) => s.points.length).map((s) => {
        const [x, y] = s.points[s.points.length - 1];
        return { s, x, y, ly: sy(y) };
      }).sort((a, b) => a.ly - b.ly)
    : [];
  for (let i = 1; i < ends.length; i++) {
    if (ends[i].ly - ends[i - 1].ly < 15) ends[i].ly = ends[i - 1].ly + 15;
  }

  const marks = new Map(series.map((s) => [s.id, missedMarks(s)]));
  const hover = hoverX === null ? null : hoverable
    .map((s) => {
      const p = nearest(s.points, hoverX);
      // Hovering a missed x that's nearer than any real point: show it as missed
      const mx = s.missed?.length ? nearest(s.missed.map((x) => [x, 0] as [number, number]), hoverX)?.[0] : undefined;
      if (mx !== undefined && (!p || Math.abs(mx - hoverX) < Math.abs(p[0] - hoverX))) {
        const ring = marks.get(s.id)?.rings.find(([x]) => x === mx);
        return { s, p: [mx, ring ? ring[1] : NaN] as [number, number], missed: true };
      }
      return { s, p, missed: false };
    })
    .filter((h): h is { s: Series; p: [number, number]; missed: boolean } =>
      h.p !== null && (!h.s.dots || Math.abs(sx(h.p[0]) - sx(hoverX)) < 12))
    .sort((a, b) => (a.missed ? 1 : 0) - (b.missed ? 1 : 0) || b.p[1] - a.p[1]);
  const hx = hover && hover.length ? sx(hover.find((h) => !h.s.dots)?.p[0] ?? hover[0].p[0]) : null;

  return (
    <div className="chart" ref={wrap}>
      {legend && hoverable.length >= 2 && (
        <div className="legend">
          {hoverable.map((s) => (
            <span key={s.id} className="legend-item">
              <i className={s.dots ? "dot-swatch" : ""} style={{ background: s.color }} />
              {s.label}
            </span>
          ))}
        </div>
      )}
      <svg width={width} height={height} role="img" aria-label={yLabel ?? "chart"}>
        <defs>
          <clipPath id={clipId}><rect x={m.left} y={m.top - 6} width={iw} height={ih + 12} /></clipPath>
        </defs>
        {geo.yt.map((t) => (
          <g key={`y${t}`}>
            <line x1={m.left} x2={m.left + iw} y1={sy(t)} y2={sy(t)} stroke={t === 0 ? INK.axis : INK.grid} />
            <text x={m.left - 8} y={sy(t)} dy="0.32em" textAnchor="end" className="tick">{fmt(t, 1)}</text>
          </g>
        ))}
        {geo.xt.map((t) => (
          <text key={`x${t}`} x={sx(t)} y={m.top + ih + 15} textAnchor="middle" className="tick">{fmt(t, 0)}</text>
        ))}
        {xLabel && <text x={m.left + iw / 2} y={height - 4} textAnchor="middle" className="axis-title">{xLabel}</text>}
        {yLabel && (
          <text transform={`translate(12,${m.top + ih / 2}) rotate(-90)`} textAnchor="middle" className="axis-title">
            {yLabel}
          </text>
        )}
        {markers?.filter((k) => k.x > geo.x0 && k.x <= geo.x1).map((k) => {
          const x = sx(k.x - 0.5); // between the last round of one stage and the first of the next
          return (
            <g key={`m${k.x}`} className="chart-marker">
              <title>{k.title ?? k.label}</title>
              <line x1={x} x2={x} y1={m.top} y2={m.top + ih} />
              <text x={x + 4} y={m.top + 9}>{k.label}</text>
            </g>
          );
        })}
        <g clipPath={`url(#${clipId})`}>
          {series.map((s) => s.dots ? (
            <g key={s.id}>
              {s.points.map(([x, y], i) => (
                <circle key={i} cx={sx(x)} cy={sy(y)} r={4.5} fill={s.color} stroke={INK.surface} strokeWidth={2} />
              ))}
            </g>
          ) : (
            <g key={s.id}>
              {s.missed?.length ? (
                <>
                  {/* solid where it finished round after round, dashed across rounds it didn't */}
                  {solidRuns(s.points, marks.get(s.id)!.gaps).map((run, i) => run.length > 1 ? (
                    <path key={i} d={path(run)} fill="none" stroke={s.color} strokeWidth={s.width ?? 2}
                      strokeOpacity={s.opacity ?? 1} strokeLinejoin="round" strokeLinecap="round" />
                  ) : (
                    // finished in one round between misses: a dot, so it isn't lost among the dashes
                    <circle key={i} cx={sx(run[0][0])} cy={sy(run[0][1])} r={2.5} fill={s.color} />
                  ))}
                  {marks.get(s.id)!.gaps.map((g, i) => (
                    <path key={`g${i}`} d={path(g)} fill="none" stroke={s.color} strokeWidth={1.5}
                      strokeOpacity={0.75} strokeDasharray="3 4" />
                  ))}
                  {marks.get(s.id)!.rings.map(([x, y], i) => (
                    <circle key={`r${i}`} cx={sx(x)} cy={sy(y)} r={3} fill={INK.surface} stroke={s.color} strokeWidth={1.5} />
                  ))}
                </>
              ) : (
                <path d={path(s.points)} fill="none" stroke={s.color} strokeWidth={s.width ?? 2}
                  strokeOpacity={s.opacity ?? 1} strokeLinejoin="round" strokeLinecap="round" />
              )}
            </g>
          ))}
        </g>
        {ends.map(({ s, x, y, ly }) => (
          <g key={`end-${s.id}`}>
            <circle cx={sx(x)} cy={sy(y)} r={3.5} fill={s.color} stroke={INK.surface} strokeWidth={2} />
            <line x1={sx(x) + 6} x2={m.left + iw + 10} y1={sy(y)} y2={ly} stroke={INK.axis} />
            <text x={m.left + iw + 14} y={ly} dy="0.32em" className="end-label">
              {s.label.length > 16 ? s.label.slice(0, 15) + "…" : s.label}
            </text>
          </g>
        ))}
        {hx !== null && hover && (
          <g pointerEvents="none">
            <line x1={hx} x2={hx} y1={m.top} y2={m.top + ih} stroke={INK.secondary} strokeDasharray="3 3" />
            {hover.filter((h) => Number.isFinite(h.p[1])).map(({ s, p, missed }) => (
              <circle key={s.id} cx={sx(p[0])} cy={sy(p[1])} r={s.dots ? 6 : 4.5}
                fill={missed ? INK.surface : s.color} stroke={missed ? s.color : INK.primary}
                strokeWidth={missed ? 2 : s.dots ? 2 : 0} />
            ))}
          </g>
        )}
        <rect x={m.left} y={m.top} width={iw} height={ih} fill="transparent"
          onMouseMove={(e) => {
            const r = e.currentTarget.getBoundingClientRect();
            setHoverX(geo.x0 + ((e.clientX - r.left) / r.width) * (geo.x1 - geo.x0));
          }}
          onMouseLeave={() => setHoverX(null)} />
      </svg>
      {hx !== null && hover && hover.length > 0 && (
        <div className="tooltip" style={{ left: Math.min(hx + 12, width - 200), top: m.top }}>
          <div className="tooltip-title">{xLabel ?? "x"} {fmt(hover[0].p[0], 0)}</div>
          {hover.map(({ s, p, missed }) => (
            <div key={s.id} className={`tooltip-row ${missed ? "missed" : ""}`}>
              <i style={missed ? { border: `1.5px solid ${s.color}` } : { background: s.color }} />
              <span>{s.label}</span>
              <b>{missed ? "not finished" : fmt(p[1], 2)}</b>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

/** The points split into the runs between gaps (each gap is a pair of neighbouring points). */
function solidRuns(pts: [number, number][], gaps: [number, number][][]): [number, number][][] {
  const cut = new Set(gaps.map((g) => g[0]));
  const runs: [number, number][][] = [[]];
  for (const p of pts) {
    runs[runs.length - 1].push(p);
    if (cut.has(p)) runs.push([]); // the next run starts after the gap
  }
  return runs.filter((r) => r.length > 0);
}
