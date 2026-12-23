// The race track with every car on it at once, drawn like a race circuit:
// grass, run-off, asphalt, red-and-white kerbs on the corners, a chequered
// start/finish line, and top-down F1 cars.
//   selected car   blue livery, with its distance sensors and its trail
//   elites         gold livery: copied unchanged from the last generation
//   others         team colours; a car that's out fades where it stopped
// Click a car to follow it; the brain panel shows that car's network.
//
// The track itself never changes during a round, so it is drawn once into an
// off-screen canvas and copied in each frame; only the cars are redrawn.

import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { fmtTime, STATUS, withAlpha } from "../../core/lib";
import type { DriverViewProps, WorldViewProps } from "../../core/views";

const SELECTED = "#338ced";
const ELITE = "#f2b705";
const HUMAN = "#f4f4f6"; // a car driven from the keyboard
const TEAMS = ["#d0453f", "#1f9d74", "#e07b2e", "#8a6ee0", "#2fa3bf", "#c9cdd3", "#d4588f", "#7c9b3d"];

/** Livery of car i. In Test mode each car is one saved generation (labels), and
 *  the policy being trained now (always listed last) wears the elite gold. */
function livery(i: number, tags?: Record<string, (boolean | number)[]>, labels?: string[]): string {
  if (labels?.[i] === "You") return HUMAN;
  if (labels) return i === labels.length - 1 && labels[i].startsWith("latest") ? ELITE : TEAMS[i % TEAMS.length];
  return tags?.elite?.[i] ? ELITE : TEAMS[i % TEAMS.length];
}
/** A trail as a smooth curve: through the midpoints of its segments, bending at each point,
 *  so a path of a few hundred points doesn't look like a polygon. */
function tracePath(ctx: CanvasRenderingContext2D, path: number[][], sx: (x: number) => number, sy: (y: number) => number) {
  ctx.beginPath();
  ctx.moveTo(sx(path[0][0]), sy(path[0][1]));
  for (let k = 1; k < path.length - 1; k++) {
    const [x, y] = path[k], [nx, ny] = path[k + 1];
    ctx.quadraticCurveTo(sx(x), sy(y), sx((x + nx) / 2), sy((y + ny) / 2));
  }
  const last = path[path.length - 1];
  ctx.lineTo(sx(last[0]), sy(last[1]));
}

const shortLabel = (l: string) => l.replace(/^latest \(.*\)$/, "latest").replace("Neuroevolution", "Evo")
  .replace(/generation /, "gen ").replace(/episode /, "ep ").replace(/round /, "r");

const C = {
  grass: "#13281b",
  grassStripe: "#163020",
  runoff: "#2a3a30",
  asphalt: "#3a3d43",
  asphaltEdge: "#44484f",
  line: "rgba(255,255,255,0.75)",
  kerbRed: "#d8352e",
  kerbWhite: "#f2f2f2",
};

type Spec = {
  center: number[][]; left: number[][]; right: number[][]; bounds: number[]; width: number;
  start: number[]; sensor_angles: number[]; sensor_range: number;
};
type State = {
  x: number[]; y: number[]; heading: number[]; speed: number[]; done: boolean[]; finished: boolean[];
  laps: number[]; rays: number[]; trail: number[][]; t: number;
  sensor_angles?: number[]; sensor_range?: number; // the selected car's own sensors, when they differ from the map's (sandbox)
  trails?: number[][][]; // every car's trail, for a small field (a sandbox race)
  obstacles?: number[][]; // [x, y, angle, half length, half width, 1 = barrel / 0 = box]
  slide?: number[]; braking?: boolean[]; finish_t?: number[]; lap_times?: number[]; total_laps?: number;
};
type View = { W: number; H: number; scale: number; sx: (x: number) => number; sy: (y: number) => number };

export function TrackView({ spec, state, tags, focus, autoFocus, onSelect, size, info, labels, maxHeight, show }: WorldViewProps) {
  const sensors = show?.sensors !== false;
  const s = spec as Spec;
  const st = state as State;
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [width, setWidth] = useState(600);
  const thumb = size === "thumb";

  useLayoutEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(el.clientWidth));
    ro.observe(el);
    setWidth(el.clientWidth);
    return () => ro.disconnect();
  }, []);

  // World -> screen: fit the track, y up.
  const view = useMemo<View>(() => {
    const [x0, y0, x1, y1] = s?.bounds ?? [0, 0, 1, 1];
    const pad = thumb ? 8 : 22;
    const maxH = thumb ? 170 : maxHeight ?? 580;
    const W = Math.max(50, width);
    const scale = Math.min((W - 2 * pad) / (x1 - x0), (maxH - 2 * pad) / (y1 - y0));
    const H = Math.round((y1 - y0) * scale + 2 * pad);
    const ox = (W - (x1 - x0) * scale) / 2;
    return { W, H, scale, sx: (x) => ox + (x - x0) * scale, sy: (y) => H - pad - (y - y0) * scale };
  }, [s, width, thumb, maxHeight]);

  const background = useMemo(() => (s ? drawCircuit(s, view, thumb) : null), [s, view, thumb]);

  useEffect(() => {
    const cv = canvas.current;
    if (!cv || !s || !st || !background) return;
    const { W, H, scale, sx, sy } = view;
    const dpr = window.devicePixelRatio || 1;
    cv.width = W * dpr;
    cv.height = H * dpr;
    const ctx = cv.getContext("2d")!;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(background, 0, 0);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    // Like the cars, obstacles are drawn a little big on a small map, so they can be seen
    for (const o of st.obstacles ?? []) drawObstacle(ctx, sx(o[0]), sy(o[1]), o, 0, Math.max(scale, thumb ? 2 : 3.5));

    // A race between a few named cars (the sandbox): every car keeps its own colour, and
    // every car's trail is drawn. In training, the selected car is blue and only its trail shows.
    const race = !!labels && labels.length > 0;
    const colourOf = (i: number) => (race ? livery(i, tags, labels) : i === focus ? SELECTED : livery(i, tags, labels));
    if (race && st.trails) {
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      st.trails.forEach((path, i) => {
        if (path.length < 2) return;
        ctx.strokeStyle = withAlpha(livery(i, tags, labels), i === focus ? 0.85 : 0.45);
        ctx.lineWidth = i === focus ? 2.5 : 1.8;
        tracePath(ctx, path, sx, sy);
        ctx.stroke();
      });
    } else if (st.trail?.length > 1) {
      ctx.strokeStyle = withAlpha(SELECTED, thumb ? 0.95 : 0.6);
      ctx.lineWidth = thumb ? 2 : 2.5;
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      tracePath(ctx, st.trail, sx, sy);
      ctx.stroke();
    }

    const n = st.x.length;
    const unit = Math.max(scale, (thumb ? 9 : 13) / CAR_LENGTH); // px per world unit, cars never vanish
    const car = (i: number, body: string, accent: string, alpha = 1) => {
      const live = !st.done[i];
      if (live && (st.slide?.[i] ?? 0) > 0.12) drawSmoke(ctx, sx(st.x[i]), sy(st.y[i]), st.heading[i], unit, st.slide![i], st.t + i);
      drawCar(ctx, sx(st.x[i]), sy(st.y[i]), st.heading[i], unit, body, accent, alpha, live && !!st.braking?.[i]);
    };

    if (!thumb) {
      const elite = tags?.elite ?? [];
      // Out of the race: faded where they stopped (finished ones get a green ring)
      for (let i = 0; i < n; i++) {
        if (!st.done[i] || i === focus) continue;
        // In a small race a crashed car stays clearly visible where it stopped; with 50 cars
        // in training, faint, so the field still racing stands out
        car(i, livery(i, tags, labels), "#111", st.finished[i] ? 0.7 : race ? 0.5 : 0.22);
        if (st.finished[i]) {
          ctx.strokeStyle = STATUS.good;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(sx(st.x[i]), sy(st.y[i]), unit * 2.6, 0, Math.PI * 2);
          ctx.stroke();
        }
      }
      // Still racing: others first, elites on top
      for (const pass of [false, true]) {
        for (let i = 0; i < n; i++) {
          if (st.done[i] || i === focus || Boolean(elite[i]) !== pass) continue;
          const body = livery(i, tags, labels);
          car(i, body, body === ELITE ? "#1a1a1a" : "#e8e8e8");
        }
      }
    }

    // The selected car: sensor rays, a speed streak, then the car with a glow
    if (focus < n) {
      const fx = sx(st.x[focus]);
      const fy = sy(st.y[focus]);
      const h = st.heading[focus];
      if (!thumb && sensors && !st.done[focus] && st.rays) {
        const range = st.sensor_range ?? s.sensor_range;
        (st.sensor_angles ?? s.sensor_angles).forEach((a, k) => {
          const ang = h + a;
          const d = st.rays[k];
          const ex = sx(st.x[focus] + Math.cos(ang) * d);
          const ey = sy(st.y[focus] + Math.sin(ang) * d);
          const near = d / range;
          const hit = near < 0.25 ? STATUS.critical : near < 0.5 ? STATUS.warning : "#7fd0ff";
          ctx.strokeStyle = withAlpha(hit, 0.85);
          ctx.lineWidth = 1.5;
          ctx.setLineDash([4, 3]);
          ctx.beginPath();
          ctx.moveTo(fx, fy);
          ctx.lineTo(ex, ey);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = hit;
          ctx.beginPath();
          ctx.arc(ex, ey, 3.5, 0, Math.PI * 2);
          ctx.fill();
        });
        const v = st.speed[focus];
        if (v > 0.2) {
          const len = unit * CAR_LENGTH * 1.6 * v;
          const bx = fx - Math.cos(-h) * unit * 2;
          const by = fy - Math.sin(-h) * unit * 2;
          const g = ctx.createLinearGradient(bx, by, bx - Math.cos(-h) * len, by - Math.sin(-h) * len);
          g.addColorStop(0, withAlpha("#7fd0ff", 0.55));
          g.addColorStop(1, withAlpha("#7fd0ff", 0));
          ctx.strokeStyle = g;
          ctx.lineWidth = unit * 1.2;
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(bx, by);
          ctx.lineTo(bx - Math.cos(-h) * len, by - Math.sin(-h) * len);
          ctx.stroke();
        }
      }
      ctx.save();
      const mine = colourOf(focus);
      ctx.shadowColor = withAlpha(race ? "#ffffff" : mine, 0.9);
      ctx.shadowBlur = thumb ? 6 : 14;
      car(focus, mine, race && mine === HUMAN ? "#111" : "#ffffff", st.done[focus] && !st.finished[focus] ? 0.55 : 1);
      ctx.restore();
      if (race && st.finished[focus]) {  // finished cars keep their green ring when selected too
        ctx.strokeStyle = STATUS.good;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(sx(st.x[focus]), sy(st.y[focus]), unit * 2.6, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
  }, [s, st, tags, focus, view, background, thumb, sensors]);

  const onClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!onSelect || !st) return;
    const r = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - r.left;
    const py = e.clientY - r.top;
    let best = -1;
    let bestD = 18 * 18;
    for (let i = 0; i < st.x.length; i++) {
      const d = (view.sx(st.x[i]) - px) ** 2 + (view.sy(st.y[i]) - py) ** 2 + (st.done[i] ? 60 : 0);
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    if (best >= 0) onSelect(best);
  };

  if (!s || !st) return <div ref={wrap} className="world-empty">Loading track…</div>;
  const noun = info.world_desc.agent_noun;
  return (
    <div className="world" ref={wrap}>
      <div className="track-stage" style={{ width: view.W, height: view.H }}>
        <canvas ref={canvas} className="track-canvas" style={{ width: view.W, height: view.H, cursor: onSelect ? "pointer" : undefined }}
          onClick={onClick} />
        {!thumb && st.x.length > 1 && <TimingTower st={st} tags={tags} labels={labels} focus={focus} onSelect={onSelect} />}
        {!thumb && focus < st.x.length && <LapPanel st={st} focus={focus} />}
      </div>
      {!thumb && (
        <div className="world-legend">
          {labels && labels.length > 0
            ? <span><i className="glow" />selected {noun} glows{autoFocus ? " (following the leader)" : ""}</span>
            : <span><i style={{ background: SELECTED }} />selected {noun}{autoFocus ? " (following the leader)" : ""}</span>}
          {labels && labels.length > 1
            ? labels.map((l, i) => <span key={i}><i style={{ background: livery(i, tags, labels) }} />{l}</span>)
            : <>
              {tags?.elite && <span><i style={{ background: ELITE }} />elite: kept from the last generation</span>}
              {(st.x.length > 1) && <span><i className="teams" />the rest of the field</span>}
            </>}
          <span className="muted">faded = out · <b style={{ color: STATUS.good }}>○</b> finished{onSelect ? ` · click a ${noun} to inspect it` : ""}</span>
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------- timing
/** F1-style running order: finished cars by finish time, then by distance covered, out cars last. */
function TimingTower({ st, tags, labels, focus, onSelect }: {
  st: State; tags?: Record<string, (boolean | number)[]>; labels?: string[]; focus: number; onSelect?: (i: number) => void;
}) {
  const n = st.x.length;
  const ft = (i: number) => st.finish_t?.[i] ?? -1;
  const order = [...Array(n).keys()].sort((a, b) => {
    const fa = ft(a) >= 0, fb = ft(b) >= 0;
    if (fa !== fb) return fa ? -1 : 1;
    if (fa) return ft(a) - ft(b);
    const oa = st.done[a], ob = st.done[b];
    if (oa !== ob) return oa ? 1 : -1;
    return st.laps[b] - st.laps[a];
  });
  const lead = order[0];
  const pace = st.t > 0.5 ? Math.max(st.laps[lead], 0.01) / st.t : 0; // leader's laps per second
  const shown = order.slice(0, 8);
  if (!shown.includes(focus) && focus < n) shown.push(focus);
  const ids = tags?.id;
  const total = st.total_laps ?? 1;
  const out = order.filter((i) => st.done[i] && ft(i) < 0).length;
  return (
    <div className="timing-tower" aria-label="Running order">
      <div className="tt-head">
        <b>LAP {Math.min(total, Math.floor(Math.max(0, st.laps[lead])) + 1)}/{total}</b>
        <span>{fmtTime(st.t)}</span>
      </div>
      {shown.map((i) => {
        const pos = order.indexOf(i) + 1;
        const fin = ft(i) >= 0;
        const gap = fin ? (i === lead ? fmtTime(ft(i)) : `+${(ft(i) - ft(lead)).toFixed(1)}`)
          : st.done[i] ? "OUT"
          : i === lead ? "Leader"
          : pace > 0 ? `+${((st.laps[lead] - st.laps[i]) / pace).toFixed(1)}` : "";
        const color = labels?.length || i !== focus ? livery(i, tags, labels) : SELECTED;
        return (
          <button key={i} className={`tt-row ${i === focus ? "on" : ""} ${st.done[i] && !fin ? "out" : ""} ${fin ? "fin" : ""}`}
            onClick={() => onSelect?.(i)} disabled={!onSelect}>
            <span className="tt-pos">{pos}</span>
            <i style={{ background: color }} />
            <span className="tt-name">{labels ? shortLabel(labels[i]) : ids ? `#${ids[i]}` : `${i + 1}`}</span>
            <span className="tt-gap">{gap}</span>
          </button>
        );
      })}
      {out > 0 && <div className="tt-foot">{out} out · {n - out} racing or finished</div>}
    </div>
  );
}

/** The selected car's lap times, and the lap it's on now. */
function LapPanel({ st, focus }: { st: State; focus: number }) {
  const laps = st.lap_times ?? [];
  const total = st.total_laps ?? 1;
  const done = laps.reduce((a, b) => a + b, 0);
  const finished = st.finished[focus];
  const best = laps.length ? Math.min(...laps) : null;
  return (
    <div className="lap-panel">
      {laps.map((t, k) => (
        <div key={k} className={`lp-row ${laps.length > 1 && t === best ? "best" : ""}`}>
          <span>Lap {k + 1}</span><b>{fmtTime(t)}</b>
        </div>
      ))}
      {!finished && !st.done[focus] && laps.length < total && (
        <div className="lp-row live"><span>Lap {laps.length + 1}</span><b>{fmtTime(Math.max(0, st.t - done))}</b></div>
      )}
      {finished && <div className="lp-row total"><span>Finish</span><b>{fmtTime(done)}</b></div>}
      {st.done[focus] && !finished && <div className="lp-row out"><span>Out</span><b>{fmtTime(st.t)}</b></div>}
      <div className="lp-speed"><b>{Math.round(st.speed[focus] * 340)}</b> km/h</div>
    </div>
  );
}

// ---------------------------------------------------------------- the circuit
/** Grass, run-off, asphalt, edge lines, kerbs and the start line, drawn once. */
function drawCircuit(s: Spec, v: View, thumb: boolean): HTMLCanvasElement {
  const { W, H, scale, sx, sy } = v;
  const dpr = window.devicePixelRatio || 1;
  const cv = document.createElement("canvas");
  cv.width = W * dpr;
  cv.height = H * dpr;
  const ctx = cv.getContext("2d")!;
  ctx.scale(dpr, dpr);
  const w = s.width;

  // Grass, mown in stripes
  ctx.fillStyle = C.grass;
  ctx.fillRect(0, 0, W, H);
  if (!thumb) {
    ctx.fillStyle = C.grassStripe;
    const band = 26;
    for (let x = -H; x < W; x += band * 2) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x + band, 0);
      ctx.lineTo(x + band + H, H);
      ctx.lineTo(x + H, H);
      ctx.fill();
    }
  }

  const loop = (pts: number[][]) => {
    ctx.beginPath();
    pts.forEach(([x, y], i) => (i ? ctx.lineTo(sx(x), sy(y)) : ctx.moveTo(sx(x), sy(y))));
    ctx.closePath();
  };
  ctx.lineJoin = "round";
  ctx.lineCap = "round";

  // Run-off, then the road
  loop(s.center);
  ctx.strokeStyle = C.runoff;
  ctx.lineWidth = (w + 5) * scale;
  ctx.stroke();
  ctx.strokeStyle = C.asphaltEdge;
  ctx.lineWidth = (w + 0.6) * scale;
  ctx.stroke();
  ctx.strokeStyle = C.asphalt;
  ctx.lineWidth = w * scale;
  ctx.stroke();

  // White edge lines
  ctx.strokeStyle = C.line;
  ctx.lineWidth = Math.max(1, 0.25 * scale);
  loop(s.left);
  ctx.stroke();
  loop(s.right);
  ctx.stroke();

  // Kerbs where the track bends hard, on both edges, slightly inside the line
  const kerbW = Math.max(thumb ? 1.5 : 2.5, 0.9 * scale);
  const dash = Math.max(thumb ? 2 : 4, 1.6 * scale);
  for (const run of bends(s.center, 1 / (2.6 * w))) {
    for (const edge of [s.left, s.right]) {
      ctx.beginPath();
      run.forEach((i, k) => {
        const [ex, ey] = edge[i];
        const [cx, cy] = s.center[i];
        const d = Math.hypot(cx - ex, cy - ey) || 1;
        const px = ex + ((cx - ex) / d) * 0.45;
        const py = ey + ((cy - ey) / d) * 0.45;
        if (k) ctx.lineTo(sx(px), sy(py));
        else ctx.moveTo(sx(px), sy(py));
      });
      ctx.lineCap = "butt";
      ctx.lineWidth = kerbW;
      ctx.strokeStyle = C.kerbWhite;
      ctx.setLineDash([]);
      ctx.stroke();
      ctx.strokeStyle = C.kerbRed;
      ctx.setLineDash([dash, dash]);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  // Chequered start/finish line across the road
  const [stx, sty, sth] = s.start;
  const tx = Math.cos(sth);
  const ty = Math.sin(sth);
  const nx = -ty;
  const ny = tx;
  const cols = thumb ? 4 : 8;
  const rows = 2;
  const cell = w / cols;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const a = -w / 2 + c * cell;
      const b = (r - rows / 2) * cell * 0.7;
      const corner = (da: number, db: number): [number, number] =>
        [sx(stx + nx * (a + da) + tx * (b + db)), sy(sty + ny * (a + da) + ty * (b + db))];
      ctx.fillStyle = (r + c) % 2 ? "#111" : "#f4f4f4";
      ctx.beginPath();
      ctx.moveTo(...corner(0, 0));
      ctx.lineTo(...corner(cell, 0));
      ctx.lineTo(...corner(cell, cell * 0.7));
      ctx.lineTo(...corner(0, cell * 0.7));
      ctx.closePath();
      ctx.fill();
    }
  }
  return cv;
}

/** Runs of centre-line indices where the track curves tighter than 1/curvature. */
function bends(center: number[][], minCurvature: number): number[][] {
  const m = center.length;
  const head = center.map((p, i) => {
    const q = center[(i + 1) % m];
    return Math.atan2(q[1] - p[1], q[0] - p[0]);
  });
  const curv = head.map((h, i) => {
    let d = head[(i + 1) % m] - h;
    d = ((d + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
    const [ax, ay] = center[i];
    const [bx, by] = center[(i + 1) % m];
    return Math.abs(d) / (Math.hypot(bx - ax, by - ay) || 1);
  });
  const smooth = curv.map((_, i) => {
    let sum = 0;
    for (let k = -2; k <= 2; k++) sum += curv[(i + k + m) % m];
    return sum / 5;
  });
  const hot = smooth.map((c) => c > minCurvature);
  const runs: number[][] = [];
  let start = hot.findIndex((h, i) => h && !hot[(i - 1 + m) % m]);
  if (start < 0) return hot.every(Boolean) ? [] : runs;
  for (let k = 0; k < m; k++) {
    const i = (start + k) % m;
    if (hot[i] && !hot[(i - 1 + m) % m]) runs.push([]);
    if (hot[i]) runs[runs.length - 1].push(i);
  }
  // Pad each run a little so kerbs start before the corner and run out after it
  return runs.map((r) => [
    ...[3, 2, 1].map((k) => (r[0] - k + m) % m), ...r, ...[1, 2, 3].map((k) => (r[r.length - 1] + k) % m),
  ]);
}

// ---------------------------------------------------------------- the car
const CAR_LENGTH = 4.4; // world units, nose to rear wing

/** An obstacle: an orange-and-white barrel, or a striped box. turn rotates the world under it. */
function drawObstacle(ctx: CanvasRenderingContext2D, x: number, y: number, [, , angle, hl, hw, barrel]: number[], turn: number, unit: number) {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(-(angle + turn));
  ctx.scale(unit, unit);
  ctx.shadowColor = "rgba(0,0,0,0.5)";
  ctx.shadowBlur = 4;
  if (barrel) {
    for (const [r, fill] of [[1, "#f07a1a"], [0.72, "#f6f2ea"], [0.42, "#f07a1a"]] as [number, string][]) {
      ctx.fillStyle = fill;
      ctx.beginPath();
      ctx.arc(0, 0, hl * r, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;
    }
  } else {
    ctx.fillStyle = "#f5c518";
    ctx.fillRect(-hl, -hw, 2 * hl, 2 * hw);
    ctx.shadowBlur = 0;
    ctx.beginPath();
    ctx.rect(-hl, -hw, 2 * hl, 2 * hw);
    ctx.clip();
    ctx.strokeStyle = "#1a1a1a";
    ctx.lineWidth = hw * 0.45;
    for (let k = -hl - 2 * hw; k < hl + 2 * hw; k += hw) {
      ctx.beginPath();
      ctx.moveTo(k, -hw);
      ctx.lineTo(k + 2 * hw, hw);
      ctx.stroke();
    }
  }
  ctx.restore();
}

/** Tyre smoke behind a sliding car: puffs drift back from the rear wheels. */
function drawSmoke(ctx: CanvasRenderingContext2D, x: number, y: number, heading: number, unit: number, slide: number, seed: number) {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(-heading);
  for (let k = 0; k < 4; k++) {
    const back = -2.2 - k * 1.1;
    const jitter = Math.sin(seed * 7.3 + k * 2.1) * 0.4;
    for (const side of [-0.8, 0.8]) {
      ctx.fillStyle = `rgba(215,215,220,${(0.32 - k * 0.07) * Math.min(1, slide * 1.6)})`;
      ctx.beginPath();
      ctx.arc(back * unit, (side + jitter) * unit, (0.55 + k * 0.35) * unit, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.restore();
}

/** A top-down F1 car centred at (x, y), nose along `heading` (radians, y up). */
function drawCar(ctx: CanvasRenderingContext2D, x: number, y: number, heading: number, unit: number,
  body: string, accent: string, alpha: number, braking = false) {
  ctx.save();
  ctx.globalAlpha *= alpha;
  ctx.translate(x, y);
  ctx.rotate(-heading);
  ctx.scale(unit, unit);
  const rect = (x0: number, y0: number, x1: number, y1: number, fill: string) => {
    ctx.fillStyle = fill;
    ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
  };
  const TYRE = "#0d0d0d";
  // Tyres
  rect(-1.85, -1.0, -1.05, -0.55, TYRE);
  rect(-1.85, 0.55, -1.05, 1.0, TYRE);
  rect(0.85, -0.92, 1.45, -0.52, TYRE);
  rect(0.85, 0.52, 1.45, 0.92, TYRE);
  // Rear wing, with the rain light glowing red under braking
  rect(-2.2, -0.85, -1.85, 0.85, accent);
  if (braking) {
    ctx.save();
    ctx.shadowColor = "#ff2a2a";
    ctx.shadowBlur = 10;
    rect(-2.35, -0.3, -2.12, 0.3, "#ff3b3b");
    ctx.restore();
  }
  // Body: wide at the sidepods, a long thin nose
  ctx.fillStyle = body;
  ctx.beginPath();
  ctx.moveTo(-1.95, -0.42);
  ctx.lineTo(-0.5, -0.62);
  ctx.lineTo(0.55, -0.34);
  ctx.lineTo(1.95, -0.13);
  ctx.lineTo(1.95, 0.13);
  ctx.lineTo(0.55, 0.34);
  ctx.lineTo(-0.5, 0.62);
  ctx.lineTo(-1.95, 0.42);
  ctx.closePath();
  ctx.fill();
  // Front wing
  rect(1.85, -0.95, 2.2, 0.95, accent);
  // Cockpit and helmet
  ctx.fillStyle = "#0b0b0b";
  ctx.beginPath();
  ctx.ellipse(-0.15, 0, 0.42, 0.22, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#ffd23f";
  ctx.beginPath();
  ctx.arc(-0.2, 0, 0.14, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

// ================================================================ driver's view
const CHASE_W = 380, CHASE_H = 300;
const MAX_SPEED = 34; // m/s: what the speed input is scaled by (world.py)

/** Your car in the sandbox, from just behind it: the car stays in the middle pointing up,
 *  and the track turns and slides past it. Much easier to drive than a car going round a map. */
export function ChaseView({ spec, state, index, labels, controls }: DriverViewProps) {
  const s = spec as Spec;
  const st = state as State;
  const canvas = useRef<HTMLCanvasElement>(null);
  // The track as paths in world units, built once per track
  const paths = useMemo(() => {
    if (!s?.left) return null;
    const loop = (pts: number[][]) => {
      const p = new Path2D();
      pts.forEach(([x, y], i) => (i ? p.lineTo(x, y) : p.moveTo(x, y)));
      p.closePath();
      return p;
    };
    const road = new Path2D();
    road.addPath(loop(s.left));
    road.addPath(loop(s.right));
    const centre = new Path2D();
    s.center.forEach(([x, y], i) => (i ? centre.lineTo(x, y) : centre.moveTo(x, y)));
    centre.closePath();
    return { road, left: loop(s.left), right: loop(s.right), centre };
  }, [s]);

  useEffect(() => {
    const cv = canvas.current;
    if (!cv || !paths || !st?.x || index < 0 || index >= st.x.length) return;
    const dpr = window.devicePixelRatio || 1;
    cv.width = CHASE_W * dpr;
    cv.height = CHASE_H * dpr;
    const ctx = cv.getContext("2d")!;
    const px = st.x[index], py = st.y[index], ph = st.heading[index];
    const speed = (st.speed?.[index] ?? 0) * MAX_SPEED;
    const zoom = 4.2 - 1.4 * Math.min(1, speed / 30); // px per metre: see further when fast
    const cx = CHASE_W / 2, cy = CHASE_H * 0.7;
    const turn = Math.PI / 2 - ph; // rotate the world so your heading points up
    const toScreen = (x: number, y: number): [number, number] => {
      const dx = x - px, dy = y - py;
      const rx = dx * Math.cos(turn) - dy * Math.sin(turn);
      const ry = dx * Math.sin(turn) + dy * Math.cos(turn);
      return [cx + rx * zoom, cy - ry * zoom];
    };

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = C.grass;
    ctx.fillRect(0, 0, CHASE_W, CHASE_H);
    // The world, in world units: centred on you, turned so you face up, y up
    ctx.save();
    ctx.translate(cx, cy);
    ctx.scale(zoom, -zoom);
    ctx.rotate(turn);
    ctx.translate(-px, -py);
    ctx.fillStyle = C.asphalt;
    ctx.fill(paths.road, "evenodd");
    ctx.strokeStyle = C.kerbWhite;
    ctx.lineWidth = 0.5;
    ctx.stroke(paths.left);
    ctx.stroke(paths.right);
    ctx.strokeStyle = "rgba(255,255,255,0.28)";
    ctx.lineWidth = 0.25;
    ctx.setLineDash([3, 4]);
    ctx.stroke(paths.centre);
    ctx.setLineDash([]);
    // Start/finish: a chequered band across the road
    const [sx0, sy0, sh] = s.start;
    const nx = -Math.sin(sh), ny = Math.cos(sh);
    for (let k = -5; k < 5; k++) {
      ctx.fillStyle = k % 2 ? "#f2f2f2" : "#111";
      const a = (k / 10) * s.width, b = ((k + 1) / 10) * s.width;
      ctx.beginPath();
      ctx.moveTo(sx0 + nx * a, sy0 + ny * a);
      ctx.lineTo(sx0 + nx * b, sy0 + ny * b);
      ctx.lineTo(sx0 + nx * b + Math.cos(sh) * 1.2, sy0 + ny * b + Math.sin(sh) * 1.2);
      ctx.lineTo(sx0 + nx * a + Math.cos(sh) * 1.2, sy0 + ny * a + Math.sin(sh) * 1.2);
      ctx.fill();
    }
    ctx.restore();

    for (const o of st.obstacles ?? []) {
      const [qx, qy] = toScreen(o[0], o[1]);
      if (qx > -30 && qx < CHASE_W + 30 && qy > -30 && qy < CHASE_H + 30) drawObstacle(ctx, qx, qy, o, turn, zoom);
    }
    // The other cars, then you, drawn on screen so they look the same as on the map
    const unit = zoom;
    for (let i = 0; i < st.x.length; i++) {
      if (i === index) continue;
      const [qx, qy] = toScreen(st.x[i], st.y[i]);
      if (qx < -30 || qx > CHASE_W + 30 || qy < -30 || qy > CHASE_H + 30) continue;
      const body = livery(i, undefined, labels);
      drawCar(ctx, qx, qy, st.heading[i] + turn, unit, body, "#e8e8e8", st.done[i] ? 0.3 : 1, !!st.braking?.[i]);
    }
    if ((st.slide?.[index] ?? 0) > 0.12 && !st.done[index]) drawSmoke(ctx, cx, cy, Math.PI / 2, unit, st.slide![index], st.t);
    drawCar(ctx, cx, cy, Math.PI / 2, unit, HUMAN, "#111", 1, !!st.braking?.[index]);

    if (st.done[index]) {
      ctx.fillStyle = "rgba(0,0,0,0.55)";
      ctx.fillRect(0, CHASE_H / 2 - 26, CHASE_W, 52);
      ctx.fillStyle = "#fff";
      ctx.font = "600 17px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(st.finished[index] ? "Finished!" : "Out", CHASE_W / 2, CHASE_H / 2 + 6);
    }
  }, [s, st, index, labels, paths]);

  const speed = (st?.speed?.[index] ?? 0) * MAX_SPEED * 3.6;
  const lap = Math.min(st?.total_laps ?? 1, Math.floor(Math.max(0, st?.laps?.[index] ?? 0)) + 1);
  const [steer = 0, throttle = 0, brake = 0] = controls ?? [];
  return (
    <div className="chase">
      <canvas ref={canvas} style={{ width: CHASE_W, height: CHASE_H }} />
      <div className="chase-hud">
        <span className="chase-speed"><b>{Math.round(speed)}</b> km/h</span>
        <span className="muted">lap {lap} of {st?.total_laps ?? 1}</span>
        <span className="chase-bars" title="Your wheel and pedals, as the car applies them">
          <span className="bar steer"><i style={{ left: `${50 - steer * 50}%` }} /></span>
          <span className="bar"><i className="go" style={{ width: `${throttle * 100}%` }} /></span>
          <span className="bar"><i className="stop" style={{ width: `${brake * 100}%` }} /></span>
        </span>
      </div>
    </div>
  );
}
