// The walkers, from the side: the selected one with its bones and muscles, the others as
// shadows behind it, and the camera following along.
//   muscles   thin and dark when relaxed, thick and bright red when pulling hard
//   strip     the whole course, with everyone on it
//   gait      the last few seconds of the selected walker: each foot's time on the ground,
//             and how hard each muscle pulled. A rhythm here is what walking looks like.

import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { fmt, INK, SERIES, STATUS, withAlpha } from "../../core/lib";
import type { WorldViewProps } from "../../core/views";

type Muscle = { name: string; strength: number; path: number[][] }; // path: 3 × [bone, how far along it, metres to its left]
type Spec = {
  body: "human" | "dog"; course: number; ground: number[]; ground_from: number; ground_step: number; start: number;
  bones: number[][]; muscles: Muscle[]; feet: string[]; history_seconds: number;
};
type State = {
  points: number[][][]; done: boolean[]; finished: boolean[]; out: (string | null)[]; far: number[]; speed: number[]; t: number;
  acts: number[][] | null; act: number[]; touch: number[];
  past_act: number[][]; past_touch: number[][]; // oldest first, activity in percent
};

const SELECTED = "#338ced";
const ELITE = "#e8b730";
const GHOST = "#8b95a5";
const BONE = "#e9e4d8";
const LABEL_W = 118;
const ROW = 12;

/** Relaxed to flat out: one hue, dark to bright. */
const red = (a: number) => {
  const mix = (lo: number, hi: number) => Math.round(lo + (hi - lo) * Math.min(1, Math.max(0, a)));
  return `rgb(${mix(82, 255)}, ${mix(44, 84)}, ${mix(48, 72)})`;
};

export function WalkerView({ spec, state, tags, focus, autoFocus, onSelect, size, info, labels, maxHeight, show }: WorldViewProps) {
  const s = spec as Spec;
  const st = state as State;
  const wrap = useRef<HTMLDivElement>(null);
  const scene = useRef<HTMLCanvasElement>(null);
  const gait = useRef<HTMLCanvasElement>(null);
  const [width, setWidth] = useState(600);
  const camera = useRef({ x: 0, y: 0, who: -1, map: null as Spec | null });
  const thumb = size === "thumb";
  const showGait = !thumb && show?.gait !== false;
  const showMuscles = show?.muscles !== false;

  useLayoutEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(el.clientWidth));
    ro.observe(el);
    setWidth(el.clientWidth);
    return () => ro.disconnect();
  }, []);

  const race = !!labels?.length;
  const colourOf = (i: number) => race ? SERIES[i % SERIES.length]
    : i === focus ? SELECTED : tags?.elite?.[i] ? ELITE : GHOST;

  const W = Math.max(80, width);
  const gaitH = s && showGait ? (s.feet.length + s.muscles.length) * ROW + 34 : 0;
  const H = thumb ? 170 : Math.max(240, Math.min((maxHeight ?? 580) - gaitH, W * 0.6));
  const strip = thumb ? 0 : 34; // the course strip along the bottom
  const tall = s?.body === "dog" ? 1.35 : 2.35; // metres of height shown
  const scale = (H - strip) / tall;

  useEffect(() => {
    const cv = scene.current;
    if (!cv || !s || !st?.points?.[focus]) return;
    const ctx = setup(cv, W, H);
    const groundAt = (x: number) => {
      const k = Math.min(Math.max((x - s.ground_from) / s.ground_step, 0), s.ground.length - 1.001);
      const i = Math.floor(k);
      return s.ground[i] + (s.ground[i + 1] - s.ground[i]) * (k - i);
    };
    // The camera glides after the selected walker; it jumps when the selection or the map changes
    const me = st.points[focus];
    const cx = (me[0][0] + me[1][0]) / 2, cy = groundAt(cx);
    const cam = camera.current;
    if (cam.who !== focus || cam.map !== s || Math.abs(cam.x - cx) > 3) Object.assign(cam, { x: cx, y: cy, who: focus, map: s });
    cam.x += (cx - cam.x) * 0.25;
    cam.y += (cy - cam.y) * 0.08;
    const floor = H - strip - scale * 0.32;
    const sx = (x: number) => W * 0.42 + (x - cam.x) * scale;
    const sy = (y: number) => floor - (y - cam.y) * scale;

    // Sky, ground, metre marks
    const sky = ctx.createLinearGradient(0, 0, 0, H);
    sky.addColorStop(0, "#12161d");
    sky.addColorStop(1, "#1b222c");
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, W, H);
    const x0 = cam.x - (W * 0.42) / scale, x1 = cam.x + (W * 0.58) / scale;
    ctx.beginPath();
    ctx.moveTo(0, H);
    for (let x = x0; x <= x1 + 0.05; x += 0.05) ctx.lineTo(sx(x), sy(groundAt(x)));
    ctx.lineTo(W, H);
    ctx.closePath();
    ctx.fillStyle = "#2a3329";
    ctx.fill();
    ctx.strokeStyle = "#6f8f5e";
    ctx.lineWidth = thumb ? 1.5 : 2.5;
    ctx.stroke();
    ctx.font = "11px system-ui";
    ctx.textAlign = "center";
    for (let m = Math.ceil(x0 - s.start); m <= x1 - s.start; m++) {
      if (m < 0 || m > s.course) continue;
      const x = sx(m + s.start), y = sy(groundAt(m + s.start));
      const big = m % 5 === 0;
      ctx.strokeStyle = withAlpha("#ffffff", big ? 0.4 : 0.15);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, y + 2);
      ctx.lineTo(x, y + (big ? 12 : 7));
      ctx.stroke();
      if (big && !thumb) {
        ctx.fillStyle = withAlpha("#ffffff", 0.45);
        ctx.fillText(`${m} m`, x, y + 24);
      }
    }
    for (const [at, colour] of [[0, "#ffffff"], [s.course, STATUS.good]] as [number, string][]) {
      const x = at + s.start;
      if (x < x0 - 1 || x > x1 + 1) continue;
      ctx.strokeStyle = withAlpha(colour, 0.55);
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 5]);
      ctx.beginPath();
      ctx.moveTo(sx(x), sy(groundAt(x)));
      ctx.lineTo(sx(x), sy(groundAt(x) + tall));
      ctx.stroke();
      ctx.setLineDash([]);
    }

    const visible = (i: number) => Math.abs(st.points[i][0][0] - cam.x) * scale < W;
    // Everyone else, behind: a stick figure each, or a full body in a race
    for (let i = 0; i < st.points.length; i++) {
      if (i === focus || !visible(i)) continue;
      const gone = st.done[i] && !st.finished[i];
      ctx.globalAlpha = race ? (gone ? 0.35 : 0.7) : gone ? 0.1 : tags?.elite?.[i] ? 0.55 : 0.28;
      drawBody(ctx, s, st.points[i], sx, sy, scale, colourOf(i), race && showMuscles ? st.acts?.[i] : undefined);
    }
    ctx.globalAlpha = st.done[focus] && !st.finished[focus] ? 0.6 : 1;
    drawBody(ctx, s, me, sx, sy, scale, colourOf(focus), showMuscles ? st.act : undefined, true);
    ctx.globalAlpha = 1;

    if (thumb) return;
    // How it's going
    const status = st.finished[focus] ? "finished" : st.out[focus] ?? `${fmt(st.speed[focus], 1)} m/s`;
    ctx.textAlign = "left";
    ctx.fillStyle = INK.primary;
    ctx.font = "600 20px system-ui";
    ctx.fillText(`${fmt(st.far[focus], 1)} m`, 14, 28);
    ctx.font = "12px system-ui";
    ctx.fillStyle = st.finished[focus] ? STATUS.good : st.out[focus] ? STATUS.serious : INK.secondary;
    ctx.fillText(status, 14, 46);

    // The course strip: the ground from start to finish, a dot for everyone
    const top = H - strip;
    const px = (far: number) => 14 + (Math.min(Math.max(far, 0), s.course) / s.course) * (W - 28);
    ctx.fillStyle = "rgba(8, 10, 12, 0.78)";
    ctx.fillRect(0, top, W, strip);
    ctx.strokeStyle = withAlpha("#ffffff", 0.25);
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let m = 0; m <= s.course; m += 0.25) ctx.lineTo(px(m), top + 23 - groundAt(m + s.start) * 14);
    ctx.stroke();
    ctx.fillStyle = STATUS.good;
    ctx.fillRect(px(s.course) - 1, top + 6, 2, 20);
    const dot = (i: number, r: number) => {
      ctx.globalAlpha = i === focus ? 1 : st.done[i] && !st.finished[i] ? 0.3 : 0.8;
      ctx.fillStyle = colourOf(i);
      ctx.beginPath();
      ctx.arc(px(st.far[i]), top + 17 - groundAt(Math.max(0, st.far[i]) + s.start) * 14, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.globalAlpha = 1;
    };
    for (let i = 0; i < st.far.length; i++) if (i !== focus) dot(i, 3);
    dot(focus, 5);
  });

  useEffect(() => {
    const cv = gait.current;
    if (!cv || !s || !st?.past_act || !showGait) return;
    const ctx = setup(cv, W, gaitH);
    const rows = s.feet.length + s.muscles.length;
    const cols = Math.round(s.history_seconds * info.world_desc.realtime_hz);
    const cw = (W - LABEL_W - 10) / cols;
    const from = cols - st.past_act.length; // newest at the right edge
    ctx.font = "10.5px system-ui";
    ctx.textBaseline = "middle";
    const row = (r: number) => r * ROW + (r >= s.feet.length ? 8 : 0);
    const label = (text: string, r: number) => {
      ctx.fillStyle = INK.secondary;
      ctx.textAlign = "right";
      ctx.fillText(text, LABEL_W - 8, row(r) + ROW / 2);
    };
    ctx.fillStyle = withAlpha("#ffffff", 0.04);
    for (let r = 0; r < rows; r++) ctx.fillRect(LABEL_W, row(r) + 1, cols * cw, ROW - 2);
    s.feet.forEach((name, f) => {
      label(name, f);
      ctx.fillStyle = "#c9d3e0";
      st.past_touch.forEach((t, k) => t[f] && ctx.fillRect(LABEL_W + (from + k) * cw, row(f) + 2, cw + 0.5, ROW - 4));
    });
    s.muscles.forEach((m, j) => {
      const r = s.feet.length + j;
      label(m.name, r);
      st.past_act.forEach((a, k) => {
        if (a[j] < 4) return;
        ctx.fillStyle = red(a[j] / 100);
        ctx.fillRect(LABEL_W + (from + k) * cw, row(r) + 1, cw + 0.5, ROW - 2);
      });
    });
    ctx.fillStyle = withAlpha("#ffffff", 0.45);
    ctx.textAlign = "left";
    ctx.fillText(`${fmt(s.history_seconds, 0)} s ago`, LABEL_W, gaitH - 9);
    ctx.textAlign = "right";
    ctx.fillText("now", W - 10, gaitH - 9);
  });

  const onClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!onSelect || !st) return;
    const r = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - r.left, py = e.clientY - r.top;
    let best = -1, bestD = 40;
    st.points.forEach((p, i) => {
      const inStrip = py > H - strip;
      const x = inStrip ? 14 + (Math.min(Math.max(st.far[i], 0), s.course) / s.course) * (W - 28)
        : W * 0.42 + ((p[0][0] + p[1][0]) / 2 - camera.current.x) * scale;
      const d = Math.abs(x - px) + (st.done[i] ? 6 : 0);
      if (d < bestD) { bestD = d; best = i; }
    });
    if (best >= 0) onSelect(best);
  };

  if (!s || !st) return <div ref={wrap} className="world-empty">Loading…</div>;
  const noun = info.world_desc.agent_noun;
  return (
    <div className="world" ref={wrap}>
      <canvas ref={scene} className="track-canvas" style={{ width: W, height: H, cursor: onSelect ? "pointer" : undefined }} onClick={onClick} />
      {showGait && <canvas ref={gait} style={{ width: W, height: gaitH }} role="img"
        aria-label="When each foot was on the ground and how hard each muscle pulled, over the last seconds" />}
      {!thumb && (
        <div className="world-legend">
          {race ? labels!.map((l, i) => <span key={i}><i style={{ background: colourOf(i) }} />{l}</span>) : <>
            <span><i style={{ background: SELECTED }} />selected {noun}{autoFocus ? " (following the leader)" : ""}</span>
            {tags?.elite && <span><i style={{ background: ELITE }} />elite: kept from the last generation</span>}
            {st.points.length > 1 && <span><i style={{ background: GHOST }} />the others</span>}
          </>}
          <span><i style={{ background: red(0) }} />relaxed <i style={{ background: red(1), marginLeft: 8 }} />pulling hard</span>
          <span className="muted">faded = out{onSelect && st.points.length > 1 ? ` · click a ${noun}, or a dot on the course, to inspect it` : ""}</span>
        </div>
      )}
    </div>
  );
}

function setup(cv: HTMLCanvasElement, w: number, h: number) {
  const dpr = window.devicePixelRatio || 1;
  cv.width = w * dpr;
  cv.height = h * dpr;
  const ctx = cv.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return ctx;
}

/** One body. With `act` (each muscle's activity, 0-1) it gets bones and muscles; without, a silhouette. */
function drawBody(ctx: CanvasRenderingContext2D, s: Spec, p: number[][], sx: (x: number) => number, sy: (y: number) => number,
  scale: number, colour: string, act?: number[], main = false) {
  const X = (i: number) => sx(p[i][0]);
  const Y = (i: number) => sy(p[i][1]);
  const alpha = ctx.globalAlpha;
  ctx.lineCap = ctx.lineJoin = "round";

  const bone = (b: number, w: number, c: string) => {
    const [i, j] = s.bones[b];
    ctx.strokeStyle = c;
    ctx.lineWidth = w * scale;
    ctx.beginPath();
    ctx.moveTo(X(i), Y(i));
    ctx.lineTo(X(j), Y(j));
    ctx.stroke();
  };
  // Metres: `along` from the trunk's far end, `up` to its left side
  const [a, b] = s.bones[0];
  const len = Math.hypot(p[b][0] - p[a][0], p[b][1] - p[a][1]);
  const ux = (p[b][0] - p[a][0]) / len, uy = (p[b][1] - p[a][1]) / len;
  const at = (q: number, along: number, up: number): [number, number] =>
    [sx(p[q][0] + ux * along - uy * up), sy(p[q][1] + uy * along + ux * up)];
  const line = (w: number, c: string, ...pts: [number, number][]) => {
    ctx.strokeStyle = c;
    ctx.lineWidth = w * scale;
    ctx.beginPath();
    pts.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.stroke();
  };
  const blob = (r: number, c: string, [x, y]: [number, number]) => {
    ctx.fillStyle = c;
    ctx.beginPath();
    ctx.arc(x, y, r * scale, 0, Math.PI * 2);
    ctx.fill();
  };
  const head = (c: string) => {
    if (s.body === "dog") {
      line(0.09, c, at(b, 0, 0.02), at(b, 0.15, 0.17)); // neck
      blob(0.075, c, at(b, 0.18, 0.2));
      line(0.055, c, at(b, 0.2, 0.19), at(b, 0.32, 0.15)); // snout
      line(0.035, c, at(b, 0.14, 0.24), at(b, 0.1, 0.32)); // ear
      line(0.03, c, at(a, -0.05, 0.03), at(a, -0.2, 0.12), at(a, -0.27, 0.24)); // tail
    } else {
      line(0.07, c, at(b, 0, 0), at(b, 0.16, -0.01));
      blob(0.115, c, at(b, 0.25, -0.02));
    }
  };

  if (!act) {
    s.bones.forEach((_, k) => bone(k, k ? 0.05 : 0.12, colour));
    head(colour);
    return;
  }

  // The far side's leg first, dimmed, then the trunk, then the near side's
  const side = (name: string) => (name.startsWith("right") ? 1 : 0);
  const half = (s.bones.length - 1) / 2; // the bones after the trunk: left side's, then right side's
  const limb = (far: boolean) => {
    ctx.globalAlpha = alpha * (far ? 0.5 : 1);
    for (let k = 1; k < s.bones.length; k++) if ((k > half) === far) bone(k, 0.075, withAlpha(colour, 0.35));
    for (let k = 1; k < s.bones.length; k++) if ((k > half) === far) {
      bone(k, 0.026, BONE);
      for (const q of s.bones[k]) blob(0.024, BONE, [X(q), Y(q)]);
    }
    s.muscles.forEach((m, k) => side(m.name) === (far ? 1 : 0) && muscle(m, act[k]));
    ctx.globalAlpha = alpha;
  };
  // A muscle: a spindle along its path that thickens and brightens as it pulls
  const muscle = (m: Muscle, pull: number) => {
    const pts = m.path.map(([k, along, off]) => {
      const [i, j] = s.bones[k];
      const dx = p[j][0] - p[i][0], dy = p[j][1] - p[i][1];
      const l = Math.hypot(dx, dy) || 1;
      return [sx(p[i][0] + dx * along - (dy / l) * off), sy(p[i][1] + dy * along + (dx / l) * off)];
    });
    const [q0, q1, q2] = pts;
    const w = (0.012 + 0.016 * m.strength) * (1 + 0.9 * pull) * scale;
    const N = 12;
    const left: number[][] = [], right: number[][] = [];
    for (let k = 0; k <= N; k++) {
      const t = k / N;
      // A curve that passes through the middle point
      const mx = 2 * q1[0] - (q0[0] + q2[0]) / 2, my = 2 * q1[1] - (q0[1] + q2[1]) / 2;
      const x = (1 - t) ** 2 * q0[0] + 2 * t * (1 - t) * mx + t * t * q2[0];
      const y = (1 - t) ** 2 * q0[1] + 2 * t * (1 - t) * my + t * t * q2[1];
      const tx = 2 * (1 - t) * (mx - q0[0]) + 2 * t * (q2[0] - mx), ty = 2 * (1 - t) * (my - q0[1]) + 2 * t * (q2[1] - my);
      const l = Math.hypot(tx, ty) || 1;
      const r = w * (0.18 + 0.82 * Math.sin(Math.PI * t) ** 1.3);
      left.push([x - (ty / l) * r, y + (tx / l) * r]);
      right.unshift([x + (ty / l) * r, y - (tx / l) * r]);
    }
    ctx.beginPath();
    [...left, ...right].forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.closePath();
    if (main && pull > 0.5) {
      ctx.shadowColor = withAlpha("#ff5448", (pull - 0.5) * 1.4);
      ctx.shadowBlur = 12;
    }
    ctx.fillStyle = red(pull);
    ctx.fill();
    ctx.shadowBlur = 0;
    ctx.strokeStyle = "rgba(0, 0, 0, 0.45)";
    ctx.lineWidth = 0.75;
    ctx.stroke();
  };

  limb(true);
  bone(0, s.body === "dog" ? 0.19 : 0.17, withAlpha(colour, 0.35));
  head(withAlpha(colour, 0.6));
  bone(0, 0.032, BONE);
  blob(0.03, BONE, [X(a), Y(a)]);
  blob(0.03, BONE, [X(b), Y(b)]);
  limb(false);
}
