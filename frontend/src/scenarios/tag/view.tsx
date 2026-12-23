// Tag from above: the arena with its crates and pillars, chasers (orange) and runners (blue).
// Around the selected player: the walls it feels, and a line to every player it can see right
// now. Lines stop at crates because its sight does, which is what hiding is about.

import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { fmt, INK, SERIES, STATUS, withAlpha } from "../../core/lib";
import { matchLabel } from "../../core/learners/selfplay";
import type { WorldViewProps } from "../../core/views";

type Spec = {
  width: number; height: number; radius: number; boxes: number[][]; pillars: number[][];
  side: number[]; sides: string[]; rays: number[]; sight: number; time_limit: number;
};
type State = {
  game: number; pos: number[][]; ang: number[]; done: boolean[]; caught: boolean[]; since_caught: number[]; tags: number[];
  t: number; ray: number[]; seen: number[]; trail: number[][][];
};

const COLOUR = [SERIES[1], SERIES[0]]; // chasers, runners
const YOU = "#ffffff";

export function TagView({ spec, state, brain, focus, autoFocus, onSelect, size, info, labels, maxHeight, show, human }: WorldViewProps) {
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

  const strip = thumb ? 0 : 30;
  const pad = 8;
  const scale = s ? Math.max(4, Math.min((width - 2 * pad) / s.width, ((maxHeight ?? 640) - strip - 2 * pad) / s.height)) : 1;
  const W = s ? s.width * scale + 2 * pad : 100;
  const H = s ? s.height * scale + 2 * pad + strip : 100;
  const you = human != null && s ? s.side.indexOf(human) : -1; // the person is their side's first player
  const X = (x: number) => pad + x * scale;
  const Y = (y: number) => strip + pad + (s.height - y) * scale;

  useEffect(() => {
    const cv = canvas.current;
    if (!cv || !s || !st?.pos) return;
    const dpr = window.devicePixelRatio || 1;
    cv.width = W * dpr;
    cv.height = H * dpr;
    const ctx = cv.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const circle = (x: number, y: number, r: number) => { ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); };

    // The floor
    ctx.fillStyle = "#1a2126";
    ctx.beginPath();
    ctx.roundRect(X(0), Y(s.height), s.width * scale, s.height * scale, 6);
    ctx.fill();
    ctx.strokeStyle = withAlpha("#ffffff", 0.035);
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = 2; x < s.width; x += 2) { ctx.moveTo(X(x), Y(0)); ctx.lineTo(X(x), Y(s.height)); }
    for (let y = 2; y < s.height; y += 2) { ctx.moveTo(X(0), Y(y)); ctx.lineTo(X(s.width), Y(y)); }
    ctx.stroke();

    if (show?.trails !== false) {
      st.pos.forEach((p, i) => {
        if (st.done[i]) return;
        ctx.strokeStyle = COLOUR[s.side[i]];
        ctx.lineWidth = Math.max(1, scale * 0.16);
        ctx.lineCap = "round";
        for (let k = 1; k <= st.trail.length; k++) {
          const a = st.trail[k - 1][i], b = st.trail[k]?.[i] ?? p;
          ctx.globalAlpha = 0.4 * (k / st.trail.length);
          ctx.beginPath();
          ctx.moveTo(X(a[0]), Y(a[1]));
          ctx.lineTo(X(b[0]), Y(b[1]));
          ctx.stroke();
        }
      });
      ctx.globalAlpha = 1;
    }

    // What the selected player senses
    const me = st.pos[focus];
    if (show?.senses !== false && !thumb && me && !st.done[focus]) {
      s.rays.forEach((deg, k) => {
        const a = st.ang[focus] + (deg * Math.PI) / 180;
        const near = 1 - st.ray[k] / 8;
        const x = X(me[0] + Math.cos(a) * st.ray[k]), y = Y(me[1] + Math.sin(a) * st.ray[k]);
        ctx.strokeStyle = withAlpha("#ffffff", 0.08 + 0.25 * near);
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(X(me[0]), Y(me[1]));
        ctx.lineTo(x, y);
        ctx.stroke();
        if (near > 0.01) {
          ctx.fillStyle = withAlpha("#ffffff", 0.35 + 0.5 * near);
          circle(x, y, 2);
          ctx.fill();
        }
      });
      for (const j of st.seen) {
        ctx.strokeStyle = withAlpha(COLOUR[s.side[j]], 0.75);
        ctx.lineWidth = 1.5;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(X(me[0]), Y(me[1]));
        ctx.lineTo(X(st.pos[j][0]), Y(st.pos[j][1]));
        ctx.stroke();
      }
      ctx.setLineDash([]);
    }

    // Crates and pillars
    for (const [x, y, hx, hy] of s.boxes) {
      const bx = X(x - hx), by = Y(y + hy), w = 2 * hx * scale, h = 2 * hy * scale;
      ctx.fillStyle = "#5a4a36";
      ctx.beginPath();
      ctx.roundRect(bx, by, w, h, 3);
      ctx.fill();
      ctx.strokeStyle = "#8a7253";
      ctx.lineWidth = Math.max(1, scale * 0.12);
      ctx.stroke();
      ctx.lineWidth = Math.max(0.5, scale * 0.06);
      ctx.beginPath();
      ctx.moveTo(bx + 3, by + 3);
      ctx.lineTo(bx + w - 3, by + h - 3);
      ctx.moveTo(bx + w - 3, by + 3);
      ctx.lineTo(bx + 3, by + h - 3);
      ctx.stroke();
    }
    for (const [x, y, r] of s.pillars) {
      ctx.fillStyle = "#4b545c";
      circle(X(x), Y(y), r * scale);
      ctx.fill();
      ctx.strokeStyle = "#76828c";
      ctx.lineWidth = Math.max(1, scale * 0.12);
      ctx.stroke();
      ctx.fillStyle = "#5d6871";
      circle(X(x), Y(y), r * scale * 0.55);
      ctx.fill();
    }
    ctx.strokeStyle = "#76828c";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.roundRect(X(0), Y(s.height), s.width * scale, s.height * scale, 6);
    ctx.stroke();

    // Players: caught ones stay as a faint cross where it happened
    const r = s.radius * scale;
    st.pos.forEach((p, i) => {
      const x = X(p[0]), y = Y(p[1]);
      if (st.caught[i]) {
        const age = st.since_caught[i];
        if (age < 0.7) { // a ring spreading out from the catch
          ctx.strokeStyle = withAlpha(COLOUR[0], 1 - age / 0.7);
          ctx.lineWidth = 2;
          circle(x, y, r * (1 + age * 4));
          ctx.stroke();
        }
        ctx.strokeStyle = withAlpha(COLOUR[1], 0.5);
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(x - r * 0.6, y - r * 0.6);
        ctx.lineTo(x + r * 0.6, y + r * 0.6);
        ctx.moveTo(x + r * 0.6, y - r * 0.6);
        ctx.lineTo(x - r * 0.6, y + r * 0.6);
        ctx.stroke();
        return;
      }
      if (i === focus && !thumb) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.5;
        circle(x, y, r * 1.55);
        ctx.stroke();
      }
      const a = -st.ang[i];
      ctx.save();
      ctx.translate(x, y);
      ctx.rotate(a);
      ctx.fillStyle = i === you ? YOU : COLOUR[s.side[i]];
      ctx.beginPath(); // a drop shape: the point is where it's heading
      ctx.moveTo(r * 1.45, 0);
      ctx.quadraticCurveTo(r * 0.7, r * 0.95, 0, r);
      ctx.arc(0, 0, r, Math.PI / 2, -Math.PI / 2);
      ctx.quadraticCurveTo(r * 0.7, -r * 0.95, r * 1.45, 0);
      ctx.fill();
      ctx.fillStyle = "#11151a";
      for (const e of [-1, 1]) { circle(r * 0.5, e * r * 0.38, r * 0.17); ctx.fill(); }
      ctx.restore();
    });

    if (thumb) return;
    // Time left, and how the runners are doing
    const left = Math.max(0, s.time_limit - st.t);
    const runners = s.side.map((k, i) => (k === 1 ? i : -1)).filter((i) => i >= 0);
    const free = runners.filter((i) => !st.caught[i]).length;
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    ctx.font = "600 13px system-ui";
    ctx.fillStyle = free ? INK.primary : STATUS.serious;
    ctx.fillText(free ? `${free} of ${runners.length} runners free` : "all runners caught", pad, strip / 2);
    ctx.textAlign = "right";
    ctx.fillStyle = INK.secondary;
    ctx.font = "13px system-ui";
    ctx.fillText(`${fmt(left, 1)} s left`, W - pad, strip / 2);
    ctx.fillStyle = "#2a3238";
    ctx.fillRect(pad, strip - 3, W - 2 * pad, 3);
    ctx.fillStyle = withAlpha("#ffffff", 0.55);
    ctx.fillRect(pad, strip - 3, (W - 2 * pad) * (left / s.time_limit), 3);
  });

  const onClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!onSelect || !st) return;
    const box = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - box.left, py = e.clientY - box.top;
    let best = -1, bestD = 30;
    st.pos.forEach((p, i) => {
      const d = Math.hypot(X(p[0]) - px, Y(p[1]) - py) + (st.done[i] ? 8 : 0);
      if (d < bestD) { bestD = d; best = i; }
    });
    if (best >= 0) onSelect(best);
  };

  if (!s || !st) return <div ref={wrap} className="world-empty">Loading…</div>;
  const match = brain?.matches?.[st.game]; // null: both sides as they are today
  return (
    <div className="world" ref={wrap}>
      <canvas ref={canvas} style={{ width: W, height: H, cursor: onSelect ? "pointer" : undefined }} onClick={onClick}
        role="img" aria-label={`Tag arena: ${s.sides[0]}s and ${s.sides[1]}s among crates and pillars`} />
      {!thumb && (<>
        {match !== undefined && <p className="small muted">In this game: {matchLabel(s.sides, match)}.</p>}
        <div className="world-legend">
          {you >= 0 && <span><i style={{ background: YOU }} />you</span>}
          {s.sides.map((n, k) => <span key={n}><i style={{ background: COLOUR[k] }} />{n}{labels?.[k] ? `: ${labels[k]}` : "s"}</span>)}
          <span className="muted">ringed = selected{autoFocus ? " automatically" : ""} · dashed = who it sees · × = caught
            {onSelect ? ` · click a ${info.world_desc.agent_noun} to inspect it` : ""}</span>
        </div>
      </>)}
    </div>
  );
}
