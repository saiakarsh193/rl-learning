// The maze with every explorer in it, plus layers from a Q-learner's table:
//   Q-values  each cell split into 4 triangles, one per move, colored by Q(s,a)
//   Value     each cell colored by its best Q-value, V(s) = max_a Q(s,a)
//             (Q and Value color only cells that have been visited: an untouched
//             cell still holds its starting guess, which says nothing yet)
//   Visits    how often the explorers have been in each cell
//   Policy    arrow for the best-known move from each cell
//   Trail     the selected explorer's path this episode

import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { fmt, INK, seqBlue, seqOrange, STATUS, withAlpha } from "../../core/lib";
import { Segmented, Toggle } from "../../core/controls";
import type { WorldViewProps } from "../../core/views";

type Overlay = "q" | "value" | "visits" | "none";
type Spec = { rows: number; cols: number; walls: string[]; start: number[]; goal: number[]; arrows: string[] };
type State = { agents: number[][]; done: boolean[]; reached: boolean[]; trail: number[][]; t: number };

const SELECTED = "#338ced";
const OTHER = "#a3a3a3";
// Triangle corners per action: up, right, down, left (cell-relative, 0..1).
const TRI: [number, number][][] = [
  [[0, 0], [1, 0], [0.5, 0.5]],
  [[1, 0], [1, 1], [0.5, 0.5]],
  [[1, 1], [0, 1], [0.5, 0.5]],
  [[0, 1], [0, 0], [0.5, 0.5]],
];
const DIRS: [number, number][] = [[0, -1], [1, 0], [0, 1], [-1, 0]];

export function MazeView(props: WorldViewProps) {
  const tabular = props.size !== "thumb" && props.brain?.kind === "tabular_q";
  const [overlay, setOverlay] = useState<Overlay>(tabular ? "value" : "none");
  const [policy, setPolicy] = useState(true);
  const [trail, setTrail] = useState(true);
  if (props.size === "thumb") return <MazeCanvas {...props} overlay="none" showPolicy={false} showTrail maxHeight={170} />;
  const opts: [Overlay, string][] = [["q", "Q-values"], ["value", "Value"], ["visits", "Visits"], ["none", "None"]];
  return (
    <div className="world">
      <div className="layer-bar">
        {tabular && (
          <Segmented size="sm" label="Layer" value={overlay} onChange={setOverlay}
            options={opts.map(([k, label]) => ({ value: k, label }))} />
        )}
        {tabular && <Toggle checked={policy} onChange={setPolicy} label="Policy arrows" />}
        <Toggle checked={trail} onChange={setTrail} label="Trail" />
      </div>
      <MazeCanvas {...props} overlay={tabular ? overlay : "none"} showPolicy={tabular && policy} showTrail={trail} maxHeight={props.maxHeight ?? 560} />
      <div className="world-legend">
        <span><i style={{ background: SELECTED }} />selected {props.info.world_desc.agent_noun}{props.autoFocus ? " (following the leader)" : ""}</span>
        {props.state?.agents?.length > 1 && <span><i style={{ background: OTHER }} />others</span>}
        {tabular && overlay !== "none" && (
          <span className="muted">
            {overlay === "visits" ? "dark = rarely visited · bright = often" : "dark = low value · bright = high · blank = not visited yet · hover a cell for numbers"}
          </span>
        )}
      </div>
    </div>
  );
}

type CanvasProps = WorldViewProps & { overlay: Overlay; showPolicy: boolean; showTrail: boolean; maxHeight: number };

function MazeCanvas({ info, spec, state, brain, focus, onSelect, overlay, showPolicy, showTrail, maxHeight, size }: CanvasProps) {
  const s = spec as Spec;
  const st = state as State;
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [width, setWidth] = useState(400);
  const [hover, setHover] = useState<[number, number] | null>(null);

  useLayoutEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(el.clientWidth));
    ro.observe(el);
    setWidth(el.clientWidth);
    return () => ro.disconnect();
  }, []);

  const rows = s?.rows ?? 1;
  const cols = s?.cols ?? 1;
  const cell = Math.max(6, Math.floor(Math.min(width / cols, maxHeight / rows)));
  const W = cell * cols;
  const H = cell * rows;
  const q: number[][] | null = overlay !== "none" && brain?.q ? brain.q : null;
  const visits: number[] | null = brain?.visits ?? null;
  const isWall = (r: number, c: number) => s.walls[r][c] === "#";

  useEffect(() => {
    const cv = canvas.current;
    if (!cv || !s || !st) return;
    const dpr = window.devicePixelRatio || 1;
    cv.width = W * dpr;
    cv.height = H * dpr;
    const ctx = cv.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    // Color scales over open cells. The low end is the 10th percentile so a
    // few very negative cells don't flatten every other value.
    const qs: number[] = [];
    const vs: number[] = [];
    let nmax = 0;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        if (isWall(r, c)) continue;
        const k = r * cols + c;
        if (brain?.q && (!visits || visits[k] > 0)) {
          qs.push(...brain.q[k]);
          vs.push(Math.max(...brain.q[k]));
        }
        if (visits) nmax = Math.max(nmax, visits[k]);
      }
    }
    const range = (xs: number[]): [number, number] => {
      if (!xs.length) return [0, 1];
      const srt = [...xs].sort((a, b) => a - b);
      return [srt[Math.floor(0.1 * (srt.length - 1))], srt[srt.length - 1]];
    };
    const [qmin, qmax] = range(qs);
    const [vmin, vmax] = range(vs);
    const nq = (v: number) => (qmax > qmin ? (v - qmin) / (qmax - qmin) : 0.5);
    const nv = (v: number) => (vmax > vmin ? (v - vmin) / (vmax - vmin) : 0.5);
    const inkOn = (t: number) => (t > 0.62 ? "#0b0b0b" : INK.primary);

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const x = c * cell;
        const y = r * cell;
        const k = r * cols + c;
        if (isWall(r, c)) {
          ctx.fillStyle = "#3a3a3a";
          ctx.fillRect(x, y, cell, cell);
          continue;
        }
        ctx.fillStyle = "#1c1c1c";
        ctx.fillRect(x, y, cell, cell);
        const seen = !visits || visits[k] > 0;
        if (q && overlay === "q" && seen) {
          for (let a = 0; a < 4; a++) {
            ctx.beginPath();
            TRI[a].forEach(([px, py], i) => (i ? ctx.lineTo(x + px * cell, y + py * cell) : ctx.moveTo(x + px * cell, y + py * cell)));
            ctx.closePath();
            ctx.fillStyle = seqBlue(nq(q[k][a]));
            ctx.fill();
            ctx.strokeStyle = INK.surface;
            ctx.lineWidth = 0.75;
            ctx.stroke();
          }
        } else if (q && overlay === "value" && seen) {
          const v = Math.max(...q[k]);
          ctx.fillStyle = seqBlue(nv(v));
          ctx.fillRect(x + 0.5, y + 0.5, cell - 1, cell - 1);
          if (cell >= 34) {
            // In the corner when arrows take the middle
            ctx.fillStyle = inkOn(nv(v));
            ctx.font = `${Math.round(cell / (showPolicy ? 4.4 : 3.6))}px system-ui, sans-serif`;
            ctx.textAlign = showPolicy ? "left" : "center";
            ctx.textBaseline = showPolicy ? "top" : "middle";
            ctx.fillText(fmt(v, 0), showPolicy ? x + 3 : x + cell / 2, showPolicy ? y + 2 : y + cell / 2);
          }
        } else if (overlay === "visits" && visits) {
          ctx.fillStyle = seqOrange(nmax ? Math.log1p(visits[k]) / Math.log1p(nmax) : 0);
          ctx.fillRect(x + 0.5, y + 0.5, cell - 1, cell - 1);
        }

        // Best-known move, where it has been
        if (showPolicy && brain?.q && visits && visits[k] > 0) {
          const qq: number[] = brain.q[k];
          const best = Math.max(...qq);
          const a = qq.indexOf(best);
          if (Math.min(...qq) !== best) {
            // Light arrow on dark cells, dark arrow on bright ones
            const bright = q !== null && overlay !== "visits" && nv(best) > 0.62;
            const ink = bright ? "#0b0b0b" : INK.primary;
            const halo = bright ? "rgba(255,255,255,0.55)" : "rgba(11,11,11,0.7)";
            const [dx, dy] = DIRS[a];
            const cx = x + cell / 2;
            const cy = y + cell / 2;
            const Lh = cell * 0.28;
            ctx.strokeStyle = halo;
            ctx.lineWidth = 3.5;
            ctx.lineCap = "round";
            ctx.beginPath();
            ctx.moveTo(cx - dx * Lh * 0.6, cy - dy * Lh * 0.6);
            ctx.lineTo(cx + dx * Lh, cy + dy * Lh);
            ctx.stroke();
            ctx.strokeStyle = ink;
            ctx.lineWidth = 1.5;
            ctx.stroke();
            const hs = Math.max(2.5, cell * 0.1);
            const tx = cx + dx * Lh;
            const ty = cy + dy * Lh;
            ctx.beginPath();
            ctx.moveTo(tx + dx * hs, ty + dy * hs);
            ctx.lineTo(tx - dy * hs, ty + dx * hs);
            ctx.lineTo(tx + dy * hs, ty - dx * hs);
            ctx.closePath();
            ctx.fillStyle = ink;
            ctx.fill();
          }
        }
      }
    }

    // Start and exit
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = INK.secondary;
    ctx.lineWidth = 1.5;
    ctx.strokeRect(s.start[1] * cell + 2, s.start[0] * cell + 2, cell - 4, cell - 4);
    ctx.setLineDash([]);
    ctx.strokeStyle = STATUS.good;
    ctx.lineWidth = 2;
    ctx.strokeRect(s.goal[1] * cell + 2, s.goal[0] * cell + 2, cell - 4, cell - 4);
    if (cell >= 18) {
      ctx.fillStyle = INK.primary;
      ctx.font = `600 ${Math.round(cell / 2.6)}px system-ui, sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("EXIT", s.goal[1] * cell + cell / 2, s.goal[0] * cell + cell / 2, cell - 4);
    }

    // Trail of the selected explorer
    if (showTrail && st.trail?.length > 1) {
      ctx.strokeStyle = withAlpha(SELECTED, 0.8);
      ctx.lineWidth = Math.max(2, cell * 0.12);
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.beginPath();
      st.trail.forEach(([r, c], i) => {
        const X = c * cell + cell / 2;
        const Y = r * cell + cell / 2;
        if (i) ctx.lineTo(X, Y);
        else ctx.moveTo(X, Y);
      });
      ctx.stroke();
    }

    // Explorers. Several can share a cell: fan them out a little.
    const count = new Map<number, number>();
    const order = st.agents.map((_, i) => i).filter((i) => i !== focus);
    if (focus < st.agents.length) order.push(focus);
    for (const i of order) {
      const [r, c] = st.agents[i];
      const key = r * cols + c;
      const k = count.get(key) ?? 0;
      count.set(key, k + 1);
      const off = i === focus ? 0 : ((k % 4) - 1.5) * cell * 0.12;
      const X = c * cell + cell / 2 + off;
      const Y = r * cell + cell / 2 + off;
      const sel = i === focus;
      ctx.globalAlpha = st.done[i] && !st.reached[i] ? 0.35 : 1;
      ctx.fillStyle = sel ? SELECTED : OTHER;
      ctx.strokeStyle = st.reached[i] ? STATUS.good : INK.surface;
      ctx.lineWidth = st.reached[i] ? 2.5 : 1.5;
      ctx.beginPath();
      ctx.arc(X, Y, Math.max(3, cell * (sel ? 0.3 : 0.22)), 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.globalAlpha = 1;
    }

    if (hover) {
      ctx.strokeStyle = INK.primary;
      ctx.lineWidth = 2;
      ctx.strokeRect(hover[1] * cell + 1, hover[0] * cell + 1, cell - 2, cell - 2);
    }
  }, [s, st, brain, focus, overlay, showPolicy, showTrail, cell, W, H, hover]);

  if (!s || !st) return <div ref={wrap} className="world-empty">Loading maze…</div>;

  const cellAt = (e: React.MouseEvent<HTMLCanvasElement>): [number, number] | null => {
    const rect = e.currentTarget.getBoundingClientRect();
    const c = Math.floor((e.clientX - rect.left) / cell);
    const r = Math.floor((e.clientY - rect.top) / cell);
    return r >= 0 && r < rows && c >= 0 && c < cols ? [r, c] : null;
  };
  const onClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const at = cellAt(e);
    if (!at || !onSelect) return;
    const i = st.agents.findIndex(([r, c]) => r === at[0] && c === at[1]);
    if (i >= 0) onSelect(i);
  };

  let tip: React.ReactNode = null;
  if (hover && size !== "thumb" && !isWall(hover[0], hover[1])) {
    const [r, c] = hover;
    const k = r * cols + c;
    const qq: number[] | undefined = brain?.q?.[k];
    const best = qq ? Math.max(...qq) : null;
    tip = (
      <div className="tooltip grid-tip" style={{ left: Math.min((c + 1) * cell + 8, Math.max(0, W - 190)), top: Math.max(0, r * cell - 4) }}>
        <div className="tooltip-title">state {k} · row {r}, col {c}</div>
        {qq ? (
          <>
            {qq.map((v, a) => (
              <div key={a} className="tooltip-row">
                <span className="arrow">{s.arrows[a]}</span>
                <span>Q(s, {info.action_labels[a]})</span>
                <b className={v === best ? "best" : ""}>{fmt(v, 2)}</b>
              </div>
            ))}
            <div className="tooltip-row"><span>updates from here</span><b>{visits?.[k] ?? 0}</b></div>
          </>
        ) : (
          <div className="tooltip-row muted"><span>This learner keeps no table.</span></div>
        )}
      </div>
    );
  }

  return (
    <div className="grid-wrap" ref={wrap}>
      <div className="grid-canvas" style={{ width: W, height: H }}>
        <canvas ref={canvas} style={{ width: W, height: H }} onClick={onClick}
          onMouseMove={(e) => size !== "thumb" && setHover(cellAt(e))} onMouseLeave={() => setHover(null)} />
        {tip}
      </div>
    </div>
  );
}
