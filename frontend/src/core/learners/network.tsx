// Brains made of a small neural network, drawn live:
//   NetworkBrain   neuroevolution: one agent's network (with the weights mutation
//                  changed marked), where it came from, last generation's scores
//                  (who was kept, who bred), trends, how the next one is bred
//   PPOBrain       PPO: the one shared policy network, the spread it samples
//                  actions from, the critic's guess, and how its updates go
// In the drawing, nodes are colored by activation (blue positive, orange
// negative, grey ~0); edges show "signal" (weight × the activation feeding it,
// what flows right now) or the weights themselves.

import { useState } from "react";
import { fmt } from "../lib";
import { Segmented } from "../controls";
import type { ProjectInfo } from "../api";
import type { BrainProps } from "../views";

const POS = "#338ced";
const NEG = "#e76624";
const MUT = "#c77dff"; // weights mutation changed
const GOLD = "#e8b730"; // elites, as on the track

function nodeFill(v: number): string {
  const t = Math.min(1, Math.abs(v));
  const [r, g, b] = v >= 0 ? [51, 140, 237] : [231, 102, 36];
  const base = 44;
  const mix = (c: number) => Math.round(base + (c - base) * t);
  return `rgb(${mix(r)},${mix(g)},${mix(b)})`;
}

type Brain = {
  input: number[]; hidden: number[]; output: number[];
  w1: number[][]; b1: number[]; w2: number[][]; b2: number[];
  agent: { id: number; origin: string; born?: number; parents?: number[]; prev_rank?: number | null; score?: number;
    parent_score?: number | null };
  generation: number; population: number; elites: number; pool: number; crossover: boolean;
  mutation_rate: number; mutation_size: number; weights: number;
  mutated: Marks & { count: number };
  last: { scores: number[]; origin: string[]; ids: number[] };
  history: { generation: number; best: number; mean: number; median: number; diversity: number;
    beat_parent: number | null; child_mean: number | null; elite_mean: number | null }[];
};

type Marks = { w1: boolean[][]; b1: boolean[]; w2: boolean[][]; b2: boolean[] };

export function NetworkBrain({ info, snap }: BrainProps) {
  const b = snap.brain as Brain;
  if (!b?.w1) return <div className="brain muted">Waiting for the first frame…</div>;
  const noun = info.world_desc.agent_noun;
  const a = b.agent;

  return (
    <div className="brain">
      <section>
        <h4>
          Neural network
          <span className="muted"> · {a.origin === "champion" ? "the champion" : `${noun} #${a.id}`}</span>
        </h4>
        <NetworkDiagram info={info} net={b} marks={b.mutated?.count ? b.mutated : undefined}
          weightsNote={`The weights themselves: this ${noun}'s genome, ${b.weights} numbers. Blue positive, orange negative, thicker = bigger.`} />
        {b.mutated?.count > 0 && (
          <p className="small"><span className="swatch" style={{ background: MUT }} /> {b.mutated.count} of its {b.weights} weights
            were <b>mutated</b> at birth (purple dashes; a ring on a neuron means its bias). Everything else it inherited.</p>
        )}
      </section>

      <ControlsNow info={info} input={b.input} wants={b.output} />

      <section>
        <h4>Where it came from</h4>
        <p>
          {a.origin === "champion" && <>The best {noun} of generation {b.generation}{a.score !== undefined ? ` (score ${fmt(a.score, 2)})` : ""}. This is the network Test mode uses.</>}
          {a.origin === "random" && <>Generation 0: its weights are random. Nothing has been selected yet.</>}
          {a.origin === "elite" && <>An elite: it ranked #{a.prev_rank} last generation, so it was copied in unchanged.</>}
          {a.origin === "child" && (
            <>Born in generation {a.born}, a child of {a.parents?.length === 2 ? <>#{a.parents[0]} and #{a.parents[1]}</> : <>#{a.parents?.[0]}</>}
              {": "}{a.parents?.length === 2 ? "each weight taken from one parent or the other, then" : "a copy of its parent,"} mutated.
              {a.parent_score != null && <> Its better parent scored <b>{fmt(a.parent_score, 2)}</b>: can it beat that?</>}</>
          )}
        </p>
      </section>

      {b.last?.scores?.length > 0 && (
        <section>
          <h4>Generation {b.generation - 1}, ranked <span className="muted">· where generation {b.generation} came from</span></h4>
          <Ranking last={b.last} elites={b.elites} pool={b.pool}
            mark={a.origin === "child" ? (a.parents ?? []) : a.origin === "elite" ? [a.id] : []}
            markLabel={a.origin === "child" ? "its parents" : a.origin === "elite" ? "itself" : ""} />
        </section>
      )}

      {b.history?.length > 1 && (
        <section>
          <h4>Over the generations</h4>
          <div className="sparks">
            <Spark label="average ÷ best" note="how close the population is to its best: mutation keeps it well below 1"
              values={b.history.map((h) => (h.best > 0 ? h.mean / h.best : 0))} format={(v) => fmt(v, 2)} min={0} max={1} />
            <Spark label="children beating a parent" note="share of children that scored more than their better parent"
              values={b.history.map((h) => (h.beat_parent ?? 0) * 100)} format={(v) => `${fmt(v, 0)}%`} min={0} />
            <Spark label="genome diversity" note="how different the networks are from each other (spread of each weight)"
              values={b.history.map((h) => h.diversity)} format={(v) => fmt(v, 2)} min={0} />
          </div>
          <p className="muted small">
            Selection pulls everyone towards the best, mutation pushes them apart. Diversity falling means the population
            is converging on one design; few children beating a parent means it's near what small mutations can improve.
          </p>
        </section>
      )}

      {a.origin !== "champion" && (<section>
        <h4>How generation {b.generation + 1} will be bred</h4>
        <ol className="steps">
          <li>All {b.population} {noun}s run every training map. An agent's score is its total over the maps.</li>
          <li><b>Elites:</b> the top {b.elites} are copied unchanged.</li>
          <li><b>Parents:</b> only the top {b.pool} may have children.</li>
          <li>{b.population - b.elites} children: {b.crossover ? <><b>crossover</b> mixes two parents' weights, then </> : "a copy of one parent, then "}
            <b>mutation</b> adds noise (size {fmt(b.mutation_size, 2)}) to {Math.round(b.mutation_rate * 100)}% of its {b.weights} weights.</li>
        </ol>
      </section>)}
    </div>
  );
}

/** A pedal: pressed by however far its output is above 0; at or below 0 the foot is off. */
function Pedal({ label, value, color, target }: { label: string; value: number; color: string; target?: number }) {
  const pressed = Math.max(0, value);
  const want = target === undefined ? undefined : Math.min(1, Math.max(0, target));
  return (
    <div className="gauge">
      <span className="gauge-label">{label}</span>
      <span className="gauge-end">off</span>
      <div className="gauge-track">
        <div className="gauge-fill" style={{ left: 0, width: `${pressed * 100}%`, background: color }} />
        {want !== undefined && <div className="gauge-target" style={{ left: `${want * 100}%` }} />}
      </div>
      <span className="gauge-end">full</span>
      <b className={pressed ? "" : "muted"}>{pressed ? `${Math.round(pressed * 100)}%` : "off"}</b>
    </div>
  );
}

// invert: +1 means "left" for steering (turning counter-clockwise), so draw it on the left.
function Gauge({ label, value, left, right, invert = false, target }: {
  label: string; value: number; left: string; right: string; invert?: boolean; target?: number;
}) {
  const pos = (v: number) => (((invert ? -v : v) + 1) / 2) * 100;
  const pct = pos(value);
  return (
    <div className="gauge">
      <span className="gauge-label">{label}</span>
      <span className="gauge-end">{left}</span>
      <div className="gauge-track">
        <div className="gauge-mid" />
        <div className="gauge-fill" style={{
          left: `${Math.min(50, pct)}%`, width: `${Math.abs(pct - 50)}%`,
          background: value >= 0 ? POS : NEG,
        }} />
        {target !== undefined && <div className="gauge-target" style={{ left: `${pos(Math.min(1, Math.max(-1, target)))}%` }} />}
      </div>
      <span className="gauge-end">{right}</span>
      <b>{fmt(value, 2)}</b>
    </div>
  );
}

type Net = { input: number[]; hidden: number[]; output: number[]; w1: number[][]; w2: number[][] };

/** A one-hidden-layer network, live: inputs left, hidden middle, outputs right. */
function NetworkDiagram({ info, net, weightsNote, doesLabel = "does", marks }: {
  info: ProjectInfo; net: Net; weightsNote: string; doesLabel?: string; marks?: Marks;
}) {
  const [mode, setMode] = useState<"signal" | "weights">("signal");
  const [hover, setHover] = useState<{ col: 0 | 1 | 2; i: number } | null>(null);
  const b = net;
  const nIn = b.input.length;
  const nH = b.hidden.length;
  const nOut = b.output.length;
  // Inputs in blocks (sensors, car, controls...) with a gap and a label between them
  const groups: [string, number][] = info.obs_groups?.length &&
    info.obs_groups.reduce((t, g) => t + g[1], 0) === nIn ? info.obs_groups : [["", nIn]];
  const GAP = groups.length > 1 ? 14 : 0;
  const rowH = Math.max(16, Math.min(28, 380 / Math.max(nIn, nH, nOut)));
  const r = Math.min(9.5, rowH * 0.44);
  const inSpan = nIn * rowH + (groups.length - 1) * GAP;
  const H = Math.max(inSpan, nH * rowH, 160) + 24;
  const W = 380;
  const xs = [104, 214, 300];
  const top = 20;
  const yIn: number[] = [];
  const groupTop: number[] = [];
  {
    let y = top + (H - top - inSpan) / 2 + rowH / 2;
    for (const [, n] of groups) {
      groupTop.push(y - rowH / 2);
      for (let k = 0; k < n; k++) { yIn.push(y); y += rowH; }
      y += GAP;
    }
  }
  // Smaller layers spread out (up to 64 px apart) so their bigger nodes never touch
  const ys = (n: number) => {
    const gap = Math.max(rowH, Math.min(64, (H - top - 30) / Math.max(1, n - 1)));
    return Array.from({ length: n }, (_, i) => top + (H - top) / 2 + (i - (n - 1) / 2) * gap);
  };
  const yH = ys(nH);
  const yOut = ys(nOut);

  // Edge strengths, normalised per layer so both layers stay readable.
  const e1 = b.w1.map((row, i) => row.map((w) => (mode === "signal" ? w * b.input[i] : w)));
  const e2 = b.w2.map((row, j) => row.map((w) => (mode === "signal" ? w * b.hidden[j] : w)));
  const max1 = Math.max(1e-6, ...e1.flat().map(Math.abs));
  const max2 = Math.max(1e-6, ...e2.flat().map(Math.abs));
  // Hovering a node shows only its own lines
  const lit = (a: [0 | 1 | 2, number], z: [0 | 1 | 2, number]) =>
    !hover || (hover.col === a[0] && hover.i === a[1]) || (hover.col === z[0] && hover.i === z[1]);
  const edge = (v: number, max: number, x1: number, y1: number, x2: number, y2: number, key: string, on: boolean) => {
    const t = Math.abs(v) / max;
    if (t < 0.06 && !(hover && on)) return null; // the faintest lines are noise: leave them out
    return (
      <line key={key} x1={x1} y1={y1} x2={x2} y2={y2} stroke={v >= 0 ? POS : NEG}
        strokeWidth={0.5 + 3 * t} strokeOpacity={on ? 0.1 + 0.8 * t : 0.03} />
    );
  };
  const hoverable = (col: 0 | 1 | 2, i: number) => ({
    onMouseEnter: () => setHover({ col, i }), onMouseLeave: () => setHover(null), style: { cursor: "default" },
  });

  return (
    <>
      <Segmented size="sm" label="Show" value={mode} onChange={setMode} options={[
        { value: "signal", label: "Signal now" }, { value: "weights", label: "Weights" },
      ]} />
      <svg width="100%" viewBox={`0 0 ${W} ${H}`} className="net" role="img" aria-label="Neural network">
        {groups.length > 1 && groups.map(([name, n], g) => (
          <g key={`grp${g}`} className="net-group">
            <rect x={4} y={groupTop[g] - 1} width={xs[0] + r + 6} height={n * rowH + 2} rx={6} />
            <text x={8} y={groupTop[g] + 9} className="net-group-label">{name}</text>
          </g>
        ))}
        {e1.map((row, i) => row.map((v, j) => edge(v, max1, xs[0], yIn[i], xs[1], yH[j], `a${i}-${j}`, lit([0, i], [1, j]))))}
        {e2.map((row, j) => row.map((v, k) => edge(v, max2, xs[1], yH[j], xs[2], yOut[k], `b${j}-${k}`, lit([1, j], [2, k]))))}
        {marks && (
          <g className="net-marks">
            {marks.w1.map((row, i) => row.map((m, j) => m && (
              <line key={`m${i}-${j}`} x1={xs[0]} y1={yIn[i]} x2={xs[1]} y2={yH[j]} stroke={MUT} strokeWidth={1.6} strokeDasharray="4 3" />)))}
            {marks.w2.map((row, j) => row.map((m, k) => m && (
              <line key={`n${j}-${k}`} x1={xs[1]} y1={yH[j]} x2={xs[2]} y2={yOut[k]} stroke={MUT} strokeWidth={1.6} strokeDasharray="4 3" />)))}
            {marks.b1.map((m, j) => m && <circle key={`r${j}`} cx={xs[1]} cy={yH[j]} r={r + 3} fill="none" stroke={MUT} strokeWidth={1.6} />)}
            {marks.b2.map((m, k) => m && <circle key={`s${k}`} cx={xs[2]} cy={yOut[k]} r={15} fill="none" stroke={MUT} strokeWidth={1.6} />)}
          </g>
        )}
        {b.input.map((v, i) => (
          <g key={`i${i}`} {...hoverable(0, i)}>
            <text x={xs[0] - r - 5} y={yIn[i]} dy="0.32em" textAnchor="end" className="net-label">{info.obs_labels[i] ?? `in ${i}`}</text>
            <circle cx={xs[0]} cy={yIn[i]} r={r} fill={nodeFill(v)} stroke="#555" />
            <text x={xs[0]} y={yIn[i]} dy="0.32em" textAnchor="middle" className="net-value">{fmt(v, 1)}</text>
          </g>
        ))}
        {b.hidden.map((v, j) => (
          <g key={`h${j}`} {...hoverable(1, j)}>
            <circle cx={xs[1]} cy={yH[j]} r={r} fill={nodeFill(v)} stroke="#555" />
            <text x={xs[1]} y={yH[j]} dy="0.32em" textAnchor="middle" className="net-value">{fmt(v, 1)}</text>
          </g>
        ))}
        {b.output.map((v, k) => (
          <g key={`o${k}`} {...hoverable(2, k)}>
            <circle cx={xs[2]} cy={yOut[k]} r={12} fill={nodeFill(v)} stroke="#777" />
            <text x={xs[2]} y={yOut[k]} dy="0.32em" textAnchor="middle" className="net-value">{fmt(v, 1)}</text>
            <text x={xs[2] + 18} y={yOut[k]} dy="0.32em" className="net-label">{info.action_labels[k] ?? `out ${k}`}</text>
          </g>
        ))}
        <text x={xs[0]} y={10} textAnchor="middle" className="net-head">sees</text>
        <text x={xs[1]} y={10} textAnchor="middle" className="net-head">hidden</text>
        <text x={xs[2]} y={10} textAnchor="middle" className="net-head">{doesLabel}</text>
      </svg>
      <p className="muted small">
        {mode === "signal"
          ? "Each line is weight × the value feeding it: what flows through the network this instant. Blue pushes up, orange pushes down."
          : weightsNote}{" "}Hover a node to see only its lines; the faintest are left out.
      </p>
    </>
  );
}

// ================================================================ PPO
type Update = {
  update: number; samples: number; kl: number; clipped: number; pi_loss: number; v_loss: number;
  explained: number; std: number[]; adv: number;
};
type PPOState = Net & {
  b1: number[]; b2: number[]; std: number[]; sample: number[]; value: number; td: number | null;
  explore: boolean; updates: number; steps: number; buffered: number; rollout: number; agents: number;
  history: Update[]; gamma: number; clip: number; reward_scale: number; weights: number;
  past?: number | null; // self-play: the round of the old copy that plays this agent
};

export function PPOBrain({ info, snap }: BrainProps) {
  const b = snap.brain as PPOState;
  if (!b?.w1) return <div className="brain muted">Waiting for the first frame…</div>;
  const noun = info.world_desc.agent_noun;
  const last = b.history[b.history.length - 1];
  const labels = info.action_labels;
  const perUpdate = b.agents * b.rollout;
  const old = b.past != null; // self-play: an old copy is playing this one, and copies don't learn

  return (
    <div className="brain">
      <section>
        <h4>Policy network <span className="muted">· the actor, shared by all {b.agents} {noun}s</span></h4>
        <NetworkDiagram info={info} net={b} doesLabel="mean"
          weightsNote={`The weights themselves: ${b.weights} numbers, the same for every ${noun}. Learning nudges all of them a little after each batch of experience.`} />
      </section>

      <section>
        <h4>{b.explore ? "What it chose" : "What it does"}</h4>
        <div className="dists">
          {labels.map((name, k) => (
            <ActionSpread key={name} label={name} mean={b.output[k]} std={b.std[k]}
              sample={b.explore ? b.sample[k] : null} />
          ))}
        </div>
        <p className="muted small">
          {b.explore
            ? <>The network gives a <b>mean</b> for each control; the {noun} then picks at random from a bell curve
              around it (the shaded band is ± one spread). That randomness is how it explores. Learning narrows the
              spread as it grows sure of itself.</>
            : <>Testing: it does exactly the mean, no randomness. That's its best guess at the right move.</>}
        </p>
      </section>

      <ControlsNow info={info} input={b.input} wants={b.explore && b.sample ? b.sample : b.output} />

      {!old && <section>
        <h4>Critic <span className="muted">· its own guess of how well things are going</span></h4>
        <div className="critic">
          <div><span>value of this moment</span><b>{fmt(b.value, 1)}</b></div>
          {b.td !== null && (
            <div title="reward from the last decision + what the next moment is worth, minus what it expected">
              <span>last decision vs expected</span>
              <b className={b.td >= 0 ? "pos" : "neg"}>{b.td >= 0 ? "+" : ""}{fmt(b.td, 2)}</b>
            </div>
          )}
        </div>
        <p className="muted small">
          The value is the reward it expects from here on, counting the near future most (γ {b.gamma}).
          A decision that turns out <b className="pos">better than expected</b> is made more likely in the next update,
          a <b className="neg">worse</b> one less likely. Being out comes out very negative.
        </p>
      </section>}

      {!old && <section>
        <h4>Learning</h4>
        {b.explore ? (<>
          <div className="update-bar" title="Decisions collected since the last update">
            <div style={{ width: `${(100 * b.buffered) / b.rollout}%` }} />
          </div>
          <p className="small">
            Update <b>{b.updates}</b> · next after {b.rollout - b.buffered} more decisions
            <span className="muted"> · each learns from up to {perUpdate.toLocaleString()} steps ({b.agents} {noun}s × {b.rollout})</span>
          </p>
        </>) : (
          <p className="small">This network has had <b>{b.updates}</b> updates, from {b.steps.toLocaleString()} steps of experience. It isn't learning now.</p>
        )}
        {b.history.length > 1 && (
          <div className="sparks">
            <Spark label="action spread" note="exploration: shrinks as it grows sure"
              values={b.history.map((h) => h.std.reduce((x, y) => x + y, 0) / h.std.length)} format={(v) => fmt(v, 2)} />
            <Spark label="critic accuracy" note="share of the outcome it predicted (1 = all)"
              values={b.history.map((h) => Math.max(-1, h.explained))} format={(v) => fmt(v, 2)} min={-1} max={1} />
            <Spark label="policy change" note={`how far each update moved it; clipped at ${Math.round(b.clip * 100)}%`}
              values={b.history.map((h) => h.clipped * 100)} format={(v) => `${fmt(v, 0)}% clipped`} min={0} />
          </div>
        )}
        {last && <p className="muted small">Last update: {last.samples.toLocaleString()} steps, {Math.round(last.clipped * 100)}% of them hit the clip.</p>}
      </section>}

      {b.explore && !old && (
        <section>
          <h4>How each update works</h4>
          <ol className="steps">
            <li>All {b.agents} {noun}s act for {b.rollout} decisions with the current network, holding each choice for a few ticks.</li>
            <li><b>Advantage:</b> for every step, did it go better or worse than the critic expected?</li>
            <li><b>Actor:</b> better-than-expected actions get more likely, worse ones less, but no action's
              chance may change by more than {Math.round(b.clip * 100)}% (the clip that keeps PPO stable).</li>
            <li><b>Critic:</b> its guesses move towards what actually happened.</li>
          </ol>
        </section>
      )}
    </div>
  );
}

/** One action's bell curve: band = mean ± spread, tick = mean, dot = what was actually picked.
 *  Pedals are drawn as the car gets them: only above 0 presses, so the scale runs off..full
 *  and anything at or below 0 sits at "off". The raw outputs are in the network drawing. */
function ActionSpread({ label, mean, std, sample }: { label: string; mean: number; std: number; sample: number | null }) {
  const pedal = label === "throttle" || label === "brake";
  const lo = pedal ? 0 : -1;
  // Steering: +1 is left, so draw it on the left, matching the Controls gauge
  const mirror = label === "steer";
  const pos = (v: number) => {
    const f = ((Math.max(lo, Math.min(1, v)) - lo) / (1 - lo)) * 100;
    return mirror ? 100 - f : f;
  };
  const left = Math.min(pos(mean - std), pos(mean + std));
  const right = Math.max(pos(mean - std), pos(mean + std));
  const shown = sample ?? mean;
  const pressed = Math.max(0, shown);
  return (
    <div className="dist" title={`${label}: network output ${fmt(mean, 2)} ± ${fmt(std, 2)}${sample !== null ? `, picked ${fmt(sample, 2)}` : ""}${pedal ? " (pressed only above 0)" : mirror ? " (+ is left, drawn on the left)" : ""}`}>
      <span className="gauge-label">{label}</span>
      <div className="dist-track">
        {!pedal && <div className="gauge-mid" />}
        <div className="dist-band" style={{ left: `${left}%`, width: `${Math.max(0, right - left)}%` }} />
        <div className="dist-mean" style={{ left: `${pos(mean)}%` }} />
        {sample !== null && <div className="dist-pick" style={{ left: `${pos(sample)}%` }} />}
      </div>
      {pedal
        ? <b className={pressed ? "" : "muted"}>{pressed ? `${Math.round(pressed * 100)}%` : "off"}</b>
        : <b>{fmt(shown, 2)}</b>}
      <span className="muted">±{fmt(std, 2)}</span>
    </div>
  );
}

function Spark({ label, note, values, format, min, max }: {
  label: string; note: string; values: number[]; format: (v: number) => string; min?: number; max?: number;
}) {
  const W = 120, H = 26;
  const lo = min ?? Math.min(...values);
  const hi = Math.max(max ?? Math.max(...values), lo + 1e-6);
  const pts = values.map((v, i) => `${(i / Math.max(1, values.length - 1)) * W},${H - 2 - ((v - lo) / (hi - lo)) * (H - 4)}`);
  return (
    <div className="spark" title={note}>
      <span>{label}<small>{note}</small></span>
      <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`}><polyline points={pts.join(" ")} fill="none" stroke={POS} strokeWidth={1.5} /></svg>
      <b>{format(values[values.length - 1])}</b>
    </div>
  );
}

/** Last generation's scores, best first: elites kept, parents' pool, the rest. */
function Ranking({ last, elites, pool, mark, markLabel }: {
  last: { scores: number[]; origin: string[]; ids: number[] }; elites: number; pool: number; mark: number[]; markLabel: string;
}) {
  const n = last.scores.length;
  const W = 360, H = 70, top = 12;
  const hi = Math.max(1e-6, ...last.scores);
  const lo = Math.min(0, ...last.scores);
  const bw = W / n;
  const y = (v: number) => top + (H - top) * (1 - (v - lo) / (hi - lo));
  const cut = (k: number, label: string) => k < n && (
    <g>
      <line x1={k * bw} x2={k * bw} y1={2} y2={H} stroke="#888" strokeDasharray="2 3" />
      <text x={k * bw + 3} y={9} className="net-label">{label}</text>
    </g>
  );
  return (
    <>
      <svg width="100%" viewBox={`0 0 ${W} ${H + 4}`} className="ranking" role="img" aria-label="Last generation's scores, ranked">
        {last.scores.map((v, i) => {
          const marked = mark.includes(last.ids[i]);
          const fill = i < elites ? GOLD : i < pool ? POS : "#5a6270";
          return (
            <g key={i}>
              <title>{`#${last.ids[i]} · ${last.origin[i]} · score ${fmt(v, 2)}${i < elites ? " · kept as elite" : i < pool ? " · parent" : ""}`}</title>
              <rect x={i * bw + 0.5} y={y(v)} width={Math.max(1, bw - 1.5)} height={Math.max(1, H - y(v))} rx={1.5}
                fill={fill} opacity={i < pool ? 1 : 0.55} />
              {marked && <polygon points={`${i * bw + bw / 2},${y(v) - 2} ${i * bw + bw / 2 - 4},${y(v) - 9} ${i * bw + bw / 2 + 4},${y(v) - 9}`} fill="#fff" />}
            </g>
          );
        })}
        {cut(elites, "kept")}
        {cut(pool, "no children")}
      </svg>
      <p className="muted small">
        Every agent of the last generation by score, best first. <span style={{ color: GOLD }}>Gold</span>: the top {elites},
        kept unchanged. <span style={{ color: POS }}>Blue</span>: the rest of the top {pool}, the parents. Grey: no children;
        their designs are gone.{markLabel && <> The white marker shows {markLabel}.</>}
      </p>
    </>
  );
}

/** The wheel and pedals live (the bars), and where the network wants them (the white
 *  marks). The rate limits make the controls chase the target instead of jumping to it,
 *  so the gap between the two is the physics catching up. Only for worlds with a car's controls. */
function ControlsNow({ info, input, wants }: { info: ProjectInfo; input: number[]; wants?: number[] }) {
  const at = (name: string) => info.obs_labels.indexOf(name);
  const out = (name: string) => info.action_labels.indexOf(name);
  const [s, t, br] = [at("steer"), at("throttle"), at("brake")];
  if (s < 0 || t < 0 || br < 0) return null;
  const want = (name: string) => (wants && out(name) >= 0 ? wants[out(name)] : undefined);
  return (
    <section>
      <h4>Controls <span className="muted">· live, and where it wants them</span></h4>
      <div className="gauges" title="Bars: the wheel and pedals right now. White marks: where the network wants them. The controls move towards the mark as fast as they physically can.">
        <Gauge label="steer" value={input[s]} invert left="left" right="right" target={want("steer")} />
        <Pedal label="throttle" value={input[t]} color={POS} target={want("throttle")} />
        <Pedal label="brake" value={input[br]} color={NEG} target={want("brake")} />
      </div>
      {wants && (
        <p className="muted small">
          Bars: where the wheel and pedals <b>are</b>. White marks: where the network <b>wants</b> them. Like hands
          and feet, the controls can only move so fast, so they chase the mark instead of jumping to it. A gap
          between the two is the controls still catching up.
        </p>
      )}
    </section>
  );
}
