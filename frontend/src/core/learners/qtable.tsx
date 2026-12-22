// The brain of a Q-learner, on the selected explorer's latest step:
//   1. Decide: the Q-values it compared, and whether it exploited or explored
//   2. Learn:  the TD update, with the real numbers plugged into the formula
// All explorers share this one table.

import { fmt, signed } from "../lib";
import type { BrainProps } from "../views";

const EVENT_TEXT: Record<string, string> = {
  bump: " · bumped into a wall, stayed put",
  goal: " · found the exit",
  timeout: " · ran out of time",
};

export function TabularBrain({ info, snap, spec }: BrainProps) {
  const b = snap.brain;
  const act = b.act as { s?: number; q?: number[]; greedy?: number; explored?: boolean; epsilon?: number } | undefined;
  const learn = b.learn as Record<string, any> | undefined;
  const arrows: string[] = spec?.arrows ?? info.action_labels;
  const cols: number = spec?.cols ?? 1;
  const cellName = (s: number | undefined) => (s === undefined ? "–" : `(${Math.floor(s / cols)},${s % cols})`);
  const fast = snap.running && (snap.speed <= 0 || snap.speed * info.world_desc.realtime_hz > 12);
  const run = snap.mode === "run";
  const noun = info.world_desc.agent_noun;

  if (!act?.q) {
    return <div className="brain muted">Press Train or Step to see the {noun} think.</div>;
  }
  const q = act.q;
  const lo = Math.min(...q, 0);
  const hi = Math.max(...q, 0);
  const span = hi - lo || 1;
  const zero = ((0 - lo) / span) * 100;

  return (
    <div className="brain">
      {fast && <div className="hint">Running fast: you're seeing a sample of steps. Slow down to about 1× to follow each one.</div>}
      {snap.n > 1 && (
        <p className="muted small">
          {snap.n} {noun}s share one Q-table. This shows {noun} {snap.focus_label}; click another in the maze to follow it.
        </p>
      )}

      <section>
        <h4>1 · Decide <span className="muted">in cell {cellName(act.s)}</span></h4>
        <div className="qbars">
          {q.map((v, a) => {
            const chosen = a === b.action;
            const greedy = a === act.greedy;
            const left = Math.min(zero, ((v - lo) / span) * 100);
            const w = Math.abs(((v - lo) / span) * 100 - zero);
            return (
              <div key={a} className={`qbar ${chosen ? "chosen" : ""}`}>
                <span className="arrow">{arrows[a]}</span>
                <div className="track">
                  <div className="zero" style={{ left: `${zero}%` }} />
                  <div className="fill" style={{ left: `${left}%`, width: `${Math.max(w, 0.8)}%`, background: chosen ? "#338ced" : "#4a4a4a" }} />
                </div>
                <b>{fmt(v, 2)}</b>
                <span className="tags">
                  {greedy && <em>best</em>}
                  {chosen && <em className="pick">picked</em>}
                </span>
              </div>
            );
          })}
        </div>
        <p className="verdict">
          {act.explored ? (
            <><b className="explore">Explored</b>: rolled under ε = {fmt(act.epsilon, 2)}, so it tried a random move instead of the best one.</>
          ) : (
            <><b className="exploit">Exploited</b>: took the move with the highest Q-value{act.epsilon ? ` (chance of exploring was ε = ${fmt(act.epsilon, 2)})` : run ? ", exploration is off while testing" : ""}.</>
          )}
        </p>
        <p className="outcome">Reward <b>{signed(b.reward, 1)}</b>{b.event ? EVENT_TEXT[b.event] ?? "" : ""}</p>
      </section>

      <section>
        <h4>2 · Learn <span className="muted">the Q-learning update</span></h4>
        {run || !learn?.rule ? (
          <p className="muted">Learning is off while testing: the table stays frozen.</p>
        ) : (
          <>
            <div className="formula">
              Q(s,a) ← Q(s,a) + α · [ r + γ · <span className="boot">max<sub>a′</sub> Q(s′,a′)</span> − Q(s,a) ]
            </div>
            <table className="td">
              <tbody>
                <tr><td>Q(s,a) before</td><td>s = {cellName(learn.s)}, a = {arrows[learn.a]}</td><td>{fmt(learn.q_before, 3)}</td></tr>
                <tr><td>reward r</td><td /><td>{signed(learn.r, 2)}</td></tr>
                <tr>
                  <td>next value</td>
                  <td className="muted">{learn.terminated ? "found the exit: nothing comes after, so 0" : `best Q-value from the next cell ${cellName(learn.s2)}`}</td>
                  <td>{fmt(learn.bootstrap, 3)}</td>
                </tr>
                <tr><td>target</td><td className="muted">r + γ·next = {signed(learn.r, 2)} + {fmt(learn.gamma, 2)} × {fmt(learn.bootstrap, 2)}</td><td>{fmt(learn.target, 3)}</td></tr>
                <tr className="em"><td>TD error δ</td><td className="muted">target − before: {learn.td_error > 0 ? "better than expected ▲" : learn.td_error < 0 ? "worse than expected ▼" : "as expected"}</td><td>{signed(learn.td_error, 3)}</td></tr>
                <tr><td>step α·δ</td><td className="muted">α = {fmt(learn.alpha, 2)}</td><td>{signed(learn.alpha * learn.td_error, 3)}</td></tr>
                <tr className="em"><td>Q(s,a) after</td><td /><td>{fmt(learn.q_after, 3)}</td></tr>
              </tbody>
            </table>
          </>
        )}
      </section>
    </div>
  );
}
