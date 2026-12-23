// Test mode for a game between two sides (tag). There's no score to reach, so testing means
// playing versions against each other: pick which saved round plays each side, or take a
// side yourself with the arrow keys. "Every version against every other" fills in a table,
// the honest measure of who got better.

import { useState } from "react";
import { api, type EvalResult, type Policy, type Watched, useEvals } from "./api";
import { Icon, Segmented, SpeedControl } from "./controls";
import { fmtTime, pct } from "./lib";
import { type Ctl, PlayControls, Stage } from "./ProjectView";
import { Keyboard } from "./Sandbox";
import { brainView, worldView } from "./views";

export function GameTest({ view, ctl, onError }: { view: Watched; ctl: Ctl; onError: (m: string) => void }) {
  const { info, snap, spec } = view;
  const World = worldView(info.world.key);
  const Brain = brainView(info.learner.viz);
  const sides = info.world_desc.sides!;
  const noun = info.learner.round_noun;
  const evals = useEvals(view.id, snap.eval_count);
  const map = snap.run_map ?? snap.map;
  const versions: Policy[] = snap.run_policies.length === 2 ? snap.run_policies : ["latest", "latest"];
  const human = snap.human ?? null;
  const last = snap.last_run?.map === map ? snap.last_run : null;

  /** Set the game up again, with something changed. */
  const setup = (change: { map?: string; policies?: Policy[]; human?: number | null; play?: boolean }) =>
    ctl({ action: "mode", mode: "run", map, policies: versions, human, play: false, ...change });
  const pickVersion = (k: number, p: Policy) => setup({ policies: versions.map((v, i) => (i === k ? p : v)) });
  const chip = (m: string) => (
    <button key={m} className={`map-chip ${m === map ? "on" : ""}`} onClick={() => setup({ map: m })}>{m}</button>
  );

  return (
    <>
      <p className="mode-intro test">
        <b>Testing.</b> Pick which saved version plays each side, or play one side yourself. Nobody learns, and nobody acts
        at random. Training is paused.
      </p>
      {human !== null && <Keyboard onToggle={() => ctl({ action: snap.running ? "pause" : "play" })} />}

      <div className="toolbar">
        <button className="btn primary wide" onClick={() => ctl({ action: snap.running ? "pause" : "play" })}>
          <Icon name={snap.running ? "pause" : "play"} /> {snap.running ? "Pause" : "Play"}
        </button>
        <button className="btn secondary icon-only" title="Start this game again" onClick={() => setup({ play: snap.running })}><Icon name="restart" /></button>
        <button className="btn secondary icon-only" title="One tick forward (pauses)" onClick={() => ctl({ action: "step", n: 1 })}><Icon name="step" /></button>
        {human === null
          ? <SpeedControl speed={snap.speed} onChange={(s) => ctl({ action: "speed", speed: s })} />
          : <span className="hint-chip">1× while you play</span>}
      </div>

      <div className="map-picker">
        <div className="map-group"><span>Training maps</span>{info.maps.train.map(chip)}</div>
        {info.maps.test.length > 0 && <div className="map-group unseen"><span>Unseen maps</span>{info.maps.test.map(chip)}</div>}
        <div className="lineup">
          <span className="lineup-title">Who plays</span>
          {sides.map((s, k) => (
            <label key={s} className="game-side">{s}s
              <select value={String(versions[k])} onChange={(e) => pickVersion(k, e.target.value === "latest" ? "latest" : Number(e.target.value))}>
                <option value="latest">latest ({noun} {snap.round})</option>
                {[...(snap.snapshots ?? [])].reverse().map((v) => <option key={v.round} value={v.round}>{noun} {v.round}</option>)}
              </select>
            </label>
          ))}
          <div className="lineup-end game-you">
            <span className="muted small">You play</span>
            <Segmented size="sm" label="The side you play for" value={human ?? -1} onChange={(v) => setup({ human: v < 0 ? null : v })}
              options={[{ value: -1, label: "nobody" }, ...sides.map((s, k) => ({ value: k, label: `a ${s}` }))]} />
          </div>
        </div>
      </div>

      <div className="project-body">
        <div className="project-main">
          <Stage world={info.world_desc.key} controls={<PlayControls snap={snap} ctl={ctl} />} render={(maxHeight, show) => (
            <World info={info} spec={spec} state={snap.world} brain={snap.brain} focus={snap.focus} autoFocus={snap.auto_focus}
              labels={snap.run_labels} human={human} size="main" maxHeight={maxHeight} show={show}
              onSelect={(i) => ctl({ action: "focus", focus: i })} />
          )} footer={human !== null && (
            <div className="sb-keys">
              <span><kbd>←</kbd><kbd>↑</kbd><kbd>↓</kbd><kbd>→</kbd> run that way</span>
              <span><kbd>Space</kbd> {snap.running ? "pause" : "start"}</span>
              <span className="muted">or WASD · you're the white {sides[human]}</span>
            </div>
          )}>
            <div>
              <h3>{map} <span className={`tag ${snap.split}`}>{snap.split === "test" ? "unseen" : "training map"}</span></h3>
              <p>{fmtTime(snap.t * info.world_desc.time_per_tick, info.world_desc.time_unit)}</p>
            </div>
            {last && (
              <span className="hint-chip" title={last.versions?.map((v, k) => `${sides[k]}s: ${v}`).join(", ")}>
                last game: {pct(last.outcome)} {info.world_desc.outcome_label} in {fmtTime(last.time, info.world_desc.time_unit)}
              </span>
            )}
          </Stage>
          <VersionTable view={view} evals={evals} onError={onError}
            onPick={(a, b) => setup({ policies: [a, b], play: true })} />
        </div>
        <aside className="card inspector">
          <header className="card-head">
            <div><h3>{snap.focus_label}</h3><p>{snap.done[snap.focus] ? "out" : "playing"}</p></div>
            {!snap.auto_focus && <button className="btn ghost sm" onClick={() => ctl({ action: "focus", focus: -1 })}>
              {human !== null ? "Follow me" : "Pick automatically"}</button>}
          </header>
          {human !== null && snap.focus === snap.world.pos?.findIndex((_: unknown, i: number) => spec?.side[i] === human) && (
            <p className="small muted">This is you. The network below shows what it would do in your place.</p>
          )}
          <Brain info={info} snap={snap} spec={spec} />
        </aside>
      </div>
    </>
  );
}

/** Saved versions of one side against saved versions of the other. Down a column the
 *  opponent stays the same, so a number that grows is the first side getting better; along
 *  a row, one that shrinks is the second side getting better. */
function VersionTable({ view, evals, onError, onPick }: {
  view: Watched; evals: EvalResult[]; onError: (m: string) => void; onPick: (a: Policy, b: Policy) => void;
}) {
  const { info, snap } = view;
  const [busy, setBusy] = useState(false);
  const sides = info.world_desc.sides!, noun = info.learner.round_noun;
  const shown = [...evals].reverse().find((e) => e.table);
  const run = () => {
    setBusy(true);
    api.evaluate(view.id).catch((e) => onError(e.message)).finally(() => setBusy(false));
  };
  const button = (
    <button className="btn primary" onClick={run} disabled={busy}><Icon name="test" /> {busy ? "Playing…" : shown ? "Play them again" : "Play them all"}</button>
  );
  if (!shown) {
    return (
      <section className="card empty-card">
        <h3>Every version against every other</h3>
        <p>Against today's opponent both sides can improve and the result stays the same. So play saved versions against each
          other on the unseen maps, and see which side beats what.</p>
        {button}
      </section>
    );
  }
  const vs = shown.versions!, saved = new Set((snap.snapshots ?? []).map((s) => s.round));
  const policy = (r: number): Policy => (saved.has(r) && r !== snap.round ? r : "latest");
  return (
    <section className="card">
      <header className="card-head">
        <div>
          <h3>Every version against every other</h3>
          <p>{info.world_desc.outcome_label}, average of {shown.games} games on unseen maps · played after {noun} {shown.at_round}</p>
        </div>
        {button}
      </header>
      <div className="cmp-scroll">
        <table className="versus">
          <thead>
            <tr><th /><th colSpan={vs.length}>{sides[1]}s from {noun}</th></tr>
            <tr><th>{sides[0]}s from {noun}</th>{vs.map((v) => <th key={v}>{v}</th>)}</tr>
          </thead>
          <tbody>
            {vs.map((a, i) => (
              <tr key={a}>
                <th>{a}</th>
                {vs.map((b, j) => {
                  const x = shown.table![i][j];
                  return (
                    <td key={b}><button style={{ background: `rgba(231, 102, 36, ${0.08 + 0.72 * x})` }} onClick={() => onPick(policy(a), policy(b))}
                      title={`${sides[0]}s from ${noun} ${a} against ${sides[1]}s from ${noun} ${b}: ${pct(x)} ${info.world_desc.outcome_label}. Click to watch.`}>{pct(x)}</button></td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="chart-note">Read <b>down a column</b>: same {sides[1]}s, later {sides[0]}s, so growing numbers mean the {sides[0]}s
        got better. Read <b>along a row</b>: same {sides[0]}s, later {sides[1]}s, so shrinking numbers mean the {sides[1]}s got better.
        Click a cell to watch that game.</p>
    </section>
  );
}
