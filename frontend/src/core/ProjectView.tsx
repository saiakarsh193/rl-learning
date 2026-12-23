// One project. Two modes, switched in the header:
//
//   Train   the whole population on the training maps, learning. Start, pause,
//           speed, progress per round, stop conditions, the selected agent's brain.
//   Test    training paused; its best policy on any map you pick, learning
//           nothing, optionally racing saved earlier generations to show the
//           progress. A full evaluation runs one policy on every map at once.
//
// Settings open in a drawer over either mode (close with ✕, Esc or a click outside).

import { type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import {
  api, type Catalog, type Config, type ControlBody, type EvalResult, type MapResult, type Policy, STATUS_LABEL,
  type SavedSnapshot, type Watched, useEvals,
} from "./api";
import { compact, downsample, fmt, fmtDuration, fmtTime, movingAverage, SERIES } from "./lib";
import { brainView, useViewToggles, worldOptions, worldView } from "./views";
import { LineChart, type Series } from "./charts";
import { Confirm, type ConfirmAsk, Drawer, Icon, ParamGroup, Segmented, SpeedControl } from "./controls";
import { GameTest } from "./GameTest";
import { ModelChip } from "./Sidebar";

type Props = {
  view: Watched; catalog: Catalog; onError: (m: string) => void;
  onChapter: (slug: string) => void;
  onDeleted: () => void;
};
export type Ctl = (body: ControlBody) => void;

const cap = (s: string) => s[0].toUpperCase() + s.slice(1);

export function ProjectView({ view, catalog, onError, onChapter, onDeleted }: Props) {
  const { info, snap } = view;
  const [settings, setSettings] = useState(false);
  const [naming, setNaming] = useState<string | null>(null); // the name being typed, while renaming
  const rename = () => {
    const name = naming?.trim();
    setNaming(null);
    if (name && name !== info.name) api.rename(view.id, name).catch((e) => onError(e.message));
  };
  const remove = () => setAsk({
    title: `Delete "${info.name}"?`,
    body: <>This run of {info.model_name} and everything it saved (its training history, saved generations and tests) is
      deleted from disk. This can't be undone. Other runs aren't touched.</>,
    confirm: "Delete run",
    onConfirm: () => api.remove(view.id).then(onDeleted, (e) => onError(e.message)),
  });
  const [saved, setSaved] = useState(false);
  const save = () => api.save(view.id).then(() => {
    setSaved(true);
    setTimeout(() => setSaved(false), 1500);
  }, (e) => onError(e.message));
  const lastTestMap = useRef<string | null>(null);
  const mode = snap.mode === "run" ? "test" : "train";
  const ctl: Ctl = (body) => {
    api.control(view.id, body).catch((e) => onError(e.message));
  };
  if (snap.run_map) lastTestMap.current = snap.run_map;

  const [ask, setAsk] = useState<ConfirmAsk | null>(null);
  const doSwitch = (m: "train" | "test") => {
    if (m === "train") ctl({ action: "mode", mode: "train" });
    else ctl({ action: "mode", mode: "run", map: lastTestMap.current ?? info.maps.test[0] ?? info.maps.train[0] });
  };
  // Train and Test share this model's simulation, so switching stops whichever is running: ask first.
  const switchMode = (m: "train" | "test") => {
    if (m === mode) return;
    const noun = info.learner.round_noun;
    if (m === "test" && snap.status === "training") {
      setAsk({
        title: "Pause training to test?",
        body: <>Training is running ({noun} {snap.round}). Testing pauses it: nothing is lost, and it carries on
          from the same point when you go back to <b>Train</b> and press <b>Resume</b>.</>,
        confirm: "Pause and test", onConfirm: () => doSwitch("test"),
      });
    } else if (m === "train" && snap.status === "running") {
      setAsk({
        title: "Stop this test run?",
        body: <>A test is running on {snap.map}. Going back to Train stops it. Training stays paused until you press <b>Resume</b>.</>,
        confirm: "Stop and go to Train", onConfirm: () => doSwitch("train"),
      });
    } else doSwitch(m);
  };

  return (
    <div className="project">
      <header className="project-head">
        <div className="titles">
          {naming === null ? (
            <h2 className="run-name">
              {info.name}
              <button className="icon-btn" title="Rename this run" onClick={() => setNaming(info.name)}><Icon name="pencil" size={13} /></button>
            </h2>
          ) : (
            <input className="run-name-input" value={naming} autoFocus maxLength={60}
              onChange={(e) => setNaming(e.target.value)} onBlur={rename}
              onKeyDown={(e) => { if (e.key === "Enter") rename(); if (e.key === "Escape") setNaming(null); }} />
          )}
          <span className="sub">
            <ModelChip catalog={catalog} scenario={info.scenario} model={info.model} name={info.model_name} />
            {info.outdated.length > 0 && (
              <span className="old-chip" title="The code has changed since this run was trained: it still opens, tests and races, but it learned on older behaviour. Reset it, or start a new run, to train on today's code.">
                trained on older code: {info.outdated.join(", ")}
              </span>
            )}
            {" "}{info.world.title} · {info.learner.title}
            {info.scenario && (
              <> · <a className="chapter-link" onClick={() => onChapter(info.scenario!)} title="How this project works, with the code it runs">
                <Icon name="book" size={13} /> Read its chapter
              </a></>
            )}
          </span>
        </div>
        <Segmented size="lg" label="Mode" value={mode} onChange={switchMode} options={[
          { value: "train", label: <><Icon name="train" /> Train</>, title: "The population learning on the training maps" },
          { value: "test", label: <><Icon name="test" /> Test</>, title: "Its best policy alone on any map, learning nothing" },
        ]} />
        <div className="head-actions">
          <span className={`pill ${snap.status}`}><i />{STATUS_LABEL[snap.status]}</span>
          <button className="btn secondary" onClick={() => setSettings(true)}><Icon name="settings" /> Settings</button>
          <button className="btn ghost" title="Write it to disk now (it also saves every 15 s, and when paused)" onClick={save}>
            <Icon name="save" /> {saved ? "Saved ✓" : "Save"}
          </button>
          <button className="btn ghost danger icon-only" title="Delete this run" aria-label="Delete this run" onClick={remove}>
            <Icon name="trash" />
          </button>
        </div>
      </header>

      {mode === "train"
        ? <TrainMode view={view} ctl={ctl} onTest={() => switchMode("test")} />
        : info.world_desc.sides?.length ? <GameTest view={view} ctl={ctl} onError={onError} />
        : <TestMode view={view} ctl={ctl} onError={onError} />}

      <Confirm ask={ask} onClose={() => setAsk(null)} />
      <Drawer open={settings} title="Settings" onClose={() => setSettings(false)} wide>
        <Settings view={view} catalog={catalog} onError={onError} />
      </Drawer>
    </div>
  );
}

// ================================================================ stage
/** The card that holds the simulation. The button in its corner (or F) blows it up to
 *  fill the screen, with play/pause and speed on top; Esc or the button again shrinks it. */
export function Stage({ children, render, controls, pinControls, footer, world }: {
  children: ReactNode; // the header: what's on, how it's going
  render: (maxHeight?: number, show?: Record<string, boolean>) => ReactNode; // the world, told how tall it may get
  world?: string; // the world's key: its display toggles get eye buttons in the header
  controls: ReactNode; // shown in the header only when full screen...
  pinControls?: boolean; // ...or always, for a page with no other play controls
  footer?: ReactNode;
}) {
  const ref = useRef<HTMLElement>(null);
  const [full, setFull] = useState(false);
  const [height, setHeight] = useState(window.innerHeight);
  const options = worldOptions(world ?? "");
  const [show, toggleShow] = useViewToggles(world ?? "");

  useEffect(() => {
    const sync = () => {
      setHeight(window.innerHeight);
      if (!document.fullscreenElement) setFull((f) => (f && document.fullscreenEnabled ? false : f));
    };
    const keys = (e: KeyboardEvent) => {
      const typing = (e.target as HTMLElement)?.closest?.("input, select, textarea");
      if (typing || e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key === "f" || e.key === "F") toggle();
      else if (e.key === "Escape") setFull(false);
    };
    document.addEventListener("fullscreenchange", sync);
    window.addEventListener("resize", sync);
    window.addEventListener("keydown", keys);
    return () => {
      document.removeEventListener("fullscreenchange", sync);
      window.removeEventListener("resize", sync);
      window.removeEventListener("keydown", keys);
    };
  });

  // The browser's real full screen where it's allowed; a page-filling overlay otherwise.
  function toggle() {
    if (full) {
      setFull(false);
      if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
    } else {
      setFull(true);
      ref.current?.requestFullscreen?.().catch(() => {});
    }
  }

  return (
    <section ref={ref} className={`card stage ${full ? "is-full" : ""}`}>
      <header className="card-head">
        {children}
        {(full || pinControls) && <div className="stage-controls">{controls}</div>}
        <div className="stage-buttons">
        {options.map((o) => {
          const on = show[o.key] !== false;
          return (
            <button key={o.key} className={`btn ghost icon-only stage-option ${on ? "" : "off"}`}
              onClick={() => toggleShow(o.key)} aria-pressed={on}
              title={`${on ? "Hide" : "Show"} ${o.label}`} aria-label={`${on ? "Hide" : "Show"} ${o.label}`}>
              <Icon name={on ? "eye" : "eye-off"} />
            </button>
          );
        })}
        <button className="btn ghost icon-only stage-toggle" onClick={toggle}
          title={full ? "Exit full screen (Esc)" : "Full screen (F)"} aria-label={full ? "Exit full screen" : "Full screen"}>
          <Icon name={full ? "shrink" : "expand"} />
        </button>
        </div>
      </header>
      {render(full ? Math.max(240, height - 150) : undefined, show)}
      {footer}
    </section>
  );
}

/** Play/pause and speed, for the full-screen header. */
export function PlayControls({ snap, ctl }: { snap: Watched["snap"]; ctl: Ctl }) {
  return (
    <>
      {snap.running
        ? <button className="btn primary small" onClick={() => ctl({ action: "pause" })}><Icon name="pause" size={13} /> Pause</button>
        : <button className="btn primary small" onClick={() => ctl({ action: "play" })}><Icon name="play" size={13} /> Play</button>}
      <SpeedControl speed={snap.speed} onChange={(s) => ctl({ action: "speed", speed: s })} />
    </>
  );
}

// ================================================================ train
function TrainMode({ view, ctl, onTest }: { view: Watched; ctl: Ctl; onTest: () => void }) {
  const { info, snap, spec } = view;
  const World = worldView(info.world.key);
  const Brain = brainView(info.learner.viz);
  const noun = info.world_desc.agent_noun;
  const roundNoun = info.learner.round_noun;
  const unit = info.world_desc.time_unit;
  const legs = snap.legs?.length ?? 1;
  const record = snap.best_times?.[snap.map];
  const sides = info.world_desc.sides ?? [];

  return (
    <>
      <p className="mode-intro train">
        <b>Training.</b> {sides.length ? `A round is one game on each of the ${legs} training maps, all at the same time. You watch one: click a map's name to switch.` : <>{snap.n > 1 ? `All ${snap.n} ${noun}s` : `The ${noun}`}
        {legs > 1 ? (snap.batched
          ? ` run all ${legs} training maps at the same time, one copy on each; their score is the total. You watch one: click a map's name to switch.`
          : ` run each of the ${legs} training maps in turn; their score is the total.`) : " on the training map."}</>}{" "}
        {info.learner_desc.round_hint}
      </p>

      {snap.finished && (
        <div className="callout">
          <Icon name="check" size={18} />
          <div>
            <b>Training stopped after {roundNoun} {snap.round}</b>
            <span>{snap.stop_reason}{snap.stop_kind === "error"
              ? " (details in the server's log). Keep training retries the round."
              : sides.length ? ". Next: test its versions against each other, or play it yourself." : ". Next: test it on maps it has never seen."}</span>
          </div>
          <button className="btn primary" onClick={onTest}><Icon name="test" /> Test it</button>
          <button className="btn secondary" onClick={() => ctl({ action: "play" })}
            title="The condition that stopped it is switched off">Keep training</button>
        </div>
      )}

      <div className="toolbar">
        {snap.running ? (
          <button className="btn primary wide" onClick={() => ctl({ action: "pause" })}><Icon name="pause" /> Pause</button>
        ) : (
          <button className="btn primary wide" onClick={() => ctl({ action: "play" })}>
            <Icon name="play" /> {snap.finished ? "Keep training" : snap.total_steps ? "Resume training" : "Start training"}
          </button>
        )}
        <button className="btn secondary icon-only" onClick={() => ctl({ action: "step", n: 1 })} title="One tick forward (pauses)">
          <Icon name="step" />
        </button>
        <SpeedControl speed={snap.speed} onChange={(s) => ctl({ action: "speed", speed: s })} />
      </div>

      <div className="project-body">
        <div className="project-main">
          <Stage world={info.world_desc.key} controls={<PlayControls snap={snap} ctl={ctl} />} render={(maxHeight, show) => (
            <World info={info} spec={spec} state={snap.world} brain={snap.brain} tags={snap.tags}
              focus={snap.focus} autoFocus={snap.auto_focus} size="main" maxHeight={maxHeight} show={show}
              onSelect={(i) => ctl({ action: "focus", focus: i })} />
          )}>
              <div>
                <h3>{cap(roundNoun)} {snap.round}</h3>
                <p>
                  {legs > 1 ? (
                    snap.batched ? (
                      <span className="legs" title="This round's maps, all run at once. Click one to watch it; ✓ = everyone there is out">
                        {snap.legs!.map((m, i) => (
                          <button key={m} className={`leg-btn ${snap.legs_done?.[i] ? "done" : ""} ${i === snap.leg ? "now" : ""}`}
                            onClick={() => ctl({ action: "watch", watch: i })}>{snap.legs_done?.[i] ? "✓ " : ""}{m}</button>
                        ))}
                      </span>
                    ) : (
                      <span className="legs" title="This round's maps, in order: every agent runs each one">
                        {snap.legs!.map((m, i) => (
                          <span key={m} className={i < snap.leg ? "done" : i === snap.leg ? "now" : ""}>{i < snap.leg ? "✓ " : ""}{m}</span>
                        ))}
                      </span>
                    )
                  ) : snap.map}
                  {" · "}{fmtTime(snap.t * info.world_desc.time_per_tick, unit)}
                  {record && <span className="record" title={`The fastest any ${noun} has finished ${snap.map}`}>
                    {" · "}record {fmtTime(record.time, unit)} <small>({roundNoun} {record.round})</small></span>}
                </p>
              </div>
              <AliveMeter alive={snap.alive} n={snap.n} noun={noun} all={snap.batched ? [snap.alive_all ?? 0, snap.n_all ?? 0] : undefined} />
          </Stage>
          <Progress view={view} />
        </div>

        <aside className="card inspector">
          <header className="card-head">
            <div>
              <h3>{sides.length ? cap(snap.focus_label) : `${cap(noun)} ${snap.focus_label}`}</h3>
              <p>score {fmt(snap.scores[snap.focus], 2)}{snap.done[snap.focus] ? " · out" : ""}</p>
            </div>
            {snap.n > 1 && (snap.auto_focus
              ? <span className="hint-chip">following the leader</span>
              : <button className="btn ghost sm" onClick={() => ctl({ action: "focus", focus: -1 })}>Follow the leader</button>)}
          </header>
          <Brain info={info} snap={snap} spec={spec} />
        </aside>
      </div>
    </>
  );
}

function AliveMeter({ alive, n, noun, all }: { alive: number; n: number; noun: string; all?: [number, number] }) {
  if (n <= 1) return <span className="hint-chip">{alive ? `${noun} going` : `${noun} done`}</span>;
  return (
    <div className="alive" title={all
      ? `${alive} of the ${n} on this map still going; ${all[0]} of ${all[1]} on all maps. The round ends when none are.`
      : `${alive} of ${n} still going; the round ends when none are`}>
      <span><b>{alive}</b> / {n} {noun}s still going{all && <small> · {all[0]} / {all[1]} on all maps</small>}</span>
      <div className="alive-bar"><div style={{ width: `${(alive / n) * 100}%` }} /></div>
    </div>
  );
}

function Progress({ view }: { view: Watched }) {
  const { info, snap, records } = view;
  // Where the curriculum moved on: a line on every chart at the first round of each new stage
  const stageMarks = useMemo(() => {
    const titles = new Map((info.world.plan?.stages ?? []).map((s) => [s.stage, s.title]));
    const out: { x: number; label: string; title: string }[] = [];
    records.forEach((r, i) => {
      if (r.stage !== undefined && i > 0 && r.stage !== records[i - 1].stage) {
        const t = titles.get(r.stage);
        out.push({ x: r.round, label: `stage ${r.stage}`, title: `Stage ${r.stage}${t ? ` · ${t}` : ""} from ${r.round}` });
      }
    });
    return out;
  }, [view.rev, records, info.world.plan]);
  const roundNoun = info.learner.round_noun;
  const sides = info.world_desc.sides ?? [];

  const series = useMemo<Series[]>(() => {
    if (!records.length) return [];
    const xs = records.map((r) => r.round);
    const win = Math.max(1, Math.round(records.length / (sides.length ? 25 : 50)));
    if (sides.length) { // a game: today's sides against each other, and each against older copies of the other
      const line = (id: string, label: string, color: string): Series => {
        const pts = records.filter((r) => r.stats?.[id] !== undefined);
        const ys = pts.map((r) => r.stats[id] * 100);
        return { id, label, color, points: downsample(pts.map((r) => r.round), win > 1 ? movingAverage(ys, win) : ys, 400) };
      };
      return [
        line("today", "today vs today", SERIES[2]),
        line("a_vs_past", `today's ${sides[0]}s vs older ${sides[1]}s`, SERIES[1]),
        line("b_vs_past", `older ${sides[0]}s vs today's ${sides[1]}s`, SERIES[0]),
      ].filter((s) => s.points.length);
    }
    const smooth = (ys: number[]) => (win > 1 ? movingAverage(ys, win) : ys);
    const out: Series[] = [
      { id: "best", label: win > 1 ? `best (avg of ${win})` : "best", color: SERIES[0], points: downsample(xs, smooth(records.map((r) => r.best)), 400) },
      { id: "mean", label: win > 1 ? `average (avg of ${win})` : "average", color: SERIES[2], points: downsample(xs, smooth(records.map((r) => r.mean)), 400) },
    ];
    if (records.every((r) => r.best === r.mean)) out.pop(); // one agent per round: best = average
    return out;
  }, [view.rev, records]);

  // The pieces the score is made of, as the world reports them: average per agent, per round.
  // They add up to the average score. Fixed colour per piece, in the order the world lists them.
  const partSeries = useMemo<Series[]>(() => {
    const names = Array.from(new Set(records.flatMap((r) => Object.keys(r.parts ?? {}))));
    const win = Math.max(1, Math.round(records.length / 50));
    return names.map((name, i) => {
      const pts = records.filter((r) => r.parts?.[name] !== undefined);
      const ys = pts.map((r) => r.parts![name]);
      return { id: `part-${name}`, label: name, color: SERIES[(i + 1) % SERIES.length],
        points: downsample(pts.map((r) => r.round), win > 1 ? movingAverage(ys, win) : ys, 400) };
    });
  }, [view.rev, records]);

  // Where a round's calculating time went, per part (deciding, the world, learning...)
  const profileSeries = useMemo<Series[]>(() => {
    const order = ["deciding", "world: sensors", "world: body", "world", "learning", "end of round", "best-policy check", "other"];
    const found = Array.from(new Set(records.flatMap((r) => Object.keys(r.profile ?? {}))));
    const names = [...order.filter((k) => found.includes(k)), ...found.filter((k) => !order.includes(k))];
    const label: Record<string, string> = { world: "world: the rest" };
    return names.map((name, i) => {
      const pts = records.filter((r) => r.profile);
      return { id: `prof-${name}`, label: label[name] ?? name, color: SERIES[i % SERIES.length],
        points: downsample(pts.map((r) => r.round), pts.map((r) => r.profile![name] ?? 0), 400) };
    });
  }, [view.rev, records]);

  // Fastest finish on each training map, per round: one line per map, fixed colour per map
  const unit = info.world_desc.time_unit;
  // Rounds that drove a map but where no one finished it are `missed`: dashed and ringed, not hidden.
  const drivenMaps = useMemo(() => [...new Set(records.flatMap((r) => r.maps ?? Object.keys(r.times ?? {})))], [view.rev, records]);
  const timeSeries = useMemo<Series[]>(() => drivenMaps.map((m, i) => {
    const pts: [number, number][] = [];
    const missed: number[] = [];
    for (const r of records) {
      if (!r.times || !(m in r.times)) continue; // not driven that round
      const t = r.times[m];
      if (t === null || t === undefined) missed.push(r.round);
      else pts.push([r.round, t]);
    }
    const points = downsample(pts.map((p) => p[0]), pts.map((p) => p[1]), 300);
    return { id: m, label: m, color: SERIES[i % SERIES.length], points, missed };
  }).filter((s) => s.points.length), [view.rev, records, drivenMaps]);
  const champion = snap.check?.total_time;
  const lastRecord = records[records.length - 1];
  // Finished rounds, plus the one under way: it ticks up live while training runs
  const pastTime = useMemo(() => records.reduce((t, r) => t + (r.wall ?? 0), 0), [view.rev, records]);
  const trainTime = pastTime + (snap.mode === "train" ? snap.round_wall ?? 0 : 0);

  const stop = snap.stop;
  const check = snap.check;
  const limit = Number(stop.max_rounds) || 0;
  const noun = info.world_desc.agent_noun;
  const legsPerRound = lastRecord?.maps?.length ?? snap.legs?.length ?? 1;
  const shortRound = ({ generation: "gen", episode: "ep" } as Record<string, string>)[roundNoun] ?? roundNoun;
  const conds: { key: string; label: string; detail: string; met?: boolean }[] = [];
  if (stop.when_solved) {
    conds.push({
      key: "s", label: "Solved",
      detail: `best policy completes all ${snap.legs?.length ?? 1} training map${(snap.legs?.length ?? 1) > 1 ? "s" : ""}` +
        (check ? ` · now ${check.solved} of ${check.of}` : " · checked once any agent succeeds"),
      met: !!check && check.solved === check.of,
    });
  }
  if (Number(stop.max_rounds) > 0) {
    conds.push({ key: "m", label: "Limit", detail: `${compact(snap.round)} of ${compact(Number(stop.max_rounds))} ${roundNoun}s` });
  }
  if (Number(stop.patience) > 0) {
    conds.push({
      key: "p", label: "Patience",
      detail: `${snap.round - snap.best_round} of ${stop.patience} ${roundNoun}s without a new best`,
    });
  }

  return (
    <section className="card">
      <header className="card-head">
        <div>
          <h3>Progress</h3>
          <p>{sides.length ? `${info.world_desc.outcome_label}, per ${roundNoun}` : `${info.world_desc.score_label}, per ${roundNoun}`}</p>
        </div>
        <dl className="stats">
          <div title={limit ? `${compact(snap.round)} ${roundNoun}s done; training stops at ${compact(limit)}` : `${roundNoun}s done`}>
            <dt>{roundNoun}s</dt>
            <dd>{compact(snap.round)}{limit > 0 && <small> / {compact(limit)}</small>}</dd>
          </div>
          {!sides.length && <div title={`The highest score any ${noun} has reached, in ${roundNoun} ${snap.best_round}`}>
            <dt>best score</dt>
            <dd>{fmt(snap.best_score, 2)}{snap.best_score != null && <small> {shortRound} {snap.best_round}</small>}</dd>
          </div>}
          {sides.length > 0 && lastRecord && (
            <div title={`Average over the last ${roundNoun}'s games`}>
              <dt>{info.world_desc.outcome_label}, last {roundNoun}</dt><dd>{Math.round(lastRecord.mean * 100)}%</dd>
            </div>
          )}
          {!sides.length && lastRecord && (
            <div title={`The average ${noun}'s score in the last ${roundNoun}. The gap to the best shows how much the ${noun}s still differ.`}>
              <dt>average, last {roundNoun}</dt><dd>{fmt(lastRecord.mean, 2)}</dd>
            </div>
          )}
          {!sides.length && lastRecord && legsPerRound > 0 && (
            <div title={`Last ${roundNoun}: of every ${noun} on every map, the share that reached the finish.` +
              (legsPerRound > 1 ? ` ${Math.round(lastRecord.success * 100)}% finished all ${legsPerRound} maps in one ${roundNoun}.` : "")}>
              <dt>runs finished</dt><dd>{Math.round((lastRecord.finish_rate ?? lastRecord.success) * 100)}%</dd>
            </div>
          )}
          {check && (
            <div title={`The best policy so far, running each training map once with no randomness (checked in ${roundNoun} ${check.round}):\n` +
              Object.entries(check.maps).map(([m, ok]) => `${m}: ${ok ? (check.times?.[m] != null ? fmtTime(check.times[m]!, unit) : "finished") : "didn't finish"}`).join("\n")}>
              <dt>best policy</dt>
              <dd>{check.solved}<small> / {check.of} maps{champion != null ? ` · ${fmtTime(champion, unit)}` : ""}</small></dd>
            </div>
          )}
          {trainTime > 0 && (
            <div title={`Real time spent training, all ${roundNoun}s (pauses don't count).` +
              (lastRecord?.wall != null ? ` The last ${roundNoun} took ${fmtDuration(lastRecord.wall)}; calculating it took ${fmtDuration(lastRecord.compute ?? 0)}, about what a ${roundNoun} takes at Max speed.` : "")}>
              <dt>training time</dt>
              <dd>{fmtDuration(trainTime)}{lastRecord?.wall != null && <small> {fmtDuration(lastRecord.wall)}/{shortRound}</small>}</dd>
            </div>
          )}
          {snap.stats.epsilon !== undefined && (
            <div title="Exploration: the chance of a random move instead of the best known one">
              <dt>ε</dt><dd>{fmt(snap.stats.epsilon, 3)}</dd>
            </div>
          )}
        </dl>
      </header>
      <LineChart series={series} height={190} legend directLabels={series.length > 1 && !sides.length} xLabel={roundNoun} yLabel={sides.length ? `% ${info.world_desc.outcome_label}` : "score"} markers={stageMarks}
        empty={`Each finished ${roundNoun} adds a point here`} />
      {info.learner_desc.chart_note && series.length > 1 && <p className="chart-note">{info.learner_desc.chart_note}</p>}
      {partSeries.length > 0 && (
        <div className="subchart">
          <h4>Score breakdown <span>average per {info.world_desc.agent_noun} · the parts add up to the average score</span></h4>
          <LineChart series={partSeries} height={170} legend directLabels={partSeries.length <= 4}
            xLabel={roundNoun} yLabel="score" markers={stageMarks} />
        </div>
      )}
      {timeSeries.length > 0 && (
        <div className="subchart">
          <h4>Fastest finish on each map <span>lower is faster · only {info.world_desc.agent_noun}s that finished count ·
            dashed line and ○ = no one finished it that {roundNoun}</span></h4>
          <LineChart series={timeSeries} height={170} legend={timeSeries.length > 1} directLabels={timeSeries.length > 1}
            xLabel={roundNoun} yLabel={unit === "s" ? "seconds" : unit} markers={stageMarks} />
        </div>
      )}
      {profileSeries.length > 0 && (
        <div className="subchart">
          <h4>Where the time goes <span>seconds of calculating per {roundNoun}, by part · about what a {roundNoun} takes at Max speed</span></h4>
          <LineChart series={profileSeries} height={170} legend directLabels={false}
            xLabel={roundNoun} yLabel="seconds" markers={stageMarks} />
        </div>
      )}
      <div className="stops">
        <span className="stops-title">Stops at whichever comes first</span>
        {conds.length ? (
          <div className="stop-list">
            {conds.map((c) => (
              <div key={c.key} className={`stop ${c.met ? "met" : ""}`}>
                <b>{c.label}</b><span>{c.detail}</span>
              </div>
            ))}
          </div>
        ) : <span className="muted">None set: it trains until you pause it. Add one in Settings.</span>}
      </div>
    </section>
  );
}

// ================================================================ test
function TestMode({ view, ctl, onError }: { view: Watched; ctl: Ctl; onError: (m: string) => void }) {
  const { info, snap, spec } = view;
  const World = worldView(info.world.key);
  const Brain = brainView(info.learner.viz);
  const evals = useEvals(view.id, snap.eval_count);
  const [busy, setBusy] = useState(false);
  const latest = evals[evals.length - 1];
  const byMap = new Map<string, MapResult>((latest?.results ?? []).map((r) => [r.map, r]));
  const noun = info.world_desc.agent_noun;
  const roundNoun = info.learner.round_noun;
  const map = snap.run_map ?? snap.map;
  const unseen = info.maps.test.includes(map);
  const unit = info.world_desc.time_unit;
  const policies: Policy[] = snap.run_policies ?? ["latest"];
  const labels = snap.run_labels ?? [];
  const racing = policies.length > 1;
  const focus = Math.min(snap.focus, policies.length - 1);
  const focusPolicy = policies[focus] ?? "latest";
  const last = snap.last_run && snap.last_run.map === map ? snap.last_run : null;
  const lastFocus = last?.results?.find((r) => r.policy === focusPolicy) ?? null;
  const saved = snap.snapshots ?? [];

  const evaluate = () => {
    setBusy(true);
    api.evaluate(view.id, focusPolicy).catch((e) => onError(e.message)).finally(() => setBusy(false));
  };
  // Picking a map waits for Play; "Start race" starts at once; restart keeps playing if it was
  const pick = (m: string, play = false) => ctl({ action: "mode", mode: "run", map: m, play });
  const choose = (ps: Policy[]) => ctl({ action: "mode", mode: "run", map, policies: ps.length ? ps : ["latest"], play: true });

  const chip = (m: string) => {
    const r = byMap.get(m);
    return (
      <button key={m} className={`map-chip ${m === map ? "on" : ""}`} onClick={() => pick(m)}
        title={r ? `Last evaluation: ${r.success ? `completed in ${fmtTime(r.time, unit)}` : "failed"}, score ${fmt(r.score, 2)}` : "Not evaluated yet"}>
        {r && <span className={`result ${r.success ? "ok" : "fail"}`}><Icon name={r.success ? "check" : "cross"} size={12} /></span>}
        {m}
        {r?.success && r.time != null && <small className="chip-time">{fmtTime(r.time, unit)}</small>}
      </button>
    );
  };

  return (
    <>
      <p className="mode-intro test">
        <b>Testing.</b> {racing
          ? <>Saved {roundNoun}s race each other, one {noun} each, with exploration and learning off. </>
          : <>Its best {info.learner.round_noun === "generation" ? noun : "policy"} alone, with exploration and learning off. </>}
        Training is paused. Maps under <i>Unseen</i> were never used for training:
        doing well there means it learned a skill, not the map.
      </p>

      <div className="toolbar">
        {snap.running ? (
          <button className="btn primary wide" onClick={() => ctl({ action: "pause" })}><Icon name="pause" /> Pause</button>
        ) : (
          <button className="btn primary wide" onClick={() => ctl({ action: "play" })}><Icon name="play" /> Play</button>
        )}
        <button className="btn secondary icon-only" title="Start this map again" onClick={() => pick(map, snap.running)}><Icon name="restart" /></button>
        <button className="btn secondary icon-only" title="One tick forward (pauses)" onClick={() => ctl({ action: "step", n: 1 })}><Icon name="step" /></button>
        <SpeedControl speed={snap.speed} onChange={(s) => ctl({ action: "speed", speed: s })} />
        <div className="toolbar-end">
          <button className="btn secondary" onClick={evaluate} disabled={busy}
            title={`Run ${labels[focus] ?? "it"} once on every map, training and unseen`}>
            <Icon name="test" /> {busy ? "Evaluating…" : racing ? `Evaluate ${labels[focus] ?? ""}` : "Evaluate on all maps"}
          </button>
        </div>
      </div>

      <div className="map-picker">
        <div className="map-group"><span>Training maps</span>{info.maps.train.map(chip)}</div>
        {info.maps.test.length > 0 && <div className="map-group unseen"><span>Unseen maps</span>{info.maps.test.map(chip)}</div>}
        <Lineup saved={saved} current={policies} roundNoun={roundNoun} every={Number(info.run?.snapshot_every) || undefined}
          onStart={choose} />
      </div>

      <div className="project-body">
        <div className="project-main">
          <Stage world={info.world_desc.key} controls={<PlayControls snap={snap} ctl={ctl} />} render={(maxHeight, show) => (
            <World info={info} spec={spec} state={snap.world} brain={snap.brain} tags={snap.tags} labels={labels}
              focus={focus} autoFocus={snap.auto_focus} size="main" maxHeight={maxHeight} show={show}
              onSelect={racing ? (i) => ctl({ action: "focus", focus: i }) : undefined} />
          )} footer={racing && last && (last.results?.length ?? 0) > 1 && (
            <div className="race-results">
              <span>Last run on {map}:</span>
              {last.results!.map((r) => (
                <span key={String(r.policy)} className={r.success ? "ok" : "fail"}>
                  <b>{r.label}</b> {r.success ? fmtTime(r.time, unit) : "didn't finish"}
                </span>
              ))}
            </div>
          )}>
              <div>
                <h3>{map} <span className={`tag ${unseen ? "test" : "train"}`}>{unseen ? "unseen" : "training map"}</span></h3>
                <p>{fmtTime(snap.t * info.world_desc.time_per_tick, unit)} · {labels[focus] ?? ""} score {fmt(snap.scores[focus], 2)}</p>
              </div>
              {lastFocus && (
                <span className={`last-run ${lastFocus.success ? "ok" : "fail"}`} title="How its last run on this map ended. It replays on a loop.">
                  <Icon name={lastFocus.success ? "check" : "cross"} size={13} />
                  {racing && <>{lastFocus.label}: </>}
                  {lastFocus.success ? `finished in ${fmtTime(lastFocus.time, unit)}` : "didn't finish"}
                </span>
              )}
              <span className="hint-chip">latest = after {roundNoun} {snap.round}</span>
          </Stage>
          <Evaluation info={info} evals={evals} latest={latest} round={snap.round} busy={busy}
            onEvaluate={evaluate} onPick={pick} current={map} />
        </div>
        <aside className="card inspector">
          <header className="card-head">
            <div>
              <h3>Its brain</h3>
              <p>{racing ? `${labels[focus]}, ` : ""}live, on {map}</p>
            </div>
          </header>
          <Brain info={info} snap={snap} spec={spec} />
        </aside>
      </div>
    </>
  );
}

/** Which policies race in Test mode. The pool is edited here and only sent with
 *  "Start race", so picking from a long list of saved generations stays cheap. */
const MAX_LINEUP = 8;
const sortPolicies = (ps: Policy[]) =>
  [...new Set(ps)].sort((a, b) => (a === "latest" ? 1e12 : a) - (b === "latest" ? 1e12 : b));

function Lineup({ saved, current, roundNoun, every, onStart }: {
  saved: SavedSnapshot[]; current: Policy[]; roundNoun: string; every?: number;
  onStart: (ps: Policy[]) => void;
}) {
  const [pool, setPool] = useState<Policy[]>(current);
  const key = current.join(",");
  useEffect(() => setPool(current), [key]); // the race that is on now
  // The best saved one: highest score that round (later wins a tie).
  const best = saved.reduce<SavedSnapshot | null>((b, s) => (!b || s.best >= b.best ? s : b), null);
  const dirty = sortPolicies(pool).join(",") !== key;
  const full = pool.length >= MAX_LINEUP;
  const add = (p: Policy) => !full && setPool(sortPolicies([...pool, p]));
  const remove = (p: Policy) => setPool(pool.filter((x) => x !== p));
  const label = (p: Policy) => (p === "latest" ? "latest" : `${roundNoun} ${p}`);
  const spread = () => {
    const k = Math.min(4, saved.length);
    const idx = [...Array(k).keys()].map((j) => Math.round((j * (saved.length - 1)) / Math.max(1, k - 1)));
    setPool(sortPolicies([...idx.map((j) => saved[j].round), ...(best ? [best.round] : []), "latest"]).slice(-MAX_LINEUP));
  };

  return (
    <div className="lineup">
      <span className="lineup-title" title={`A copy is saved every ${every || "N"} ${roundNoun}s (Settings)`}>Race lineup</span>
      <div className="lineup-pool">
        {pool.map((p) => (
          <span key={String(p)} className={`lineup-chip ${p === "latest" ? "latest" : ""}`}>
            {best && p === best.round && <span className="star" title="Best saved so far">★</span>}
            {label(p)}
            <button title={`Take ${label(p)} out`} onClick={() => remove(p)}><Icon name="cross" size={11} /></button>
          </span>
        ))}
        {pool.length === 0 && <small className="muted">Empty: add at least one.</small>}
      </div>
      <GenerationPicker saved={saved} pool={pool} best={best} roundNoun={roundNoun} full={full}
        onToggle={(p) => (pool.includes(p) ? remove(p) : add(p))} />
      {best && !pool.includes(best.round) && !full && (
        <button className="btn ghost small" onClick={() => add(best.round)} title={`${roundNoun} ${best.round}, score ${fmt(best.best, 2)}`}>
          ★ Add best
        </button>
      )}
      {saved.length > 1 && <button className="btn ghost small" onClick={spread} title="Evenly spaced from the first save to now, plus the best">Spread</button>}
      <div className="lineup-end">
        {dirty && <button className="btn ghost small" onClick={() => setPool(current)}>Undo</button>}
        <button className="btn primary small" disabled={!dirty || pool.length === 0} onClick={() => onStart(sortPolicies(pool))}>
          <Icon name="play" size={13} /> {pool.length > 1 ? "Start race" : "Start"}
        </button>
      </div>
    </div>
  );
}

/** A button that opens a list of every saved generation, newest first, with its score
 *  as a bar against the best. Click a row to put it in the pool or take it out. */
function GenerationPicker({ saved, pool, best, roundNoun, full, onToggle }: {
  saved: SavedSnapshot[]; pool: Policy[]; best: SavedSnapshot | null; roundNoun: string; full: boolean;
  onToggle: (p: Policy) => void;
}) {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const away = (e: MouseEvent) => { if (!box.current?.contains(e.target as Node)) setOpen(false); };
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    document.addEventListener("mousedown", away);
    document.addEventListener("keydown", esc);
    return () => { document.removeEventListener("mousedown", away); document.removeEventListener("keydown", esc); };
  }, [open]);
  const lo = Math.min(0, ...saved.map((s) => s.best));
  const hi = Math.max(lo + 1e-9, ...saved.map((s) => s.best));
  const row = (p: Policy, title: string, sub: string, score: number | null) => {
    const on = pool.includes(p);
    const isBest = best !== null && p === best.round;
    return (
      <button key={String(p)} role="menuitemcheckbox" aria-checked={on} className={`gp-row ${on ? "on" : ""}`}
        disabled={!on && full} onClick={() => onToggle(p)}>
        <span className="gp-check">{on && <Icon name="check" size={12} />}</span>
        <span className="gp-name">{title}{isBest && <span className="gp-best">★ best</span>}</span>
        <span className="gp-bar">{score !== null && <i style={{ width: `${((score - lo) / (hi - lo)) * 100}%` }} />}</span>
        <span className="gp-score">{sub}</span>
      </button>
    );
  };
  return (
    <div className="gp" ref={box}>
      <button className={`btn secondary small ${open ? "on" : ""}`} onClick={() => setOpen(!open)} aria-haspopup="menu" aria-expanded={open}>
        <Icon name="plus" size={12} /> Add {roundNoun}s
        <span className="gp-count">{saved.length}</span>
      </button>
      {open && (
        <div className="gp-panel" role="menu">
          <header>
            <b>Saved {roundNoun}s</b>
            <span>{full ? "lineup full (8)" : "score that round"}</span>
          </header>
          <div className="gp-list">
            {row("latest", "latest", "today", null)}
            {saved.length === 0 && <p className="muted small gp-empty">None saved yet. They're kept while it trains.</p>}
            {[...saved].reverse().map((s) => row(s.round, `${roundNoun} ${s.round}`, fmt(s.best, 2), s.best))}
          </div>
        </div>
      )}
    </div>
  );
}

function Evaluation({ info, evals, latest, round, busy, onEvaluate, onPick, current }: {
  info: Watched["info"]; evals: EvalResult[]; latest: EvalResult | undefined; round: number; busy: boolean;
  onEvaluate: () => void; onPick: (m: string) => void; current: string;
}) {
  const World = worldView(info.world.key);
  const roundNoun = info.learner.round_noun;
  const [sel, setSel] = useState<number | null>(null);
  const shown = evals.find((e) => e.id === sel) ?? latest;
  useEffect(() => setSel(null), [latest?.id]);

  if (!shown?.results) {
    return (
      <section className="card empty-card">
        <h3>Evaluation</h3>
        <p>Run its best policy once on every map, training and unseen, and see where it succeeds.</p>
        <button className="btn primary" onClick={onEvaluate} disabled={busy}><Icon name="test" /> {busy ? "Evaluating…" : "Evaluate on all maps"}</button>
      </section>
    );
  }
  const count = (split: "train" | "test") => {
    const rs = shown.results!.filter((r) => r.split === split);
    return { ok: rs.filter((r) => r.success).length, of: rs.length };
  };
  const tr = count("train");
  const te = count("test");
  const unit = info.world_desc.time_unit;
  const ofSnapshot = shown.policy !== undefined && shown.policy !== "latest";
  const stale = !ofSnapshot && shown.id === latest?.id && round > shown.at_round;

  return (
    <section className="card">
      <header className="card-head">
        <div>
          <h3>Evaluation #{shown.id}</h3>
          <p>
            {ofSnapshot ? <>saved {roundNoun} {shown.at_round}</> : <>after {roundNoun} {shown.at_round}</>}
            {stale && <> · it has trained {round - shown.at_round} more {roundNoun}s since, <a onClick={onEvaluate}>run again</a></>}
          </p>
        </div>
        <div className="score-tiles">
          <div className="tile"><span>Training maps</span><b>{tr.ok}<small> / {tr.of}</small></b>
            {shown.train_time != null && <em title="Total over the training maps">{fmtTime(shown.train_time, unit)}</em>}</div>
          {te.of > 0 && <div className={`tile ${te.ok === te.of ? "good" : te.ok === 0 ? "bad" : ""}`}><span>Unseen maps</span><b>{te.ok}<small> / {te.of}</small></b>
            {shown.test_time != null && <em title="Total over the unseen maps">{fmtTime(shown.test_time, unit)}</em>}</div>}
        </div>
      </header>
      <div className="map-grid">
        {shown.results.map((r) => (
          <button key={r.map} className={`map-card ${r.success ? "ok" : "fail"} ${r.map === current ? "on" : ""}`}
            onClick={() => onPick(r.map)} title="Watch it on this map">
            <World info={info} spec={r.spec} state={r.frame} focus={0} size="thumb" />
            <div className="map-meta">
              <b>{r.map}</b>
              <span className={`tag ${r.split}`}>{r.split === "train" ? "training" : "unseen"}</span>
            </div>
            <div className={`map-result ${r.success ? "ok" : "fail"}`}>
              <Icon name={r.success ? "check" : "cross"} size={13} />
              {r.success ? "finished in" : "failed after"} {fmtTime(r.time ?? r.ticks * info.world_desc.time_per_tick, unit)}
            </div>
          </button>
        ))}
      </div>
      {evals.length > 1 && (
        <details className="history">
          <summary>Earlier evaluations ({evals.length - 1})</summary>
          <table className="table">
            <thead><tr><th>#</th><th className="n">{roundNoun}</th><th className="n">training</th><th className="n">unseen</th><th className="n">time, training maps</th></tr></thead>
            <tbody>
              {[...evals].reverse().map((e) => (
                <tr key={e.id} className={e.id === shown.id ? "sel" : ""} onClick={() => setSel(e.id)}>
                  <td>{e.id}</td><td className="n">{e.at_round}{e.policy !== undefined && e.policy !== "latest" ? " (saved)" : ""}</td>
                  <td className="n">{e.train_success === null ? "–" : `${Math.round(e.train_success * 100)}%`}</td>
                  <td className="n">{e.test_success === null ? "–" : `${Math.round(e.test_success * 100)}%`}</td>
                  <td className="n">{fmtTime(e.train_time, unit)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}
    </section>
  );
}

// ================================================================ settings
function Settings({ view, catalog, onError }: { view: Watched; catalog: Catalog; onError: (m: string) => void }) {
  const { info, snap } = view;
  const [world, setWorld] = useState<Config>(info.world.config);
  const [learner, setLearner] = useState<Config>(info.learner.config);
  const [stop, setStop] = useState<Config>(snap.stop);
  const [run, setRun] = useState<Config>(info.run ?? {});
  const [pending, setPending] = useState<string[]>([]);
  const [tab, setTab] = useState<"world" | "learner" | "run">("world");
  const timer = useRef<number>();
  const queued = useRef<{ world: Config; learner: Config; stop: Config; run: Config }>({ world: {}, learner: {}, stop: {}, run: {} });

  useEffect(() => setPending([]), [snap.generation]); // a reset applies pending edits
  useEffect(() => setStop(snap.stop), [JSON.stringify(snap.stop)]);

  // Sliders fire many changes: merge them and send once things settle.
  const send = (part: "world" | "learner" | "stop" | "run", name: string, v: number | string | boolean) => {
    queued.current[part][name] = v;
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => {
      const payload = queued.current;
      queued.current = { world: {}, learner: {}, stop: {}, run: {} };
      api.config(view.id, payload).then((r) => setPending((p) => [...new Set([...p, ...r.pending_reset])]), (e) => onError(e.message));
    }, 250);
  };
  const note = (p: { live: boolean; name: string }) =>
    p.live ? undefined : pending.includes(p.name) ? "applies on reset" : "on reset";
  const d = info.defaults;
  const differs = (now: Config, def: Config) => Object.keys(def).some((k) => k in now && now[k] !== def[k]);
  const anyChanged = differs(world, d.world) || differs(learner, d.learner) || differs(stop, d.stop) || differs(run, d.run);
  const restoreAll = () => {
    setWorld({ ...world, ...d.world }); setLearner({ ...learner, ...d.learner }); setStop({ ...stop, ...d.stop }); setRun({ ...run, ...d.run });
    api.config(view.id, d).then((r) => setPending((p) => [...new Set([...p, ...r.pending_reset])]), (e) => onError(e.message));
  };

  return (
    <div className="settings">
      <div className="settings-intro">
        <p className="muted small">
          Saved with the project as you change them, so they're still here when you reopen it. Most apply at once; ones
          marked <span className="note">on reset</span> change the shape of things and wait for a reset. Defaults come from
          the project's definition in code.
        </p>
        <button className="btn secondary small" disabled={!anyChanged} onClick={restoreAll}
          title="Every setting back to the project's definition in code">
          <Icon name="restart" size={12} /> Restore all defaults
        </button>
      </div>
      <Segmented label="Settings" value={tab} onChange={setTab} options={[
        { value: "world", label: info.world.title },
        { value: "learner", label: `${info.learner.title} model` },
        { value: "run", label: "Run" },
      ]} />
      {tab === "world" && (
        <ParamGroup title={info.world.title} subtitle="The same for every model of this project: what they train on, sense and are scored by"
          params={info.world_desc.params} values={world} note={note} fallback={d.world}
          onChange={(k, v) => { setWorld((c) => ({ ...c, [k]: v })); send("world", k, v); }} />
      )}
      {tab === "learner" && (
        <ParamGroup title={info.learner.title} subtitle="How this model learns: only this model has these"
          params={info.learner_desc.params} values={learner} note={note} fallback={d.learner}
          onChange={(k, v) => { setLearner((c) => ({ ...c, [k]: v })); send("learner", k, v); }} />
      )}
      {tab === "run" && (<>
      <ParamGroup title="Stop conditions" subtitle="Training stops at whichever comes first." params={catalog.stop_params} values={stop} fallback={d.stop}
        onChange={(k, v) => { setStop((c) => ({ ...c, [k]: v })); send("stop", k, v); }} />
      <ParamGroup title="Saved generations" subtitle={`Copies to race in Test mode · ${snap.snapshots?.length ?? 0} saved in data/${info.scenario ?? "…"}/${view.id}/snapshots`}
        params={catalog.run_params} values={run} fallback={d.run}
        onChange={(k, v) => { setRun((c) => ({ ...c, [k]: v })); send("run", k, v); }} />
      <section className="param-group danger">
        <header><h4>Danger zone</h4></header>
        <div className="danger-row">
          <div><b>Reset training</b><p>Back to an untrained learner. Clears progress, evaluations and saved generations; settings stay.</p></div>
          <button className="btn danger" onClick={() => {
            if (confirm(`Reset "${info.name}"? Its training history and evaluations are erased. This can't be undone.`)) {
              api.control(view.id, { action: "reset" }).catch((e) => onError(e.message));
            }
          }}>Reset</button>
        </div>
      </section>
      </>)}
    </div>
  );
}
