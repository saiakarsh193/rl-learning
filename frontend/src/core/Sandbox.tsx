// The sandbox of a scenario: race saved policies from any of its models on one
// track, and drive a car yourself. Nothing learns here; it only reads the models'
// saved data. Changing the track or the lineup puts the cars back on the grid.
//
//   top      track: a preset (the models' own tracks) or a custom one (style, seed,
//            shape settings), the lineup, and the race's options: laps, obstacles, and
//            whether cars collide and see each other
//   centre   the race (full screen with F), then the results
//   right    the brain of the car you're following, whichever model it is

import { useEffect, useRef, useState } from "react";
import {
  api, drive, type Entrant, type ParamSpec, type Policy, type RaceOptions, type SandboxInfo, type SandboxOption,
  type SandboxSnap, useLab,
} from "./api";
import { Icon, ParamField, Segmented, SpeedControl, Toggle } from "./controls";
import { fmt, fmtTime } from "./lib";
import { Stage } from "./ProjectView";
import { brainView, driverView, worldView } from "./views";

type Props = { scenario: string; onError: (e: string) => void; onChapter: (slug: string) => void };

export function SandboxView({ scenario, onError, onChapter }: Props) {
  const { watched } = useLab();
  const [busy, setBusy] = useState(false);
  if (!watched || watched.id !== `sandbox:${scenario}`) return <div className="empty">Loading…</div>;
  const info = watched.info as unknown as SandboxInfo;
  const snap = watched.snap as unknown as SandboxSnap;
  const spec = watched.spec;

  const ctl = (action: string, extra: object = {}) =>
    api.sandboxControl(scenario, { action, ...extra }).catch((e) => onError(e.message));
  const setup = (body: { map?: string; entrants?: Entrant[]; human?: boolean; race?: Partial<RaceOptions> }) => {
    setBusy(true);
    api.sandboxSetup(scenario, body).catch((e) => onError(e.message)).finally(() => setBusy(false));
  };
  const lineup: Entrant[] = snap.entrants.filter((e) => e.run !== "you").map((e) => ({ run: e.run, policy: e.policy }));
  const human = snap.entrants.some((e) => e.run === "you");
  const race = snap.race;

  return (
    <div className="project sandbox">
      <header className="project-head">
        <div>
          <h1>Sandbox</h1>
          <p className="muted">
            {info.title}: race saved models against each other, and against you. Nothing learns here.
            {" "}<a className="chapter-link" onClick={() => onChapter(scenario)}><Icon name="book" size={13} /> Read its chapter</a>
          </p>
        </div>
      </header>

      <div className="sandbox-setup card">
        <TrackPicker info={info} current={snap.map} busy={busy} onPick={(map) => setup({ map })} />
        <div className="sb-lineup">
          <span className="sb-label">Lineup</span>
          <div className="lineup-pool">
            {snap.entrants.length === 0 && <span className="muted small">No cars yet: add some saved models.</span>}
            {snap.entrants.map((e, i) => (
              <span key={i} className={`lineup-chip ${e.run === "you" ? "you" : ""}`}>
                {e.label}
                <button aria-label={`Remove ${e.label}`} onClick={() => e.run === "you"
                  ? setup({ human: false })
                  : setup({ entrants: lineup.filter((_, j) => j !== i) })}>
                  <Icon name="close" size={11} />
                </button>
              </span>
            ))}
          </div>
          <ModelPicker options={info.options} lineup={lineup} full={snap.entrants.length >= info.max_entrants}
            onAdd={(e) => setup({ entrants: [...lineup, e] })} />
          {lineup.length > 0 && (
            <button className="btn ghost small" disabled={busy} onClick={() => setup({ entrants: [] })}
              title="Take every model's car off the grid (your own car stays if you're driving)">
              <Icon name="trash" size={12} /> Clear lineup
            </button>
          )}
        </div>
        <div className="sb-lineup">
          <span className="sb-label">Race</span>
          <NumberBox label="Laps" title="How many laps every car drives (1–20)" value={race.laps} min={1} max={20}
            disabled={busy} onChange={(laps) => setup({ race: { laps } })} />
          <span className="sb-divider" />
          <Toggle checked={!!race.obstacles} onChange={(v) => setup({ race: { obstacles: v ? 1 : 0 } })} label="Obstacles" />
          {!!race.obstacles && (
            <>
              <NumberBox label="per km" title="How many barrels and boxes stand on each kilometre of track (1–20)"
                value={race.obstacles_per_km} min={1} max={20} disabled={busy}
                onChange={(n) => setup({ race: { obstacles_per_km: n } })} />
              <button className="btn ghost small" disabled={busy} title="Move them to new random spots"
                onClick={() => setup({ race: { spots: (race.spots + 1) % 10000 } })}>
                <Icon name="shuffle" size={13} /> Shuffle
              </button>
            </>
          )}
          <span className="sb-divider" />
          <span title="Cars bump into each other instead of passing through. They start on a staggered grid, in lineup order.">
            <Toggle checked={!!race.collisions} onChange={(v) => setup({ race: { collisions: v ? 1 : 0 } })} label="Cars collide" />
          </span>
          <span title="Each car's distance sensors stop at the other cars, as they do at walls and obstacles">
            <Toggle checked={!!race.see_cars} onChange={(v) => setup({ race: { see_cars: v ? 1 : 0 } })} label="Sensors see other cars" />
          </span>
          <div className="sb-you">
            <Toggle checked={human} onChange={(v) => setup({ human: v })} label="Drive a car yourself" />
          </div>
        </div>
      </div>

      <div className="project-body">
        <div className="project-main">
          <Stage pinControls world={info.world_desc.key} controls={<RaceControls snap={snap} human={human} ctl={ctl} />} render={(maxHeight, show) => {
            const World = worldView(info.world_desc.key);
            return (
              <World info={info as any} spec={spec} state={snap.world} focus={snap.focus} autoFocus={snap.auto_focus}
                size="main" maxHeight={maxHeight} labels={snap.labels} show={show}
                onSelect={(i) => ctl("focus", { focus: i })} />
            );
          }} footer={human && <Keys snap={snap} />}>
            <div>
              <h3>{snap.map}</h3>
              <p>{fmtTime(snap.seconds, "s")} · {snap.entrants.length} car{snap.entrants.length === 1 ? "" : "s"}
                {snap.entrants.length > 0 && <> · {snap.alive} still going</>}</p>
            </div>
          </Stage>
          {snap.results && <Results snap={snap} />}
        </div>
        <aside className="card inspector">
          <FocusBrain info={info} snap={snap} spec={spec} />
        </aside>
      </div>
      {human && <Keyboard onToggle={() => ctl(snap.running ? "pause" : "play")} />}
      {human && driverView(info.world_desc.key) && (
        <DriverPanel info={info} snap={snap} spec={spec} onClose={() => setup({ human: false })}
          onToggle={() => ctl(snap.running ? "pause" : "play")} onRestart={() => ctl("restart")} />
      )}
    </div>
  );
}

/** A small number field that applies on Enter or when you leave it, and snaps back if it's out of range. */
function NumberBox({ label, title, value, min, max, disabled, onChange }: {
  label: string; title: string; value: number; min: number; max: number; disabled?: boolean; onChange: (n: number) => void;
}) {
  return (
    <label className="sb-num" title={title}>
      <span>{label}</span>
      <input type="number" min={min} max={max} key={value} defaultValue={value} disabled={disabled}
        onKeyDown={(e) => { if (e.key === "Enter") (e.target as HTMLInputElement).blur(); }}
        onBlur={(e) => {
          const n = Math.round(Number(e.target.value));
          if (n >= min && n <= max && n !== value) onChange(n);
          else e.target.value = String(value);
        }} />
    </label>
  );
}

function RaceControls({ snap, human, ctl }: { snap: SandboxSnap; human: boolean; ctl: (a: string, x?: object) => void }) {
  const over = !!snap.results;
  return (
    <div className="sb-controls">
      {snap.running
        ? <button className="btn primary small" onClick={() => ctl("pause")}><Icon name="pause" size={13} /> Pause</button>
        : <button className="btn primary small" onClick={() => ctl("play")} disabled={!snap.entrants.length}>
            <Icon name="play" size={13} /> {over ? "Race again" : snap.t ? "Resume" : "Start race"}
          </button>}
      <button className="btn secondary small" onClick={() => ctl("restart")} disabled={!snap.t}><Icon name="restart" size={13} /> Back to the grid</button>
      {human && snap.human_driving
        ? <span className="hint-chip">1× while you drive</span>
        : <SpeedControl speed={snap.speed} onChange={(s) => ctl("speed", { speed: s || 16 })} />}
    </div>
  );
}

/** A track name: "circuit 42", or with shape settings "circuit 42 · size 1.5, corners 18".
 *  A yes/no setting is its bare name: "circuit 42 · clockwise". Shape values are numbers
 *  (yes/no as 1/0) so the sliders and toggles share one record. */
function parseTrack(name: string) {
  const [head, tail = ""] = name.split(" · ");
  const [style = "circuit", seed = ""] = head.split(" ");
  const shape: Record<string, number> = {};
  for (const item of tail.split(",").map((x) => x.trim()).filter(Boolean)) {
    const [k, v] = item.split(" ");
    if (k && v === undefined) shape[k] = 1;
    else if (k && Number.isFinite(Number(v))) shape[k] = Number(v);
  }
  return { style, seed, shape };
}

const asNumber = (v: unknown) => (typeof v === "boolean" ? Number(v) : Number(v));

function trackName(style: string, seed: string, params: ParamSpec[], shape: Record<string, number>) {
  const changed = params.filter((p) => shape[p.name] !== undefined && shape[p.name] !== asNumber(p.default))
    .map((p) => (p.kind === "bool" ? (shape[p.name] ? p.name : "") : `${p.name} ${Number(shape[p.name].toFixed(2))}`))
    .filter(Boolean);
  return `${style} ${Number(seed)}` + (changed.length ? ` · ${changed.join(", ")}` : "");
}

/** Two ways to pick a track: a preset (the tracks the models train and test on), or a
 *  custom one built from a style, a seed and that style's shape settings. */
function TrackPicker({ info, current, busy, onPick }: {
  info: SandboxInfo; current: string; busy: boolean; onPick: (m: string) => void;
}) {
  const known = [...info.maps.train, ...info.maps.test];
  const now = parseTrack(current);
  const [style, setStyle] = useState(now.style);
  const [seed, setSeed] = useState(now.seed);
  const [shape, setShape] = useState<Record<string, number>>(now.shape);
  const [help, setHelp] = useState(false);
  // Whatever track is on (a preset, or one built here) fills in the custom panel
  useEffect(() => {
    const t = parseTrack(current);
    setStyle(t.style); setSeed(t.seed); setShape(t.shape);
  }, [current]);

  const params = info.track_params?.[style] ?? [];
  const value = (p: ParamSpec) => shape[p.name] ?? asNumber(p.default);
  const valid = /^\d{1,9}$/.test(seed.trim());
  const name = valid ? trackName(style, seed.trim(), params, shape) : "";
  const changed = params.some((p) => value(p) !== p.default);
  const build = () => valid && onPick(name);
  const random = () => {
    const n = String(100 + Math.floor(Math.random() * 9900));
    setSeed(n);
    onPick(trackName(style, n, params, shape));
  };

  return (
    <div className="sb-tracks">
      <div className="sb-track">
        <span className="sb-label">Track</span>
        <select className="select small" value={known.includes(current) ? current : ""} aria-label="Preset track"
          onChange={(e) => e.target.value && onPick(e.target.value)}>
          <option value="" disabled>{known.includes(current) ? "Presets" : `Custom: ${current}`}</option>
          <optgroup label="Training tracks">{info.maps.train.map((m) => <option key={m}>{m}</option>)}</optgroup>
          <optgroup label="Unseen tracks">{info.maps.test.map((m) => <option key={m}>{m}</option>)}</optgroup>
        </select>
        <span className="muted small">the tracks the models train and test on</span>
      </div>

      <div className="sb-custom">
        <div className="sb-custom-row">
          <span className="sb-label">Custom</span>
          <button className={`btn ghost small icon-only ${help ? "on" : ""}`} onClick={() => setHelp((h) => !h)}
            title="How tracks are built, and what each setting means" aria-label="How tracks are built" aria-expanded={help}>
            <Icon name="info" size={15} />
          </button>
          <Segmented size="sm" label="Track style" value={style} onChange={(s) => { setStyle(s); setShape({}); }}
            options={info.styles.map((s) => ({ value: s, label: s }))} />
          <span className="sb-seed" title={`The same style, seed and settings always build the same track. ${style} 1, 2, 3… with default settings are the presets.`}>
            <span className="muted small">seed</span>
            <input inputMode="numeric" aria-label="Track seed" value={seed} placeholder="e.g. 42"
              onChange={(e) => setSeed(e.target.value.replace(/[^0-9]/g, ""))}
              onKeyDown={(e) => { if (e.key === "Enter") build(); e.stopPropagation(); }} />
          </span>
          <button className="btn secondary small" onClick={random} disabled={busy} title="A new random seed, with these settings">
            <Icon name="restart" size={12} /> Random seed
          </button>
          {changed && <button className="btn ghost small" onClick={() => setShape({})}>Default shape</button>}
          <button className="btn primary small" onClick={build} disabled={busy || !valid || name === current}>
            {busy ? "Building…" : "Build track"}
          </button>
        </div>
        {help && <TrackHelp style={style} />}
        {params.length > 0 && (
          <div className="sb-shape">
            {params.map((p) => (
              <div key={p.name} title={p.help}>
                <ParamField spec={{ ...p, help: "" }} value={p.kind === "bool" ? Boolean(value(p)) : value(p)} fallback={p.default}
                  onChange={(v) => setShape((sh) => ({ ...sh, [p.name]: asNumber(v) }))} />
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

/** The (i) panel: how the generator builds a track, and every setting in plain words. */
function TrackHelp({ style }: { style: string }) {
  return (
    <div className="sb-help">
      <div>
        <h5>Seed and style</h5>
        <p><b>Seed</b> is a number that makes all the random choices. The same seed with the same settings builds
          the same track every time; change it for a different track of the same kind.</p>
        <p><b>Loop</b>: a smooth, wobbly ring. No straights, no sharp corners. <b>Circuit</b>: like a real race
          track, straights joined by corners, some of them very sharp.</p>
      </div>
      {style === "circuit" ? (
        <div>
          <h5>How a circuit is built</h5>
          <ol>
            <li><b>Corners</b>: dots are scattered round a circle, and the track will join them up. This setting is
              how many. <b>0 means "let the seed choose"</b>, somewhere from 9 to 14.</li>
            <li><b>Hairpins</b>: some dots are pulled in towards the middle, so the track doubles back on itself
              there. That makes a <i>hairpin</i>, a U-turn you must brake hard for. This is the share of dots
              pulled in: 0 = none, 0.35 = about a third.</li>
            <li>Each corner is rounded off: very sharp ones become tight bends, gentle ones become fast
              <i> sweepers</i>.</li>
            <li><b>Chicanes</b>: a long straight may get a <i>chicane</i>, a quick left-right wiggle in the middle
              of it. It isn't one of the corners above; it's extra, added on a straight to stop cars going flat
              out all the way. This is the chance each long straight gets one: 0 = never, 1 = every time.</li>
          </ol>
        </div>
      ) : (
        <div>
          <h5>How a loop is built</h5>
          <p>Start with a circle, then add waves round its edge, the way a wobbly ring is drawn.</p>
          <ul>
            <li><b>Turns</b>: how many waves. More waves, more bends round the lap.</li>
            <li><b>Curviness</b>: how deep the waves are. Deeper waves mean tighter bends; 1 is normal.</li>
          </ul>
        </div>
      )}
      <div>
        <h5>For both</h5>
        <p><b>Size</b> scales the track's outline. 1 is the size the models train on; 2 makes the straights between
          corners twice as long. The corners stay as tight, and the road stays the same width.</p>
        <p><b>Width</b> is the metres between the walls. Corners are sized in track widths, so a narrower
          track also has tighter ones, and the same seed gives a somewhat different track. Narrower is harder.</p>
        <p><b>Clockwise</b> mirrors the track so it runs the other way round. Tracks are built anticlockwise,
          so they turn left more than right; a clockwise one turns right more, so every left-hander becomes a
          right-hander. Some of the training tracks run clockwise for that reason.</p>
        <p>The defaults (size 1, width 10, {style === "circuit" ? "corners 0, hairpins 0.35, chicanes 0.55" : "turns 8, curviness 1"},
          anticlockwise) build the same kind of track the models train and test on. If no track fits your settings, try another
          seed, a bigger size, or fewer corners.</p>
      </div>
    </div>
  );
}

/** Pick saved policies from every run: grouped by run (labelled with its model), newest first, with their score. */
function ModelPicker({ options, lineup, full, onAdd }: {
  options: SandboxOption[]; lineup: Entrant[]; full: boolean; onAdd: (e: Entrant) => void;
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
  const all = options.flatMap((o) => o.policies.map((p) => p.best ?? 0));
  const lo = Math.min(0, ...all);
  const hi = Math.max(lo + 1e-9, ...all);
  const count = (r: string, p: Policy) => lineup.filter((e) => e.run === r && e.policy === p).length;
  // Runs start folded: with many runs and many saved generations, a flat list is unusable
  const [expanded, setExpanded] = useState<Set<string>>(new Set());
  const toggle = (run: string) => setExpanded((prev) => {
    const next = new Set(prev);
    if (next.has(run)) next.delete(run); else next.add(run);
    return next;
  });
  return (
    <div className="gp" ref={box}>
      <button className={`btn secondary small ${open ? "on" : ""}`} onClick={() => setOpen(!open)} disabled={full}>
        <Icon name="plus" size={12} /> Add a car
      </button>
      {open && (
        <div className="gp-panel sb-panel" role="menu">
          {options.length === 0 && <p className="muted small gp-empty">No runs yet: start one from the sidebar.</p>}
          {options.map((o) => {
            const latest = o.policies.find((p) => p.policy === "latest");
            const inLineup = lineup.filter((e) => e.run === o.run).length;
            const isOpen = expanded.has(o.run);
            return (
              <div key={o.run} className={`sb-model ${isOpen ? "open" : ""}`}>
                {/* The run's row: click to see every saved generation; "latest" adds its latest at once */}
                <header className="sb-run" onClick={() => toggle(o.run)} title={isOpen ? "Hide its saved generations" : "Show its saved generations"}>
                  <span className="sb-caret"><Icon name="chevron" size={12} /></span>
                  <b>{o.name}</b><span className="model-chip"><i />{o.model_name}</span>
                  {o.outdated.length > 0 && <span className="old-chip" title={o.outdated.join(", ")}>older code</span>}
                  {inLineup > 0 && <b className="sb-n" title="Cars of this run in the lineup">{inLineup}</b>}
                  <span className="sb-spacer" />
                  {latest ? (
                    <button className="btn secondary small sb-now" disabled={full}
                      title={`Add ${o.name}'s latest policy (${latest.label}), best ${latest.best !== null ? fmt(latest.best, 2) : "–"}`}
                      onClick={(ev) => { ev.stopPropagation(); onAdd({ run: o.run, policy: latest.policy }); }}>
                      <Icon name="plus" size={11} /> latest
                    </button>
                  ) : <span className="muted small">not trained</span>}
                </header>
                {isOpen && (
                  <div className="gp-list">
                    {o.policies.length === 0 && <p className="muted small gp-empty">Nothing saved yet: train it first.</p>}
                    {o.policies.map((p) => {
                      const n = count(o.run, p.policy);
                      return (
                        <button key={String(p.policy)} className="gp-row" disabled={full}
                          onClick={() => { onAdd({ run: o.run, policy: p.policy }); }}>
                          <span className="gp-check">{n > 0 && <b className="sb-n">{n}</b>}</span>
                          <span className="gp-name">{p.label}</span>
                          <span className="gp-bar">{p.best !== null && <i style={{ width: `${((p.best - lo) / (hi - lo)) * 100}%` }} />}</span>
                          <span className="gp-score">{p.best !== null ? fmt(p.best, 2) : "–"}</span>
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

function Results({ snap }: { snap: SandboxSnap }) {
  return (
    <section className="card">
      <header className="card-head"><div><h3>Results</h3><p>{snap.map}</p></div></header>
      <ol className="sb-results">
        {snap.results!.map((r, k) => (
          <li key={r.index} className={r.success ? "ok" : "fail"}>
            <span className="pos">{r.success ? k + 1 : "–"}</span>
            <b>{r.label}</b>
            <span>{r.success ? fmtTime(r.time, "s") : `out: ${r.event ?? "didn't finish"}`}</span>
            <span className="muted">score {fmt(r.score, 2)}</span>
          </li>
        ))}
      </ol>
    </section>
  );
}

function FocusBrain({ info, snap, spec }: { info: SandboxInfo; snap: SandboxSnap; spec: any }) {
  const e = snap.entrants[snap.focus];
  if (!e) return <div className="brain muted">Add cars to the lineup, then start the race.</div>;
  if (e.run === "you") {
    const h = snap.human ?? [0, 0, 0];
    return (
      <div className="brain">
        <section>
          <h4>You</h4>
          <p className="small muted">No network: your own eyes and reflexes. The cars you race only see their {info.obs_labels.length} numbers.</p>
          <div className="dists">
            {["steer", "throttle", "brake"].map((name, k) => (
              <div key={name} className="dist"><span className="gauge-label">{name}</span>
                <div className="dist-track">
                  {k === 0 && <div className="gauge-mid" />}
                  <div className="dist-mean" style={{ left: `${((Math.max(-1, Math.min(1, k === 0 ? -h[k] : h[k] * 2 - 1)) + 1) / 2) * 100}%` }} />
                </div>
                <b>{fmt(h[k], 2)}</b><span />
              </div>
            ))}
          </div>
        </section>
      </div>
    );
  }
  const Brain = brainView(e.viz);
  return (
    <>
      <header className="card-head"><div><h3>{e.label}</h3><p>its network, live</p></div></header>
      <Brain info={{ ...info, obs_labels: e.obs_labels ?? info.obs_labels, obs_groups: e.obs_groups ?? info.obs_groups } as any}
        snap={snap as any} spec={spec} />
    </>
  );
}

/** Arrow keys or WASD drive; space starts and pauses. Sent on every change. */
export function Keyboard({ onToggle }: { onToggle: () => void }) {
  const held = useRef(new Set<string>());
  const toggle = useRef(onToggle);
  toggle.current = onToggle;
  useEffect(() => {
    const map: Record<string, string> = {
      ArrowLeft: "left", a: "left", A: "left", ArrowRight: "right", d: "right", D: "right",
      ArrowUp: "up", w: "up", W: "up", ArrowDown: "down", s: "down", S: "down",
    };
    const send = () => {
      const k = held.current;
      drive((k.has("left") ? 1 : 0) - (k.has("right") ? 1 : 0), k.has("up") ? 1 : 0, k.has("down") ? 1 : 0);
    };
    const typing = (e: KeyboardEvent) => (e.target as HTMLElement)?.closest?.("input, select, textarea");
    const down = (e: KeyboardEvent) => {
      const arrow = e.key.startsWith("Arrow");
      if (typing(e) && !arrow) return; // arrows always drive, even from a slider or a text box
      if (e.key === " ") { e.preventDefault(); if (!e.repeat) toggle.current(); return; }
      const k = map[e.key];
      if (!k) return;
      e.preventDefault();
      e.stopPropagation();
      if (!held.current.has(k)) { held.current.add(k); send(); }
    };
    const up = (e: KeyboardEvent) => {
      const k = map[e.key];
      if (k && held.current.delete(k)) send();
    };
    const blur = () => { held.current.clear(); send(); };
    window.addEventListener("keydown", down, true); // capture: before a focused field sees the key
    window.addEventListener("keyup", up, true);
    window.addEventListener("blur", blur);
    return () => {
      window.removeEventListener("keydown", down, true);
      window.removeEventListener("keyup", up, true);
      window.removeEventListener("blur", blur);
      blur();
    };
  }, []);
  return null;
}

function Keys({ snap }: { snap: SandboxSnap }) {
  return (
    <div className="sb-keys">
      <span><kbd>←</kbd><kbd>→</kbd> steer</span>
      <span><kbd>↑</kbd> throttle</span>
      <span><kbd>↓</kbd> brake</span>
      <span><kbd>Space</kbd> {snap.running ? "pause" : "start"}</span>
      <span className="muted">or WASD · you're the white car</span>
    </div>
  );
}

/** A small floating window with the driver's view of your car: drag it by its title,
 *  close it to stop driving. While it's open, the arrow keys drive. */
function DriverPanel({ info, snap, spec, onClose, onToggle, onRestart }: {
  info: SandboxInfo; snap: SandboxSnap; spec: any; onClose: () => void; onToggle: () => void; onRestart: () => void;
}) {
  const View = driverView(info.world_desc.key)!;
  const index = Math.max(0, snap.labels.indexOf("You"));
  const [pos, setPos] = useState(() => ({ x: window.innerWidth - 420, y: window.innerHeight - 410 }));
  const drag = useRef<{ dx: number; dy: number } | null>(null);
  const over = !!snap.results;
  return (
    <div className="driver-panel" style={{ left: Math.max(0, pos.x), top: Math.max(0, pos.y) }} role="dialog" aria-label="Driver's view">
      <header
        onPointerDown={(e) => {
          if ((e.target as HTMLElement).closest("button")) return;
          drag.current = { dx: e.clientX - pos.x, dy: e.clientY - pos.y };
          (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
        }}
        onPointerMove={(e) => {
          const d = drag.current;
          if (d) setPos({ x: Math.min(window.innerWidth - 120, e.clientX - d.dx), y: Math.min(window.innerHeight - 60, e.clientY - d.dy) });
        }}
        onPointerUp={() => { drag.current = null; }}>
        <span className="driver-title">Driver's view</span>
        <button className="btn primary small" onClick={onToggle} disabled={!snap.entrants.length}>
          <Icon name={snap.running ? "pause" : "play"} size={12} /> {snap.running ? "Pause" : over ? "Race again" : snap.t ? "Resume" : "Start"}
        </button>
        <button className="btn secondary small icon-only" onClick={onRestart} disabled={!snap.t}
          title="Back to the grid: every car to the start line" aria-label="Back to the grid">
          <Icon name="restart" size={13} />
        </button>
        <button className="btn ghost icon-only small" onClick={onClose} title="Close: stop driving (your car leaves the race)" aria-label="Close and stop driving">
          <Icon name="close" size={14} />
        </button>
      </header>
      <View spec={spec} state={snap.world} index={index} labels={snap.labels} controls={snap.human} />
      <p className="driver-keys"><kbd>←</kbd><kbd>→</kbd> steer · <kbd>↑</kbd> throttle · <kbd>↓</kbd> brake · <kbd>Space</kbd> start/pause</p>
    </div>
  );
}
