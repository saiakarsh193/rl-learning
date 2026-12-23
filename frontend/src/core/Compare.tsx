// Compare runs: several runs of one scenario on the same chart, a table of where each
// ended up, and the settings that differ between them, which is what a difference in the
// curves can be put down to. It only reads: runs needn't be open, and a run that's still
// training adds its rounds as they finish.

import { useEffect, useMemo, useState } from "react";
import { api, type Catalog, type Config, type ParamSpec, type ProjectMeta, type RoundRecord, useLab } from "./api";
import { LineChart, type Series } from "./charts";
import { Segmented } from "./controls";
import { compact, downsample, fmt, fmtDuration, movingAverage, pct, SERIES } from "./lib";
import { ModelChip } from "./Sidebar";

const MAX = SERIES.length; // one colour each

const METRICS = {
  mean: { label: "Average score", y: "score", of: (r: RoundRecord) => r.mean },
  best: { label: "Best score", y: "score", of: (r: RoundRecord) => r.best },
  finished: { label: "Runs finished", y: "% finished", of: (r: RoundRecord) => (r.finish_rate ?? r.success) * 100 },
};
const AXES = {
  round: { label: "Rounds", x: "round" },
  time: { label: "Training time", x: "minutes of training" },
  steps: { label: "Steps", x: "thousand steps" },
};

export function CompareView({ catalog, scenario, onOpen, onError }: {
  catalog: Catalog; scenario: string; onOpen: (id: string) => void; onError: (e: string) => void;
}) {
  const { library, open } = useLab();
  const title = catalog.scenarios.find((s) => s.key === scenario)?.title ?? scenario;
  const runs = useMemo(() => library.filter((m) => m.scenario === scenario).sort((a, b) => a.created - b.created), [library, scenario]);
  // Which colour each picked run has. It keeps it while others come and go.
  const [slots, setSlots] = useState<Record<string, number>>(() =>
    Object.fromEntries(runs.filter((m) => m.counters.round > 0).slice(-MAX).map((m, i) => [m.id, i])));
  const [metric, setMetric] = useState<keyof typeof METRICS>("mean");
  const [axis, setAxis] = useState<keyof typeof AXES>("round");
  const [history, setHistory] = useState<Record<string, RoundRecord[]>>({});

  const picked = runs.filter((m) => m.id in slots);
  const toggle = (id: string) => setSlots((prev) => {
    if (id in prev) return Object.fromEntries(Object.entries(prev).filter(([k]) => k !== id));
    const used = new Set(Object.values(prev));
    const free = SERIES.findIndex((_, i) => !used.has(i));
    return free < 0 ? prev : { ...prev, [id]: free };
  });

  // Fetched again whenever a picked run has finished another round
  const rounds = picked.map((m) => `${m.id}@${open[m.id]?.round ?? m.counters.round}`).join(" ");
  useEffect(() => {
    let live = true;
    Promise.all(picked.map((m) => api.history(m.id).then((h) => [m.id, h] as const)))
      .then((all) => live && setHistory(Object.fromEntries(all)), (e) => live && onError(e.message));
    return () => { live = false; };
  }, [rounds]);

  const label = (m: ProjectMeta) => `${m.model_name} · ${m.name}`;
  const series = useMemo<Series[]>(() => picked.map((m) => {
    const h = history[m.id] ?? [];
    let wall = 0;
    const xs = h.map((r) => {
      wall += r.wall ?? 0;
      return axis === "round" ? r.round : axis === "time" ? wall / 60 : r.total_steps / 1000;
    });
    const win = Math.max(1, Math.round(h.length / 50));
    const ys = h.map(METRICS[metric].of);
    return { id: m.id, label: label(m), color: SERIES[slots[m.id]], points: downsample(xs, win > 1 ? movingAverage(ys, win) : ys, 400) };
  }).filter((s) => s.points.length), [history, slots, metric, axis, runs]);

  const models = new Set(picked.map((m) => m.model));
  return (
    <div className="project compare">
      <header className="project-head">
        <div>
          <h1>Compare runs</h1>
          <p className="muted">{title}: pick up to {MAX} runs to see their training side by side.</p>
        </div>
      </header>

      <section className="card cmp-picks">
        {runs.length === 0 && <span className="muted small">No runs yet: start one from the sidebar.</span>}
        {runs.map((m) => {
          const on = m.id in slots;
          return (
            <button key={m.id} className={`cmp-pick ${on ? "on" : ""}`} aria-pressed={on} onClick={() => toggle(m.id)}
              disabled={!on && picked.length >= MAX} title={on ? "Take it off the chart" : "Put it on the chart"}>
              <i style={{ background: on ? SERIES[slots[m.id]] : "transparent" }} />
              <b>{m.name}</b>
              <ModelChip catalog={catalog} scenario={scenario} model={m.model} name={m.model_name} />
              {m.counters.round === 0 && <span className="muted small">not trained</span>}
            </button>
          );
        })}
      </section>

      <section className="card">
        <header className="card-head">
          <div>
            <h3>{METRICS[metric].label}</h3>
            <p>per {models.size === 1 ? picked[0]?.learner.round_noun ?? "round" : "round"}. Scores only compare fairly between runs
              with the same scoring, tracks and obstacles; what differs is listed below.</p>
          </div>
          <div className="cmp-controls">
            <Segmented size="sm" label="What to plot" value={metric} onChange={setMetric}
              options={Object.entries(METRICS).map(([value, m]) => ({ value: value as keyof typeof METRICS, label: m.label }))} />
            <Segmented size="sm" label="Against" value={axis} onChange={setAxis}
              options={Object.entries(AXES).map(([value, a]) => ({ value: value as keyof typeof AXES, label: a.label }))} />
          </div>
        </header>
        <LineChart series={series} height={300} legend xLabel={AXES[axis].x} yLabel={METRICS[metric].y}
          empty={picked.length ? "These runs haven't finished a round yet" : "Pick some runs above"} />
      </section>

      {picked.length > 0 && (
        <section className="card">
          <header className="card-head"><div><h3>Where they ended up</h3><p>after each run's last finished round · click a run to open it</p></div></header>
          <div className="cmp-scroll">
            <table className="cmp-table">
              <thead><tr>
                <th>Run</th><th>Rounds</th><th>Best score</th><th>Average, last round</th><th>Runs finished, last round</th>
                <th title="Its last Test: the share of unseen tracks the policy finished">Unseen tracks</th><th>Training time</th><th>Steps</th>
              </tr></thead>
              <tbody>
                {picked.map((m) => {
                  const h = history[m.id] ?? [], last = h[h.length - 1];
                  return (
                    <tr key={m.id}>
                      <td><RunName m={m} color={SERIES[slots[m.id]]} onOpen={onOpen} /></td>
                      <td>{h.length ? compact(last.round + 1) : 0}</td>
                      <td>{h.length ? fmt(h.reduce((b, r) => Math.max(b, r.best), -Infinity), 2) : "–"}</td>
                      <td>{last ? fmt(last.mean, 2) : "–"}</td>
                      <td>{last ? pct(last.finish_rate ?? last.success) : "–"}</td>
                      <td>{m.last_eval?.test_success != null ? pct(m.last_eval.test_success) : "not tested"}</td>
                      <td>{h.length ? fmtDuration(h.reduce((t, r) => t + (r.wall ?? 0), 0)) : "–"}</td>
                      <td>{last ? compact(last.total_steps) : "–"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {picked.length > 1 && <Differences catalog={catalog} runs={picked} color={(id) => SERIES[slots[id]]} onOpen={onOpen} />}
    </div>
  );
}

function RunName({ m, color, onOpen }: { m: ProjectMeta; color: string; onOpen: (id: string) => void }) {
  return (
    <button className="cmp-run" onClick={() => onOpen(m.id)} title="Open this run">
      <i style={{ background: color }} /><b>{m.name}</b><small>{m.model_name}</small>
    </button>
  );
}

/** Every setting that isn't the same in all the picked runs. A learner's settings are only
 *  compared between runs of that learner. */
function Differences({ catalog, runs, color, onOpen }: {
  catalog: Catalog; runs: ProjectMeta[]; color: (id: string) => string; onOpen: (id: string) => void;
}) {
  type Row = { key: string; group: string; label: string; help: string; cells: string[] };
  const rows: Row[] = [];
  const show = (v: unknown) => (typeof v === "boolean" ? (v ? "on" : "off") : String(v));
  const add = (prefix: string, params: ParamSpec[], config: (m: ProjectMeta) => Config | null) => {
    for (const p of params) {
      // A run older than a setting doesn't have it: it behaves as the setting's default
      const cells = runs.map((m) => { const c = config(m); return c ? show(c[p.name] ?? p.default) : "–"; });
      if (new Set(cells.filter((c) => c !== "–")).size > 1) {
        rows.push({ key: `${prefix}.${p.name}`, group: p.section ?? prefix, label: p.label, help: p.help, cells });
      }
    }
  };
  for (const key of new Set(runs.map((m) => m.world.key))) {
    add("World", catalog.worlds.find((w) => w.key === key)?.params ?? [], (m) => (m.world.key === key ? m.world.config : null));
  }
  for (const key of new Set(runs.map((m) => m.learner.key))) {
    const spec = catalog.learners.find((l) => l.key === key);
    add(spec?.title ?? key, spec?.params ?? [], (m) => (m.learner.key === key ? m.learner.config : null));
  }
  add("Run", catalog.stop_params, (m) => m.stop);

  return (
    <section className="card">
      <header className="card-head"><div><h3>Settings that differ</h3>
        <p>everything else is the same{new Set(runs.map((m) => m.learner.key)).size > 1 && " (a model's own settings are only compared with runs of that model)"}</p></div></header>
      {rows.length === 0 ? <p className="muted small">Nothing: these runs have the same settings, so any gap between them comes from the model or from chance.</p> : (
        <div className="cmp-scroll">
          <table className="cmp-table">
            <thead><tr><th>Setting</th>{runs.map((m) => <th key={m.id}><RunName m={m} color={color(m.id)} onOpen={onOpen} /></th>)}</tr></thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.key} title={r.help}>
                  <td><b>{r.label}</b> <small className="muted">{r.group}</small></td>
                  {r.cells.map((c, i) => <td key={i}>{c}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
