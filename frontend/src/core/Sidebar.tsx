// Left column: each scenario (such as Self-driving cars) with its runs under it. A run
// is one training of one of the scenario's models (PPO, Neuroevolution, ...): its own
// settings, history, saved generations and tests. A scenario can hold any number of
// runs of each model; "New run" starts another. Open runs keep training in the
// background while you look at another. After the runs: Compare runs (once there are
// two), and the sandbox if the scenario has one.

import { useEffect, useState } from "react";
import { api, type Catalog, type ProjectMeta, type Scenario, STATUS_LABEL, useLab } from "./api";
import { Icon } from "./controls";
import { ago, compact, fmt, pct } from "./lib";

type Props = {
  catalog: Catalog; selected: string | null; onSelect: (id: string) => void;
  onNewRun: (scenario: string, model?: string) => void;
};

// One colour per model, in the order the scenario declares them, so a run's model is
// recognisable at a glance in the sidebar, the run's header and the sandbox.
const TINTS = ["#e07b2e", "#2fa3bf", "#8a6ee0", "#d4588f", "#7c9b3d"];
export function modelTint(catalog: Catalog, scenario: string | null, model: string): string {
  const models = catalog.scenarios.find((sc) => sc.key === scenario)?.models ?? [];
  const i = models.findIndex((m) => m.key === model);
  return TINTS[(i < 0 ? 0 : i) % TINTS.length];
}

export function ModelChip({ catalog, scenario, model, name }: { catalog: Catalog; scenario: string | null; model: string; name: string }) {
  return <span className="model-chip"><i style={{ background: modelTint(catalog, scenario, model) }} />{name}</span>;
}

export function Sidebar({ catalog, selected, onSelect, onNewRun }: Props) {
  const { library, open } = useLab();

  const item = (m: ProjectMeta) => {
    const live = open[m.id];
    const status = live?.status ?? m.status;
    const round = live?.round ?? m.counters.round;
    const best = live ? live.best_score : m.counters.best_score;
    return (
      <li key={m.id} className={`${m.id === selected ? "sel" : ""} ${live ? "is-open" : ""}`}
        onClick={() => onSelect(m.id)} title={live ? "Open: training continues in the background" : "Saved on disk: click to load it"}>
        <div className="row1">
          <b>{m.name}</b>
          <span className={`pill ${status}`}>{STATUS_LABEL[status]}</span>
        </div>
        <div className="row2">
          <ModelChip catalog={catalog} scenario={m.scenario} model={m.model} name={m.model_name} />
          {m.outdated.length > 0 && <span className="old-chip" title={`Trained on older code: ${m.outdated.join(", ")}`}>older code</span>}
        </div>
        <small>
          {m.learner.round_noun} {compact(round)}{best !== null && <> · best {fmt(best, 2)}</>}
          {m.last_eval?.test_success !== undefined && m.last_eval?.test_success !== null && <> · unseen {pct(m.last_eval.test_success)}</>}
          {!live && <> · {ago(m.updated)}</>}
        </small>
      </li>
    );
  };

  return (
    <aside className="sidebar">
      {catalog.scenarios.map((sc) => {
        // Newest run first; a run keeps its place while it trains
        const runs = library.filter((m) => m.scenario === sc.key).sort((a, b) => b.created - a.created);
        return (
          <section key={sc.key} className="scenario-group">
            <div className="group-head">
              <h2>{sc.title}</h2>
              <button className="btn ghost small new-run" onClick={() => onNewRun(sc.key)} title={`Start a new run of one of ${sc.title}'s models`}>
                <Icon name="plus" size={12} /> New run
              </button>
            </div>
            <ul className="project-list">
              {runs.length === 0 && <li className="empty-runs" onClick={() => onNewRun(sc.key)}>No runs yet: start one</li>}
              {runs.map(item)}
              {runs.length > 1 && (
                <li className={`sandbox-item ${selected === `compare:${sc.key}` ? "sel" : ""}`} onClick={() => onSelect(`compare:${sc.key}`)}
                  title="Put several runs on one chart, with the settings that differ">
                  <div className="row1"><b>Compare runs</b><span className="pill compare">charts</span></div>
                  <small>learning curves side by side</small>
                </li>
              )}
              {sc.sandbox ? (
                <li className={`sandbox-item ${selected === `sandbox:${sc.key}` ? "sel" : ""}`} onClick={() => onSelect(`sandbox:${sc.key}`)}
                  title="Race saved models from any of its runs, and drive one yourself">
                  <div className="row1"><b>Sandbox</b><span className="pill sandbox">race</span></div>
                  <small>saved models head to head, and you</small>
                </li>
              ) : null}
            </ul>
          </section>
        );
      })}
    </aside>
  );
}

/** Start a new run: pick the model, name it, and start from the model's own settings or
 *  from another run's (handy for "the same, but with one setting changed"). */
export function NewRunDialog({ catalog, scenario, model, onClose, onCreated, onError }: {
  catalog: Catalog; scenario: Scenario; model?: string; onClose: () => void;
  onCreated: (id: string) => void; onError: (msg: string) => void;
}) {
  const { library } = useLab();
  const [pick, setPick] = useState(model ?? scenario.models[0]?.key ?? "");
  const [name, setName] = useState("");
  const [from, setFrom] = useState("");
  const [busy, setBusy] = useState(false);
  const runs = library.filter((m) => m.scenario === scenario.key && m.model === pick).sort((a, b) => b.created - a.created);
  const ids = new Set(library.map((m) => m.id));
  let n = 1;
  while (ids.has(`${scenario.key}.${pick}.run-${n}`)) n++;

  useEffect(() => setFrom(""), [pick]);
  useEffect(() => {
    const esc = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", esc);
    return () => window.removeEventListener("keydown", esc);
  }, [onClose]);

  const create = () => {
    if (!pick || busy) return;
    setBusy(true);
    api.newRun({ scenario: scenario.key, model: pick, name, copy_from: from || null })
      .then((info) => { onCreated(info.id); onClose(); }, (e) => { onError(e.message); setBusy(false); });
  };

  return (
    <div className="drawer-backdrop confirm-backdrop" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="confirm new-run-dialog" role="dialog" aria-label="New run">
        <h3>New run · {scenario.title}</h3>
        <div className="confirm-body">
          <label className="nr-label">Model</label>
          <div className="nr-models">
            {scenario.models.map((m) => (
              <button key={m.key} className={`nr-model ${pick === m.key ? "on" : ""}`} onClick={() => setPick(m.key)}>
                <ModelChip catalog={catalog} scenario={scenario.key} model={m.key} name={m.name} />
                {m.subtitle && <small>{m.subtitle}</small>}
                <small className="muted">{library.filter((r) => r.scenario === scenario.key && r.model === m.key).length} runs so far</small>
              </button>
            ))}
          </div>
          <label className="nr-label" htmlFor="nr-name">Name</label>
          <input id="nr-name" className="nr-input" placeholder={`Run ${n}`} value={name} maxLength={60} autoFocus
            onChange={(e) => setName(e.target.value)} onKeyDown={(e) => e.key === "Enter" && create()} />
          <label className="nr-label" htmlFor="nr-from">Settings</label>
          <select id="nr-from" className="nr-input" value={from} onChange={(e) => setFrom(e.target.value)}>
            <option value="">The model's defaults</option>
            {runs.map((r) => <option key={r.id} value={r.id}>Copy from {r.name}</option>)}
          </select>
          <p className="small muted">The run starts untrained and paused. Settings can still be changed before you start it.</p>
        </div>
        <div className="confirm-actions">
          <button className="btn ghost" onClick={onClose}>Cancel</button>
          <button className="btn primary" disabled={!pick || busy} onClick={create}><Icon name="plus" size={13} /> Create run</button>
        </div>
      </div>
    </div>
  );
}
