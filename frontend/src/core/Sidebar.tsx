// Left column: each scenario (a project, such as Self-driving cars) with its
// models under it. Click a model to show its run; open ones keep training in
// the background while you look at another. A scenario with a sandbox lists it
// last. Models are defined in code (each scenario's SCENARIO dict), not here.

import { type Catalog, type ProjectMeta, STATUS_LABEL, useLab } from "./api";
import { ago, compact, fmt, pct } from "./lib";

type Props = { catalog: Catalog; selected: string | null; onSelect: (id: string) => void };

export function Sidebar({ catalog, selected, onSelect }: Props) {
  const { library, open } = useLab();
  const groups = catalog.scenarios.map((sc) => ({
    key: sc.key, title: sc.title, sandbox: !!(sc as any).sandbox,
    projects: library.filter((m) => m.scenario === sc.key),
  }));
  const other = library.filter((m) => !catalog.scenarios.some((sc) => sc.key === m.scenario));
  if (other.length) groups.push({ key: "_other", title: "Other", sandbox: false, projects: other });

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
        <small>{m.subtitle || m.learner.title}</small>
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
      {library.length === 0 && <p className="muted small">No projects yet.</p>}
      {groups.filter((g) => g.projects.length).map((g) => (
        <section key={g.key} className="scenario-group">
          <h2>{g.title}</h2>
          <ul className="project-list">
            {g.projects.map(item)}
            {g.sandbox && (
              <li className={`sandbox-item ${selected === `sandbox:${g.key}` ? "sel" : ""}`} onClick={() => onSelect(`sandbox:${g.key}`)}
                title="Race saved models from any of its models, and drive one yourself">
                <div className="row1"><b>Sandbox</b><span className="pill sandbox">race</span></div>
                <small>saved models head to head, and you</small>
              </li>
            )}
          </ul>
        </section>
      ))}
    </aside>
  );
}
