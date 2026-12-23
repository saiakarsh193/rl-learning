import { lazy, StrictMode, Suspense, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { api, type Catalog, connect, useLab, watch } from "./core/api";
import { CompareView } from "./core/Compare";
import { ProjectView } from "./core/ProjectView";
import { SandboxView } from "./core/Sandbox";
import { NewRunDialog, Sidebar } from "./core/Sidebar";
import "./styles.css";

// Markdown + KaTeX are big and only needed on the Chapters tab.
const Chapters = lazy(() => import("./core/Chapters").then((m) => ({ default: m.Chapters })));

type Tab = "lab" | "chapters";
const STORE_KEY = "rl-lab-selected";

function App() {
  const [tab, setTab] = useState<Tab>("lab");
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [chapter, setChapter] = useState<string>("lab");
  const [newRun, setNewRun] = useState<{ scenario: string; model?: string } | null>(null);
  const { library, watched, connected } = useLab();

  useEffect(() => {
    connect();
    api.catalog().then(setCatalog, (e) => setLoadError(e.message));
    const last = localStorage.getItem(STORE_KEY);
    if (last && (/^(sandbox|compare):/.test(last) || last.split(".").length === 3)) select(last);
  }, []);

  useEffect(() => {
    watch(selected?.startsWith("compare:") ? null : selected); // comparing reads saved history, no live stream
    if (selected) localStorage.setItem(STORE_KEY, selected);
    else localStorage.removeItem(STORE_KEY);
  }, [selected]);

  useEffect(() => {
    if (!error) return;
    const t = setTimeout(() => setError(null), 6000);
    return () => clearTimeout(t);
  }, [error]);

  // Opening is a no-op for a run that's already open. A model's id ("<scenario>.<model>",
  // from a doc's link) opens its most recently used run, or offers to start one.
  function select(id: string) {
    setTab("lab");
    if (id.startsWith("compare:")) {
      setSelected(id);
      return;
    }
    if (!id.startsWith("sandbox:") && id.split(".").length === 2) {
      const [scenario, model] = id.split(".");
      const latest = library.filter((m) => m.scenario === scenario && m.model === model).sort((a, b) => b.updated - a.updated)[0];
      if (!latest) {
        setNewRun({ scenario, model });
        return;
      }
      id = latest.id;
    }
    const opening = id.startsWith("sandbox:") ? api.sandbox(id.slice(8)) : api.open(id);
    opening.then(() => setSelected(id), (e) => {
      setSelected(null);
      if (!String(e.message).startsWith("no project")) setError(e.message);
    });
  }

  function readChapter(slug: string) {
    setChapter(slug);
    setTab("chapters");
  }

  const device = catalog?.device;

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand"><i />RL Lab</div>
        <nav className="tabs">
          {(["lab", "chapters"] as Tab[]).map((t) => (
            <button key={t} className={tab === t ? "on" : ""} onClick={() => setTab(t)}>
              {{ lab: "Lab", chapters: "Chapters" }[t]}
            </button>
          ))}
        </nav>
        <div className="status">
          {device && (
            <span className="badge" title={device.note ?? ""}>
              {device.cuda ? `GPU · ${device.gpu}` : device.torch ? "CPU · torch without CUDA" : "CPU · numpy"}
            </span>
          )}
          <span className={`conn ${connected ? "ok" : ""}`}>{connected ? "live" : "connecting…"}</span>
        </div>
      </header>

      {loadError && <div className="error banner">Can't reach the server: {loadError}. Is run.py running?</div>}
      {error && <div className="error banner" onClick={() => setError(null)}>{error}</div>}

      {catalog && tab === "lab" && (
        <div className="lab">
          <Sidebar catalog={catalog} selected={selected} onSelect={select} onNewRun={(scenario, model) => setNewRun({ scenario, model })} />
          <main>
            {selected?.startsWith("compare:") ? (
              <CompareView key={`${selected} ${library.length > 0}`} catalog={catalog} scenario={selected.slice(8)}
                onOpen={select} onError={setError} />
            ) : selected?.startsWith("sandbox:") ? (
              <SandboxView key={selected} scenario={selected.slice(8)} onError={setError} onChapter={readChapter} />
            ) : watched && watched.id === selected ? (
              <ProjectView view={watched} catalog={catalog} onError={setError}
                onChapter={readChapter} onDeleted={() => setSelected(null)} />
            ) : selected ? (
              <div className="empty">Loading…</div>
            ) : (
              <div className="empty">
                <h2>Pick a run</h2>
                <p>
                  Each scenario's runs are listed on the left: pick one, or start a new run of one of its models.
                  Not sure where to start? Read the <a onClick={() => readChapter("lab")}>overview chapter</a>.
                </p>
              </div>
            )}
          </main>
        </div>
      )}
      {catalog && newRun && catalog.scenarios.some((s) => s.key === newRun.scenario) && (
        <NewRunDialog catalog={catalog} scenario={catalog.scenarios.find((s) => s.key === newRun.scenario)!}
          model={newRun.model} onClose={() => setNewRun(null)} onCreated={select} onError={setError} />
      )}
      {catalog && tab === "chapters" && (
        <Suspense fallback={<div className="empty">Loading chapters…</div>}>
          <Chapters slug={chapter} onSlug={setChapter} onOpenProject={select} />
        </Suspense>
      )}
    </div>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
