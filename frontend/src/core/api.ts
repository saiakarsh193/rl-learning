// Talking to the Python server (backend/rllab/server.py):
//   types      mirror what the server sends
//   api        REST calls (control, open/close, evaluate, settings...)
//   useLab()   live state, fed by one WebSocket (/ws): every project's status,
//              plus full frames of the one project being watched
//   useEvals() a project's evaluation runs, refetched when a new one lands

import { useEffect, useState, useSyncExternalStore } from "react";

// ================================================================ types
export type ParamSpec = {
  name: string;
  kind: "float" | "int" | "bool" | "choice";
  default: unknown;
  label: string;
  help: string;
  min: number | null;
  max: number | null;
  step: number | null;
  choices: string[] | null;
  live: boolean;
  section?: string; // a sub-heading in the settings
};

export type WorldSpec = {
  key: string; title: string; description: string; obs_kind: string; action_kind: string;
  sides?: string[]; outcome_label?: string; // a game between sides (tag): their names, and what a game's result means
  realtime_hz: number; agent_noun: string; score_label: string; time_unit: string; time_per_tick: number; params: ParamSpec[];
};

export type LearnerSpec = {
  key: string; title: string; description: string; obs_kinds: string[]; action_kinds: string[];
  viz: string; round_noun: string; round_hint: string; chart_note: string; params: ParamSpec[]; worlds: string[];
};

export type Config = Record<string, number | string | boolean>;

/** A scenario (rllab/scenarios/<key>/) and the projects it defines in code. */
export type Scenario = {
  key: string; title: string; summary: string; order: number;
  models: { key: string; name: string; learner: string; subtitle?: string; description?: string }[];
  sandbox?: unknown;
};

export type Device = { torch: string | null; device: string; cuda: boolean; gpu: string | null; note: string | null };

export type Catalog = {
  scenarios: Scenario[]; worlds: WorldSpec[]; learners: LearnerSpec[];
  stop_params: ParamSpec[]; run_params: ParamSpec[]; device: Device;
};

export type MapResult = {
  map: string; split: "train" | "test"; success: boolean; score: number; ticks: number; seconds: number;
  time?: number | null; // how long it took, if it succeeded (world's time unit)
  spec: any; frame: any;
};

export type EvalResult = {
  id: number; time: number; at_round: number; at_steps: number | null; seconds: number;
  policy?: Policy; // which policy was evaluated: the latest, or a snapshot's round
  train_success: number | null; test_success: number | null;
  train_score: number | null; test_score: number | null;
  train_time?: number | null; test_time?: number | null; // total, only if it finished every map
  results?: MapResult[];
  // a game: saved versions (their rounds) against each other, table[first side's version][second side's version]
  versions?: number[]; table?: number[][]; games?: number;
};

export type Check = {
  round: number; solved: number; of: number; maps: Record<string, boolean>;
  times?: Record<string, number | null>; total_time?: number | null;
};
export type BestTime = { time: number; round: number };
/** "latest" = the policy being trained; a number = a snapshot saved after that round. */
export type Policy = "latest" | number;
export type SavedSnapshot = { round: number; best: number; file: string };
export type RunResult = { policy: Policy; label: string; success: boolean; time: number | null; score: number };
export type LastRun = {
  map: string; results?: RunResult[];
  outcome?: number; time?: number; versions?: string[]; human?: number | null; // a game's result
};

// running = its best policy replaying in the Run view, not training.
export type ProjectStatus = "training" | "running" | "paused" | "finished" | "closed";

export const STATUS_LABEL: Record<ProjectStatus, string> = {
  training: "training", running: "running best", paused: "paused", finished: "finished", closed: "closed",
};

/** A project as saved on disk (the project list). */
export type ProjectMeta = {
  id: string; name: string; scenario: string | null; subtitle: string; description: string;
  model: string; model_name: string; // the declared model this is a run of
  versions: { world: number; learner: number }; outdated: string[]; // code changed since it was trained
  created: number; updated: number; seed: number | null; speed: number;
  world: { key: string; title: string; config: Config; plan?: { stages: { stage: number; title: string }[] } };
  learner: { key: string; title: string; config: Config; viz: string; round_noun: string };
  stop: Config; run: Config; snapshots: SavedSnapshot[]; finished: boolean; stop_reason: string | null;
  counters: { round: number; total_steps: number; best_score: number | null; best_round: number };
  check: Check | null;
  last_eval: EvalResult | null;
  open: boolean;
  status: ProjectStatus;
};

/** An open project's static description. */
export type ProjectInfo = Omit<ProjectMeta, "open" | "status"> & {
  world_desc: WorldSpec; learner_desc: LearnerSpec;
  defaults: { world: Config; learner: Config; stop: Config; run: Config }; // from the project's definition in code
  maps: { train: string[]; test: string[] };
  obs_labels: string[]; action_labels: string[]; obs_groups?: [string, number][];
};

export type RoundRecord = {
  round: number; maps?: string[]; ticks: number; best: number; mean: number; success: number;
  times?: Record<string, number | null>; // fastest finish on each map this round
  total_steps: number; solved?: number; stats: Record<string, number>;
  finish_rate?: number; // share of all runs (agent × map) that finished
  wall?: number; compute?: number; // seconds: real time while running, and time spent calculating
  profile?: Record<string, number>; // seconds of calculating spent in each part of the round
  parts?: Record<string, number>; // named pieces of the score the world reports, averaged per agent
  stage?: number; // the curriculum stage (from 1) the round belonged to
};

export type Snapshot = {
  id: string; status: ProjectStatus; running: boolean; speed: number;
  mode: "train" | "run"; run_map: string | null; map: string; split: "train" | "test";
  round: number; total_steps: number; t: number; seconds: number;
  leg: number; legs: string[]; // a round runs every training map in turn; batched: leg = the map on screen
  batched?: boolean; legs_done?: boolean[] | null; // batched: every map driven at once, and which are over
  n_all?: number; alive_all?: number; // batched: every agent on every map
  n: number; alive: number; scores: number[]; done: boolean[];
  focus: number; auto_focus: boolean; focus_label: string; tags: Record<string, (boolean | number)[]>;
  world: any; brain: any; stats: Record<string, number>;
  best_score: number | null; best_round: number; check: Check | null;
  round_wall?: number; // real seconds the current round has run so far
  best_times: Record<string, BestTime>; last_run: LastRun | null;
  human?: number | null; // testing a game: the side a person plays for
  run_policies: Policy[]; run_labels: string[]; snapshots: SavedSnapshot[];
  stop: Config; finished: boolean; stop_reason: string | null; stop_kind?: string | null;
  generation: number; spec_version: number; eval_count: number;
};

export type Brief = { id: string; status: ProjectStatus; mode: string; round: number; best_score: number | null; total_steps: number };

export type Chapter = {
  slug: string; title: string; order: number; summary: string; body?: string;
  path: string; // the file in the repo, e.g. rllab/core/learners/ppo.md
  scenario: string | null; // null for the overview and model chapters
  kind: "overview" | "scenario" | "model";
  projects: { id: string; name: string; subtitle: string }[];
};

// ================================================================ REST
async function json<T>(r: Response): Promise<T> {
  if (!r.ok) {
    const body = await r.json().catch(() => ({ detail: r.statusText }));
    throw new Error(typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail));
  }
  return r.json();
}
const get = <T,>(url: string) => fetch(url).then((r) => json<T>(r));
const post = <T = unknown,>(url: string, body?: unknown) =>
  fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  }).then((r) => json<T>(r));

export type ControlBody = {
  action: "play" | "pause" | "step" | "speed" | "mode" | "focus" | "watch" | "reset";
  watch?: number; // training with all maps at once: which map to show
  n?: number; speed?: number; mode?: "train" | "run"; map?: string; policies?: Policy[]; focus?: number | null;
  play?: boolean; // run mode: start at once instead of waiting for Play
  human?: number | null; // testing a game: the side you play for
};

export const api = {
  catalog: () => get<Catalog>("/api/catalog"),
  projects: () => get<ProjectMeta[]>("/api/projects"),
  control: (id: string, body: ControlBody) => post(`/api/projects/${id}/control`, body),
  config: (id: string, body: { world?: Config; learner?: Config; stop?: Config; run?: Config }) =>
    post<{ pending_reset: string[] }>(`/api/projects/${id}/config`, body),
  open: (id: string) => post<ProjectInfo>(`/api/projects/${id}/open`),
  close: (id: string) => post(`/api/projects/${id}/close`),
  save: (id: string) => post(`/api/projects/${id}/save`),
  newRun: (body: { scenario: string; model: string; name?: string; copy_from?: string | null }) =>
    post<ProjectInfo>("/api/runs", body),
  history: (id: string) => get<RoundRecord[]>(`/api/runs/${id}/history`), // works for closed runs too
  rename: (id: string, name: string) => post(`/api/projects/${id}/rename`, { name }),
  remove: (id: string) => fetch(`/api/projects/${id}`, { method: "DELETE" }).then((r) => json(r)),
  evaluate: (id: string, policy: Policy = "latest") => post<EvalResult>(`/api/projects/${id}/evaluate?policy=${policy}`),
  evals: (id: string) => get<EvalResult[]>(`/api/projects/${id}/evals`),
  chapters: () => get<Chapter[]>("/api/chapters"),
  sandbox: (scenario: string) => get<SandboxInfo>(`/api/sandbox/${scenario}`),
  sandboxSetup: (scenario: string, body: { map?: string; entrants?: Entrant[]; human?: boolean; race?: Partial<RaceOptions> }) =>
    post<SandboxInfo>(`/api/sandbox/${scenario}/setup`, body),
  sandboxControl: (scenario: string, body: { action: string; speed?: number; focus?: number }) =>
    post(`/api/sandbox/${scenario}/control`, body),
  chapter: (slug: string) => get<Chapter>(`/api/chapters/${slug}`),
};

// ================================================================ sandbox
export type Entrant = { run: string; policy: Policy | null }; // run "you": the person at the keyboard
export type SandboxOption = {
  run: string; name: string; model: string; model_name: string; learner: string; round_noun: string; outdated: string[];
  policies: { policy: Policy; label: string; round: number; best: number | null }[];
};
export type SandboxInfo = {
  id: string; scenario: string; title: string; world_desc: WorldSpec; maps: { train: string[]; test: string[] };
  styles: string[]; obs_labels: string[]; action_labels: string[]; obs_groups?: [string, number][]; options: SandboxOption[]; max_entrants: number;
  track_params: Record<string, ParamSpec[]>; // shape settings per track style
};
/** The race's own options (RACE_OPTIONS in sandbox.py); the on/off ones are 0 or 1. */
export type RaceOptions = {
  laps: number; obstacles: number; obstacles_per_km: number;
  spots: number; // which random spots the obstacles stand in
  collisions: number; see_cars: number;
};
export type SandboxSnap = {
  id: string; running: boolean; speed: number; map: string;
  race: RaceOptions;
  t: number; seconds: number; n: number; alive: number;
  scores: number[]; done: boolean[]; focus: number; auto_focus: boolean;
  entrants: {
    run: string; policy: Policy | null; name: string; label: string; viz: string;
    obs_labels?: string[]; obs_groups?: [string, number][]; // what this car's network sees (its run's sensors)
  }[];
  labels: string[]; world: any; brain: any; human: number[] | null; human_driving?: boolean; generation: number; spec_version: number;
  results: { index: number; label: string; run: string; success: boolean; time: number | null; score: number; event: string | null }[] | null;
};

// ================================================================ live store
export type Watched = {
  id: string;
  info: ProjectInfo;
  spec: any; // the current map's geometry
  snap: Snapshot;
  records: RoundRecord[]; // grows in place; rev changes when it does
  rev: number;
};

type LabState = {
  library: ProjectMeta[];
  open: Record<string, Brief>;
  watched: Watched | null;
  connected: boolean;
};

let state: LabState = { library: [], open: {}, watched: null, connected: false };
const listeners = new Set<() => void>();
let libraryVersion = -1;
let watching: string | null = null;
let ws: WebSocket | null = null;

const emit = () => listeners.forEach((l) => l());

export function refreshLibrary() {
  api.projects().then((library) => {
    state = { ...state, library };
    emit();
  });
}

type Tick = {
  type: string;
  library: number;
  open: Brief[];
  watched: null | {
    snap: Snapshot; info?: ProjectInfo; reset?: boolean; spec?: any; records: RoundRecord[];
  };
};

function apply(msg: Tick) {
  if (msg.type !== "tick") return;
  if (msg.library !== libraryVersion) {
    libraryVersion = msg.library;
    refreshLibrary();
  }
  const open: Record<string, Brief> = {};
  for (const b of msg.open) open[b.id] = b;
  let watched = state.watched;
  const w = msg.watched;
  if (!w || w.snap.id !== watching) {
    watched = null;
  } else {
    const prev = watched && watched.id === w.snap.id && !w.reset ? watched : null;
    if (prev || w.info) {
      const records = prev ? prev.records : [];
      for (const r of w.records) records.push(r);
      watched = {
        id: w.snap.id,
        info: w.info ?? prev!.info,
        spec: w.spec ?? prev?.spec,
        snap: w.snap,
        records,
        rev: (prev?.rev ?? 0) + (w.records.length || !prev ? 1 : 0),
      };
    }
  }
  state = { ...state, open, watched };
  emit();
}

function send(msg: object) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg));
}

function openSocket() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.onopen = () => {
    state = { ...state, connected: true };
    send({ type: "watch", id: watching });
    emit();
  };
  ws.onmessage = (ev) => apply(JSON.parse(ev.data));
  ws.onclose = () => {
    ws = null;
    libraryVersion = -1;
    state = { ...state, connected: false };
    emit();
    setTimeout(openSocket, 1000); // server restarted or the network dropped
  };
}

export function connect() {
  if (!ws) openSocket();
}

/** A person driving a sandbox car, or playing a game in Test mode: sent straight down the socket, no round trip. */
export function drive(steer: number, throttle: number, brake: number) {
  send({ type: "drive", steer, throttle, brake });
}

/** Stream full frames of this project (null: none). */
export function watch(id: string | null) {
  if (id === watching) return;
  watching = id;
  state = { ...state, watched: null };
  emit();
  send({ type: "watch", id });
}

export function useLab(): LabState {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => state,
  );
}

// Evaluation runs: fetched once per new run (the snapshot carries eval_count).
const evalCache = new Map<string, { count: number; list: EvalResult[] }>();

export function useEvals(id: string, count: number): EvalResult[] {
  const [list, setList] = useState<EvalResult[]>(evalCache.get(id)?.list ?? []);
  useEffect(() => {
    const cached = evalCache.get(id);
    if (cached && cached.count === count) {
      setList(cached.list);
      return;
    }
    if (count === 0) {
      evalCache.set(id, { count, list: [] });
      setList([]);
      return;
    }
    let live = true;
    api.evals(id).then((l) => {
      evalCache.set(id, { count, list: l });
      if (live) setList(l);
    });
    return () => {
      live = false;
    };
  }, [id, count]);
  return list;
}
