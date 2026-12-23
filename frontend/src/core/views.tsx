// Visualization registry.
//
// A world picks its renderer by its `key` (scenarios/index.ts, one view per
// scenario folder); a learner picks its brain panel by its `viz` (below, from
// core/learners/, since learners are shared). Both keys are set on the Python
// class. Anything unregistered falls back to a raw JSON view, so a new
// backend works before its visuals exist.

import { useState } from "react";
import { DRIVER_VIEWS, WORLD_OPTIONS, WORLD_VIEWS } from "../scenarios";
import type { ProjectInfo, Snapshot } from "./api";
import { NetworkBrain, PPOBrain } from "./learners/network";
import { TabularBrain } from "./learners/qtable";
import { SelfPlayBrain } from "./learners/selfplay";

export type WorldViewProps = {
  info: ProjectInfo;
  spec: any; // the map (render_spec)
  state: any; // this frame (render_state)
  brain?: any; // the learner's internals, for overlays such as a Q-table
  tags?: Record<string, (boolean | number)[]>; // per-agent labels from the learner (elite flags, ids)
  focus: number; // the selected agent
  autoFocus?: boolean;
  onSelect?: (i: number) => void;
  size: "main" | "thumb";
  labels?: string[]; // Test mode: which saved policy drives each agent ("generation 10", "latest")
  maxHeight?: number; // how tall the main view may get (larger when full screen)
  human?: number | null; // Test mode of a game: the side a person plays for
  show?: Record<string, boolean>; // display toggles (WORLD_OPTIONS), off when false
};
export type ViewOption = { key: string; label: string };
/** A first-person view for the car you drive in the sandbox: it stays put, the world moves. */
export type DriverViewProps = {
  spec: any; state: any; index: number; labels?: string[];
  controls?: number[] | null; // what your wheel and pedals are doing: steer, throttle, brake
};
export type DriverView = (p: DriverViewProps) => JSX.Element;
export type WorldView = (p: WorldViewProps) => JSX.Element;
export type BrainProps = { info: ProjectInfo; snap: Snapshot; spec: any };

const BRAIN_VIEWS: Record<string, (p: BrainProps) => JSX.Element> = {
  tabular_q: TabularBrain,
  network: NetworkBrain,
  "actor-critic": PPOBrain,
  "self-play": SelfPlayBrain,
};

function RawView({ state }: WorldViewProps) {
  return <pre className="raw">{JSON.stringify(state, null, 1).slice(0, 2000)}</pre>;
}

function NoBrain({ info }: BrainProps) {
  return (
    <div className="brain muted">
      {info.learner.title} has no internals to show
      {info.learner.key === "random" ? ": it doesn't learn, it rolls dice every step." : "."}
    </div>
  );
}

export const worldView = (key: string) => WORLD_VIEWS[key] ?? RawView;
export const worldOptions = (key: string): ViewOption[] => WORLD_OPTIONS[key] ?? [];
export const driverView = (key: string): DriverView | null => DRIVER_VIEWS[key] ?? null;

/** A world view's display toggles, remembered in this browser. */
export function useViewToggles(world: string): [Record<string, boolean>, (key: string) => void] {
  const store = (k: string) => `rl-lab:show:${world}:${k}`;
  const [show, setShow] = useState<Record<string, boolean>>(() => Object.fromEntries(
    worldOptions(world).map((o) => [o.key, localStorage.getItem(store(o.key)) !== "0"])));
  const toggle = (k: string) => setShow((s) => {
    const next = { ...s, [k]: s[k] === false };
    localStorage.setItem(store(k), next[k] ? "1" : "0");
    return next;
  });
  return [show, toggle];
}
export const brainView = (viz: string) => BRAIN_VIEWS[viz] ?? NoBrain;
