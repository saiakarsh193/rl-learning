// Scenario views, by world key (the world's `key` on its Python class).
// Each scenario's folder mirrors rllab/scenarios/<name>/ in the RL package.
import type { DriverView, ViewOption, WorldView } from "../core/views";
import { MazeView } from "./maze/view";
import { WalkerView } from "./muscle_walkers/view";
import { ChaseView, TrackView } from "./self_driving_cars/view";
import { TagView } from "./tag/view";

export const WORLD_VIEWS: Record<string, WorldView> = {
  maze: MazeView,
  track: TrackView,
  walker: WalkerView,
  tag: TagView,
};

// The sandbox's driver's view, for worlds you can drive in yourself.
export const DRIVER_VIEWS: Record<string, DriverView> = {
  track: ChaseView,
};

// Display toggles a view offers: an eye button each, next to full screen.
// The view gets them as `show` (true unless switched off).
export const WORLD_OPTIONS: Record<string, ViewOption[]> = {
  track: [{ key: "sensors", label: "sensor lines" }],
  walker: [{ key: "muscles", label: "muscles" }, { key: "gait", label: "gait chart" }],
  tag: [{ key: "senses", label: "what the selected player senses" }, { key: "trails", label: "trails" }],
};
