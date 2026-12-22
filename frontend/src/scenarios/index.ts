// Scenario views, by world key (the world's `key` on its Python class).
// Each scenario's folder mirrors rllab/scenarios/<name>/ in the RL package.
import type { DriverView, ViewOption, WorldView } from "../core/views";
import { MazeView } from "./maze/view";
import { ChaseView, TrackView } from "./self_driving_cars/view";

export const WORLD_VIEWS: Record<string, WorldView> = {
  maze: MazeView,
  track: TrackView,
};

// Display toggles a view offers: an eye button each, next to full screen.
// The view gets them as `show` (true unless switched off).
// The sandbox's driver's view, for worlds you can drive in yourself.
export const DRIVER_VIEWS: Record<string, DriverView> = {
  track: ChaseView,
};

export const WORLD_OPTIONS: Record<string, ViewOption[]> = {
  track: [{ key: "sensors", label: "sensor lines" }],
};
