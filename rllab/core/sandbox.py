"""The sandbox: race saved models of one scenario against each other, and against you.

Training and testing each happen inside one run of a model. The sandbox sits above
them: pick any saved policy from any of the scenario's runs ("Neuroevolution · Run 1,
generation 40", "PPO · Run 2, now"), put them on one map, a fresh random one or a known
one, and watch them race. One agent can be driven by a person: its actions come
from the keyboard instead of a learner.

Nothing learns here, and nothing is saved: it only reads the runs' data.
"""
from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from .base import LEARNERS, SCENARIOS, WORLDS, declared_projects, jsonable, load_plugins, resolve_params
from .project import LATEST, MAX_RUN_TICKS

MAX_ENTRANTS = 8
# The race's own options, for worlds that use them: name -> (default, lowest, highest). The
# world finds each in its config as "race_<name>".
RACE_OPTIONS = {
    "laps": (2, 1, 20),  # how many laps every car drives
    "obstacles": (0, 0, 1),  # obstacles on the road or not...
    "obstacles_per_km": (4, 1, 20),  # ...and how many
    "spots": (0, 0, 9999),  # which random spots they stand in: change it to shuffle them
    "collisions": (0, 0, 1),  # cars bump into each other instead of passing through
    "see_cars": (0, 0, 1),  # cars' sensors see the other cars
}
HUMAN = "you"


class Sandbox:
    def __init__(self, scenario: str, store):
        load_plugins()
        if scenario not in SCENARIOS or not SCENARIOS[scenario].get("sandbox"):
            raise KeyError(scenario)
        self.scenario = scenario
        self.id = f"sandbox:{scenario}"
        self.store = store
        self.models = [d for d in declared_projects() if d["scenario"] == scenario]
        first = self.models[0]
        self.world_cls = WORLDS[first["world"]]
        # Every model is trained on the world as its scenario declares it, so they all see the same inputs.
        self.world_config = resolve_params(self.world_cls.params, first.get("world_config"))
        self.world_config.update({f"race_{k}": v[0] for k, v in RACE_OPTIONS.items()})
        self.world = self.world_cls(self.world_config, seed=0)
        self.lock = threading.RLock()
        self.entrants: list[dict] = []  # {run, policy, label, viz} or {run: "you"}
        self.learners: list[Any] = []  # one per entrant, None for the person
        self.owns: list[Any] = []  # per entrant: a world with its run's own settings (None for the person)
        self.views: list[Any] = []  # per entrant: shared world's observations -> its own, or None
        declared = SCENARIOS[scenario]["sandbox"]
        self.map = (declared.get("map") if isinstance(declared, dict) else None) or self.world.maps()["test"][0]
        self.speed = 1.0
        self.running = False
        self.human_target = np.zeros(3)  # what the keys ask for: steer, throttle, brake
        self.human_now = np.zeros(3)  # what the car's wheel and pedals are doing (the world eases them)
        self.focus = 0
        self.auto_focus = True
        self.generation = 0
        self.spec_version = 0
        self._quit = False
        self._wake = threading.Event()
        self.setup(map_name=self.map, entrants=[], human=False)
        self._thread = threading.Thread(target=self._loop, name=f"sandbox-{scenario}", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------ what can race
    def _runs(self) -> list[dict]:
        """This scenario's runs of its declared models, newest activity first."""
        keys = {d["key"] for d in self.models}
        return [m for m in self.store.list() if m.get("scenario") == self.scenario and m.get("model") in keys]

    def _meta(self, run: str) -> dict:
        meta = next((m for m in self._runs() if m["id"] == run), None)
        if meta is None:
            raise ValueError(f"no run {run!r}")
        return meta

    def options(self) -> list[dict]:
        """Every run and the policies it has saved: its latest, and its snapshots."""
        out = []
        for meta in self._runs():
            noun = LEARNERS[meta["learner"]["key"]].round_noun
            live = self.store.open.get(meta["id"])
            folder = self.store.root / self.scenario / meta["model"] / meta["id"].rsplit(".", 1)[1]
            policies = []
            if live is not None or (folder / "checkpoint.npz").exists():
                rnd = meta.get("counters", {}).get("round", 0)
                best = meta.get("counters", {}).get("best_score")
                policies.append({"policy": LATEST, "label": f"latest ({noun} {rnd})", "round": rnd, "best": best})
            for snap in reversed(meta.get("snapshots", [])):
                policies.append({"policy": snap["round"], "label": f"{noun} {snap['round']}", "round": snap["round"],
                                 "best": snap.get("best")})
            out.append({"run": meta["id"], "name": meta["name"], "model": meta["model"],
                        "model_name": meta["model_name"], "learner": meta["learner"]["key"],
                        "round_noun": noun, "outdated": meta["outdated"], "policies": policies})
        return out

    def _load(self, run: str, policy) -> tuple[Any, dict, Any]:
        """A fresh learner holding one saved policy of one run, the run's details, and a world
        built with the run's own settings (its inputs: how many sensors, how far they see)."""
        meta = self._meta(run)
        folder = self.store.root / self.scenario / meta["model"] / run.rsplit(".", 1)[1]
        cls = LEARNERS[meta["learner"]["key"]]
        lc, wc = meta["learner"], meta["world"]
        own = self.world_cls(resolve_params(self.world_cls.params, wc.get("active", wc.get("config"))), seed=0)
        learner = cls(own, resolve_params(cls.params, lc.get("active", lc.get("config"))), 0)
        live = self.store.open.get(run)
        if policy == LATEST and live is not None:
            with live.lock:
                state = {k: np.array(v) if isinstance(v, np.ndarray) else v
                         for k, v in live.learner.state_dict().items()}
        else:
            if policy == LATEST:
                path = folder / "checkpoint.npz"
            else:
                entry = next((s for s in meta.get("snapshots", []) if s["round"] == int(policy)), None)
                if entry is None:
                    raise ValueError(f"{meta['name']} has no snapshot from round {policy}")
                path = folder / entry["file"]
            if not path.exists():
                raise ValueError(f"{meta['name']} hasn't saved anything yet: train it first")
            with np.load(path) as z:
                state = {k: z[k] for k in z.files}
        try:
            learner.load_state_dict(state)
        except (ValueError, KeyError) as e:
            raise ValueError(f"{meta['name']} ({meta['model_name']})'s saved network doesn't fit its own "
                             f"settings: the code changed how it's built since ({e})") from None
        return learner, meta, own

    # ------------------------------------------------------------ the race
    def setup(self, map_name: str | None = None, entrants: list[dict] | None = None,
              human: bool | None = None, race: dict[str, int] | None = None) -> None:
        """Line up a race (paused on the grid). Leave a part out to keep it. race: changes to
        the race's options (see RACE_OPTIONS)."""
        for k, v in (race or {}).items():
            if k not in RACE_OPTIONS:
                raise ValueError(f"no race option {k!r}")
            _, low, high = RACE_OPTIONS[k]
            if not low <= v <= high:
                raise ValueError(f"{k} must be between {low} and {high}")
        if map_name is not None and hasattr(self.world, "track"):  # any seed builds a track
            self.world.track(map_name)  # fail early on a bad name or shape, before touching the race
        with self.lock:
            for k, v in (race or {}).items():
                self.world_config[f"race_{k}"] = self.world.config[f"race_{k}"] = int(v)
            if entrants is not None or human is not None:
                chosen = [e for e in (entrants if entrants is not None else self.entrants) if e["run"] != HUMAN]
                want_human = human if human is not None else any(e["run"] == HUMAN for e in self.entrants)
                if len(chosen) + want_human > MAX_ENTRANTS:
                    raise ValueError(f"at most {MAX_ENTRANTS} cars")
                learners, lineup, owns = [], [], []
                for e in chosen:
                    policy = LATEST if e["policy"] in (LATEST, None) else int(e["policy"])
                    learner, meta, own = self._load(e["run"], policy)
                    owns.append(own)
                    cls = LEARNERS[meta["learner"]["key"]]
                    when = "latest" if policy == LATEST else f"{cls.round_noun} {policy}"
                    model_name = meta["model_name"]
                    lineup.append({"run": e["run"], "policy": policy, "name": meta["name"], "model_name": model_name,
                                   "label": f"{model_name} · {meta['name']} · {when}", "viz": cls.viz,
                                   "obs_labels": list(own.obs_labels), "obs_groups": [list(g) for g in own.obs_groups]})
                    learners.append(learner)
                if want_human:
                    lineup.append({"run": HUMAN, "policy": None, "name": "You", "label": "You", "viz": "none"})
                    learners.append(None)
                # One world for every car: if they were trained with different sensors, it casts
                # all of their rays, and each car reads only its own (see World.obs_view)
                shared = self.world_cls.shared_config(self.world_config, [o.config for o in owns])
                if shared != self.world.config:
                    self.world = self.world_cls(shared, seed=0)
                views = [self.world.obs_view(o) for o in owns]
                for o, v, d in zip(owns, views, lineup):
                    if v is None and o.observation_space.shape != self.world.observation_space.shape:
                        raise ValueError(f"{d['label']} sees {o.observation_space.shape[0]} inputs and this world "
                                         f"gives {self.world.observation_space.shape[0]}: it can't race here")
                if want_human:
                    owns.append(None)
                    views.append(None)
                self.entrants, self.learners, self.owns, self.views = lineup, learners, owns, views
            if map_name is not None:
                self.map = map_name
            self.restart()

    def restart(self) -> None:
        with self.lock:
            self.running = False
            n = max(1, len(self.entrants))
            self.obs = self.world.reset(n, self.map)
            self.n = n
            self.t = 0
            self.done = np.zeros(n, dtype=bool) if self.entrants else np.ones(n, dtype=bool)
            self.scores = np.zeros(n)
            self.done_at = np.zeros(n, dtype=int)
            self.events: list[str | None] = [None] * n
            self.human_target[:] = 0
            self.human_now[:] = 0
            if self._human_driving():
                self.speed = 1.0  # back on the grid: real time again
            self.results: list[dict] | None = None
            self.spec_version += 1
            self.generation += 1

    def _tick(self) -> None:
        actions = np.zeros((self.n, int(np.prod(self.world.action_space.shape))))
        for i, learner in enumerate(self.learners):
            if learner is None:
                # The person: the keys ask for full lock or full pedal, and the car moves
                # its controls there as fast as they go, like every other car.
                actions[i] = self.human_target
            else:
                obs = self.obs[i:i + 1] if self.views[i] is None else self.views[i](self.obs[i:i + 1])
                actions[i] = np.asarray(learner.act(obs, False, 0)[0])[0]
        active = ~self.done
        step = self.world.step(actions)
        controls = getattr(self.world, "controls", None)
        if controls is not None and self.learners and self.learners[-1] is None:
            self.human_now = np.array(controls[self.n - 1])
        self.scores += step.reward * active
        self.t += 1
        ev = step.info.get("events")
        for i in np.flatnonzero(step.done & active):
            self.done_at[i] = self.t
            self.events[i] = ev[i] if ev is not None else None
        self.obs = step.obs
        self.done = step.done.copy()
        if self.done.all() or self.t >= MAX_RUN_TICKS:
            self.running = False
            ok = self.world.success()
            dt = self.world.time_per_tick
            self.results = sorted(
                [{"index": i, "label": e["label"], "run": e["run"], "success": bool(ok[i]),
                  "time": float(self.done_at[i] * dt) if ok[i] else None, "score": float(self.scores[i]),
                  "event": self.events[i]} for i, e in enumerate(self.entrants)],
                key=lambda r: (not r["success"], r["time"] if r["success"] else -r["score"]))

    def _loop(self) -> None:
        next_time = time.perf_counter()
        while not self._quit:
            if not self.running:
                self._wake.wait(0.25)
                self._wake.clear()
                next_time = time.perf_counter()
                continue
            now = time.perf_counter()
            if now < next_time:
                time.sleep(min(next_time - now, 0.02))
                continue
            rate = self.speed * self.world.realtime_hz
            interval = 1.0 / rate
            due = min(int((now - next_time) / interval) + 1, max(1, int(rate * 0.05)))
            with self.lock:
                for _ in range(due):
                    if not self.running:
                        break
                    self._tick()
            next_time += due * interval
            if next_time < now - 0.25:
                next_time = now

    # ------------------------------------------------------------ controls
    def play(self) -> None:
        with self.lock:
            if not self.entrants:
                raise ValueError("add at least one car first")
            if self.done.all():
                self.restart()
            self.running = True
        self._wake.set()

    def pause(self) -> None:
        self.running = False

    def _human_driving(self) -> bool:
        """A person's car is in the race and still going (it's always the last car)."""
        return bool(self.entrants) and self.entrants[-1]["run"] == HUMAN and not self.done[-1]

    def set_speed(self, speed: float) -> None:
        # A person can't drive faster than real time; once their car is out or home, any speed.
        self.speed = 1.0 if self._human_driving() else max(0.1, min(16.0, speed))

    def set_focus(self, index: int | None) -> None:
        with self.lock:
            if index is None or index < 0:
                self.auto_focus = True
            else:
                self.focus = min(int(index), self.n - 1)
                self.auto_focus = False

    def drive(self, steer: float, throttle: float, brake: float) -> None:
        self.human_target[:] = np.clip([steer, throttle, brake], -1, 1)

    def close(self) -> None:
        self._quit = True
        self._wake.set()

    # ------------------------------------------------------------ views
    def _resolve_focus(self) -> int:
        if not self.auto_focus:
            return min(self.focus, self.n - 1)
        progress = getattr(self.world, "progress", None)
        alive = ~self.done
        if progress is not None and alive.any():
            return int(np.flatnonzero(alive)[np.argmax(progress[alive])])
        return int(np.argmax(self.scores))

    def info(self) -> dict:
        sc = SCENARIOS[self.scenario]
        maps = self.world.all_maps()
        return jsonable({"id": self.id, "scenario": self.scenario, "title": sc["title"],
                         "world_desc": self.world_cls.describe(), "maps": maps,
                         "styles": sorted({m.split()[0] for m in maps["train"] + maps["test"]}),
                         # the shape settings a track of each style takes, if the world has any
                         "track_params": {s: [p.to_dict() for p in ps]
                                          for s, ps in getattr(self.world_cls, "track_params", {}).items()},
                         "obs_labels": list(self.world.obs_labels), "obs_groups": [list(g) for g in self.world.obs_groups],
                         "action_labels": list(self.world.action_labels),
                         "options": self.options(), "max_entrants": MAX_ENTRANTS})

    def spec(self) -> dict:
        with self.lock:
            return jsonable({"version": self.spec_version, **self.world.render_spec()})

    def snapshot(self) -> dict:
        with self.lock:
            f = self._resolve_focus()
            learner = self.learners[f] if f < len(self.learners) else None
            brain = None
            if learner is not None:
                obs = self.obs[f] if self.views[f] is None else self.views[f](self.obs[f:f + 1])[0]
                brain = {"kind": self.entrants[f]["viz"], **learner.inspect(0, obs, False)}
            return jsonable({
                "id": self.id, "running": self.running, "speed": self.speed, "map": self.map,
                "race": {k: self.world_config[f"race_{k}"] for k in RACE_OPTIONS},
                "t": self.t, "seconds": self.t * self.world.time_per_tick, "n": self.n,
                "alive": int((~self.done).sum()) if self.entrants else 0,
                "scores": self.scores, "done": self.done, "focus": f, "auto_focus": self.auto_focus,
                "entrants": self.entrants, "labels": [e["label"] for e in self.entrants],
                "world": self.world.render_state_as(f, self.owns[f]) if f < len(self.owns) and self.owns[f] is not None
                else self.world.render_state(f), "brain": brain, "results": self.results,
                "human": self.human_now if any(e["run"] == HUMAN for e in self.entrants) else None,
                "human_driving": self._human_driving(),
                "generation": self.generation, "spec_version": self.spec_version,
            })
