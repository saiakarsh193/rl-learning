"""Projects: training runs you can start, pause, close, resume, run and evaluate.

A project is one learner in one world. Training goes in rounds: the learner
puts its agents in a training map (one explorer, or a whole population of
cars), and the round ends when every agent is done. A round is an episode for
Q-learning and a generation for a genetic algorithm.

Projects are defined in code: each scenario's SCENARIO dict lists the projects
it offers, and the store creates any that don't exist yet. Their run data lives
apart from the code, in data/<scenario>/<model>/<run>/ (RL_LAB_DATA moves it). A
run folder is self-contained, so it can be copied to another machine and
resumed there:

    project.json     world + learner + configs, stop conditions, counters
    rounds.jsonl     one line per finished round: the learning curve
    checkpoint.npz   the learner's state (Q-table, population of networks...)
    evals.json       evaluation runs and their results
    snapshots/       the learner's state every N rounds (round-000010.npz ...),
                     so Test mode can bring back earlier generations

Training stops by itself at the first stop condition that's met (STOP_PARAMS):
a round limit, "solved" (the best policy, without exploration, completes every
training map: checked after any round where some agent succeeded), or no
improvement for a while.

Modes
    train   the learner's agents on the training maps, learning
    run     its best policy on any map you pick, training maps or not,
            learning nothing: see what it has actually learned. Saved
            snapshots can join it, one agent each: generation 10, 20 and now
            racing side by side shows the progress.

Evaluation runs the best policy once on every map, training and test, and
records success and score per map. Test maps are never trained on, so they
show whether it learned a skill or memorized the training maps.

While open, a project ticks in its own background thread. Speed is a multiple
of real time (the world's realtime_hz); 0 = as fast as the CPU allows. Drawing
is separate: the server samples snapshot() ~25 times a second.
"""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from .base import LEARNERS, WORLDS, Param, declared_projects, jsonable, load_plugins, resolve_params

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("RL_LAB_DATA", ROOT / "data"))
FORMAT = 3  # project.json layout; older folders are ignored
AUTOSAVE_SECONDS = 15
MAX_RUN_TICKS = 100_000  # per run, in case a world has no time limit
EVAL_SEED = 7_777_777

STOP_PARAMS = [
    Param("max_rounds", "int", 0, "Round limit",
          "Stop after this many rounds (episodes or generations). 0 = no limit.",
          min=0, max=100_000, step=10),
    Param("when_solved", "bool", True, "Stop when solved",
          "Stop once the best policy, with no exploration, completes every training map. "
          "Checked after any round in which some agent succeeded."),
    Param("patience", "int", 0, "Patience",
          "Stop when the best score hasn't improved for this many rounds. 0 = off.",
          min=0, max=100_000, step=10),
]


# Not about stopping: how the run keeps its history.
RUN_PARAMS = [
    Param("snapshot_every", "int", 10, "Save a snapshot every",
          "Keep a copy of the learner every this many rounds (and after the first), to bring back "
          "in Test mode. 0 = off.", min=0, max=10_000, step=5),
    Param("check_every", "int", 1, "Check the best policy every",
          "Every this many rounds (and on the last), the best policy runs every training map once "
          "with no randomness: the \"best policy\" figure. It costs about one more map's run, so "
          "not every round. 1 = every round.", min=1, max=100),
]
LATEST = "latest"  # the policy being trained, as opposed to a saved snapshot (a round number)


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _offset_seed(seed: int | None, offset: int) -> int | None:
    return None if seed is None else seed + offset


def run_policy_many(learner, world, maps: list[str]) -> dict[str, tuple[bool, float, int]]:
    """The best policy, one agent on each map, all at once (a batch_maps world)."""
    obs = world.reset_many(1, maps)
    score, done_at, t = np.zeros(len(maps)), np.zeros(len(maps), dtype=int), 0
    done = np.zeros(len(maps), dtype=bool)
    while t < MAX_RUN_TICKS and not done.all():
        actions, _ = learner.act(obs, False, 0)
        step = world.step(actions)
        score += step.reward * ~done
        t += 1
        done_at[step.done & ~done] = t
        done = step.done.copy()
        obs = step.obs
    done_at[~done] = t
    ok = world.success()
    return {m: (bool(ok[k]), float(score[k]), int(done_at[k])) for k, m in enumerate(maps)}


def run_policy(learner, world, map_name: str) -> tuple[bool, float, int]:
    """The learner's best policy, alone (n=1) on one map until it's done."""
    obs = world.reset(1, map_name)
    score, t = 0.0, 0
    while t < MAX_RUN_TICKS:
        actions, _ = learner.act(obs, False, 0)
        step = world.step(actions)
        score += float(step.reward[0])
        t += 1
        obs = step.obs
        if step.done[0]:
            break
    return bool(world.success()[0]), score, t


def play_versions(world, versions: list, reps: int) -> np.ndarray:
    """Every version of the first side against every version of the second, on the world's
    unseen maps, `reps` games on each, all at once and without exploration. The average
    outcome, [first side's version, second side's version]."""
    V, maps = len(versions), world.maps()["test"] * reps
    M = len(maps)
    side = np.asarray(world.player_sides())
    P = len(side)
    obs = world.reset_many(P, maps * (V * V))
    game = np.arange(V * V * M)
    version = np.stack([game // (V * M), game // M % V], 1)[:, side].ravel()  # who plays each row
    side = np.tile(side, len(game))
    rows = [(k, v, np.flatnonzero((side == k) & (version == i))) for k in range(2) for i, v in enumerate(versions)]
    for _ in range(MAX_RUN_TICKS):
        actions = np.zeros((len(side), world.action_space.shape[0]))
        for k, v, r in rows:
            actions[r] = v.act_side(k, obs[r])
        step = world.step(actions)
        obs = step.obs
        if step.done.all():
            break
    return world.outcome().reshape(V, V, M).mean(2)


class Project:
    def __init__(self, folder: Path, meta: dict, state: dict | None = None,
                 records: list[dict] | None = None, evals: list[dict] | None = None):
        load_plugins()
        world_key, learner_key = meta["world"]["key"], meta["learner"]["key"]
        if world_key not in WORLDS:
            raise ValueError(f"unknown world {world_key!r}")
        if learner_key not in LEARNERS:
            raise ValueError(f"unknown learner {learner_key!r}")
        self.folder = folder
        self.id: str = meta["id"]
        self.name: str = meta["name"]  # the run's own name, e.g. "Run 2"
        self.model: str = meta["model"]  # the model it's a run of, e.g. "ppo"
        self.model_name: str = meta["model_name"]
        self.scenario: str | None = meta.get("scenario")
        self.subtitle: str = meta.get("subtitle", "")
        self.description: str = meta.get("description", "")
        self.created: float = meta["created"]
        self.world_cls = WORLDS[world_key]
        self.learner_cls = LEARNERS[learner_key]
        self.versions: dict = meta["versions"]
        if not self.learner_cls.supports(self.world_cls):
            raise ValueError(f"{self.learner_cls.title} can't learn in {self.world_cls.title}: it needs "
                             f"{'/'.join(sorted(self.learner_cls.obs_kinds))} observations, "
                             f"the world gives {self.world_cls.obs_kind}")
        # "config" is what Settings shows; "active" is what the saved world and
        # learner were built with. They differ while a structural edit waits for
        # a reset, and the checkpoint only fits the active one.
        w, l = meta["world"], meta["learner"]
        self.world_config = resolve_params(self.world_cls.params, w.get("active", w.get("config")))
        self.learner_config = resolve_params(self.learner_cls.params, l.get("active", l.get("config")))
        self.stop = resolve_params(STOP_PARAMS, meta.get("stop"))
        self.run_params = resolve_params(RUN_PARAMS, meta.get("run"))
        self.snapshots: list[dict] = meta.get("snapshots", [])  # [{round, best, file}]
        self._snap_cache: dict[int, Any] = {}
        self.run_policies: list = [LATEST]
        self.game = bool(self.world_cls.sides)  # a game between sides: run_policies = one version per side
        self.human: int | None = None  # a game being tested: the side a person plays for
        self._keys = (0.0, 0.0)
        self._run_learners: list = []
        self.seed: int | None = meta.get("seed")
        self.speed = float(meta.get("speed", 1.0))
        self.mode = "train"
        self.run_map: str | None = None

        self.lock = threading.RLock()
        self._wake = threading.Event()
        self._quit = False
        self._pending_ticks = 0
        self.running = False
        self.generation = 0  # bumps on reset, so clients drop old data
        self.spec_version = 0  # bumps when the map changes
        self.info_version = 0  # bumps when info() changes mid-run (a curriculum added maps)
        self._spec_map: str | None = None
        self.evals: list[dict] = evals or []

        counters = meta.get("counters", {})
        self._build(start_round=int(counters.get("round", 0)))
        if state:
            self.learner.load_state_dict(state)
        self.world_config = resolve_params(self.world_cls.params, w.get("config"))
        self.learner_config = resolve_params(self.learner_cls.params, l.get("config"))
        self.total_steps = int(counters.get("total_steps", 0))
        self.records = records or []
        self.best_score = float(counters["best_score"]) if counters.get("best_score") is not None else -np.inf
        self.best_round = int(counters.get("best_round", 0))
        self.best_times: dict[str, dict] = counters.get("best_times", {})  # fastest finish per map
        self.last_run: dict | None = None
        self.check: dict | None = meta.get("check")
        self.finished = bool(meta.get("finished", False))
        self.stop_reason: str | None = meta.get("stop_reason")
        self._stop_kind: str | None = meta.get("stop_kind")
        self._dirty = False
        self._saved_records = len(self.records)
        self._rewrite_records = False
        self._last_save = time.monotonic()

        self._thread = threading.Thread(target=self._loop, name=f"project-{self.id}", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------ setup
    def _build(self, start_round: int = 0) -> None:
        """Fresh world and untrained learner from the current config."""
        # Offset the seed by the round count so a resumed project doesn't
        # replay randomness it already saw. Copies of the configs, so
        # structural edits wait for the next reset.
        seed = _offset_seed(self.seed, start_round)
        self.world = self.world_cls(dict(self.world_config), seed)
        self.learner = self.learner_cls(self.world, dict(self.learner_config), seed)
        self._eval_world = None
        self.round = start_round
        self.total_steps = 0
        self.records: list[dict] = []
        self.best_score, self.best_round = -np.inf, 0
        self.best_times, self.last_run = {}, None
        self._maps_known = False  # the first round after a build sets the maps; that's no change
        self.check = None
        self.finished, self.stop_reason, self._stop_kind = False, None, None
        self.focus, self.auto_focus, self._focus_t = 0, True, 0
        self.watch_map = 0  # with batched maps: which of the round's maps is on screen
        self.mode, self.run_map, self.human = "train", None, None
        self.generation += 1
        self._start_round()

    def _start_round(self) -> None:
        """A training round runs every agent on every training map and only then lets
        the learner learn from the totals, so what it keeps is good everywhere, not just
        on the last map it saw. A batch_maps world drives all the maps at once (one leg,
        n agents per map); otherwise they're driven in turn, one "leg" per map."""
        # How long the round takes: wall = real time while running (pauses don't count),
        # compute = time spent calculating (what a round costs at Max speed).
        self._round_wall = self._round_compute = 0.0
        self._last_tick_at = self._tick_t0 = None
        if self.mode == "run" and self.run_map:
            self._run_learners = [self._policy(p) for p in self.run_policies]
            self.legs, n = [self.run_map], self.learner.population if self.game else len(self.run_policies)
        else:
            before = list(self.world.maps()["train"])
            self.world.set_round(self.round)
            if self.world.maps()["train"] != before:
                self.info_version += 1  # the curriculum changed the training maps
                if self._maps_known:
                    self.learner.maps_changed()
            self._maps_known = True
            self.legs, n = list(self.world.maps()["train"]), self.learner.population
        self.group = n  # agents per map
        self.batched = self.mode == "train" and self.world_cls.batch_maps and len(self.legs) > 1
        if self.batched:
            n *= len(self.legs)  # every agent on every map, all at once
        self.profile: dict[str, float] = {}  # seconds spent in each part of the round, for profiling
        self.n = n
        self.scores = np.zeros(n)
        self.parts: dict[str, np.ndarray] = {}  # named pieces of the score a world reports, summed
        self.round_success = np.ones(n, dtype=bool)  # succeeded on every leg so far
        self.round_ticks = 0
        self.leg_times: dict[str, float | None] = {}  # fastest finish on each leg's map
        self.leg_finished: list[float] = []  # per leg: share of agents that finished it
        self.leg = 0
        self._start_leg()

    def _start_leg(self) -> None:
        n = self.n
        if self.batched:
            self.obs = self.world.reset_many(self.group, self.legs)
            self.watch_map = min(self.watch_map, len(self.legs) - 1)
            self.world.watch(self.watch_map)
        else:
            self.obs = self.world.reset(n, self.legs[self.leg])
            self.watch_map = 0
        self.done = np.zeros(n, dtype=bool)
        self.done_at = np.zeros(n, dtype=int)  # tick each agent was done
        self.t = 0
        self.last: dict = {}
        g = self._watched()
        if self.auto_focus or not g.start <= self.focus < g.stop:
            self.focus, self._focus_t = g.start + (self.focus % self.group if not self.auto_focus else 0), 0
        self._spec_changed()

    def _maps_running(self) -> int:
        """Batched maps: how many of them still have an agent going (before this tick's step)."""
        return int((~self.done.reshape(len(self.legs), self.group)).any(axis=1).sum())

    def _watched(self) -> slice:
        """The agents on the map that's on screen."""
        if self.batched:
            return slice(self.watch_map * self.group, (self.watch_map + 1) * self.group)
        return slice(0, self.n)

    def _spec_changed(self) -> None:
        if self.world.map != self._spec_map:
            self._spec_map = self.world.map
            self.spec_version += 1

    def _set_watch(self, k: int) -> None:
        local = (self.focus - self._watched().start) % self.group
        self.watch_map = max(0, min(int(k), len(self.legs) - 1))
        self.world.watch(self.watch_map)
        self.focus = self._watched().start + local
        self._focus_t = -10**9  # auto focus re-picks the leader there
        self._spec_changed()

    # ------------------------------------------------------------ the loop
    def _resolve_focus(self) -> int:
        """Auto focus follows the leader: re-picked when it's done, or every second."""
        if self.batched and self.done[self._watched()].all() and not self.done.all():
            # Everyone on this map is out: move the view to the next map still racing
            left = [k for k in range(len(self.legs)) if not self.done[k * self.group:(k + 1) * self.group].all()]
            self._set_watch(next((k for k in left if k > self.watch_map), left[0]))
        g = self._watched()
        if self.human is not None and self.auto_focus:  # follow the person
            self.focus = self._human_player()
            return self.focus
        if self.auto_focus and (self.done[self.focus] or self.t - self._focus_t >= self.world.realtime_hz):
            alive = ~self.done[g]
            cand = np.where(alive, self.scores[g], -np.inf) if alive.any() else self.scores[g]
            self.focus, self._focus_t = g.start + int(np.argmax(cand)), self.t
        return self.focus

    def _tick(self) -> None:
        """One tick, timed for the round's wall and compute time. Caller holds the lock."""
        t0 = time.perf_counter()
        if self._last_tick_at is not None and t0 - self._last_tick_at < 1.0:  # a longer gap was a pause
            self._round_wall += t0 - self._last_tick_at
        self._last_tick_at = self._tick_t0 = t0
        try:
            self._step()
        except Exception as e:  # don't let the training thread die silently: stop and say why
            traceback.print_exc()
            self._pending_ticks = 0
            self._tick_t0 = None
            self._finish("error", f"Something went wrong in round {self.round}: {type(e).__name__}: {e}")
            return
        if self._tick_t0 is not None:  # None: the round ended inside this tick and was already timed
            self._round_compute += time.perf_counter() - t0

    def _step(self) -> None:
        """One tick: every agent acts, the world moves, the learner learns."""
        train = self.mode == "train"
        focus = self._resolve_focus()
        active = ~self.done
        t0 = time.perf_counter()
        if train:
            actions, act_info = self.learner.act(self.obs, train, focus)
        elif self.game:  # one version plays each side, and maybe a person one of the players
            side = np.asarray(self.world.player_sides())
            actions, act_info = np.zeros((self.n, self.world.action_space.shape[0])), {}
            for k, lr in enumerate(self._run_learners):
                actions[side == k] = lr.act_side(k, self.obs[side == k])
            if self.human is not None:
                i = self._human_player()
                actions[i] = self.world.key_action(i, *self._keys)
        else:  # run mode: agent i is driven by policy i (now, or a saved snapshot)
            outs = [lr.act(self.obs[i:i + 1], False, 0) for i, lr in enumerate(self._run_learners)]
            actions = np.concatenate([np.asarray(a) for a, _ in outs])
            act_info = outs[focus][1]
        t1 = time.perf_counter()
        step = self.world.step(actions)
        t2 = time.perf_counter()
        learn_info = self.learner.observe(self.obs, actions, step, active, focus) if train else {}
        t3 = time.perf_counter()
        prof = self.profile
        prof["deciding"] = prof.get("deciding", 0.0) + t1 - t0
        prof["world"] = prof.get("world", 0.0) + t2 - t1
        prof["learning"] = prof.get("learning", 0.0) + t3 - t2
        self.scores += step.reward * active
        for name, value in step.info.get("parts", {}).items():
            self.parts.setdefault(name, np.zeros(self.n))
            self.parts[name] += value * active
        self.t += 1
        if train:
            # One step per map still being driven: what it was when the maps ran one after another
            self.total_steps += self._maps_running() if self.batched else 1
        events = step.info.get("events")
        self.last = {"act": act_info, "learn": learn_info, "obs": self.obs[focus],
                     "action": actions[focus], "reward": float(step.reward[focus]) if active[focus] else 0.0,
                     "event": events[focus] if events is not None else None}
        self.obs = step.obs
        self.done_at[step.done & ~self.done] = self.t
        self.done = step.done.copy()
        if self.done.all():
            self._end_leg()

    def _world_timings(self) -> None:
        """Fold the world's own timings (e.g. its sensors) into the round's profile."""
        for k, v in getattr(self.world, "timings", {}).items():
            self.profile[f"world: {k}"] = self.profile.get(f"world: {k}", 0.0) + v
            self.profile["world"] = self.profile.get("world", 0.0) - v
        if hasattr(self.world, "timings"):
            self.world.timings = {}

    def _end_leg(self) -> None:
        self._world_timings()
        if self.batched:
            # Every map was driven at once: per-map results, then each agent's totals
            success, L, n = self.world.success(), len(self.legs), self.group
            tpt = self.world.time_per_tick
            for k, m in enumerate(self.legs):
                ok = success[k * n:(k + 1) * n]
                times = self.done_at[k * n:(k + 1) * n][ok] * tpt
                self.leg_times[m] = float(times.min()) if times.size else None
                self.leg_finished.append(float(ok.mean()))
            self.round_success = success.reshape(L, n).all(axis=0)
            self.scores = self.scores.reshape(L, n).sum(axis=0)
            self.parts = {k: v.reshape(L, n).sum(axis=0) for k, v in self.parts.items()}
            self.round_ticks += int(self.done_at.reshape(L, n).max(axis=1).sum())  # each map's own length
            self.n, self.done, self.focus = n, self.done.reshape(L, n).all(axis=0), self.focus % n
            self.batched = False  # the arrays are per agent now
            self._end_round()
            return
        success = self.world.success()
        times = self.done_at[success] * self.world.time_per_tick
        self.leg_times[self.world.map] = float(times.min()) if times.size else None
        self.round_success &= success
        self.leg_finished.append(float(success.mean()) if len(success) else 0.0)
        self.round_ticks += self.t
        self.leg += 1
        if self.leg < len(self.legs):
            self._start_leg()
        else:
            self._end_round()

    def _human_player(self) -> int:
        """The person is the first player of their side."""
        return int(np.flatnonzero(np.asarray(self.world.player_sides()) == self.human)[0])

    def set_keys(self, x: float, y: float) -> None:
        self._keys = (float(np.clip(x, -1, 1)), float(np.clip(y, -1, 1)))

    def _end_round(self) -> None:
        success = self.round_success
        if self.mode == "run" and self.game:
            self.last_run = {"map": self.world.map, "outcome": float(self.world.outcome()[0]),
                             "time": self.t * self.world.time_per_tick,
                             "versions": [self._label(p) for p in self.run_policies], "human": self.human}
            if self.human is not None:
                self.running = False  # the next game waits until they're ready
            self._start_round()
            return
        if self.mode == "run":
            tpt = self.world.time_per_tick
            self.last_run = {"map": self.world.map, "results": [
                {"policy": p, "label": self._label(p), "success": bool(success[i]), "score": float(self.scores[i]),
                 "time": float(self.done_at[i] * tpt) if success[i] else None}
                for i, p in enumerate(self.run_policies)]}
            self._start_round()  # play it again
            return
        t0 = time.perf_counter()
        stats = self.learner.end_round(self.scores.copy(), success.copy())
        self.profile["end of round"] = time.perf_counter() - t0
        record = {"round": self.round, **({"stage": self.world.stage + 1} if self.world.stage is not None else {}),
                  "maps": self.legs, "ticks": self.round_ticks,
                  "best": float(self.scores.max()), "mean": float(self.scores.mean()),
                  "success": float(success.mean()) if len(success) else 0.0,
                  # share of all runs (agent × map) that finished: kinder than success when there are many maps
                  "finish_rate": float(np.mean(self.leg_finished)) if self.leg_finished else 0.0,
                  "times": self.leg_times, "total_steps": self.total_steps, "stats": stats,
                  "parts": {k: float(v.mean()) for k, v in self.parts.items()}}
        self.round += 1
        if self.game:  # no best player: a round is the average outcome of its games
            record["best"] = record["mean"] = float(self.world.outcome().mean())
        elif record["best"] > self.best_score + 1e-9:
            self.best_score, self.best_round = record["best"], self.round
        for name, fastest in self.leg_times.items():
            old = self.best_times.get(name)
            if fastest is not None and (old is None or fastest < old["time"] - 1e-9):
                self.best_times[name] = {"time": fastest, "round": self.round}
        every = self.run_params["snapshot_every"]
        if every and (self.round == 1 or self.round % every == 0):
            self._save_snapshot(record["best"])
        every = self.run_params.get("check_every", 1)
        last = bool(self.stop["max_rounds"]) and self.round >= self.stop["max_rounds"]
        if (success.any() or record["finish_rate"] > 0) and (every <= 1 or self.round % every == 0 or last):
            t0 = time.perf_counter()
            self.check = self._greedy_check()
            self.profile["best-policy check"] = time.perf_counter() - t0
            record["solved"] = self.check["solved"]
        spent = time.perf_counter() - self._tick_t0 if self._tick_t0 is not None else 0.0
        record["wall"], record["compute"] = self._round_wall + spent, self._round_compute + spent
        other = record["compute"] - sum(self.profile.values())
        record["profile"] = {k: round(v, 4) for k, v in {**self.profile, "other": max(other, 0.0)}.items() if v > 0}
        self.records.append(record)

        if self.stop["when_solved"] and self.check and self.check["round"] == self.round \
                and self.check["solved"] == self.check["of"] and not self.world.more_maps_coming:
            self._finish("solved", f"its best policy completes all {self.check['of']} training map(s)")
        elif self.stop["max_rounds"] and self.round >= self.stop["max_rounds"]:
            self._finish("max_rounds", f"reached the limit of {self.stop['max_rounds']} rounds")
        elif self.stop["patience"] and not self.game and self.round - self.best_round >= self.stop["patience"]:
            self._finish("patience", f"no new best score in {self.stop['patience']} rounds")
        self._start_round()

    def _greedy_check(self) -> dict:
        """Does the best policy (no exploration) complete every training map?"""
        if self._eval_world is None:
            self._eval_world = self.world_cls(dict(self.world_config), EVAL_SEED)
        self._eval_world.update_config(self.world.config)  # settings changed since it was built
        maps = self.world.maps()["train"]
        if self.world_cls.batch_maps and len(maps) > 1:
            runs = run_policy_many(self.learner, self._eval_world, maps)
        else:
            runs = {m: run_policy(self.learner, self._eval_world, m) for m in maps}
        tpt = self.world_cls.time_per_tick
        times = {m: r[2] * tpt if r[0] else None for m, r in runs.items()}
        solved = sum(r[0] for r in runs.values())
        return {"round": self.round, "solved": solved, "of": len(maps), "maps": {m: r[0] for m, r in runs.items()},
                "times": times, "total_time": sum(times.values()) if solved == len(maps) else None}

    # ------------------------------------------------------------ snapshots
    def _save_snapshot(self, best: float) -> None:
        state = self.learner.state_dict()
        if not state:
            return  # nothing learned to keep (e.g. the random baseline)
        name = f"snapshots/round-{self.round:06d}.npz"
        path = self.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".npz.tmp")
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **{k: np.asarray(v) for k, v in state.items()})
        os.replace(tmp, path)
        self.snapshots = [s for s in self.snapshots if s["round"] != self.round]
        self.snapshots.append({"round": self.round, "best": best, "file": name})
        self._dirty = True

    def _policy(self, policy):
        """The learner behind a policy: the live one, or a snapshot loaded into a fresh learner."""
        if policy == LATEST:
            return self.learner
        r = int(policy)
        if r not in self._snap_cache:
            entry = next((s for s in self.snapshots if s["round"] == r), None)
            if entry is None:
                raise ValueError(f"no snapshot from round {r}")
            learner = self.learner_cls(self.world, dict(self.learner.config), self.seed)
            with np.load(self.folder / entry["file"]) as z:
                learner.load_state_dict({k: z[k] for k in z.files})
            self._snap_cache[r] = learner
        return self._snap_cache[r]

    def _label(self, policy) -> str:
        noun = self.learner_cls.round_noun
        return f"latest ({noun} {self.round})" if policy == LATEST else f"{noun} {policy}"

    def _finish(self, kind: str, reason: str) -> None:
        self.running = False
        self.finished = True
        self._stop_kind = kind
        self.stop_reason = reason
        self._dirty = True  # the loop saves it

    def _loop(self) -> None:
        next_time = time.perf_counter()
        while not self._quit:
            if self.running and time.monotonic() - self._last_save > AUTOSAVE_SECONDS:
                self.save()
            if not self.running:
                if self._pending_ticks > 0:
                    with self.lock:
                        self._tick()
                        self._pending_ticks -= 1
                    continue
                if self._dirty:
                    self.save()  # just stopped by a stop condition
                self._wake.wait(0.25)
                self._wake.clear()
                next_time = time.perf_counter()
                continue

            if self.speed <= 0 and self.human is None:
                # Unlimited: a ~10 ms batch under the lock, then let the server
                # and other projects have a turn.
                with self.lock:
                    deadline = time.perf_counter() + 0.010
                    while self.running and time.perf_counter() < deadline:
                        self._tick()
                time.sleep(0.0005)
                next_time = time.perf_counter()
                continue

            now = time.perf_counter()
            if now < next_time:
                self._wake.wait(min(next_time - now, 0.1))
                self._wake.clear()
                continue
            rate = (1.0 if self.human is not None else self.speed) * self.world.realtime_hz  # a person plays in real time
            interval = 1.0 / rate
            # Ticks due now, capped at ~50 ms worth so we never stall.
            due = min(int((now - next_time) / interval) + 1, max(1, int(rate * 0.05)))
            with self.lock:
                for _ in range(due):
                    if not self.running:
                        break
                    self._tick()
            next_time += due * interval
            if next_time < now - 0.25:
                next_time = now  # fell behind (slow world): don't build a backlog

    # ------------------------------------------------------------ controls
    def play(self) -> None:
        with self.lock:
            if self.finished and self.mode == "train":
                # Keep going past the stop: turn off the condition that fired.
                if self._stop_kind == "max_rounds":
                    self.stop["max_rounds"] = 0
                elif self._stop_kind == "solved":
                    self.stop["when_solved"] = False
                elif self._stop_kind == "patience":
                    self.best_round = self.round
                self.finished, self.stop_reason, self._stop_kind = False, None, None
            self.running = True
        self._wake.set()

    def pause(self) -> None:
        self.running = False
        self._wake.set()
        self.save()

    def step(self, n: int = 1) -> None:
        self.running = False
        self._pending_ticks += max(1, int(n))
        self._wake.set()

    def set_speed(self, speed: float) -> None:
        self.speed = max(0.0, float(speed))
        self._wake.set()

    def set_mode(self, mode: str, map_name: str | None = None, policies: list | None = None,
                 play: bool = False, human: int | None = None) -> None:
        """train: the population learning. run: test the best policy alone on
        one map, learning nothing. Switching either way pauses, so nothing runs
        until asked to; play=True starts a test map at once (a "Start race").
        In a game, policies is one version per side, and human the side a person plays for."""
        with self.lock:
            if mode == "run":
                maps = self.world.all_maps()
                if map_name not in maps["train"] + maps["test"]:
                    raise ValueError(f"no map {map_name!r}")
                if policies is not None:
                    chosen = [LATEST if p == LATEST else int(p) for p in policies] or [LATEST]
                    saved = {s["round"] for s in self.snapshots}
                    if any(p != LATEST and p not in saved for p in chosen):
                        raise ValueError("no such snapshot")
                    # oldest first, "now" last: the order they're listed and coloured in
                    self.run_policies = sorted(set(chosen), key=lambda p: (p == LATEST, 0 if p == LATEST else p))
                    if self.game:
                        self.run_policies = (chosen * 2)[:2]  # one version per side, in the sides' order
                if self.game and len(self.run_policies) < 2:
                    self.run_policies = [LATEST, LATEST]
                self.human = human if self.game and human in (0, 1) else None
                self._keys = (0.0, 0.0)
                self.mode, self.run_map = "run", map_name
                self.running = play
            else:
                self.mode, self.run_map, self.human = "train", None, None
                self.running = False
            self.last_run = None
            self._start_round()
        self._wake.set()

    def set_focus(self, index: int | None) -> None:
        with self.lock:
            if index is None or index < 0:
                self.auto_focus = True
                self._focus_t = -10**9  # re-pick the leader on the next tick
            else:
                self.auto_focus = False
                g = self._watched()
                self.focus = g.start + min(int(index), g.stop - g.start - 1)

    def set_watch(self, k: int) -> None:
        """Training with batched maps: put map k of the round on screen."""
        with self.lock:
            if self.batched:
                self._set_watch(k)

    def update_config(self, world: dict | None = None, learner: dict | None = None,
                      stop: dict | None = None, run: dict | None = None) -> list[str]:
        """Change knobs. Live ones apply now; structural ones on reset().

        Returns the names of changed params that wait for a reset.
        """
        pending: list[str] = []
        with self.lock:
            for cls, current, target, changes in (
                (self.world_cls, self.world_config, self.world, world),
                (self.learner_cls, self.learner_config, self.learner, learner),
            ):
                if not changes:
                    continue
                merged = resolve_params(cls.params, {**current, **changes})
                live_names = {p.name for p in cls.params if p.live}
                changed = {k: v for k, v in merged.items() if v != current[k]}
                live = {k: v for k, v in changed.items() if k in live_names}
                pending += [k for k in changed if k not in live_names]
                current.update(merged)
                if live:
                    target.update_config(live)
            if stop:
                self.stop = resolve_params(STOP_PARAMS, {**self.stop, **stop})
            if run:
                self.run_params = resolve_params(RUN_PARAMS, {**self.run_params, **run})
        self.save()
        return pending

    def _code_versions(self) -> dict:
        return {"world": self.world_cls.version, "learner": self.learner_cls.version}

    def outdated(self) -> list[str]:
        return outdated(self.versions, self.world_cls, self.learner_cls)

    def reset(self) -> None:
        """Forget everything: untrained learner, empty history, no evaluations."""
        with self.lock:
            self.versions = self._code_versions()  # retrained from scratch on today's code
            self.running = False
            self._pending_ticks = 0
            self._build()
            self.evals = []
            self.snapshots, self._snap_cache, self.run_policies = [], {}, [LATEST]
            shutil.rmtree(self.folder / "snapshots", ignore_errors=True)
            self._saved_records = 0
            self._rewrite_records = True
        self.save()

    def close(self, save: bool = True) -> None:
        self._quit = True
        self.running = False
        self._wake.set()
        self._thread.join(timeout=2)
        if save:
            self.save()

    # ------------------------------------------------------------ evaluation
    def evaluate(self, policy=LATEST) -> dict:
        """A policy (the latest, or a saved snapshot's round), once on every map:
        the training maps and the unseen test maps.

        A frozen copy, so training keeps going meanwhile.
        """
        if self.game:
            return self._evaluate_game()
        with self.lock:
            if policy in (None, LATEST):
                policy = LATEST
                learner = copy.deepcopy(self.learner)
                at_round, at_steps = self.round, self.total_steps
            else:
                policy = int(policy)
                learner = self._policy(policy)  # a snapshot never changes: no copy needed
                at_round = policy
                at_steps = next((r["total_steps"] for r in self.records if r["round"] == policy - 1), None)
        world = self.world_cls(dict(self.world_config), EVAL_SEED)
        world.set_round(self.round)  # the training maps as they stand now
        maps = world.maps()
        t0 = time.perf_counter()
        results = []
        for split in ("train", "test"):
            for name in maps[split]:
                success, score, ticks = run_policy(learner, world, name)
                results.append({"map": name, "split": split, "success": success, "score": score,
                                "ticks": ticks, "seconds": ticks / world.realtime_hz,
                                "time": ticks * world.time_per_tick if success else None,
                                "spec": world.render_spec(), "frame": world.render_state(0)})

        def mean(split: str, key: str):
            xs = [float(r[key]) for r in results if r["split"] == split]
            return float(np.mean(xs)) if xs else None

        def total_time(split: str):  # only if it finished every map of the split
            ts = [r["time"] for r in results if r["split"] == split]
            return float(sum(ts)) if ts and None not in ts else None

        result = jsonable({
            "time": time.time(), "at_round": at_round, "at_steps": at_steps, "policy": policy,
            "seconds": time.perf_counter() - t0,
            "train_success": mean("train", "success"), "test_success": mean("test", "success"),
            "train_score": mean("train", "score"), "test_score": mean("test", "score"),
            "train_time": total_time("train"), "test_time": total_time("test"),
            "results": results,
        })
        with self.lock:
            result["id"] = len(self.evals) + 1
            self.evals.append(result)
        self.save()
        return result

    def _evaluate_game(self, most: int = 5, reps: int = 3) -> dict:
        """There's no score to reach in a game, so versions are measured against each other:
        a few saved rounds and the latest, each side of one against each side of the others."""
        with self.lock:
            saved = [s["round"] for s in self.snapshots if s["round"] < self.round]
            pick = sorted({saved[round(i)] for i in np.linspace(0, len(saved) - 1, min(most - 1, len(saved)))}) if saved else []
            versions = [self._policy(r) for r in pick] + [copy.deepcopy(self.learner)]
            at_round, at_steps, config = self.round, self.total_steps, dict(self.world.config)
        t0 = time.perf_counter()
        world = self.world_cls(config, EVAL_SEED)
        table = play_versions(world, versions, reps)
        result = jsonable({"time": time.time(), "at_round": at_round, "at_steps": at_steps, "policy": LATEST,
                           "seconds": time.perf_counter() - t0, "versions": pick + [at_round], "table": table,
                           "games": len(world.maps()["test"]) * reps, "train_success": None, "test_success": None})
        with self.lock:
            result["id"] = len(self.evals) + 1
            self.evals.append(result)
        self.save()
        return result

    # ------------------------------------------------------------ disk
    def meta(self) -> dict:
        last = self.evals[-1] if self.evals else None
        return jsonable({
            "format": FORMAT, "id": self.id, "name": self.name, "scenario": self.scenario,
            "model": self.model, "model_name": self.model_name,
            "versions": self.versions, "outdated": self.outdated(),
            "subtitle": self.subtitle, "description": self.description, "created": self.created,
            "updated": time.time(), "seed": self.seed, "speed": self.speed,
            "world": {"key": self.world_cls.key, "title": self.world_cls.title, "config": self.world_config,
                      "active": self.world.config,
                      **({"plan": plan} if (plan := self.world.plan()) else {})},
            "learner": {"key": self.learner_cls.key, "title": self.learner_cls.title,
                        "config": self.learner_config, "active": self.learner.config, "viz": self.learner_cls.viz,
                        "round_noun": self.learner_cls.round_noun},
            "stop": self.stop, "run": self.run_params, "snapshots": self.snapshots,
            "finished": self.finished, "stop_reason": self.stop_reason, "stop_kind": self._stop_kind,
            "counters": {"round": self.round, "total_steps": self.total_steps,
                         "best_score": self.best_score if np.isfinite(self.best_score) else None,
                         "best_round": self.best_round, "best_times": self.best_times},
            "check": self.check,
            "last_eval": {k: v for k, v in last.items() if k != "results"} if last else None,
        })

    def save(self) -> None:
        with self.lock:
            self.folder.mkdir(parents=True, exist_ok=True)
            _write_atomic(self.folder / "project.json", json.dumps(self.meta(), indent=1).encode())
            ckpt = self.folder / "checkpoint.npz"
            state = self.learner.state_dict()
            if state:
                tmp = ckpt.with_suffix(".npz.tmp")
                with open(tmp, "wb") as f:
                    np.savez_compressed(f, **{k: np.asarray(v) for k, v in state.items()})
                os.replace(tmp, ckpt)
            elif ckpt.exists():
                ckpt.unlink()
            lines = "".join(json.dumps(jsonable(r)) + "\n" for r in self.records[self._saved_records:])
            mode = "w" if self._rewrite_records else "a"
            with open(self.folder / "rounds.jsonl", mode, encoding="utf-8") as f:
                f.write(lines)
            self._saved_records = len(self.records)
            self._rewrite_records = False
            _write_atomic(self.folder / "evals.json", json.dumps(self.evals).encode())
            self._last_save = time.monotonic()
            self._dirty = False

    @classmethod
    def load(cls, folder: Path) -> "Project":
        meta = json.loads((folder / "project.json").read_text(encoding="utf-8"))
        if meta.get("format") != FORMAT:
            raise ValueError("this project was made by an older version of the lab")
        state = None
        if (folder / "checkpoint.npz").exists():
            with np.load(folder / "checkpoint.npz") as z:
                state = {k: z[k] for k in z.files}
        records = []
        if (folder / "rounds.jsonl").exists():
            with open(folder / "rounds.jsonl", encoding="utf-8") as f:
                records = [json.loads(line) for line in f if line.strip()]
        evals = json.loads((folder / "evals.json").read_text()) if (folder / "evals.json").exists() else []
        return cls(folder, meta, state, records, evals)

    # ------------------------------------------------------------ views
    def status(self) -> str:
        if self.running:
            return "running" if self.mode == "run" else "training"
        return "finished" if self.finished else "paused"

    def defaults(self) -> dict:
        """The settings this project starts from: its scenario's declaration in code,
        filled in with each parameter's default. "Restore defaults" goes back to these."""
        decl = next((d for d in declared_projects() if d["scenario"] == self.scenario and d["key"] == self.model), {})
        run = {k: decl[k] for k in ("snapshot_every", "check_every") if decl.get(k) is not None}
        return {"world": resolve_params(self.world_cls.params, decl.get("world_config")),
                "learner": resolve_params(self.learner_cls.params, decl.get("learner_config")),
                "stop": resolve_params(STOP_PARAMS, decl.get("stop")),
                "run": resolve_params(RUN_PARAMS, run or None)}

    def info(self) -> dict:
        """Static description, sent once per client (and again after a reset)."""
        with self.lock:
            return jsonable({**self.meta(), "defaults": self.defaults(), "world_desc": self.world_cls.describe(),
                             "learner_desc": self.learner_cls.describe(), "maps": self.world.all_maps(),
                             "obs_labels": list(self.world.obs_labels), "obs_groups": [list(g) for g in self.world.obs_groups],
                             "action_labels": list(self.world.action_labels)})

    def spec(self) -> dict:
        with self.lock:
            return jsonable({"version": self.spec_version, **self.world.render_spec()})

    def brief(self) -> dict:
        """A few numbers for the project list."""
        return jsonable({"id": self.id, "status": self.status(), "mode": self.mode, "round": self.round,
                         "best_score": self.best_score if np.isfinite(self.best_score) else None,
                         "total_steps": self.total_steps})

    def snapshot(self) -> dict:
        """Everything the browser needs to draw one frame."""
        with self.lock:
            train = self.mode == "train"
            f = min(self.focus, self.n - 1)
            g = self._watched()
            lf = f - g.start  # the focus among the agents on screen
            return jsonable({
                "id": self.id, "status": self.status(), "running": self.running, "speed": self.speed,
                "mode": self.mode, "run_map": self.run_map, "map": self.world.map,
                "split": "train" if self.world.map in self.world.all_maps()["train"] else "test",
                "round": self.round, "total_steps": self.total_steps, "t": self.t,
                "round_wall": self._round_wall,  # real seconds this round has run so far (pauses don't count)
                "leg": self.watch_map if self.batched else self.leg, "legs": self.legs, "batched": self.batched,
                "legs_done": [bool(self.done[k * self.group:(k + 1) * self.group].all()) for k in range(len(self.legs))]
                if self.batched else None,
                "seconds": self.t / self.world.realtime_hz,
                "n": g.stop - g.start, "alive": int((~self.done[g]).sum()), "scores": self.scores[g], "done": self.done[g],
                "alive_all": int((~self.done).sum()), "n_all": self.n,
                "focus": lf, "auto_focus": self.auto_focus,
                "focus_label": self.learner.describe_agent(f % self.group) if train or self.game else self._label(self.run_policies[f]),
                "tags": self.learner.tags() if train else {},
                "run_policies": self.run_policies, "run_labels": [self._label(p) for p in self.run_policies],
                "snapshots": self.snapshots,
                "world": self.world.render_state(lf),
                "brain": {"kind": self.learner_cls.viz,
                          **(self.learner if train else self._run_learners[int(self.world.player_sides()[f])] if self.game
                             else self._run_learners[f]).inspect(f if train or self.game else 0, self.obs[f], train),
                          **self.last},
                "human": self.human,
                "stats": self.learner.stats(),
                "best_score": self.best_score if np.isfinite(self.best_score) else None,
                "best_round": self.best_round, "check": self.check,
                "best_times": self.best_times, "last_run": self.last_run,
                "stop": self.stop, "finished": self.finished, "stop_reason": self.stop_reason,
                "generation": self.generation, "spec_version": self.spec_version, "info_version": self.info_version,
                "eval_count": len(self.evals),
            })

    def records_since(self, cursor: int) -> list[dict[str, Any]]:
        with self.lock:
            return jsonable(self.records[cursor:])


def outdated(versions: dict, world_cls, learner_cls) -> list[str]:
    """What changed in the code since a run was trained, e.g. ["Car track v1 → v2"]: the run
    still opens, but its numbers came from older behaviour."""
    return [f"{cls.title} v{versions[part]} → v{cls.version}"
            for part, cls in (("world", world_cls), ("learner", learner_cls)) if versions[part] != cls.version]


class ProjectStore:
    """Every run, the open ones in memory, each on disk under root/<scenario>/<model>/<run>/.
    A scenario declares its models in code; each model can have any number of runs, each
    with its own settings, history, snapshots and tests. A run's id is
    "<scenario>.<model>.<run>", e.g. "self-driving-cars.ppo.run-2"."""

    ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,60}\.[a-z0-9][a-z0-9-]{0,60}\.[a-z0-9][a-z0-9-]{0,60}$")

    def __init__(self, root: Path = DATA_DIR):
        self.root = root
        self.open: dict[str, Project] = {}
        self._lock = threading.Lock()
        self.version = 0  # bumps whenever the run list changes

    def bump(self) -> None:
        self.version += 1

    def _saved(self) -> dict[str, Path]:
        """id -> folder, for every run on disk."""
        found: dict[str, Path] = {}
        if self.root.exists():
            for f in self.root.glob("*/*/*/project.json"):
                run = f.parent
                found[f"{run.parent.parent.name}.{run.parent.name}.{run.name}"] = run
        return found

    def _folder(self, pid: str) -> Path:
        if not self.ID_RE.match(pid):
            raise KeyError(pid)
        folder = self._saved().get(pid)
        if folder is None:
            raise KeyError(pid)
        return folder

    def create(self, name: str, world: str, learner: str, world_config: dict | None = None,
               learner_config: dict | None = None, stop: dict | None = None,
               seed: int | None = None, speed: float = 1.0, *, scenario: str = "misc", model: str = "model",
               model_name: str = "", subtitle: str = "", description: str = "",
               snapshot_every: int | None = None, check_every: int | None = None) -> Project:
        """A new run of a model, in root/<scenario>/<model>/run-<n>/, opened (paused)."""
        with self._lock:
            taken = set(self._saved()) | set(self.open)
            n = 1
            while f"{scenario}.{model}.run-{n}" in taken:
                n += 1
            key = f"run-{n}"
            pid = f"{scenario}.{model}.{key}"
            if not self.ID_RE.match(pid):
                raise ValueError(f"id {pid!r} is invalid")
            meta = {"format": FORMAT, "id": pid, "model": model, "model_name": model_name or model,
                    "versions": {"world": WORLDS[world].version, "learner": LEARNERS[learner].version},
                    "name": name or f"Run {n}", "scenario": scenario, "subtitle": subtitle,
                    "description": description, "created": time.time(), "seed": seed, "speed": speed,
                    "stop": stop, "world": {"key": world, "config": world_config},
                    "learner": {"key": learner, "config": learner_config},
                    "run": {k: v for k, v in (("snapshot_every", snapshot_every), ("check_every", check_every))
                            if v is not None} or None}
            project = Project(self.root / scenario / model / key, meta)  # validates before touching disk
            self.open[pid] = project
            self.bump()
        project.save()
        return project

    def new_run(self, scenario: str, model: str, name: str = "", copy_from: str | None = None) -> Project:
        """A new run of one of a scenario's declared models: with the model's settings from
        code, or with the settings of another run of the same model."""
        d = next((d for d in declared_projects() if d["scenario"] == scenario and d["key"] == model), None)
        if d is None:
            raise KeyError(f"{scenario}.{model}")
        world_config, learner_config, stop = d.get("world_config"), d.get("learner_config"), d.get("stop")
        seed, speed = d.get("seed"), d.get("speed", 1.0)
        snapshot_every, check_every = d.get("snapshot_every"), d.get("check_every")
        if copy_from:
            src = self.open[copy_from].meta() if copy_from in self.open else \
                json.loads((self._folder(copy_from) / "project.json").read_text(encoding="utf-8"))
            if src.get("scenario") != scenario or src.get("model") != model:
                raise ValueError("settings can only be copied from a run of the same model")
            world_config, learner_config = src["world"].get("config"), src["learner"].get("config")
            stop, seed, speed = src.get("stop"), src.get("seed"), src.get("speed", speed)
            run = src.get("run") or {}
            snapshot_every, check_every = run.get("snapshot_every"), run.get("check_every")
        return self.create(name.strip(), d["world"], d["learner"], world_config, learner_config, stop, seed, speed,
                           scenario=scenario, model=model, model_name=d["name"], subtitle=d.get("subtitle", ""),
                           description=d.get("description", ""), snapshot_every=snapshot_every,
                           check_every=check_every)

    def rename(self, pid: str, name: str) -> None:
        name = name.strip()[:60]
        if not name:
            raise ValueError("a run needs a name")
        if pid in self.open:
            p = self.open[pid]
            with p.lock:
                p.name = name
                p.info_version += 1  # clients pick up the new name
            p.save()
        else:
            f = self._folder(pid) / "project.json"
            meta = json.loads(f.read_text(encoding="utf-8"))
            meta["name"] = name
            _write_atomic(f, json.dumps(meta, indent=1).encode())
        self.bump()

    def get(self, pid: str) -> Project:
        """An open project."""
        try:
            return self.open[pid]
        except KeyError:
            raise KeyError(pid) from None

    def resume(self, pid: str) -> Project:
        """Open a saved project (no-op if it's already open)."""
        with self._lock:
            if pid in self.open:
                return self.open[pid]
            project = Project.load(self._folder(pid))
            self.open[pid] = project
            self.bump()
            return project

    def close(self, pid: str) -> None:
        with self._lock:
            project = self.open.pop(pid)
            self.bump()
        project.close()

    def delete(self, pid: str) -> None:
        """Remove a run and all its data."""
        with self._lock:
            project = self.open.pop(pid, None)
            folder = project.folder if project else self._saved().get(pid)
            self.bump()
        if project:
            project.close(save=False)
        if folder and folder.exists():
            shutil.rmtree(folder)
        elif not project:
            raise KeyError(pid)

    def history(self, pid: str) -> list[dict]:
        """A run's finished rounds, from memory if it's open, else from its file."""
        project = self.open.get(pid)
        if project:
            with project.lock:
                return jsonable(list(project.records))
        path = self._folder(pid) / "rounds.jsonl"
        if not path.exists():
            return []
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def list(self) -> list[dict]:
        """Every run, open or saved, newest activity first."""
        load_plugins()
        out: dict[str, dict] = {}
        for pid, folder in self._saved().items():
            try:
                meta = json.loads((folder / "project.json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if meta.get("format") == FORMAT and meta["world"]["key"] in WORLDS and meta["learner"]["key"] in LEARNERS:
                out[pid] = {**meta, "open": False, "status": "finished" if meta.get("finished") else "closed",
                            "outdated": outdated(meta["versions"], WORLDS[meta["world"]["key"]],
                                                 LEARNERS[meta["learner"]["key"]])}
        for pid, p in list(self.open.items()):
            out[pid] = {**p.meta(), "open": True, "status": p.status()}
        return sorted(out.values(), key=lambda m: m.get("updated", 0), reverse=True)

    def shutdown(self) -> None:
        for p in list(self.open.values()):
            p.close()
