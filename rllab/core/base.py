"""The plugin contract: what a world and a learner must provide.

A project puts one learner in one world. A world can hold many agents at once
(a population of cars, a team of explorers), so every call works on a batch:
row i of every array belongs to agent i.

    World     reset(n, map) -> obs[n]          step(actions[n]) -> Step
    Learner   act(obs) -> actions[n]           observe(...)  (learn from a step)
              end_round(scores) -> stats       (e.g. breed the next generation)
    Param     a knob; the UI builds its forms from these

Where things live (discovered automatically at startup):
    rllab/core/learners/*.py    learners any scenario can use (@register_learner)
    rllab/scenarios/<name>/     one folder per scenario: its world(s)
                                (@register_world), its chapter.md, and in
                                __init__.py a SCENARIO dict naming its projects
The core chapter (core/chapter.md) has the recipes.
"""
from __future__ import annotations

import importlib
import pkgutil
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, ClassVar

import numpy as np


# ============================================================== spaces
@dataclass(frozen=True)
class Discrete:
    """A finite set {0, 1, ..., n-1}. Tabular learners need this: one row per state."""

    n: int
    kind: str = "discrete"


@dataclass(frozen=True)
class Box:
    """A vector of real numbers. Neural networks take this."""

    shape: tuple[int, ...]
    low: float = float("-inf")
    high: float = float("inf")
    kind: str = "box"


Space = Discrete | Box


# ============================================================== params
@dataclass
class Param:
    name: str
    kind: str  # "float" | "int" | "bool" | "choice"
    default: Any
    label: str = ""
    help: str = ""
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: list[str] | None = None
    # live=True: can change while training. live=False: structural (map size,
    # network shape...), takes effect when training is reset.
    live: bool = True
    section: str = ""  # a sub-heading to group it under in the settings

    def coerce(self, value: Any) -> Any:
        if value is None:
            return self.default
        if self.kind in ("float", "int"):
            v = float(value)
            if self.min is not None:
                v = max(self.min, v)
            if self.max is not None:
                v = min(self.max, v)
            return int(round(v)) if self.kind == "int" else v
        if self.kind == "bool":
            if isinstance(value, str):
                return value.strip().lower() in ("1", "true", "yes", "on")
            return bool(value)
        if self.kind == "choice":
            if value not in (self.choices or []):
                raise ValueError(f"{self.name}: {value!r} is not one of {self.choices}")
            return value
        raise ValueError(f"unknown param kind {self.kind!r}")

    def to_dict(self) -> dict:
        return {**asdict(self), "label": self.label or self.name}


def resolve_params(params: list[Param], overrides: dict | None) -> dict:
    """Fill in defaults, coerce types and reject unknown keys."""
    overrides = overrides or {}
    unknown = set(overrides) - {p.name for p in params}
    if unknown:
        raise ValueError(f"unknown parameter(s): {', '.join(sorted(unknown))}")
    return {p.name: p.coerce(overrides.get(p.name)) for p in params}


# ============================================================== world
@dataclass
class Step:
    """What one tick of the world returns, one row per agent."""

    obs: np.ndarray
    reward: np.ndarray  # float [n]
    done: np.ndarray  # bool [n]: this agent is finished (it stays finished until reset)
    terminated: np.ndarray  # bool [n]: finished for real (goal, crash), not cut off by the clock
    info: dict = field(default_factory=dict)


class World(ABC):
    """The simulation. Subclass, decorate with @register_world, put it in rllab/worlds/.

    Agents that are done stay done: the world ignores their actions and gives
    them reward 0 until the next reset(). A round ends when every agent is done.

    A world has named maps, split into training maps (the learner practises on
    these) and test maps it never sees during training. Evaluation runs on both,
    which is how you tell learning a skill from memorizing a map.

    Visual hooks: render_spec() describes the current map (sent when it changes),
    render_state(focus) is the small per-frame state (sent ~25x a second). The
    browser picks a renderer by `key` (frontend/src/viz/index.tsx).
    """

    key: ClassVar[str] = ""
    title: ClassVar[str] = ""
    description: ClassVar[str] = ""
    params: ClassVar[list[Param]] = []
    # Bump when the same settings would behave differently (physics, scoring, what an input
    # means, the network's shape): runs trained on an older version are flagged as outdated.
    version: ClassVar[int] = 1
    obs_kind: ClassVar[str] = "discrete"  # lets the UI filter learners before an instance exists
    action_kind: ClassVar[str] = "discrete"
    realtime_hz: ClassVar[float] = 10.0  # ticks per second at 1x speed
    agent_noun: ClassVar[str] = "agent"  # "car", "explorer"... for the UI
    score_label: ClassVar[str] = "score"  # what an agent's score (sum of its rewards) means
    # How long a successful agent took is a metric of its own (faster is better),
    # measured in ticks x time_per_tick, shown in time_unit ("steps", "s").
    time_unit: ClassVar[str] = "steps"
    time_per_tick: ClassVar[float] = 1.0

    observation_space: Space
    action_space: Space
    obs_labels: list[str] = []  # names of the observation vector's entries (Box worlds)
    obs_groups: list[tuple[str, int]] = []  # optional: consecutive inputs drawn as a block, e.g. ("sensors", 17)
    action_labels: list[str] = []

    def __init__(self, config: dict, seed: int | None = None):
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.map = ""

    @abstractmethod
    def maps(self) -> dict[str, list[str]]:
        """{"train": [...], "test": [...]} map names."""

    more_maps_coming = False  # a curriculum will add training maps in a later round

    def all_maps(self) -> dict[str, list[str]]:
        """Every map a person can pick, including training maps of other curriculum stages."""
        return self.maps()

    stage: int | None = None  # a curriculum's current stage (0-based), set by set_round

    def plan(self) -> dict | None:
        """A curriculum's plan, written to project.json for the record: stages, rounds and maps."""
        return None

    def set_round(self, round: int) -> None:
        """Called before every training round. A world with a curriculum (training
        maps that change as training goes on) updates maps()["train"] here."""

    @abstractmethod
    def reset(self, n: int, map_name: str) -> np.ndarray: ...

    # A world that can put n agents on each of several maps at once (agent i on maps[i // n])
    # sets batch_maps and implements reset_many() and watch(k), which picks the map that
    # render_spec() and render_state(focus) show, focus counted among that map's agents.
    # A training round then drives all its maps at once instead of one after another.
    batch_maps: ClassVar[bool] = False

    def reset_many(self, n: int, maps: list[str]) -> np.ndarray:
        raise NotImplementedError

    def watch(self, k: int) -> None:
        pass

    @abstractmethod
    def step(self, actions: np.ndarray) -> Step: ...

    def success(self) -> np.ndarray:
        """bool [n]: which agents completed the task this round."""
        return np.zeros(0, dtype=bool)

    def update_config(self, changes: dict) -> None:
        """Apply live parameter changes mid-training."""
        self.config.update(changes)

    # A game between sides (tag's chasers and runners): the "agents" are the players of one
    # game, player_sides() says whose side each is on, and a map holds one game. There's no
    # best agent then: how a game went is its outcome(), from 0 (all the second side's way)
    # to 1 (all the first side's). key_action() lets a person play: it turns the arrow keys held
    # (x: right +1 / left -1, y: up +1 / down -1) into player i's action. Their learner is a
    # Learner with act_side(k, obs): side k's best actions (core/learners/self_play.py).
    sides: ClassVar[list[str]] = []
    outcome_label: ClassVar[str] = ""

    def player_sides(self) -> np.ndarray:
        return np.zeros(0, dtype=int)

    def outcome(self) -> np.ndarray:
        """float [games]: how each game stands."""
        return np.zeros(0)

    def key_action(self, i: int, x: float, y: float) -> np.ndarray:
        raise NotImplementedError

    def render_spec(self) -> dict:
        return {}

    def render_state(self, focus: int) -> dict:
        return {}

    # Agents trained with different settings in one world (the sandbox): the world is built
    # from a config that can serve all of them, and each agent sees it through its own view.
    @classmethod
    def shared_config(cls, base: dict, configs: list[dict]) -> dict:
        """A config whose observations every one of `configs` can be derived from."""
        return base

    def obs_view(self, own: "World"):
        """A function turning this world's observations into what an agent trained in a world
        like `own` expects, or None if they're already the same."""
        return None

    def render_state_as(self, focus: int, own: "World") -> dict:
        """render_state, as the focused agent (trained in a world like `own`) sees it."""
        return self.render_state(focus)

    @classmethod
    def describe(cls) -> dict:
        return {"key": cls.key, "title": cls.title, "description": cls.description,
                "obs_kind": cls.obs_kind, "action_kind": cls.action_kind,
                "realtime_hz": cls.realtime_hz, "agent_noun": cls.agent_noun,
                "sides": cls.sides, "outcome_label": cls.outcome_label,
                "score_label": cls.score_label, "time_unit": cls.time_unit, "time_per_tick": cls.time_per_tick,
                "params": [p.to_dict() for p in cls.params]}


# ============================================================== learner
class Learner(ABC):
    """The algorithm. Subclass, decorate with @register_learner, put it in rllab/learners/.

    Every tick:   actions, info = act(obs, explore, focus)
                  info          = observe(obs, actions, step, active, focus)
    Every round:  stats         = end_round(scores, success)

    `explore=False` means "your best policy, no randomness": the greedy policy,
    the champion of the last generation... That's what evaluations and the Run
    view use. `focus` is the agent the user is looking at: return what it was
    thinking (it reaches the brain panel). act() and observe() may get k x population
    rows when a world drives several maps at once: row i is agent i % population on
    map i // population, and inspect(focus) then gets the row. inspect() returns its internals
    (Q-table, network weights and activations...); `viz` names the panel that
    draws them. state_dict() / load_state_dict() save and restore everything.
    """

    key: ClassVar[str] = ""
    title: ClassVar[str] = ""
    description: ClassVar[str] = ""
    params: ClassVar[list[Param]] = []
    # Bump when the same settings would behave differently (physics, scoring, what an input
    # means, the network's shape): runs trained on an older version are flagged as outdated.
    version: ClassVar[int] = 1
    obs_kinds: ClassVar[set[str]] = {"discrete", "box"}
    action_kinds: ClassVar[set[str]] = {"discrete", "box"}
    viz: ClassVar[str] = "none"
    round_noun: ClassVar[str] = "round"  # what one round is called: "episode", "generation"
    # One sentence on what happens during and after a round, shown while training.
    round_hint: ClassVar[str] = "When every agent is out, the next round starts."
    chart_note: ClassVar[str] = ""  # how to read best vs average for this learner, under the progress chart

    def __init__(self, world: World, config: dict, seed: int | None = None):
        self.obs_space = world.observation_space
        self.action_space = world.action_space
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.population = 1  # how many agents it puts in the world

    @classmethod
    def supports(cls, world_cls: type[World]) -> bool:
        return world_cls.obs_kind in cls.obs_kinds and world_cls.action_kind in cls.action_kinds and not world_cls.sides

    @abstractmethod
    def act(self, obs: np.ndarray, explore: bool, focus: int) -> tuple[np.ndarray, dict]: ...

    def observe(self, obs: np.ndarray, actions: np.ndarray, step: Step,
                active: np.ndarray, focus: int) -> dict:
        """Learn from one tick. `active`: agents that were still going before it."""
        return {}

    def end_round(self, scores: np.ndarray, success: np.ndarray) -> dict:
        """The round is over (every agent done). Returns stats to log with it."""
        return self.stats()

    def maps_changed(self) -> None:
        """The training maps just changed mid-run (a curriculum step). A learner
        that has grown confident can loosen up here to explore the new maps."""

    def update_config(self, changes: dict) -> None:
        self.config.update(changes)

    def stats(self) -> dict:
        return {}

    def tags(self) -> dict[str, list]:
        """Per-agent labels for the world view, e.g. {"elite": [True, False, ...]}."""
        return {}

    def describe_agent(self, i: int) -> str:
        return f"#{i + 1}"

    def inspect(self, focus: int, obs: Any, explore: bool) -> dict:
        return {}

    def state_dict(self) -> dict[str, Any]:
        """Everything needed to resume: arrays and plain scalars."""
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        pass

    @classmethod
    def describe(cls) -> dict:
        return {"key": cls.key, "title": cls.title, "description": cls.description,
                "obs_kinds": sorted(cls.obs_kinds), "action_kinds": sorted(cls.action_kinds),
                "viz": cls.viz, "round_noun": cls.round_noun, "round_hint": cls.round_hint, "chart_note": cls.chart_note,
                "params": [p.to_dict() for p in cls.params]}


# ============================================================== registry
WORLDS: dict[str, type[World]] = {}
LEARNERS: dict[str, type[Learner]] = {}


def register_world(cls):
    WORLDS[cls.key] = cls
    return cls


def register_learner(cls):
    LEARNERS[cls.key] = cls
    return cls


SCENARIOS: dict[str, dict] = {}  # folder name -> its SCENARIO dict (+ "key", "dir")


@lru_cache(maxsize=1)
def load_plugins() -> None:
    """Import core/learners/* and every scenario package, so decorators run.

    A scenario package's __init__.py imports its world modules and defines
    SCENARIO = {"title", "summary", "order", "projects": [project, ...]}, where
    each project is what the store creates on first start: key (also its id and
    folder name), name, subtitle, description, world, learner, world_config,
    learner_config, stop, seed, speed.
    """
    learners = importlib.import_module("rllab.core.learners")
    for mod in pkgutil.iter_modules(learners.__path__):
        importlib.import_module(f"rllab.core.learners.{mod.name}")
    scenarios = importlib.import_module("rllab.scenarios")
    for mod in pkgutil.iter_modules(scenarios.__path__):
        if not mod.ispkg:
            continue
        pkg = importlib.import_module(f"rllab.scenarios.{mod.name}")
        info = getattr(pkg, "SCENARIO", None)
        if info is not None:
            key = mod.name.replace("_", "-")  # the folder name, as a URL/data-folder key
            SCENARIOS[key] = {**info, "key": key, "dir": Path(pkg.__file__).parent}


def declared_projects() -> list[dict]:
    """Every model the scenarios declare, each tagged with its scenario. A model is one
    learner trained on the scenario's world, with its own run data, snapshots and settings."""
    load_plugins()
    return [{**m, "scenario": key} for key, sc in SCENARIOS.items() for m in sc.get("models", [])]


def catalog() -> dict:
    load_plugins()
    scenarios = sorted(({k: v for k, v in sc.items() if k != "dir"} for sc in SCENARIOS.values()),
                       key=lambda sc: sc.get("order", 999))
    return {"scenarios": scenarios,
            "worlds": [c.describe() for c in WORLDS.values()],
            "learners": [{**c.describe(), "worlds": [w for w, wc in WORLDS.items() if c.supports(wc)]}
                         for c in LEARNERS.values()]}


# ============================================================== helpers
def jsonable(x: Any, decimals: int = 4) -> Any:
    """numpy values -> compact JSON-friendly Python values."""
    if isinstance(x, np.ndarray):
        return np.round(x, decimals).tolist() if np.issubdtype(x.dtype, np.floating) else x.tolist()
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return round(v, decimals) if np.isfinite(v) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, dict):
        return {k: jsonable(v, decimals) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v, decimals) for v in x]
    return x


@lru_cache(maxsize=1)
def device_info() -> dict:
    """What compute is available. Current learners use numpy; big networks will use torch."""
    try:
        import torch
    except ImportError:
        return {"torch": None, "device": "cpu", "cuda": False, "gpu": None,
                "note": "PyTorch not installed: current learners run on numpy (CPU), which is right "
                        "for their size. Big neural networks will need it."}
    cuda = torch.cuda.is_available()
    return {"torch": torch.__version__, "device": "cuda" if cuda else "cpu", "cuda": cuda,
            "gpu": torch.cuda.get_device_name(0) if cuda else None,
            "note": None if cuda else "PyTorch is a CPU build: install the CUDA build to train on the GPU."}


def torch_device():
    """The device torch-based learners should put their tensors on."""
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
