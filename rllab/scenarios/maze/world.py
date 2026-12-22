"""Maze: explorers on a grid, looking for the exit.

Each explorer starts top-left and wants the exit bottom-right. Every move
costs -1, so the fastest route scores best; walls block. An explorer is done
when it reaches the exit or runs out of time.

Mazes are generated, not drawn: "maze 3" of a given size is always the same
maze. The first few are for training, the rest are test mazes the learner
never sees while training. The observation is just the explorer's cell
number, which is exactly why a Q-table can't carry anything over to a new
maze (chapter 01).
"""
from __future__ import annotations

import numpy as np

from ...core import Discrete, Param, Step, World, register_world

MOVES = np.array([(-1, 0), (0, 1), (1, 0), (0, -1)])  # up, right, down, left


def generate_maze(size: int, index: int, openness: float) -> np.ndarray:
    """A (2*size+1)^2 grid of walls (True) carved by a randomized depth-first search.

    That alone makes a perfect maze (exactly one route between any two cells);
    `openness` then knocks down that fraction of the remaining inner walls, so
    there are shortcuts and loops.
    """
    rng = np.random.default_rng(1000 * size + index)
    n = 2 * size + 1
    wall = np.ones((n, n), dtype=bool)
    visited = np.zeros((size, size), dtype=bool)
    visited[0, 0] = True
    wall[1, 1] = False
    stack = [(0, 0)]
    while stack:
        r, c = stack[-1]
        options = [(r + dr, c + dc) for dr, dc in MOVES
                   if 0 <= r + dr < size and 0 <= c + dc < size and not visited[r + dr, c + dc]]
        if not options:
            stack.pop()
            continue
        nr, nc = options[rng.integers(len(options))]
        wall[r + nr + 1, c + nc + 1] = False  # the wall between the two cells
        wall[2 * nr + 1, 2 * nc + 1] = False
        visited[nr, nc] = True
        stack.append((nr, nc))
    inner = [(r, c) for r in range(1, n - 1) for c in range(1, n - 1)
             if wall[r, c] and (r % 2) != (c % 2)]
    k = int(round(openness * len(inner)))
    for i in rng.choice(len(inner), size=k, replace=False) if k else []:
        wall[inner[i]] = False
    return wall


@register_world
class Maze(World):
    key = "maze"
    title = "Maze"
    description = ("Explorers look for the exit of a generated maze. Every step costs −1, "
                   "so shorter routes score better. Test mazes are never trained on.")
    agent_noun = "explorer"
    score_label = "return (−1 per step)"
    realtime_hz = 8.0
    obs_kind = "discrete"
    action_kind = "discrete"
    action_labels = ["up", "right", "down", "left"]
    params = [
        Param("size", "int", 6, "Maze size", "Cells per side. The grid is 2 × size + 1 squares, walls included.",
              min=3, max=12, live=False),
        Param("train_mazes", "int", 1, "Training mazes", "How many mazes it trains on, one round each in turn.",
              min=1, max=8, live=False),
        Param("test_mazes", "int", 4, "Test mazes",
              "Mazes it never trains on. Evaluation runs on these too.", min=0, max=8, live=False),
        Param("openness", "float", 0.1, "Openness",
              "Share of inner walls knocked down, so there is more than one route.",
              min=0.0, max=0.5, step=0.05, live=False),
        Param("max_steps", "int", 200, "Time limit",
              "An explorer that hasn't found the exit after this many steps is out.", min=20, max=5000, step=10),
    ]

    def __init__(self, config: dict, seed: int | None = None):
        super().__init__(config, seed)
        self.size = config["size"]
        self.rows = self.cols = 2 * self.size + 1
        self.observation_space = Discrete(self.rows * self.cols)
        self.action_space = Discrete(4)
        names = [f"maze {i + 1}" for i in range(config["train_mazes"] + config["test_mazes"])]
        self._maps = {"train": names[:config["train_mazes"]], "test": names[config["train_mazes"]:]}
        self._walls: dict[str, np.ndarray] = {}
        self.start = np.array([1, 1])
        self.goal = np.array([self.rows - 2, self.cols - 2])
        self.reset(1, names[0])

    def maps(self) -> dict[str, list[str]]:
        return self._maps

    def walls(self, name: str) -> np.ndarray:
        if name not in self._walls:
            self._walls[name] = generate_maze(self.size, int(name.split()[-1]), self.config["openness"])
        return self._walls[name]

    def reset(self, n: int, map_name: str) -> np.ndarray:
        self.map = map_name
        self.wall = self.walls(map_name)
        self.pos = np.tile(self.start, (n, 1))
        self.done = np.zeros(n, dtype=bool)
        self.reached = np.zeros(n, dtype=bool)
        self.t = 0
        self.history = [self.pos.copy()]
        return self._obs()

    def _obs(self) -> np.ndarray:
        return self.pos[:, 0] * self.cols + self.pos[:, 1]

    def step(self, actions: np.ndarray) -> Step:
        actions = np.asarray(actions, dtype=int)
        active = ~self.done
        self.t += 1
        target = self.pos + MOVES[actions]  # the outer wall keeps targets on the grid
        blocked = self.wall[target[:, 0], target[:, 1]]
        move = active & ~blocked
        self.pos[move] = target[move]
        reward = np.where(active, -1.0, 0.0)
        reached = active & (self.pos == self.goal).all(axis=1)
        timeout = active & ~reached & (self.t >= self.config["max_steps"])
        self.reached |= reached
        self.done |= reached | timeout
        events = [None] * len(actions)
        for i in np.flatnonzero(active):
            events[i] = "goal" if reached[i] else "timeout" if timeout[i] else "bump" if blocked[i] else None
        self.history.append(self.pos.copy())
        # Reaching the exit really ends it; running out of time is a cut-off
        # (the explorer could have kept going), so it isn't "terminated".
        return Step(self._obs(), reward, self.done.copy(), self.reached.copy(), {"events": events})

    def success(self) -> np.ndarray:
        return self.reached.copy()

    def render_spec(self) -> dict:
        return {"type": "grid", "rows": self.rows, "cols": self.cols, "map": self.map,
                "walls": ["".join("#" if w else "." for w in row) for row in self.wall],
                "start": self.start, "goal": self.goal, "arrows": ["↑", "→", "↓", "←"]}

    def render_state(self, focus: int) -> dict:
        trail = [h[focus] for h in self.history[-400:]]
        return {"agents": self.pos, "done": self.done, "reached": self.reached,
                "trail": trail, "t": self.t}
