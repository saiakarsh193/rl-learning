r"""Classic learners: a random baseline and tabular Q-learning.

Q-learning keeps a table Q[state, action]: its guess of the total future
reward for taking that action in that state. After every step it nudges one
entry toward what just happened (the TD update, chapter 01):

    target = r + gamma * max_a' Q[s', a']        (0 instead of the max if the episode ended)
    Q[s, a] += alpha * (target - Q[s, a])

Several explorers can share one table: they all read it to choose moves and
all write their experience into it, so it fills in faster. It is still one
brain, a lookup table indexed by state number, which is why it can't help in a
maze it has never seen.
"""
from __future__ import annotations

import numpy as np

from ..base import Learner, Param, Step, World, register_learner


@register_learner
class RandomPolicy(Learner):
    key = "random"
    title = "Random"
    description = "Picks every action at random and never learns. The baseline: anything that learns should beat it."
    round_hint = "Nothing is learned: every round is as random as the first."
    params = [Param("agents", "int", 10, "Agents", "How many random agents to put in the world.",
                    min=1, max=200, live=False)]

    def __init__(self, world: World, config: dict, seed: int | None = None):
        super().__init__(world, config, seed)
        self.population = config["agents"]

    def act(self, obs, explore, focus):
        n = len(obs)
        space = self.action_space
        if space.kind == "discrete":
            return self.rng.integers(space.n, size=n), {}
        lo = space.low if np.isfinite(space.low) else -1.0
        hi = space.high if np.isfinite(space.high) else 1.0
        return self.rng.uniform(lo, hi, size=(n, *space.shape)), {}


TD_PARAMS = [
    Param("explorers", "int", 1, "Explorers",
          "Agents exploring at once. They all read and update the same Q-table, so it fills in faster.",
          min=1, max=50, live=False),
    Param("alpha", "float", 0.5, "Learning rate α",
          "How far each update moves Q(s,a) toward the target. 1 = replace it outright.",
          min=0.01, max=1.0, step=0.01),
    Param("gamma", "float", 0.99, "Discount γ",
          "How much future rewards count. 0 = only the next reward matters.", min=0.0, max=1.0, step=0.01),
    Param("epsilon", "float", 0.1, "Exploration ε",
          "Chance of a random action instead of the best-known one.", min=0.0, max=1.0, step=0.01),
    Param("epsilon_decay", "float", 1.0, "ε decay per episode",
          "ε is multiplied by this after each episode. 1 = constant.", min=0.9, max=1.0, step=0.001),
    Param("epsilon_min", "float", 0.01, "Minimum ε", "Decay stops here.", min=0.0, max=1.0, step=0.01),
    Param("init_q", "float", 0.0, "Initial Q",
          "Every entry starts here. Above the true values (optimistic) makes untried moves look "
          "attractive, which drives exploration.", min=-100, max=100, step=1, live=False),
]


@register_learner
class QLearning(Learner):
    key = "q_learning"
    title = "Q-learning"
    description = ("A table of guesses, Q(state, action), corrected after every step toward "
                   "reward + the best guess from the next state.")
    obs_kinds = {"discrete"}
    action_kinds = {"discrete"}
    viz = "tabular_q"
    round_noun = "episode"
    round_hint = ("Every step, each explorer corrects one entry of the shared Q-table. "
                  "When all have found the exit or run out of steps (on every training maze), the next episode starts.")
    params = TD_PARAMS

    def __init__(self, world: World, config: dict, seed: int | None = None):
        super().__init__(world, config, seed)
        self.population = config["explorers"]
        self.n_states, self.n_actions = self.obs_space.n, self.action_space.n
        self.Q = np.full((self.n_states, self.n_actions), float(config["init_q"]))
        self.visits = np.zeros(self.n_states, dtype=np.int64)
        self.epsilon = config["epsilon"]
        self.updates = 0

    def update_config(self, changes):
        super().update_config(changes)
        if "epsilon" in changes:
            self.epsilon = changes["epsilon"]

    def act(self, obs, explore, focus):
        obs = np.asarray(obs, dtype=int)
        q = self.Q[obs]
        # argmax with random tie-breaking (all-zero rows early on would always pick "up")
        ties = q == q.max(axis=1, keepdims=True)
        greedy = np.argmax(ties * self.rng.random(q.shape), axis=1)
        actions = greedy.copy()
        explored = np.zeros(len(obs), dtype=bool)
        if explore and self.epsilon > 0:
            explored = self.rng.random(len(obs)) < self.epsilon
            actions[explored] = self.rng.integers(self.n_actions, size=int(explored.sum()))
        return actions, {"s": obs[focus], "q": q[focus], "greedy": greedy[focus],
                         "explored": explored[focus], "epsilon": self.epsilon if explore else 0.0}

    def observe(self, obs, actions, step: Step, active, focus):
        alpha, gamma = self.config["alpha"], self.config["gamma"]
        info: dict = {}
        # One explorer at a time: two of them can update the same entry in one tick.
        for i in np.flatnonzero(active):
            s, a, r, s2 = int(obs[i]), int(actions[i]), float(step.reward[i]), int(step.obs[i])
            terminated = bool(step.terminated[i])
            q_before = self.Q[s, a]
            bootstrap = 0.0 if terminated else float(self.Q[s2].max())
            target = r + gamma * bootstrap
            td_error = target - q_before
            self.Q[s, a] = q_before + alpha * td_error
            self.visits[s] += 1
            self.updates += 1
            if i == focus:
                info = {"rule": "q_learning", "s": s, "a": a, "r": r, "s2": s2, "terminated": terminated,
                        "alpha": alpha, "gamma": gamma, "q_before": q_before, "bootstrap": bootstrap,
                        "target": target, "td_error": td_error, "q_after": self.Q[s, a]}
        return info

    def end_round(self, scores, success):
        self.epsilon = max(self.config["epsilon_min"], self.epsilon * self.config["epsilon_decay"])
        return self.stats()

    def stats(self):
        return {"epsilon": self.epsilon, "updates": self.updates}

    def inspect(self, focus, obs, explore):
        return {"q": self.Q, "visits": self.visits, "epsilon": self.epsilon}

    def state_dict(self):
        return {"Q": self.Q, "visits": self.visits, "epsilon": self.epsilon, "updates": self.updates}

    def load_state_dict(self, state):
        if state["Q"].shape != self.Q.shape:
            raise ValueError(f"checkpoint Q-table is {state['Q'].shape}, expected {self.Q.shape}")
        self.Q = np.array(state["Q"], dtype=float)
        self.visits = np.array(state["visits"], dtype=np.int64)
        self.epsilon = float(state["epsilon"])
        self.updates = int(state["updates"])
