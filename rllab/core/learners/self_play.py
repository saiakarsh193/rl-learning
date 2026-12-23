"""Self-play: two sides learn by playing each other, each with its own PPO.

For worlds that are a game between sides (World.sides), like tag. Every player of a side
shares that side's network, and both networks learn from the same games:

    side 0 (chasers)  its own actor and critic  <- what the chasers did and earned
    side 1 (runners)  its own actor and critic  <- what the runners did and earned

To each side the other is just part of the world, but a part that keeps changing: as one
gets better, the other's old habits stop working. That's what makes it keep learning, and
also what can make it run in circles, forgetting how to beat a trick it hasn't seen for a
while. So copies of both networks are kept along the way, and in a share of the games one
side is played by an old copy. The copy doesn't learn; the side facing it does.

Those games are a measurement too. Against today's opponent a side can improve and still
win no more often, because the opponent improved as well. Against a fixed old copy,
getting better shows.
"""
from __future__ import annotations

import numpy as np

from ..base import Param, Step, World, register_learner
from .ppo import Learner, PPO

ACTOR = ("W1", "b1", "W2", "b2", "log_std")  # all a kept copy needs: it acts, it doesn't learn


@register_learner
class SelfPlay(Learner):
    key = "self_play"
    title = "Self-play (PPO × 2)"
    description = ("Two sides, one network each, learning from the same games: against each other as they are now, "
                   "and against older copies of each other.")
    obs_kinds = {"box"}
    action_kinds = {"box"}
    viz = "self-play"
    round_noun = "round"
    round_hint = ("Both sides learn as they play. In some of the games one side is played by an older copy of itself, "
                  "so the other doesn't forget how to beat it.")
    chart_note = ("Today against today, a flat line doesn't mean nobody is learning: both sides may be improving at the "
                  "same pace. The games against older copies show it: a side that got better does better there than today's "
                  "opponent lets it.")
    params = [
        Param("past_share", "float", 0.34, "Games against the past",
              "The share of each round's games where one side is played by an older copy. 0 = only today's opponent.",
              min=0, max=1, step=0.01, section="Self-play"),
        Param("keep_every", "int", 10, "Keep a copy every", "Both networks are copied every this many rounds, as future opponents.",
              min=1, max=200, section="Self-play"),
        Param("keep", "int", 16, "Copies kept", "When there are more, they're thinned out evenly, always keeping the first.",
              min=2, max=40, section="Self-play"),
        *[p for p in PPO.params if p.name != "agents"],
    ]

    def __init__(self, world: World, config: dict, seed: int | None = None):
        super().__init__(world, config, seed)
        self.sides = list(world.sides)
        self.who = np.asarray(world.player_sides())  # the side of each player of a game
        self.population = len(self.who)
        self.count = [int((self.who == k).sum()) for k in range(len(self.sides))]
        self.ppo = [PPO(world, self._ppo_config(k), None if seed is None else seed * 10 + k) for k in range(len(self.sides))]
        self.pool: list[dict] = []  # kept copies, oldest first: {round, nets: one actor per side}
        self.rounds = 0
        # Per game of this round: None (today against today), or (the side the past plays, which copy)
        self.matches: list[tuple[int, int] | None] = []
        self._new_round = True
        self._held = 0  # ticks the copies have held their decision
        self._past_act: dict[int, np.ndarray] = {}  # game -> the actions of its copy's players
        self._outcome = np.zeros(0)
        self._last: dict[str, float] = {}

    @classmethod
    def supports(cls, world_cls):
        return world_cls.obs_kind == "box" and world_cls.action_kind == "box" and len(world_cls.sides) == 2

    def _ppo_config(self, k: int) -> dict:
        return {**{p.name: self.config[p.name] for p in PPO.params if p.name != "agents"}, "agents": self.count[k]}

    def update_config(self, changes):
        super().update_config(changes)
        for k, lr in enumerate(self.ppo):
            lr.update_config(self._ppo_config(k))

    # ------------------------------------------------------------ who plays whom
    def _draw_matches(self, games: int) -> None:
        self.matches = [None] * games
        n = min(games, round(self.config["past_share"] * games)) if self.pool else 0
        first = self.rounds  # which side faces the past takes turns
        for i, g in enumerate(self.rng.permutation(games)[:n]):
            self.matches[g] = ((first + i) % 2, int(self.rng.integers(len(self.pool))))
        self._held, self._past_act = 0, {}
        self._new_round = False

    def _rows(self, k: int, n: int) -> np.ndarray:
        """Side k's rows among n (every player of every game), game by game."""
        return np.flatnonzero(np.tile(self.who == k, n // self.population))

    def _past_rows(self, n: int) -> np.ndarray:
        """bool [n]: played by an old copy."""
        out = np.zeros((n // self.population, self.population), dtype=bool)
        for g, m in enumerate(self.matches):
            if m is not None:
                out[g] = self.who == m[0]
        return out.ravel()

    # ------------------------------------------------------------ acting and learning
    def act_side(self, k: int, obs: np.ndarray) -> np.ndarray:
        """Side k's best policy, no randomness: for tests and for games between saved versions."""
        return self.ppo[k].actor(np.asarray(obs, dtype=float))[1]

    def act(self, obs, explore, focus):
        n = len(obs)
        actions = np.zeros((n, self.ppo[0].n_out))
        if explore and (self._new_round or len(self.matches) != n // self.population):
            self._draw_matches(n // self.population)
        for k, lr in enumerate(self.ppo):
            rows = self._rows(k, n)
            actions[rows] = lr.act(obs[rows], explore, 0)[0]
        if explore:
            fresh = self._held % self.config["decide_every"] == 0
            for g, m in enumerate(self.matches):
                if m is None:
                    continue
                rows = g * self.population + np.flatnonzero(self.who == m[0])
                if fresh or g not in self._past_act:
                    p = self.pool[m[1]]["nets"][m[0]]
                    _, mu = _actor(p, obs[rows])
                    self._past_act[g] = mu + np.exp(p["log_std"]) * self.rng.normal(size=mu.shape)
                actions[rows] = self._past_act[g]
            self._held += 1
        return actions, {}

    def observe(self, obs, actions, step, active, focus):
        n = len(obs)
        learning = active & ~self._past_rows(n)
        events = np.array(step.info.get("events", [None] * n), dtype=object)
        for k, lr in enumerate(self.ppo):
            r = self._rows(k, n)
            lr.observe(obs[r], actions[r], Step(step.obs[r], step.reward[r], step.done[r], step.terminated[r],
                                                {"events": events[r]}), learning[r], 0)
        self._outcome = np.asarray(step.info["outcome"], dtype=float)
        return {}

    def end_round(self, scores, success):
        def mean(kind):
            xs = [o for o, m in zip(self._outcome, self.matches) if (None if m is None else m[0]) == kind]
            return float(np.mean(xs)) if xs else None

        self.rounds += 1
        # The outcome of each kind of game. "a" and "b" are the sides, in the world's order.
        self._last = {k: v for k, v in (("today", mean(None)), ("a_vs_past", mean(1)), ("b_vs_past", mean(0))) if v is not None}
        if self.rounds == 1 or self.rounds % self.config["keep_every"] == 0:
            self.pool.append({"round": self.rounds,
                              "nets": [{p: lr.p[p].astype(np.float32) for p in ACTOR} for lr in self.ppo]})
            while len(self.pool) > self.config["keep"]:
                gaps = [self.pool[i + 1]["round"] - self.pool[i - 1]["round"] for i in range(1, len(self.pool) - 1)]
                del self.pool[1 + int(np.argmin(gaps))]
        self._new_round = True
        return self.stats()

    # ------------------------------------------------------------ reporting
    def stats(self):
        out = dict(self._last)
        for s, lr in zip(("a", "b"), self.ppo):
            out[f"{s}_std"] = float(np.exp(lr.p["log_std"]).mean())
        out["updates"] = self.ppo[0].updates
        return out

    def describe_agent(self, i):
        k = int(self.who[i])
        return f"{self.sides[k]} {int((self.who[:i] == k).sum()) + 1}"

    def inspect(self, focus, obs, explore):
        i, g = focus % self.population, focus // self.population
        k = int(self.who[i])
        nth = int((self.who[:i] == k).sum())
        out = self.ppo[k].inspect(g * self.count[k] + nth, obs, explore)
        match = self.matches[g] if explore and g < len(self.matches) else None
        past = None
        if match is not None and match[0] == k and match[1] < len(self.pool):  # an old copy is playing this one
            kept = self.pool[match[1]]
            p, past = kept["nets"][k], kept["round"]
            h, mu = _actor(p, np.asarray(obs, dtype=float).reshape(1, -1))
            out.update(hidden=h[0], output=mu[0], w1=p["W1"], b1=p["b1"], w2=p["W2"], b2=p["b2"],
                       std=np.exp(p["log_std"]), sample=self._past_act[g][nth] if g in self._past_act else mu[0])
        out.update(side=k, sides=self.sides, past=past, copies=[c["round"] for c in self.pool],
                   matches=[None if m is None else {"side": m[0], "round": self.pool[m[1]]["round"]} for m in self.matches]
                   if explore and not self._new_round else [])
        return out

    # ------------------------------------------------------------ checkpoints
    def state_dict(self):
        out = {f"{k}_{name}": v for k, lr in enumerate(self.ppo) for name, v in lr.state_dict().items()}
        out["rounds"] = self.rounds
        out["pool_rounds"] = np.array([c["round"] for c in self.pool], dtype=int)
        for k in range(len(self.sides)):
            for p in ACTOR if self.pool else ():
                out[f"pool{k}_{p}"] = np.stack([c["nets"][k][p] for c in self.pool])
        return out

    def load_state_dict(self, state):
        for k, lr in enumerate(self.ppo):
            lr.load_state_dict({name[2:]: v for name, v in state.items() if name.startswith(f"{k}_")})
        self.rounds = int(state["rounds"])
        self.pool = [{"round": int(r), "nets": [{p: np.array(state[f"pool{k}_{p}"][i]) for p in ACTOR}
                                                for k in range(len(self.sides))]}
                     for i, r in enumerate(state["pool_rounds"])]
        self.matches, self._new_round = [], True


def _actor(p: dict, x: np.ndarray):
    h = np.tanh(x @ p["W1"] + p["b1"])
    return h, np.tanh(h @ p["W2"] + p["b2"])
