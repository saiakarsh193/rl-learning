"""Neuroevolution: a genetic algorithm that breeds neural networks.

Every agent in the population has its own small network:

    sensors + speed --> hidden layer (tanh) --> outputs (tanh), e.g. steer and throttle

A generation is one round: all of them drive at once, and each one's score
(its fitness) is how far it got. Then the next generation is bred:

    elites     the best few are copied unchanged, so the best never gets lost
    parents    only the top share of the population may have children
    crossover  a child takes each weight from one of two parents at random
    mutation   some of the child's weights get random noise added

There is no gradient and no backpropagation: the networks improve only
because better drivers have more children. A network's weights are its genome:
one flat vector per agent, so the whole population is one matrix and all of
them think in one batched matrix multiply.
"""
from __future__ import annotations

import math

import numpy as np

from ..base import Learner, Param, World, register_learner

ORIGINS = ["random", "elite", "child"]
# What end_round records per generation (the brain panel's trend lines)
HISTORY = ["generation", "best", "mean", "median", "diversity", "beat_parent", "child_mean", "elite_mean"]
HISTORY_LEN = 120


@register_learner
class Neuroevolution(Learner):
    key = "neuroevolution"
    title = "Neuroevolution"
    description = ("A population of small neural networks. Each generation the best survive and have "
                   "children: mixed and mutated copies. No gradients, just selection.")
    obs_kinds = {"box"}
    action_kinds = {"box"}
    viz = "network"
    round_noun = "generation"
    round_hint = ("Nothing changes while they drive. Once every car is out on the last map, "
                  "the best totals become parents and their children make up the next generation.")
    chart_note = ("Don't expect the average to catch up with best. Each generation, all but the elites "
                  "are new children, and mutation breaks most of them: a champion drives at the edge of "
                  "grip, so small changes to its weights send it off the road. The average levels off "
                  "where mutation and selection balance, well below best. Smaller mutations raise it, "
                  "but the search for something better slows down.")
    params = [
        Param("population", "int", 50, "Population", "Networks per generation, all in the world at once.",
              min=4, max=300, live=False),
        Param("hidden", "int", 8, "Hidden neurons", "Size of the single hidden layer.", min=1, max=32, live=False),
        Param("elites", "int", 3, "Elites", "The best few are copied into the next generation unchanged.",
              min=0, max=20),
        Param("parents", "float", 0.2, "Parent share",
              "Only this top share of the generation gets to have children.", min=0.05, max=1.0, step=0.05),
        Param("crossover", "bool", True, "Crossover",
              "Children mix two parents' weights. Off: one parent, mutation only."),
        Param("mutation_rate", "float", 0.15, "Mutation rate",
              "Share of a child's weights that get random noise.", min=0.0, max=1.0, step=0.01),
        Param("mutation_size", "float", 0.4, "Mutation size",
              "How big that noise is (its standard deviation).", min=0.01, max=2.0, step=0.01),
    ]

    def __init__(self, world: World, config: dict, seed: int | None = None):
        super().__init__(world, config, seed)
        self.population = n = config["population"]
        self.n_in = int(np.prod(self.obs_space.shape))
        self.n_out = int(np.prod(self.action_space.shape))
        h = config["hidden"]
        self.shapes = [(self.n_in, h), (h,), (h, self.n_out), (self.n_out,)]
        self.sizes = [int(np.prod(s)) for s in self.shapes]
        self.genomes = self._random(n)
        self.ids = np.arange(1, n + 1)
        self.next_id = n + 1
        self.parent_ids = np.zeros((n, 2), dtype=int)  # 0 = none
        self.born = np.zeros(n, dtype=int)
        self.origin = np.zeros(n, dtype=int)  # index into ORIGINS
        self.prev_rank = np.full(n, -1)  # rank in the previous generation (elites only)
        self.mutated = np.zeros_like(self.genomes, dtype=bool)  # which weights mutation changed at birth
        self.parent_score = np.full(n, np.nan)  # its better parent's score (children only)
        self.history = np.zeros((0, len(HISTORY)))  # one row per finished generation, see HISTORY
        self.last_scores = np.zeros(0)  # the finished generation, best first: score, origin, id
        self.last_origin = np.zeros(0, dtype=int)
        self.last_ids = np.zeros(0, dtype=int)
        self.generation = 0
        self.champion = self.genomes[0].copy()  # best of the last finished generation
        self.champion_mutated = np.zeros(self.champion.shape, dtype=bool)
        self.champion_id = 1
        self.champion_score = math.nan

    # ------------------------------------------------------------ the networks
    def _random(self, n: int) -> np.ndarray:
        parts = []
        for shape, size in zip(self.shapes, self.sizes):
            scale = 1 / math.sqrt(shape[0]) if len(shape) == 2 else 0.5
            parts.append(self.rng.normal(0, scale, (n, size)))
        return np.concatenate(parts, axis=1)

    def _unpack(self, g: np.ndarray) -> list[np.ndarray]:
        out, o = [], 0
        for shape, size in zip(self.shapes, self.sizes):
            out.append(g[:, o:o + size].reshape(len(g), *shape))
            o += size
        return out

    def forward(self, g: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Every network in g on its own input row, at once."""
        w1, b1, w2, b2 = self._unpack(g)
        hidden = np.tanh(np.einsum("ni,nih->nh", x, w1) + b1)
        return hidden, np.tanh(np.einsum("nh,nho->no", hidden, w2) + b2)

    def act(self, obs, explore, focus):
        x = np.asarray(obs, dtype=float).reshape(len(obs), -1)
        # Several maps at once: row i is genome i % population (on map i // population)
        g = self.genomes[np.arange(len(x)) % self.population] if explore else np.repeat(self.champion[None], len(x), axis=0)
        return self.forward(g, x)[1], {}

    # ------------------------------------------------------------ evolution
    def end_round(self, scores, success):
        cfg = self.config
        n = self.population
        order = np.argsort(-scores, kind="stable")
        # What this generation tells us, before it's replaced
        kids = self.origin == 2
        beat = scores[kids] > self.parent_score[kids]
        elite_rows = self.origin == 1
        row = [self.generation, scores.max(), scores.mean(), np.median(scores),
               float(self.genomes.std(axis=0).mean()),
               beat.mean() if kids.any() else np.nan,
               scores[kids].mean() if kids.any() else np.nan,
               scores[elite_rows].mean() if elite_rows.any() else np.nan]
        self.history = np.concatenate([self.history, [row]])[-HISTORY_LEN:]
        self.last_scores, self.last_origin, self.last_ids = scores[order], self.origin[order], self.ids[order]
        self.champion_mutated = self.mutated[order[0]].copy()
        self.champion = self.genomes[order[0]].copy()
        self.champion_id = int(self.ids[order[0]])
        self.champion_score = float(scores[order[0]])
        elites = order[:min(cfg["elites"], n)]
        pool = order[:max(2, math.ceil(cfg["parents"] * n))]
        m = n - len(elites)

        p1 = self.rng.choice(pool, size=m)
        p2 = self.rng.choice(pool, size=m)
        children = self.genomes[p1].copy()
        if cfg["crossover"]:
            mix = self.rng.random(children.shape) < 0.5
            children = np.where(mix, self.genomes[p2], children)
        mutate = self.rng.random(children.shape) < cfg["mutation_rate"]
        children += mutate * self.rng.normal(0, cfg["mutation_size"], children.shape)

        self.genomes = np.concatenate([self.genomes[elites], children])
        self.mutated = np.concatenate([np.zeros((len(elites), children.shape[1]), dtype=bool), mutate])
        self.parent_score = np.concatenate([np.full(len(elites), np.nan),
                                            np.maximum(scores[p1], scores[p2]) if cfg["crossover"] else scores[p1]])
        self.parent_ids = np.concatenate([
            self.parent_ids[elites],
            np.stack([self.ids[p1], self.ids[p2] if cfg["crossover"] else np.zeros(m, dtype=int)], axis=1)])
        self.ids = np.concatenate([self.ids[elites], np.arange(self.next_id, self.next_id + m)])
        self.next_id += m
        self.born = np.concatenate([self.born[elites], np.full(m, self.generation + 1)])
        self.origin = np.concatenate([np.full(len(elites), 1), np.full(m, 2)])
        self.prev_rank = np.concatenate([np.arange(len(elites)), np.full(m, -1)])
        self.generation += 1
        return {"generation": self.generation, "champion": self.champion_id,
                "mutation_rate": cfg["mutation_rate"], "mutation_size": cfg["mutation_size"]}

    def stats(self):
        return {"generation": self.generation, "champion": self.champion_id,
                "champion_score": self.champion_score}

    def tags(self):
        return {"elite": self.origin == 1, "id": self.ids}

    def describe_agent(self, i: int) -> str:
        return f"#{self.ids[i]}"

    def inspect(self, focus, obs, explore):
        focus = focus % self.population  # a row of a several-maps batch is a genome
        g = self.genomes[focus] if explore else self.champion
        x = np.asarray(obs, dtype=float).reshape(1, -1)
        hidden, out = self.forward(g[None], x)
        w1, b1, w2, b2 = (a[0] for a in self._unpack(g[None]))
        mask = self.mutated[focus] if explore else self.champion_mutated
        m1, mb1, m2, mb2 = (a[0] for a in self._unpack(mask[None]))
        if explore:
            agent = {"id": self.ids[focus], "origin": ORIGINS[self.origin[focus]], "born": self.born[focus],
                     "parents": [int(p) for p in self.parent_ids[focus] if p],
                     "prev_rank": int(self.prev_rank[focus]) + 1 if self.prev_rank[focus] >= 0 else None,
                     "parent_score": None if np.isnan(self.parent_score[focus]) else float(self.parent_score[focus])}
        else:
            agent = {"id": self.champion_id, "origin": "champion", "score": self.champion_score}
        cfg = self.config
        return {"input": x[0], "hidden": hidden[0], "output": out[0], "w1": w1, "b1": b1, "w2": w2, "b2": b2,
                "agent": agent, "generation": self.generation, "population": self.population,
                "elites": min(cfg["elites"], self.population),
                "pool": max(2, math.ceil(cfg["parents"] * self.population)),
                "crossover": cfg["crossover"], "mutation_rate": cfg["mutation_rate"],
                "mutation_size": cfg["mutation_size"], "weights": int(sum(self.sizes)),
                "mutated": {"w1": m1, "b1": mb1, "w2": m2, "b2": mb2, "count": int(mask.sum())},
                "last": {"scores": self.last_scores, "origin": [ORIGINS[o] for o in self.last_origin],
                         "ids": self.last_ids},
                "history": [{k: (None if np.isnan(v) else float(v)) for k, v in zip(HISTORY, r)} for r in self.history]}

    # ------------------------------------------------------------ checkpoints
    def state_dict(self):
        return {"genomes": self.genomes, "ids": self.ids, "next_id": self.next_id,
                "parent_ids": self.parent_ids, "born": self.born, "origin": self.origin,
                "prev_rank": self.prev_rank, "generation": self.generation, "champion": self.champion,
                "champion_id": self.champion_id, "champion_score": self.champion_score,
                "mutated": self.mutated, "parent_score": self.parent_score, "history": self.history,
                "last_scores": self.last_scores, "last_origin": self.last_origin, "last_ids": self.last_ids,
                "champion_mutated": self.champion_mutated}

    def load_state_dict(self, state):
        if state["genomes"].shape != self.genomes.shape:
            raise ValueError(f"checkpoint population is {state['genomes'].shape}, expected {self.genomes.shape}")
        for k in ("genomes", "ids", "parent_ids", "born", "origin", "prev_rank", "champion", "mutated",
                  "parent_score", "history", "last_scores", "last_origin", "last_ids", "champion_mutated"):
            setattr(self, k, np.array(state[k]))
        self.next_id = int(state["next_id"])
        self.generation = int(state["generation"])
        self.champion_id = int(state["champion_id"])
        self.champion_score = float(state["champion_score"])
