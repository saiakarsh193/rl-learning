"""PPO (Proximal Policy Optimization): reinforcement learning with an actor and a critic.

Unlike neuroevolution, every agent drives with the SAME network, and it learns
while they drive, from every single step:

    actor   sensors --> hidden (tanh) --> the MEAN of each action (tanh)
            plus a learned spread (std) per action: the agent samples its
            action from a bell curve around the mean. That randomness is its
            exploration; it shrinks as the policy grows sure of itself.
    critic  sensors --> hidden (tanh) --> one number: the value V(s), how much
            reward it expects from here on.

Every `rollout` ticks it learns from what all agents just did:

    1. advantage   for each step: did things go better or worse than the critic
                   expected? A = (reward + what came after) - V(s), with GAE
                   blending one-step and long-run estimates (lambda).
    2. actor       make actions with A > 0 more likely and A < 0 less likely,
                   but clip the change: the new policy may not move more than
                   `clip` (20%) away from the one that collected the data.
                   That clip is the "proximal" in PPO: small, safe steps.
    3. critic      move V(s) towards what actually happened.

Both networks are plain numpy, with backprop and Adam written out below: about
the smallest complete PPO there is. The networks are tiny, so the CPU is fine.
"""
from __future__ import annotations

import math

import numpy as np

from ..base import Learner, Param, World, register_learner

LOG2PI = math.log(2 * math.pi)
HISTORY = 60  # updates kept for the brain panel's sparklines


@register_learner
class PPO(Learner):
    key = "ppo"
    title = "PPO (actor-critic)"
    description = ("Reinforcement learning: one shared network drives every agent, tries actions with some "
                   "random spread, and learns from each step which ones did better than expected.")
    obs_kinds = {"box"}
    action_kinds = {"box"}
    viz = "actor-critic"
    round_noun = "round"
    round_hint = ("Every car drives with the same network and learns as they go: every few ticks, all "
                  "their recent steps are used to nudge it. A round is just every car driving every map once.")
    chart_note = ("Every car has the same network, so the gap between best and average is the random spread "
                  "in their actions (exploration) plus luck. As the policy grows sure of itself and the spread "
                  "shrinks, the average closes in on best.")
    params = [
        Param("agents", "int", 50, "Cars at once",
              "How many agents drive at the same time, all with the one network. More = more experience "
              "per update.", min=1, max=300, live=False),
        Param("hidden", "int", 8, "Hidden neurons", "Size of the actor's hidden layer (the critic has 4× more).",
              min=2, max=32, live=False),
        Param("decide_every", "int", 4, "Decide every",
              "Ticks between decisions (30 ticks = 1 s). It holds each action in between, so a random try "
              "lasts long enough to change where the car goes, and there are fewer steps to trace a crash "
              "back through.", min=1, max=15),
        Param("rollout", "int", 128, "Decisions per update",
              "It learns after this many decisions, from every agent's steps since the last update.",
              min=8, max=1024),
        Param("epochs", "int", 4, "Passes per update", "How many times each batch of steps is learned from.",
              min=1, max=20),
        Param("minibatches", "int", 4, "Minibatches", "Each pass is split into this many gradient steps.",
              min=1, max=32),
        Param("lr", "float", 0.001, "Learning rate", "Step size of the Adam optimizer.",
              min=0.00001, max=0.01, step=0.00001),
        Param("gamma", "float", 0.99, "Discount γ",
              "How much future reward counts. 0.99 at 30 ticks a second looks about 3 seconds ahead.",
              min=0.8, max=0.999, step=0.001),
        Param("lam", "float", 0.95, "GAE λ",
              "Blends short, low-noise advantage estimates (0) with long, unbiased ones (1).",
              min=0.0, max=1.0, step=0.01),
        Param("clip", "float", 0.2, "Clip ε",
              "Each update may change an action's probability by at most this share.", min=0.01, max=0.5, step=0.01),
        Param("entropy", "float", 0.001, "Entropy bonus",
              "A small reward for keeping the action spread wide, so it doesn't stop exploring too soon.",
              min=0.0, max=0.05, step=0.0005),
        Param("reward_scale", "float", 100.0, "Reward scale",
              "Rewards are multiplied by this before learning, so values are not tiny numbers.",
              min=1.0, max=1000.0, step=1.0),
        Param("crash_penalty", "float", 10.0, "Crash penalty",
              "Taken off the (scaled) reward when an agent's run ends any way but succeeding. Only the "
              "learner sees it: scores stay the world's own. Without it a crash only costs the reward it "
              "would have earned later, a weak and slow signal.", min=0.0, max=100.0, step=0.5),
        Param("init_std", "float", 0.6, "Starting spread",
              "The random spread (std) of each action before any learning.", min=0.05, max=2.0, step=0.05,
              live=False),
    ]

    def __init__(self, world: World, config: dict, seed: int | None = None):
        super().__init__(world, config, seed)
        self.population = config["agents"]
        self.n_in = int(np.prod(self.obs_space.shape))
        self.n_out = int(np.prod(self.action_space.shape))
        h, hc = config["hidden"], 4 * config["hidden"]
        r = self.rng
        self.p = {  # the actor, then the critic
            "W1": r.normal(0, 1 / math.sqrt(self.n_in), (self.n_in, h)), "b1": np.zeros(h),
            "W2": r.normal(0, 0.01, (h, self.n_out)), "b2": np.zeros(self.n_out),
            "log_std": np.full(self.n_out, math.log(config["init_std"])),
            "V1": r.normal(0, 1 / math.sqrt(self.n_in), (self.n_in, hc)), "c1": np.zeros(hc),
            "V2": r.normal(0, 1 / math.sqrt(hc), (hc, 1)), "c2": np.zeros(1),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}  # Adam's running averages
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.adam_t = 0
        self.updates = 0
        self.steps_seen = 0
        self.rounds = 0
        self.history: list[dict] = []  # one entry per update
        self.buf: list[dict] = []
        self._pending: dict | None = None
        self._held = 0  # ticks the pending decision has been held
        self._next_obs: np.ndarray | None = None
        self.last_sample = np.zeros((self.population, self.n_out))
        self.last_td = np.zeros(self.population)

    # ------------------------------------------------------------ the networks
    def actor(self, x: np.ndarray):
        p = self.p
        h = np.tanh(x @ p["W1"] + p["b1"])
        return h, np.tanh(h @ p["W2"] + p["b2"])

    def critic(self, x: np.ndarray):
        p = self.p
        hc = np.tanh(x @ p["V1"] + p["c1"])
        return hc, (hc @ p["V2"] + p["c2"])[:, 0]

    def _logp(self, a: np.ndarray, mu: np.ndarray) -> np.ndarray:
        ls = self.p["log_std"]
        z = (a - mu) / np.exp(ls)
        return (-0.5 * z * z - ls - 0.5 * LOG2PI).sum(axis=1)

    def act(self, obs, explore, focus):
        x = np.asarray(obs, dtype=float).reshape(len(obs), -1)
        _, mu = self.actor(x)
        if not explore:
            return mu, {}
        if self._next_obs is not None and not np.array_equal(x, self._next_obs):
            # The world was reset under us (mode switch, new round): drop a half-held decision
            # and cut every chain here.
            self._pending = None
            if self.buf:
                self.buf[-1]["done"] = self.buf[-1]["done"] | self.buf[-1]["active"]
        if self._pending is not None:  # still holding the last decision
            return self._pending["act"], {}
        a = mu + np.exp(self.p["log_std"]) * self.rng.normal(size=mu.shape)
        _, v = self.critic(x)
        n = len(x)
        self._pending = {"obs": x, "act": a, "logp": self._logp(a, mu), "value": v,
                         "reward": np.zeros(n), "active": None, "done": np.zeros(n, bool), "term": np.zeros(n, bool)}
        self._held = 0
        self.last_sample = a
        return a, {}

    # ------------------------------------------------------------ learning
    def observe(self, obs, actions, step, active, focus):
        t = self._pending
        if t is None:
            return {}
        r = np.asarray(step.reward, dtype=float) * self.config["reward_scale"]
        term = np.asarray(step.terminated, dtype=bool)
        events = step.info.get("events")
        if events is not None and self.config["crash_penalty"]:
            failed = np.array([e is not None and e != "finished" for e in events]) & term
            r = r - self.config["crash_penalty"] * failed
        if t["active"] is None:
            t["active"] = active.copy()  # who was driving when it decided
        live = active & t["active"]
        t["reward"] += r * live
        t["done"] |= np.asarray(step.done, dtype=bool) & live
        t["term"] |= term & live
        self._held += 1
        self.steps_seen += int(live.sum())
        nxt = np.asarray(step.obs, dtype=float).reshape(len(step.obs), -1)
        self._next_obs = nxt
        if self._held < self.config["decide_every"] and not (t["done"] | ~t["active"]).all():
            return {}
        # The decision is over: what did the next state turn out to be worth?
        self._pending = None
        _, v_next = self.critic(nxt)
        t["v_next"] = v_next
        self.buf.append(t)
        self.last_td = np.where(t["active"], t["reward"] + self.config["gamma"] * v_next * ~t["term"] - t["value"], 0.0)
        # Learn after `rollout` decisions of `agents` cars. With several maps at once, a decision
        # counts once for every map that still had a car going, exactly as if the maps had been
        # driven one after another (a map whose cars are all out would already be over).
        pop = self.population
        rows = t["active"].reshape(-1, pop) if len(t["active"]) % pop == 0 else t["active"][None]
        t["maps_live"] = int(rows.any(axis=1).sum())
        if sum(b["maps_live"] for b in self.buf) >= self.config["rollout"]:
            self._update()
        return {}

    def _advantages(self, buf):
        """GAE, backwards through the rollout, per agent."""
        g, lam = self.config["gamma"], self.config["lam"]
        T, n = len(buf), len(buf[0]["reward"])  # rows: agents, or agents x maps
        adv = np.zeros((T, n))
        running = np.zeros(n)
        for i in range(T - 1, -1, -1):
            b = buf[i]
            delta = b["reward"] + g * b["v_next"] * ~b["term"] - b["value"]
            running = delta + g * lam * running * ~b["done"]
            running = np.where(b["active"], running, 0.0)
            adv[i] = running
        return adv

    def _update(self) -> None:
        cfg = self.config
        # The buffer can span a change in the number of rows (a new stage drives more maps at
        # once). Chains are already cut there, so each run of equal shape is worked out alone.
        runs, parts = [], {k: [] for k in ("obs", "act", "logp", "value", "adv")}
        for b in self.buf:
            if runs and len(runs[-1][-1]["reward"]) == len(b["reward"]):
                runs[-1].append(b)
            else:
                runs.append([b])
        for run in runs:
            mask = np.stack([b["active"] for b in run])
            parts["adv"].append(self._advantages(run)[mask])
            for k in ("obs", "act", "logp", "value"):
                parts[k].append(np.stack([b[k] for b in run])[mask])
        obs, act, logp_old, v_old, adv = (np.concatenate(parts[k]) for k in ("obs", "act", "logp", "value", "adv"))
        ret = adv + v_old
        self.buf = []
        n = len(obs)
        if n < 2:
            return
        stats = {"kl": [], "clipped": [], "pi_loss": [], "v_loss": []}
        k = max(1, min(cfg["minibatches"], n // 2))
        for _ in range(cfg["epochs"]):
            for idx in np.array_split(self.rng.permutation(n), k):
                s = self._step(obs[idx], act[idx], logp_old[idx], adv[idx], ret[idx])
                for key in stats:
                    stats[key].append(s[key])
        _, v_new = self.critic(obs)
        var = ret.var()
        self.updates += 1
        self.history.append({
            "update": self.updates, "samples": n,
            "kl": float(np.mean(stats["kl"])), "clipped": float(np.mean(stats["clipped"])),
            "pi_loss": float(np.mean(stats["pi_loss"])), "v_loss": float(np.mean(stats["v_loss"])),
            "explained": float(1 - (ret - v_new).var() / var) if var > 1e-12 else 0.0,
            "std": np.exp(self.p["log_std"]).tolist(), "adv": float(np.abs(adv).mean()),
        })
        del self.history[:-HISTORY]

    def grads(self, obs, act, logp_old, adv, ret):
        """The PPO loss on one minibatch and its gradient for every parameter (backprop by hand)."""
        cfg, p = self.config, self.p
        B = len(obs)
        a_n = (adv - adv.mean()) / (adv.std() + 1e-8)
        h, mu = self.actor(obs)
        hc, v = self.critic(obs)
        std = np.exp(p["log_std"])
        z = (act - mu) / std
        logp = (-0.5 * z * z - p["log_std"] - 0.5 * LOG2PI).sum(axis=1)
        ratio = np.exp(logp - logp_old)
        clipped = np.clip(ratio, 1 - cfg["clip"], 1 + cfg["clip"])
        surr1, surr2 = ratio * a_n, clipped * a_n
        take = surr1 <= surr2  # the min picks the unclipped term: the gradient flows through it
        entropy = (p["log_std"] + 0.5 * (LOG2PI + 1)).sum()
        vf = 0.5
        loss = -np.minimum(surr1, surr2).mean() + vf * ((v - ret) ** 2).mean() - cfg["entropy"] * entropy

        dlogp = -(take * ratio * a_n) / B
        dmu = dlogp[:, None] * z / std
        dz2 = dmu * (1 - mu * mu)
        dh = dz2 @ p["W2"].T
        dz1 = dh * (1 - h * h)
        dv = 2 * vf * (v - ret) / B
        dzc = (dv[:, None] @ p["V2"].T) * (1 - hc * hc)
        g = {
            "W2": h.T @ dz2, "b2": dz2.sum(0), "W1": obs.T @ dz1, "b1": dz1.sum(0),
            "log_std": (dlogp[:, None] * (z * z - 1)).sum(0) - cfg["entropy"],
            "V2": hc.T @ dv[:, None], "c2": np.array([dv.sum()]), "V1": obs.T @ dzc, "c1": dzc.sum(0),
        }
        info = {"kl": float((logp_old - logp).mean()), "clipped": float((np.abs(ratio - 1) > cfg["clip"]).mean()),
                "pi_loss": float(-np.minimum(surr1, surr2).mean()), "v_loss": float(((v - ret) ** 2).mean())}
        return loss, g, info

    def _step(self, *batch) -> dict:
        """One Adam step on one minibatch, gradients clipped to a total length of 0.5."""
        _, g, info = self.grads(*batch)
        norm = math.sqrt(sum(float((x * x).sum()) for x in g.values()))
        scale = min(1.0, 0.5 / (norm + 1e-8))
        self.adam_t += 1
        lr, b1, b2 = self.config["lr"], 0.9, 0.999
        for k, gk in g.items():
            gk = gk * scale
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * gk * gk
            mh = self.m[k] / (1 - b1 ** self.adam_t)
            vh = self.v[k] / (1 - b2 ** self.adam_t)
            self.p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
        self.p["log_std"] = np.clip(self.p["log_std"], math.log(0.02), math.log(2.0))
        return info

    # ------------------------------------------------------------ reporting
    def maps_changed(self) -> None:
        """New training maps: by now the spread has shrunk to suit the old ones, too
        small to stumble on what the new ones need (hard braking for a hairpin).
        Widen it back to the starting spread and let the gradient shrink it again."""
        start = math.log(self.config["init_std"])
        self.p["log_std"] = np.maximum(self.p["log_std"], start)
        self.m["log_std"][:] = 0  # forget Adam's momentum, which was pushing it down
        self.v["log_std"][:] = 0

    def end_round(self, scores, success):
        self.rounds += 1
        return self.stats()

    def stats(self):
        last = self.history[-1] if self.history else {}
        out = {"updates": self.updates, "steps": self.steps_seen,
               "std": float(np.exp(self.p["log_std"]).mean())}
        if last:
            out.update(kl=last["kl"], explained=last["explained"])
        return out

    def inspect(self, focus, obs, explore):
        x = np.asarray(obs, dtype=float).reshape(1, -1)
        h, mu = self.actor(x)
        _, v = self.critic(x)
        p = self.p
        sample = self.last_sample[focus] if explore and focus < len(self.last_sample) else mu[0]
        return {"input": x[0], "hidden": h[0], "output": mu[0], "w1": p["W1"], "b1": p["b1"],
                "w2": p["W2"], "b2": p["b2"], "std": np.exp(p["log_std"]), "sample": sample,
                "value": float(v[0]), "td": float(self.last_td[focus]) if explore and focus < len(self.last_td) else None,
                "explore": explore, "updates": self.updates, "steps": self.steps_seen,
                "buffered": len(self.buf), "rollout": self.config["rollout"], "agents": self.population,
                "history": self.history[-HISTORY:], "gamma": self.config["gamma"],
                "clip": self.config["clip"], "reward_scale": self.config["reward_scale"],
                "weights": int(sum(p[k].size for k in ("W1", "b1", "W2", "b2", "log_std")))}

    # ------------------------------------------------------------ checkpoints
    def state_dict(self):
        out = {f"p_{k}": v for k, v in self.p.items()}
        out.update({f"m_{k}": v for k, v in self.m.items()})
        out.update({f"v_{k}": v for k, v in self.v.items()})
        out.update(adam_t=self.adam_t, updates=self.updates, steps_seen=self.steps_seen, rounds=self.rounds)
        return out

    def load_state_dict(self, state):
        for k in self.p:
            if np.shape(state[f"p_{k}"]) != self.p[k].shape:
                raise ValueError(f"checkpoint {k} is {np.shape(state[f'p_{k}'])}, expected {self.p[k].shape}")
        for k in self.p:
            self.p[k] = np.array(state[f"p_{k}"], dtype=float)
            self.m[k] = np.array(state[f"m_{k}"], dtype=float)
            self.v[k] = np.array(state[f"v_{k}"], dtype=float)
        self.adam_t, self.updates = int(state["adam_t"]), int(state["updates"])
        self.steps_seen, self.rounds = int(state["steps_seen"]), int(state["rounds"])
        self.buf, self._pending, self._next_obs, self._held = [], None, None, 0
