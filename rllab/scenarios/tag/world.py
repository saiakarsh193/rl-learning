"""Tag: chasers against runners in an arena with things to hide behind.

    row i of one game    chasers first, then runners (player_sides() says which is which)
    a runner that's touched by a chaser is caught, and out
    a game ends when every runner is caught, or when the time is up

Everyone has the same body: it turns, and it runs forwards (or slowly backwards) in the
direction it faces. Both sides have the same top speed; runners turn faster. Neither can walk through walls, crates or pillars, nor see through them.

Many games run at once as arrays shaped [games, players, ...], so a training round plays
all its arenas together (batch_maps).
"""
from __future__ import annotations

import math
import time

import numpy as np

from rllab.core.base import Box, Param, Step, World, register_world

DT = 1 / 30
WIDTH, HEIGHT = 32.0, 20.0  # the arena, metres
RADIUS = 0.45  # a player's body
REACH = 2 * RADIUS + 0.1  # a chaser this close to a runner has caught it
ACCEL = 14.0  # how fast anyone gets up to speed or stops, m/s²
TURN = (3.2, 4.6)  # turning speed, rad/s: chasers, runners
BACKWARDS = 0.4  # running backwards, as a share of full speed
FEEL = 8.0  # how far a player feels walls, metres
TRAIL = 30  # ticks of recent path kept for drawing

# Directions a player feels walls in, right to left, degrees from straight ahead
RAYS = [-120, -75, -35, 0, 35, 75, 120, 180]
RAY_NAMES = ["right 120°", "right 75°", "right 35°", "ahead", "left 35°", "left 75°", "left 120°", "behind"]


# ================================================================ the arena
def make_arena(name: str, count: int) -> dict:
    """The arena called e.g. "arena 3": the number seeds where its crates and pillars stand,
    so a name always means the same arena. Every gap is wide enough to run through."""
    rng = np.random.default_rng([77, int(name.split()[1])])
    boxes, pillars = [], []
    for k in range(count):
        for _ in range(200):
            if k % 2 == 0:
                hx, hy = rng.uniform(0.7, 2.4), rng.uniform(0.7, 2.4)
                if hx > 1.6 and hy > 1.6:
                    continue  # no huge blocks
            else:
                hx = hy = rng.uniform(0.6, 1.4)
            x, y = rng.uniform(2.2 + hx, WIDTH - 2.2 - hx), rng.uniform(2.2 + hy, HEIGHT - 2.2 - hy)
            others = [(b[0], b[1], b[2], b[3]) for b in boxes] + [(p[0], p[1], p[2], p[2]) for p in pillars]
            if all(max(abs(x - ox) - hx - ow, abs(y - oy) - hy - oh) > 1.9 for ox, oy, ow, oh in others):
                (boxes if k % 2 == 0 else pillars).append((x, y, hx, hy) if k % 2 == 0 else (x, y, hx))
                break
    # Free spots on a 1 m grid, where players can start
    gx, gy = np.meshgrid(np.arange(1, WIDTH), np.arange(1, HEIGHT))
    spots = np.stack([gx.ravel(), gy.ravel()], 1).astype(float)
    ok = np.ones(len(spots), dtype=bool)
    for x, y, hx, hy in boxes:
        ok &= np.maximum(np.abs(spots[:, 0] - x) - hx, np.abs(spots[:, 1] - y) - hy) > 0.6
    for x, y, r in pillars:
        ok &= np.hypot(spots[:, 0] - x, spots[:, 1] - y) > r + 0.6
    return {"boxes": boxes, "pillars": pillars, "spots": spots[ok]}


def first_hit(o: np.ndarray, d: np.ndarray, boxes: np.ndarray, pillars: np.ndarray) -> np.ndarray:
    """How far along d (in lengths of d) a line from o meets a crate or pillar; inf if it
    never does. o, d: [games, ..., 2]; boxes [games, B, 4]; pillars [games, C, 3]."""
    shape = o.shape[:-1]
    g = len(o)
    o, d = o.reshape(g, -1, 1, 2), d.reshape(g, -1, 1, 2)
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    out = np.full((g, o.shape[1]), np.inf)
    if boxes.shape[1]:
        b = boxes[:, None]
        t1, t2 = (b[..., :2] - b[..., 2:] - o) / d, (b[..., :2] + b[..., 2:] - o) / d
        near, far = np.minimum(t1, t2).max(-1), np.maximum(t1, t2).min(-1)
        out = np.minimum(out, np.where((far >= near) & (far > 0), np.maximum(near, 0), np.inf).min(-1))
    if pillars.shape[1]:
        m = o - pillars[:, None, :, :2]
        a, b, c = (d * d).sum(-1), (m * d).sum(-1), (m * m).sum(-1) - pillars[:, None, :, 2] ** 2
        disc = b * b - a * c
        t = (-b - np.sqrt(np.maximum(disc, 0))) / a
        out = np.minimum(out, np.where((disc > 0) & (t > 0), t, np.inf).min(-1))
    return out.reshape(shape)


# ================================================================ the game
@register_world
class Tag(World):
    key = "tag"
    title = "Tag arena"
    description = "Chasers try to touch every runner before the time is up. Crates and pillars block the way and the view."
    version = 1
    obs_kind = "box"
    action_kind = "box"
    realtime_hz = 30.0
    agent_noun = "player"
    score_label = "share of the runners caught"
    time_unit = "s"
    time_per_tick = DT
    batch_maps = True
    sides = ["chaser", "runner"]
    outcome_label = "runners caught"
    params = [
        Param("chasers", "int", 2, "Chasers", "How many chasers in a game.", min=1, max=8, live=False, section="Players"),
        Param("runners", "int", 5, "Runners", "How many runners in a game.", min=1, max=12, live=False, section="Players"),
        Param("chaser_speed", "float", 6.0, "Chasers' speed", "Top speed, m/s.", min=3, max=12, step=0.1, section="Players"),
        Param("runner_speed", "float", 6.0, "Runners' speed",
              "Top speed, m/s. Runners also turn faster, which is what dodging is made of.", min=3, max=12, step=0.1,
              section="Players"),
        Param("sight", "float", 14.0, "Sight", "How far a player sees other players, metres. Never through crates or pillars.",
              min=4, max=40, step=1, section="Players"),
        Param("time_limit", "float", 20.0, "Game length", "Seconds. Runners still free when it's up have escaped.",
              min=5, max=60, step=1, section="The game"),
        Param("team_share", "float", 0.5, "Shared credit",
              "The share of each catch's point that is split among all chasers; the rest goes to the one that made it. "
              "0 = everyone for themselves, 1 = all credit is the team's.", min=0, max=1, step=0.05, section="The game"),
        Param("obstacles", "int", 8, "Crates and pillars", "How many stand in each arena.", min=0, max=14, live=False,
              section="The arenas"),
        Param("train_arenas", "int", 6, "Training arenas", "A round plays one game in each, all at the same time.",
              min=1, max=16, live=False, section="The arenas"),
    ]
    obs_labels = [f"wall {n}" for n in RAY_NAMES] + [
        "rival: near", "rival: ahead", "rival: left", "it moves: ahead", "it moves: left",
        "2nd rival: near", "2nd: ahead", "2nd: left", "mate: near", "mate: ahead", "mate: left", "own speed"]
    obs_groups = [("feels", 8), ("rivals", 8), ("mate", 3), ("self", 1)]
    action_labels = ["turn", "run"]

    def __init__(self, config, seed=None):
        super().__init__(config, seed)
        self.C, self.R = config["chasers"], config["runners"]
        self.P = self.C + self.R
        self.side = np.array([0] * self.C + [1] * self.R)
        self.rival = self.side[:, None] != self.side[None]  # [P, P]
        self.mate = ~self.rival & ~np.eye(self.P, dtype=bool)
        self.observation_space = Box((len(self.obs_labels),), -1.0, 1.0)
        self.action_space = Box((2,), -1.0, 1.0)
        self.turn = np.array(TURN)[self.side]
        self._arenas: dict[str, dict] = {}
        self.view = 0
        self.timings: dict[str, float] = {}

    def player_sides(self):
        return self.side

    def maps(self):
        return {"train": [f"arena {i + 1}" for i in range(self.config["train_arenas"])],
                "test": [f"arena {i}" for i in (21, 22, 23)]}

    def arena(self, name: str) -> dict:
        if name not in self._arenas:
            self._arenas[name] = make_arena(name, self.config["obstacles"])
        return self._arenas[name]

    # ------------------------------------------------------------ starting
    def reset(self, n, map_name):
        return self.reset_many(n, [map_name])

    def reset_many(self, n, maps):
        if n != self.P:
            raise ValueError(f"a game of tag has {self.P} players, not {n}")
        G = len(maps)
        arenas = [self.arena(m) for m in maps]
        # Every arena's crates and pillars as arrays; spare rows stand far outside
        nb, np_ = max(len(a["boxes"]) for a in arenas), max(len(a["pillars"]) for a in arenas)
        self.boxes, self.pillars = np.full((G, nb, 4), 0.1), np.full((G, np_, 3), 0.1)
        self.boxes[..., :2] = self.pillars[..., :2] = -99.0
        for g, a in enumerate(arenas):
            if a["boxes"]:
                self.boxes[g, :len(a["boxes"])] = a["boxes"]
            if a["pillars"]:
                self.pillars[g, :len(a["pillars"])] = a["pillars"]
        self.names, self.G = list(maps), G
        self.pos = np.stack([self._start(a["spots"]) for a in arenas])
        self.ang = self.rng.uniform(-math.pi, math.pi, (G, self.P))
        self.speed = np.zeros((G, self.P))
        self.done = np.zeros((G, self.P), dtype=bool)
        self.caught = np.zeros((G, self.P), dtype=bool)
        self.caught_at = np.full((G, self.P), -1)
        self.tags = np.zeros((G, self.P), dtype=int)  # catches made, per chaser
        self.t = 0
        self.trail: list[np.ndarray] = []
        self.watch(min(self.view, G - 1))
        return self._observe().reshape(G * self.P, -1)

    def _start(self, spots):
        """Chasers together at a random spot, runners anywhere at least 8 m from it."""
        home = spots[self.rng.integers(len(spots))]
        far = np.hypot(*(spots - home).T)
        near = np.argsort(far)[:4 * self.C]
        away = np.flatnonzero(far > 8)
        return np.concatenate([spots[self.rng.choice(near, self.C, replace=False)],
                               spots[self.rng.choice(away, self.R, replace=False)]])

    def watch(self, k):
        self.view = k
        self.map = self.names[k]
        self.trail = []

    # ------------------------------------------------------------ one tick
    def step(self, actions):
        G, P = self.G, self.P
        a = np.clip(np.asarray(actions, dtype=float).reshape(G, P, 2), -1, 1)
        going = ~self.done
        cfg = self.config
        top = np.array([cfg["chaser_speed"], cfg["runner_speed"]])[self.side]
        self.ang = np.where(going, (self.ang + a[..., 0] * self.turn * DT + math.pi) % (2 * math.pi) - math.pi, self.ang)
        want = top * np.where(a[..., 1] > 0, a[..., 1], a[..., 1] * BACKWARDS)
        self.speed = np.where(going, self.speed + np.clip(want - self.speed, -ACCEL * DT, ACCEL * DT), 0.0)
        face = np.stack([np.cos(self.ang), np.sin(self.ang)], -1)
        before = self.pos
        self.pos = self._collide(before + face * (self.speed * DT)[..., None] * going[..., None], going)
        # Running into something costs the speed that didn't turn into movement
        moved = ((self.pos - before) * face).sum(-1) / DT
        self.speed = np.where(np.abs(moved) < np.abs(self.speed), moved, self.speed)
        self.t += 1

        # Who caught whom: each runner in reach goes to the nearest chaser
        reward = np.zeros((G, P))
        C = self.C
        gap = np.linalg.norm(self.pos[:, :C, None] - self.pos[:, None, C:], axis=-1)  # [games, chasers, runners]
        gap[~np.broadcast_to(going[:, :C, None], gap.shape)] = np.inf
        got = (gap.min(1) < REACH) & going[:, C:]
        share = cfg["team_share"]
        for g, r in zip(*np.nonzero(got)):
            who = int(gap[g, :, r].argmin())
            self.tags[g, who] += 1
            reward[g, who] += 1 - share
            reward[g, :C] += share / C
        self.caught[:, C:] |= got
        self.caught_at[:, C:][got] = self.t
        # A runner earns a point spread over the game, for as long as it stays free
        limit = round(cfg["time_limit"] / DT)
        reward[:, C:] = (going[:, C:] & ~got) / limit

        over = self.caught[:, C:].all(1)
        time_up = self.t >= limit
        terminated = np.zeros((G, P), dtype=bool)
        terminated[:, C:] = got
        terminated[:, :C] = over[:, None] & going[:, :C]  # nothing left to chase: no more reward to come
        events = np.full((G, P), None, dtype=object)
        if time_up:
            events[going] = "time"
        events[:, C:][got] = "caught"
        events[:, :C][terminated[:, :C]] = "finished"
        self.done = self.done | self.caught | over[:, None] | time_up
        self.trail.append(self.pos[self.view].copy())
        del self.trail[:-TRAIL]
        t0 = time.perf_counter()
        obs = self._observe()
        self.timings["sensors"] = self.timings.get("sensors", 0.0) + time.perf_counter() - t0
        flat = G * P
        return Step(obs.reshape(flat, -1), reward.reshape(flat), self.done.reshape(flat).copy(), terminated.reshape(flat),
                    {"events": events.reshape(flat).tolist(), "outcome": self.caught[:, C:].mean(1)})

    def _collide(self, pos, going):
        """Teammates can't overlap, and nobody gets into a crate, a pillar or the wall."""
        d = pos[:, :, None] - pos[:, None]
        dist = np.linalg.norm(d, axis=-1) + 1e-9
        both = self.mate & going[:, :, None] & going[:, None]
        push = np.where(both, np.maximum(2 * RADIUS - dist, 0) / 2, 0.0)
        pos = pos + (d / dist[..., None] * push[..., None]).sum(2)
        if self.boxes.shape[1]:
            b = self.boxes[:, None]
            rel = pos[:, :, None] - b[..., :2]
            out = rel - np.clip(rel, -b[..., 2:], b[..., 2:])  # from the nearest point of the crate to the player
            far = np.linalg.norm(out, axis=-1)
            shove = np.where((far < RADIUS) & (far > 0), (RADIUS - far) / np.maximum(far, 1e-9), 0.0)[..., None] * out
            # Right inside (pushed in by a teammate): out through the nearest face
            deep = b[..., 2:] - np.abs(rel)
            inside = (deep > 0).all(-1)
            axis = deep.argmin(-1)
            face = np.zeros_like(rel)
            np.put_along_axis(face, axis[..., None], 1.0, -1)
            shove = np.where(inside[..., None], face * np.where(rel >= 0, 1, -1) * (deep + RADIUS), shove)
            pos = pos + shove.sum(2)
        if self.pillars.shape[1]:
            c = self.pillars[:, None]
            rel = pos[:, :, None] - c[..., :2]
            far = np.linalg.norm(rel, axis=-1) + 1e-9
            pos = pos + (rel / far[..., None] * np.maximum(c[..., 2] + RADIUS - far, 0)[..., None]).sum(2)
        return np.clip(pos, RADIUS, [WIDTH - RADIUS, HEIGHT - RADIUS])

    # ------------------------------------------------------------ what a player senses
    def _observe(self):
        G, P = self.G, self.P
        here = ~self.done
        face = np.stack([np.cos(self.ang), np.sin(self.ang)], -1)
        left = np.stack([-face[..., 1], face[..., 0]], -1)
        # Walls, crates and pillars by feel: 1 = touching, 0 = nothing within FEEL metres
        ang = self.ang[..., None] + np.radians(RAYS)
        d = np.stack([np.cos(ang), np.sin(ang)], -1)
        o = np.broadcast_to(self.pos[:, :, None], d.shape)
        safe = np.where(np.abs(d) < 1e-9, 1e-9, d)
        wall = np.where(safe > 0, (np.array([WIDTH, HEIGHT]) - o) / safe, -o / safe).min(-1)
        self.ray = np.minimum(np.minimum(wall, first_hit(o, d, self.boxes, self.pillars)), FEEL)
        feel = 1 - self.ray / FEEL
        # Other players: seen if near enough and nothing stands in between
        to = self.pos[:, None] - self.pos[:, :, None]  # [games, me, them, 2]
        dist = np.linalg.norm(to, axis=-1) + 1e-9
        clear = first_hit(np.broadcast_to(self.pos[:, :, None], to.shape), to, self.boxes, self.pillars) >= 1
        self.seen = clear & (dist < self.config["sight"]) & here[:, :, None] & here[:, None]
        unit = to / dist[..., None]
        near = 1 - dist / self.config["sight"]
        ahead, side = (unit * face[:, :, None]).sum(-1), (unit * left[:, :, None]).sum(-1)
        vel = face * self.speed[..., None] / 10

        def nearest(mask, k):
            """The k-th nearest player I can see among mask: (index, near, ahead, left), zeros if there's none."""
            far = np.where(self.seen & mask, dist, np.inf)
            if k >= P:
                j = np.zeros((G, P), dtype=int)
                ok = np.zeros((G, P), dtype=bool)
            else:
                j = np.argsort(far, axis=-1)[..., k]
                ok = np.isfinite(np.take_along_axis(far, j[..., None], -1)[..., 0])
            pick = lambda x: np.where(ok, np.take_along_axis(x, j[..., None], -1)[..., 0], 0.0)
            return j, ok, [pick(near), pick(ahead), pick(side)]

        j, ok, first = nearest(self.rival, 0)
        v = np.take_along_axis(vel, j[..., None], 1) * ok[..., None]
        moves = [(v * face).sum(-1), (v * left).sum(-1)]
        _, _, second = nearest(self.rival, 1)
        _, _, mate = nearest(self.mate, 0)
        obs = np.concatenate([feel, np.stack([*first, *moves, *second, *mate, self.speed / 10], -1)], -1)
        return obs * here[..., None]

    # ------------------------------------------------------------ results, a person playing, drawing
    def outcome(self):
        return self.caught[:, self.C:].mean(1)

    def success(self):
        """There's no finish line: how a game went is its outcome()."""
        return np.zeros(self.G * self.P, dtype=bool)

    def key_action(self, i, x, y):
        """A person points where to go; the player turns that way and runs once it roughly faces it."""
        if not x and not y:
            return np.zeros(2)
        off = (math.atan2(y, x) - self.ang[self.view, i] + math.pi) % (2 * math.pi) - math.pi
        return np.array([np.clip(off / (self.turn[i] * DT), -1, 1), 1.0 if abs(off) < 1.2 else 0.25])

    def render_spec(self):
        a = self.arena(self.map)
        return {"width": WIDTH, "height": HEIGHT, "radius": RADIUS, "boxes": np.array(a["boxes"]).reshape(-1, 4),
                "pillars": np.array(a["pillars"]).reshape(-1, 3), "side": self.side, "sides": self.sides,
                "rays": RAYS, "sight": self.config["sight"], "time_limit": self.config["time_limit"]}

    def render_state(self, focus):
        g = self.view
        return {"game": g, "pos": self.pos[g], "ang": self.ang[g], "done": self.done[g], "caught": self.caught[g],
                "since_caught": np.where(self.caught[g], (self.t - self.caught_at[g]) * DT, -1.0), "tags": self.tags[g],
                "t": self.t * DT, "ray": self.ray[g, focus], "seen": np.flatnonzero(self.seen[g, focus]),
                "trail": np.round(np.array(self.trail[::3]), 2) if self.trail else []}
