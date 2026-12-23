"""Muscle walkers: a 2D body of bones and muscles that has to learn to walk.

The learner doesn't move the legs. It only decides how hard each muscle pulls, 30
times a second; bones, joints, gravity and the ground do the rest. Walking is whatever
pattern of pulling happens to carry the body forward without falling.

The body (BODIES: a human or a dog) is data: points with a mass, bones between them,
joints between bones, muscles across joints.

    bones     rigid rods between two points. The mass sits in the points.
    joints    the angle between two bones, with a range it can't leave
    muscles   only ever PULL, turning their joint one way. So they come in opposing
              pairs: one bends the knee, another straightens it. Some cross two joints
              (hamstrings, calf) and turn both.
              Force = activation x strength x length x speed, all as in real muscle:
              strongest near its resting length, weaker the faster it shortens, and
              stronger while being stretched. Activation follows the command with a
              short delay, so no muscle switches on or off at once.
    ground    pushes points up out of it, and holds them sideways by friction

Each tick is cut into SUBSTEPS small ones: forces move the points, then bones pull their
two ends back to the right distance and the ground pushes out whatever sank into it
("position-based dynamics"). Simple, and it can't blow up.

A walker is out when it falls (its body gets too low or tips over), stops making headway
(stall), reaches the end of the course, or runs out of time. Its score is the metres it
covered, plus a little for staying up, minus a little for effort, plus a bonus for
finishing, bigger the faster.
"""
from __future__ import annotations

import math
import time

import numpy as np

from ...core import Box, Param, Step, World, register_world

try:  # compiles the physics; without it the same code runs in Python, right but far slower
    from numba import njit
except ImportError:
    def njit(**_):
        return lambda f: f

DT = 1 / 30  # one tick: the learner decides, then the body moves
SUBSTEPS = 16
GRAVITY = 9.81
RISE, FALL = 0.04, 0.06  # seconds a muscle's activation takes to follow the command, up and down
ARM = 0.25  # how much of its length a muscle shortens per radian its joint turns
V_MAX = 4.0  # shortening speed (lengths per second) at which a muscle can't pull at all
STALL_SECONDS = 3.0
GROUND_STEP = 0.1  # metres between the points the ground's height is given at
LOOK_AHEAD = (0.4, 0.8, 1.4)  # metres in front where it sees the ground's height
HISTORY = 120  # ticks of muscle activity and footfalls kept for the view


# ---------------------------------------------------------------- the bodies
# Everyone walks to the right. Angles are counter-clockwise, so + swings a hanging leg forward.
# A muscle: name, {joint: how strongly it turns it, + or -}, strength (N m), and the line it's
# drawn along: (bone, how far along it, metres to its left side).
def _human() -> dict:
    points = [("hip", 0.0, 0.92, 20, 0.09), ("chest", 0.0, 1.42, 28, 0.12)]  # name, x, y, kg, radius
    bones, joints, muscles, feet = [("torso", 0, 1)], [], [], []
    for side in ("left", "right"):
        p, b, j = len(points), len(bones), len(joints)
        points += [(f"{side} knee", 0.0, 0.49, 5, 0.05), (f"{side} ankle", 0.0, 0.06, 2.5, 0.06),
                   (f"{side} toe", 0.2, 0.03, 1.2, 0.03)]
        bones += [(f"{side} thigh", 0, p), (f"{side} shin", p, p + 1), (f"{side} foot", p + 1, p + 2)]
        joints += [(f"{side} hip", 0, b, -0.6, 1.5), (f"{side} knee", b, b + 1, -2.2, 0.0),
                   (f"{side} ankle", b + 1, b + 2, -0.7, 0.4)]
        hip, knee, ankle = j, j + 1, j + 2
        thigh, shin, foot = b, b + 1, b + 2
        muscles += [
            (f"{side} hip flexor", {hip: 1}, 130, [(0, 0.28, -0.06), (thigh, 0.05, 0.08), (thigh, 0.35, 0.05)]),
            (f"{side} glute", {hip: -1}, 170, [(0, 0.14, 0.08), (thigh, 0.02, -0.1), (thigh, 0.32, -0.05)]),
            (f"{side} quads", {knee: 1}, 190, [(thigh, 0.1, 0.05), (thigh, 0.55, 0.08), (shin, 0.09, 0.05)]),
            (f"{side} hamstrings", {hip: -0.6, knee: -0.6}, 130, [(thigh, 0.05, -0.07), (thigh, 0.5, -0.075), (shin, 0.12, -0.045)]),
            (f"{side} calf", {ankle: -1, knee: -0.25}, 150, [(thigh, 0.96, -0.045), (shin, 0.33, -0.075), (foot, -0.3, 0.02)]),
            (f"{side} shin", {ankle: 1}, 50, [(shin, 0.1, 0.045), (shin, 0.4, 0.05), (foot, 0.35, 0.03)]),
        ]
        feet.append((f"{side} foot", [p + 1, p + 2]))
    return {"points": points, "bones": bones, "joints": joints, "muscles": muscles, "feet": feet,
            "stiff": 500.0, "damp": 1.0, "low": 0.62, "tip": 1.1, "head": "human"}


def _dog() -> dict:
    points = [("hip", 0.0, 0.52, 8, 0.09), ("shoulder", 0.62, 0.52, 11, 0.1)]
    bones, joints, muscles, feet = [("back", 0, 1)], [], [], []
    for side in ("left", "right"):
        for end in ("hind", "front"):
            p, b, j = len(points), len(bones), len(joints)
            root, x, knee_x = (0, 0.0, 0.12) if end == "hind" else (1, 0.62, -0.1)
            points += [(f"{side} {end} {'knee' if end == 'hind' else 'elbow'}", x + knee_x, 0.285, 1.0, 0.035),
                       (f"{side} {end} paw", x + (0.02 if end == "hind" else -0.03), 0.035, 0.6, 0.035)]
            bones += [(f"{side} {end} upper leg", root, p), (f"{side} {end} lower leg", p, p + 1)]
            up, lo, top, mid = b, b + 1, j, j + 1
            name = f"{side} {end}"
            if end == "hind":
                joints += [(f"{name} hip", 0, up, -0.9, 0.9), (f"{name} knee", up, lo, -1.0, 0.75)]
                muscles += [
                    (f"{name} hip flexor", {top: 1}, 45, [(0, 0.25, -0.07), (up, 0.1, 0.07), (up, 0.55, 0.035)]),
                    (f"{name} glute", {top: -1}, 60, [(0, 0.08, 0.07), (up, -0.05, -0.08), (up, 0.45, -0.04)]),
                    (f"{name} quads", {mid: 1}, 50, [(up, 0.1, 0.05), (up, 0.6, 0.055), (lo, 0.12, 0.03)]),
                    (f"{name} hamstrings", {mid: -1, top: -0.4}, 40, [(up, -0.05, -0.06), (up, 0.55, -0.055), (lo, 0.2, -0.03)]),
                ]
            else:
                joints += [(f"{name} shoulder", 0, up, -0.9, 0.9), (f"{name} elbow", up, lo, -0.75, 1.2)]
                muscles += [
                    (f"{name} shoulder", {top: 1}, 45, [(0, 0.93, 0.08), (up, -0.05, 0.08), (up, 0.5, 0.035)]),
                    (f"{name} lat", {top: -1}, 55, [(0, 0.55, 0.01), (0, 0.82, -0.05), (up, 0.45, -0.035)]),
                    (f"{name} triceps", {mid: -1}, 50, [(up, 0.08, -0.05), (up, 0.55, -0.05), (lo, -0.03, -0.035)]),
                    (f"{name} biceps", {mid: 1}, 35, [(up, 0.12, 0.04), (up, 0.6, 0.045), (lo, 0.18, 0.025)]),
                ]
            feet.append((f"{name} paw", [p + 1]))
    return {"points": points, "bones": bones, "joints": joints, "muscles": muscles, "feet": feet,
            "stiff": 150.0, "damp": 0.3, "low": 0.5, "tip": 1.0, "head": "dog"}


BODIES = {"human": _human, "dog": _dog}


class Body:
    """A body plan as arrays, the way the physics wants it."""

    def __init__(self, name: str):
        b = self.plan = BODIES[name]()
        P, J, M = b["points"], b["joints"], b["muscles"]
        self.rest = np.array([[p[1], p[2]] for p in P], dtype=float)
        self.mass = np.array([p[3] for p in P], dtype=float)
        self.radius = np.array([p[4] for p in P], dtype=float)
        self.bones = np.array([[i, j] for _, i, j in b["bones"]])
        d = self.rest[self.bones[:, 1]] - self.rest[self.bones[:, 0]]
        self.length = np.hypot(*d.T)
        ang = np.arctan2(d[:, 1], d[:, 0])
        self.joints = np.array([[p, q] for _, p, q, _, _ in J])
        self.joint_rest = ang[self.joints[:, 1]] - ang[self.joints[:, 0]]  # standing = 0
        self.lo, self.hi = np.array([[lo, hi] for *_, lo, hi in J], dtype=float).T
        self.pull = np.zeros((len(M), len(J)))  # how much each muscle turns each joint
        for k, (_, turns, _, _) in enumerate(M):
            for j, s in turns.items():
                self.pull[k, j] = s
        self.strength = np.array([m[2] for m in M], dtype=float)
        self.muscle_names = [m[0] for m in M]
        self.joint_names = [j[0] for j in J]
        self.foot_of = np.full(len(P), -1)  # which foot each point belongs to
        for f, (_, pts) in enumerate(b["feet"]):
            self.foot_of[pts] = f
        self.foot_names = [f for f, _ in b["feet"]]
        self.torso_rest = float(ang[0])
        self.stand = float(self.rest[:2, 1].mean())  # height of the body's middle, standing


# ---------------------------------------------------------------- physics, compiled
@njit(cache=True)
def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


@njit(cache=True)
def _height(ground, x):
    k = (x + 5.0) / GROUND_STEP
    k = min(max(k, 0.0), len(ground) - 1.001)
    i = int(k)
    return ground[i] + (ground[i + 1] - ground[i]) * (k - i)


@njit(cache=True)
def _joints(x, v, bones, joints, joint_rest, ang, om, th, tw):
    """Every bone's angle and turning speed, then every joint's."""
    for b in range(len(bones)):
        i, j = bones[b]
        dx, dy = x[j, 0] - x[i, 0], x[j, 1] - x[i, 1]
        ang[b] = math.atan2(dy, dx)
        om[b] = (dx * (v[j, 1] - v[i, 1]) - dy * (v[j, 0] - v[i, 0])) / (dx * dx + dy * dy)
    for k in range(len(joints)):
        p, q = joints[k]
        th[k] = _wrap(ang[q] - ang[p] - joint_rest[k])
        tw[k] = om[q] - om[p]


@njit(cache=True)
def _simulate(X, V, A, want, live, terrain, grounds, touch, theta, omega, mass, radius, bones, length, joints,
              joint_rest, lo, hi, pull, strength, foot_of, stiff, damp, friction, gravity):
    """One tick for every live walker. X, V, A (activation) change in place."""
    h = DT / SUBSTEPS
    P, B, J, M = len(mass), len(bones), len(joints), len(strength)
    ang, om, tau, f, old = np.zeros(B), np.zeros(B), np.zeros(J), np.zeros((P, 2)), np.zeros((P, 2))
    for n in range(len(X)):
        if not live[n]:
            continue
        x, v, a, ground = X[n], V[n], A[n], grounds[terrain[n]]
        touch[n] = 0.0
        for _ in range(SUBSTEPS):
            _joints(x, v, bones, joints, joint_rest, ang, om, theta[n], omega[n])
            # Joints: a little drag, and a stiff stop at each end of the range
            for k in range(J):
                t, w = theta[n, k], omega[n, k]
                tau[k] = -damp * w
                if t < lo[k]:
                    tau[k] += stiff * (lo[k] - t) - 3 * damp * w
                elif t > hi[k]:
                    tau[k] += stiff * (hi[k] - t) - 3 * damp * w
            # Muscles: each pulls its joints one way
            for m in range(M):
                a[m] += (want[n, m] - a[m]) * h / (RISE if want[n, m] > a[m] else FALL)
                long, fast = 0.0, 0.0  # how stretched it is, how fast it shortens
                for k in range(J):
                    if pull[m, k] != 0.0:
                        long -= ARM * pull[m, k] * theta[n, k]
                        fast += ARM * pull[m, k] * omega[n, k]
                by_length = max(0.3, 1 - (long / 0.8) ** 2)
                by_speed = min(1.4, max(0.0, 1 - fast / V_MAX))
                force = a[m] * strength[m] * by_length * by_speed
                for k in range(J):
                    if pull[m, k] != 0.0:
                        tau[k] += pull[m, k] * force
            # A joint's torque turns its two bones opposite ways: a pair of forces at each bone's ends
            for i in range(P):
                f[i, 0], f[i, 1] = 0.0, -gravity * mass[i]
            for k in range(J):
                for e in range(2):
                    b = joints[k, e]
                    i, j = bones[b]
                    s = (tau[k] if e == 1 else -tau[k]) / length[b]
                    px, py = -math.sin(ang[b]) * s, math.cos(ang[b]) * s
                    f[j, 0] += px; f[j, 1] += py
                    f[i, 0] -= px; f[i, 1] -= py
            for i in range(P):
                for c in range(2):
                    old[i, c] = x[i, c]
                    v[i, c] += f[i, c] / mass[i] * h
                    x[i, c] += v[i, c] * h
            # Put right what those moves broke: bone lengths, then points inside the ground
            for _it in range(4):
                for b in range(B):
                    i, j = bones[b]
                    dx, dy = x[j, 0] - x[i, 0], x[j, 1] - x[i, 1]
                    d = math.sqrt(dx * dx + dy * dy)
                    c = (d - length[b]) / d / (1 / mass[i] + 1 / mass[j])
                    x[i, 0] += dx * c / mass[i]; x[i, 1] += dy * c / mass[i]
                    x[j, 0] -= dx * c / mass[j]; x[j, 1] -= dy * c / mass[j]
                for i in range(P):
                    y = _height(ground, x[i, 0])
                    slope = (_height(ground, x[i, 0] + 0.05) - _height(ground, x[i, 0] - 0.05)) / 0.1
                    norm = math.sqrt(1 + slope * slope)
                    deep = (y + radius[i] - x[i, 1]) / norm
                    if deep > 0:
                        nx, ny = -slope / norm, 1 / norm
                        x[i, 0] += nx * deep; x[i, 1] += ny * deep
                        # Friction undoes sideways movement, up to its share of the push
                        slip = (x[i, 0] - old[i, 0]) * ny - (x[i, 1] - old[i, 1]) * nx
                        hold = min(max(slip, -friction * deep), friction * deep)
                        x[i, 0] -= ny * hold; x[i, 1] += nx * hold
                        if foot_of[i] >= 0:
                            touch[n, foot_of[i]] = 1.0
            for i in range(P):
                for c in range(2):
                    v[i, c] = (x[i, c] - old[i, c]) / h
        _joints(x, v, bones, joints, joint_rest, ang, om, theta[n], omega[n])


# ---------------------------------------------------------------- the ground
def make_ground(name: str, course: float) -> np.ndarray:
    """Height every GROUND_STEP metres, from 5 m behind the start to 8 m past the finish.
    "hills 3" and "bumps 3" are always the same; the first metres are flat, to start on."""
    x = np.arange(-5, course + 8 + GROUND_STEP, GROUND_STEP)
    kind, _, seed = name.partition(" ")
    if kind == "flat":
        return np.zeros_like(x)
    rng = np.random.default_rng([{"hills": 1, "bumps": 2}[kind], int(seed)])
    y = np.zeros_like(x)
    # Long gentle waves up and down, or short low ones to trip over
    lo, hi, tall, waves = (5.0, 12.0, 0.16, 3) if kind == "hills" else (0.8, 2.5, 0.014, 5)
    for _ in range(waves):
        y += tall * rng.uniform(0.5, 1.0) * np.sin(2 * np.pi * x / rng.uniform(lo, hi) + rng.uniform(0, 2 * np.pi))
    fade = np.clip((x - 1.0) / 3.0, 0, 1)
    return y * fade


# ---------------------------------------------------------------- the world
@register_world
class MuscleWalkers(World):
    key = "walker"
    title = "Muscle walkers"
    description = ("A 2D body of bones and muscles. The learner only sets how hard each muscle pulls; "
                   "it has to find out how to stand, step and keep its balance.")
    agent_noun = "walker"
    score_label = "score (metres walked + staying up − effort + finish bonus)"
    obs_kind = "box"
    action_kind = "box"
    realtime_hz = 1 / DT
    time_unit = "s"
    time_per_tick = DT
    batch_maps = True
    params = [
        Param("body", "choice", "human", "Body", "A human on two legs, with 12 muscles, or a dog on four, with 16. "
              "Two legs are harder: standing still is already a balancing act.",
              choices=list(BODIES), live=False, section="Body"),
        Param("strength", "float", 1.0, "Muscle strength", "Multiplies every muscle's pull. 1 is about an athlete's.",
              min=0.4, max=2.0, step=0.1, section="Body"),
        Param("gravity_scale", "float", 1.0, "Gravity", "1 is Earth, 0.17 the Moon.", min=0.1, max=1.5, step=0.05, section="Body"),
        Param("hills", "int", 1, "Hilly grounds", "How many hilly grounds it trains on, besides the flat one.",
              min=0, max=4, live=False, section="Ground"),
        Param("bumps", "int", 1, "Bumpy grounds", "How many bumpy grounds it trains on.",
              min=0, max=4, live=False, section="Ground"),
        Param("friction", "float", 1.0, "Grip", "How well feet hold the ground: 1 is a shoe on tarmac, 0.2 is ice.",
              min=0.1, max=2.0, step=0.1, section="Ground"),
        Param("course", "float", 30.0, "Course length (m)", "How far it is to the finish.",
              min=10, max=100, step=5, live=False, section="Ground"),
        Param("time_limit", "float", 30.0, "Time limit (s)", "A walker still on its way after this long is out.",
              min=5, max=120, step=5, section="Score"),
        Param("upright", "float", 0.5, "Staying up",
              "Points per second for not having fallen. It pays for balance before there's any walking to pay for.",
              min=0.0, max=5.0, step=0.1, section="Score"),
        Param("effort_cost", "float", 0.5, "Effort cost",
              "Points lost per second with every muscle pulling flat out. Higher: calmer, more economical walking. "
              "Too high: standing still is cheapest.", min=0.0, max=5.0, step=0.1, section="Score"),
        Param("finish_bonus", "float", 1.0, "Finish bonus",
              "Points for every second left on the clock at the finish, so faster is better. Keep it above "
              "'Staying up', or dawdling pays.", min=0.0, max=10.0, step=0.1, section="Score"),
    ]

    def __init__(self, config: dict, seed: int | None = None):
        super().__init__(config, seed)
        self.body = b = Body(config["body"])
        joints = [n.replace("left ", "L ").replace("right ", "R ") for n in b.joint_names]
        feet = [n.replace("left ", "L ").replace("right ", "R ") for n in b.foot_names]
        self.obs_labels = [*joints, *(f"{n} speed" for n in joints), "lean", "lean speed", "height",
                           "speed", "up/down speed", *feet, *(f"ground {d:g} m" for d in LOOK_AHEAD)]
        self.obs_groups = [("joint angles", len(joints)), ("joint speeds", len(joints)), ("balance", 5),
                           ("feet on ground", len(feet)), ("ground ahead", len(LOOK_AHEAD))]
        self.action_labels = [n.replace("left ", "L ").replace("right ", "R ") for n in b.muscle_names]
        self.observation_space = Box((len(self.obs_labels),))
        self.action_space = Box((len(b.strength),), -1.0, 1.0)
        self._maps = {"train": ["flat", *(f"hills {k + 1}" for k in range(config["hills"])),
                                *(f"bumps {k + 1}" for k in range(config["bumps"]))],
                      "test": ["hills 11", "hills 12", "bumps 11", "bumps 12"]}  # never trained on
        self._grounds: dict[str, np.ndarray] = {}
        self.reset(1, "flat")

    def maps(self) -> dict[str, list[str]]:
        return self._maps

    def ground(self, name: str) -> np.ndarray:
        if name not in self._grounds:
            self._grounds[name] = make_ground(name, self.config["course"])
        return self._grounds[name]

    # ------------------------------------------------------------ simulation
    def reset(self, n: int, map_name: str) -> np.ndarray:
        return self.reset_many(n, [map_name])

    def reset_many(self, n: int, maps: list[str]) -> np.ndarray:
        b, N = self.body, n * len(maps)
        self.names, self.group, self.view = list(maps), n, 0
        self.G = np.stack([self.ground(m) for m in maps])
        self.terrain = np.repeat(np.arange(len(maps)), n)
        self.X = np.tile(b.rest, (N, 1, 1))
        self.V = np.zeros_like(self.X)
        self.A = np.zeros((N, len(b.strength)))  # how active each muscle is, 0-1
        self.theta, self.omega = np.zeros((N, len(b.joints))), np.zeros((N, len(b.joints)))
        self.touch = np.ones((N, len(b.foot_names)))
        self.start = self.X[:, :2, 0].mean(axis=1)
        self.far = np.zeros(N)  # metres covered
        self.mark, self.last_gain = np.zeros(N), np.zeros(N, dtype=int)  # for the stall rule
        self.done, self.terminated, self.finished = (np.zeros(N, dtype=bool) for _ in range(3))
        self.out: list[str | None] = [None] * N  # why each one is out
        self.t = 0
        self.past_A = np.zeros((HISTORY, *self.A.shape), dtype=np.float32)
        self.past_touch = np.zeros((HISTORY, *self.touch.shape), dtype=np.float32)
        self.timings: dict[str, float] = {}
        return self._obs()

    def watch(self, k: int) -> None:
        self.view = max(0, min(int(k), len(self.names) - 1))

    @property
    def map(self) -> str:
        return self.names[self.view]

    @map.setter
    def map(self, _):
        pass  # set by the base class before the first reset

    def _heights(self, x: np.ndarray, who: np.ndarray | None = None) -> np.ndarray:
        """Ground height at x[i] (any shape after the first axis) on walker i's own ground."""
        g = self.terrain if who is None else self.terrain[who]
        k = np.clip((x + 5.0) / GROUND_STEP, 0, self.G.shape[1] - 1.001)
        i = k.astype(int)
        row = g.reshape(-1, *([1] * (x.ndim - 1)))
        lo, hi = self.G[row, i], self.G[row, i + 1]
        return lo + (hi - lo) * (k - i)

    def _posture(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The torso: its middle's x, height above the ground (1 = standing), lean and lean speed."""
        hip, top = self.X[:, 0], self.X[:, 1]
        mid = (hip + top) / 2
        d, dv = top - hip, self.V[:, 1] - self.V[:, 0]
        lean = (np.arctan2(d[:, 1], d[:, 0]) - self.body.torso_rest + np.pi) % (2 * np.pi) - np.pi
        spin = (d[:, 0] * dv[:, 1] - d[:, 1] * dv[:, 0]) / (d ** 2).sum(1)
        height = (mid[:, 1] - self._heights(mid[:, 0])) / self.body.stand
        return mid[:, 0], height, lean, spin

    def _obs(self) -> np.ndarray:
        b = self.body
        x, height, lean, spin = self._posture()
        vel = self.V[:, :2].mean(axis=1)
        here = self._heights(x)[:, None]
        ahead = self._heights(x[:, None] + np.array(LOOK_AHEAD)) - here
        angle = 2 * (self.theta - b.lo) / (b.hi - b.lo) - 1  # -1 and 1 are the ends of the joint's range
        return np.clip(np.column_stack([
            angle, self.omega / 10, lean, spin / 5, 4 * (height - 1), vel[:, 0] / 3, vel[:, 1] / 2,
            self.touch, ahead / 0.3]), -2, 2)

    def step(self, actions: np.ndarray) -> Step:
        b, cfg = self.body, self.config
        live = ~self.done
        self.t += 1
        want = (np.clip(np.asarray(actions, dtype=float), -1, 1) + 1) / 2  # -1 = relaxed, 1 = flat out
        t0 = time.perf_counter()
        _simulate(self.X, self.V, self.A, want, live, self.terrain, self.G, self.touch, self.theta, self.omega,
                  b.mass, b.radius, b.bones, b.length, b.joints, b.joint_rest, b.lo, b.hi, b.pull,
                  b.strength * cfg["strength"], b.foot_of, b.plan["stiff"], b.plan["damp"], cfg["friction"],
                  cfg["gravity_scale"] * GRAVITY)
        self.timings["body"] = self.timings.get("body", 0.0) + time.perf_counter() - t0
        k = self.t % HISTORY
        self.past_A[k], self.past_touch[k] = self.A, self.touch

        x, height, lean, _ = self._posture()
        far = np.minimum(x - self.start, cfg["course"])
        gain = np.where(live, far - self.far, 0.0)
        self.far = np.where(live, far, self.far)
        effort = np.where(live, (self.A ** 2).mean(axis=1) * cfg["effort_cost"] * DT, 0.0)
        moved = live & (self.far > self.mark + 0.3)  # 30 cm of new ground
        self.mark[moved], self.last_gain[moved] = self.far[moved], self.t

        limit = cfg["time_limit"] / DT
        finished = live & (far >= cfg["course"])
        fell = live & ~finished & ((height < b.plan["low"]) | (np.abs(lean) > b.plan["tip"]))
        stalled = live & ~finished & ~fell & (self.t - self.last_gain > STALL_SECONDS / DT)
        timeout = live & ~finished & ~fell & ~stalled & (self.t >= limit)
        bonus = np.where(finished, cfg["finish_bonus"] * max(0.0, cfg["time_limit"] - self.t * DT), 0.0)
        events: list[str | None] = [None] * len(live)
        for name, hit in (("finished", finished), ("fell", fell), ("stalled", stalled), ("timeout", timeout)):
            for i in np.flatnonzero(hit):
                events[i] = self.out[i] = name
        self.finished |= finished
        self.terminated |= finished | fell | stalled
        self.done |= finished | fell | stalled | timeout
        upright = np.where(live & ~fell, cfg["upright"] * DT, 0.0)
        parts = {"distance": gain, "staying up": upright, "lost: effort": -effort, "finish bonus": bonus}
        return Step(self._obs(), gain + upright - effort + bonus, self.done.copy(), self.terminated.copy(),
                    {"events": events, "parts": parts})

    def success(self) -> np.ndarray:
        return self.finished.copy()

    # ------------------------------------------------------------ drawing
    def render_spec(self) -> dict:
        b, p = self.body, self.body.plan
        return {"type": "walker", "map": self.map, "body": self.config["body"], "course": self.config["course"],
                "ground": np.round(self.G[self.view], 3), "ground_from": -5.0, "ground_step": GROUND_STEP,
                "start": float(b.rest[:2, 0].mean()), "bones": b.bones, 
                "muscles": [{"name": m[0], "strength": m[2] / float(b.strength.max()), "path": m[3]} for m in p["muscles"]],
                "feet": b.foot_names, "history_seconds": HISTORY * DT}

    def render_state(self, focus: int) -> dict:
        v = slice(self.view * self.group, (self.view + 1) * self.group)
        i = v.start + focus
        now = self.t % HISTORY
        order = np.arange(now - min(self.t, HISTORY - 1), now + 1) % HISTORY  # oldest first
        order = order[1:] if self.t < HISTORY else order
        few = self.group <= 8  # a race: show everyone's muscles, not just the selected one's
        return {"points": np.round(self.X[v], 3), "done": self.done[v], "finished": self.finished[v],
                "out": self.out[v], "far": np.round(self.far[v], 2), "t": self.t,
                "speed": np.round(self.V[v, :2, 0].mean(axis=1), 2),
                "acts": np.round(self.A[v], 2) if few else None, "act": np.round(self.A[i], 2),
                "touch": self.touch[i], "past_act": (100 * self.past_A[order, i]).astype(int),
                "past_touch": self.past_touch[order, i].astype(int)}
