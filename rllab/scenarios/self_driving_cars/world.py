"""Race track: cars that steer by what their distance sensors see.

Each car has a few distance sensors (rays fanned out from its nose), knows its
own speed, and feels how much it is sliding sideways. That is all it sees: no
map, no position. Each tick it says where it wants its steering wheel, throttle and
brake; they move there as fast as hands and feet can (rate limits), never in one jump.

A car is out when it leaves the track (crash), stops making progress (stall),
drives the wrong way, finishes the laps, or runs out of time. Its score is how
far it got, in laps, plus a bonus for finishing fast (1 for an instant finish,
0 at the time limit): the sum of its rewards, since each tick's reward is the
progress it made along the track. So among cars that finish, faster ranks higher.

Tracks are generated, in two styles; "circuit 2" is always the same track.
A name can also carry shape settings ("circuit 42 · size 1.5, corners 18"); the
sandbox builds those, and training uses the defaults:
    loop      a smooth, wobbly ring: gentle bends, no surprises
    circuit   built like a racing circuit: long straights, hairpins that need
              hard braking, fast sweepers, chicanes; start/finish on the
              longest straight
By default it trains on loops and is tested on circuits it has never seen,
which is a real test of whether it learned to drive. Because the car
only sees distances to walls, what it learns can carry over to tracks it has
never driven, which test tracks check.

Obstacles (barrels and boxes) can stand on the road, in new random spots every round,
the same for every car. To the sensors they look just like walls: a short reading. In
the sandbox, cars can also see and bump into each other the same way.

Physics: a simple racing-game car, but with the things that make racing hard.
    tyres     can push the car with at most `grip` of acceleration, in any mix
              of braking, accelerating and turning (the "friction circle").
              Braking hard while turning leaves less grip for the turn.
    downforce grip grows with speed squared: a fast car corners harder
    engine    pull is limited by traction when slow, by power when fast
    drag      grows with speed squared, which sets the top speed (~32)
    controls  each output in [-1, 1] moves a control: +1 turns the wheel left (or
              presses a pedal down) as fast as it can go, -1 the other way,
              0 holds it where it is. Top speeds: STEER_RATE, THROTTLE_RATE,
              BRAKE_RATE. The wheel stays in [-1, 1], the pedals in [0, 1].
    steering  the front wheels turn up to MAX_STEER; at speed u that asks for a
              yaw rate of u*tan(angle)/wheelbase
    sliding   if the turn asks for more grip than is left, the tyres can't hold
              the car on its line: it keeps some sideways velocity and slides
              wide, scrubbing speed. The car "feels" this slide (an input).
Too fast into a corner therefore means sliding into the wall, so a good driver
brakes in a straight line before the corner and accelerates out of it.
"""
from __future__ import annotations

import time
import zlib
from dataclasses import dataclass

import numpy as np

try:  # optional: compiles the sensor ray cast, many times faster than numpy
    from numba import njit
except ImportError:
    njit = None

from ...core import Box, Param, Step, World, register_world

DT = 1 / 30  # seconds per tick
MAX_SPEED = 34.0  # for scaling the speed input; the top speed itself comes from drag
ENGINE = 16.0  # max forward acceleration: traction-limited when slow
POWER = 190.0  # acceleration x speed: power-limited when fast
AERO_DRAG = 0.0058  # drag acceleration per speed^2
ROLLING = 0.4  # rolling resistance
BRAKE = 40.0  # brakes can do more than the tyres hold: grip is the limit
GRIP = 22.0  # tyre grip (max total acceleration) when slow
DOWNFORCE = 0.025  # extra grip per speed^2
WHEELBASE = 3.0
MAX_STEER = 0.5  # front wheel angle, radians
STEER_FADE = 22.0  # speed-sensitive steering: full lock halves at this speed, a third at top speed
# How fast the controls can move, per second (the wheel spans -1..1, the pedals 0..1):
STEER_RATE = 3.0  # centre to full lock in 1/3 s, lock to lock in 2/3 s
THROTTLE_RATE = 6.0  # foot off to flat out in 1/6 s
BRAKE_RATE = 8.0  # brakes bite a little faster
RATE_PER_TICK = np.array([STEER_RATE, THROTTLE_RATE, BRAKE_RATE]) * DT
LOW, HIGH = np.array([-1.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0])
YAW_SLACK = 1.25  # the nose can turn this much faster than grip allows: the slide
SCRUB = 1.5  # sliding sideways rubs off this much forward speed per unit of slide
SLIDE_SCALE = 6.0  # sideways speed that reads as a full slide (input = 1)
CAR_HALF = 1.0  # a crash is the car's centre this close to a wall
# For obstacles and other cars, a car's body is two discs this far ahead of and behind its centre
BODY = 1.1
BOUNCE = 0.3  # how much of their closing speed two bumping cars keep, going apart
GRID_GAP = 4.5  # metres between one car and the next on a staggered starting grid
STALL_SECONDS = 3.0  # out if its best progress hasn't grown in this long
SPACING = 1.5  # distance between centre-line points
# The sensors can test a coarser copy of the walls (every WALL_STRIDE-th point): 2 halves the
# numpy version's cost, but readings then differ from the exact walls by about 3 cm on
# average, up to about half a metre when a ray grazes a wall. With Numba the ray cast is fast
# enough to use the exact walls (1); without it, the coarse copy keeps rounds quick.
WALL_STRIDE = 1 if njit else 2
SENSOR_ANGLES = {"3": [-45, 0, 45], "5": [-90, -45, 0, 45, 90], "7": [-90, -60, -30, 0, 30, 60, 90],
                 "11": [-90, -60, -40, -20, -5, 5, 20, 40, 60, 90, 180],
                 # 17: denser towards the front, where corners are judged; a pair at +-5 deg looks
                 # straight ahead and also tells which way the road bends. Two look back over the
                 # shoulders and one straight behind, for a car that has spun or is sliding.
                 "15": [-135, -90, -60, -45, -30, -20, -5, 5, 20, 30, 45, 60, 90, 135, 180],
                 # 16: the same plus one dead ahead. Between +-5 deg there's a gap wider than an
                 # obstacle from about 10 m on, so without it a car can miss one right in front.
                 "16": [-135, -90, -60, -45, -30, -20, -5, 0, 5, 20, 30, 45, 60, 90, 135, 180],
                 "17": [-135, -90, -60, -45, -30, -20, -12, -5, 5, 12, 20, 30, 45, 60, 90, 135, 180]}


def sensor_name(angle: float) -> str:
    """A ray's name from its angle off the nose (+ = left): "ahead", "left 20°", "behind"."""
    a = int(round(angle))
    if a == 0:
        return "ahead"
    if abs(a) == 180:
        return "behind"
    return f"{'left' if a > 0 else 'right'} {abs(a)}°"


# The training plan: three stages, always in this order. How many rounds each lasts, how
# many tracks it trains on and how many laps a car drives are settings (stage1_rounds,
# stage1_tracks, stage1_laps, ...); a stage with 0 rounds is skipped. Training circuits are
# numbered after the unseen test circuits 1-5.
TEST_CIRCUITS = [f"circuit {i}" for i in range(1, 6)]
TEST_SMALL = 2  # the first two test circuits are normal size; the rest have stage 3's bigger shape
STAGES = [
    {"title": "Stage 1 · loops", "about": "Flowing loops: learning to steer and stay on the road."},
    {"title": "Stage 2 · circuits", "about": "Circuits: hairpins, chicanes and long straights, so braking hard."},
    {"title": "Stage 3 · big circuits", "about": "Longer circuits with more corners, so no track can simply be memorised."},
]
# Defaults per stage: rounds, laps, tracks, how many of the tracks run clockwise, obstacles per
# km (none while the cars learn to steer, then more as the tracks get harder)
STAGE_DEFAULTS = [(10, 2, 3, 1, 0), (30, 2, 5, 2, 4), (30, 1, 5, 2, 6)]


def _clockwise_picks(n: int, count: int) -> set[int]:
    """Which of a stage's n tracks run clockwise: every second one first, so the two
    directions alternate, then the rest."""
    order = list(range(1, n, 2)) + list(range(0, n, 2))
    return set(order[:max(0, min(count, n))])


def stage_maps(config: dict) -> list[list[str]]:
    """Each stage's training tracks. Seeds never overlap the test circuits (1-5): stage 2's
    circuits start at 6, stage 3's straight after them."""
    n1, n2, n3 = (config[f"stage{k}_tracks"] for k in (1, 2, 3))
    cw = [_clockwise_picks(n, config[f"stage{k}_clockwise"]) for k, n in ((1, n1), (2, n2), (3, n3))]
    loops = [_name("loop", i, {"clockwise": j in cw[0]}) for j, i in enumerate(range(1, n1 + 1))]
    circuits = [_name("circuit", i, {"clockwise": j in cw[1]}) for j, i in enumerate(range(6, 6 + n2))]
    big = [_big(i, config, clockwise=j in cw[2]) for j, i in enumerate(range(6 + n2, 6 + n2 + n3))]
    return [loops, circuits, big]


def _name(style: str, seed: int, shape: dict) -> str:
    """A track name from its style, seed and the shape settings that differ from the defaults:
    "circuit 12 · size 1.6, corners 16, clockwise"."""
    parts = []
    for p in TRACK_PARAMS[style]:
        v = shape.get(p.name, p.default)
        if v == p.default:
            continue
        parts.append(p.name if p.kind == "bool" else f"{p.name} {v:g}")
    return f"{style} {seed}" + (f" · {', '.join(parts)}" if parts else "")


def _big(seed: int, config: dict, clockwise: bool = False) -> str:
    """A circuit with stage 3's bigger shape (size, corners, hairpins), as a track name."""
    return _name("circuit", seed, {"size": config["stage3_size"], "corners": config["stage3_corners"],
                                   "hairpins": config["stage3_hairpins"], "clockwise": clockwise})


def test_maps(config: dict) -> list[str]:
    """The unseen test circuits: 1-2 normal size, 3-5 as big as stage 3's."""
    return [m if i < TEST_SMALL else _big(i + 1, config) for i, m in enumerate(TEST_CIRCUITS)]


def _stage_params() -> list[Param]:
    out = []
    for k, (st, (rounds, laps, tracks, clockwise, obstacles)) in enumerate(zip(STAGES, STAGE_DEFAULTS), 1):
        sec = st["title"]
        out.append(Param(f"stage{k}_rounds", "int", rounds, "Rounds",
                         f"{st['about']} How many rounds this stage lasts; 0 skips it.", min=0, max=1000, section=sec))
        out.append(Param(f"stage{k}_tracks", "int", tracks, "Tracks",
                         "How many different tracks this stage trains on. Every round drives each of them once.",
                         min=1, max=10, section=sec, live=False))
        out.append(Param(f"stage{k}_clockwise", "int", clockwise, "Clockwise",
                         "How many of this stage's tracks run clockwise (mirrored). Tracks are built "
                         "anticlockwise, so they turn left more than right; clockwise ones teach right-handers too.",
                         min=0, max=10, section=sec, live=False))
        out.append(Param(f"stage{k}_laps", "int", laps, "Laps",
                         "Laps a car drives on each track in this stage.", min=1, max=5, section=sec))
        out.append(Param(f"stage{k}_obstacles", "int", obstacles, "Obstacles (per km)",
                         "Barrels and boxes on the road, per kilometre of track. 0 = a clear road in this "
                         "stage. Only used while 'Obstacles in training' is on.",
                         min=0, max=20, section=sec))
    out.append(Param("stage3_size", "float", 1.6, "Size",
                     "How much bigger stage 3's circuits are: longer straights between corners.",
                     min=1.0, max=2.5, step=0.1, section=STAGES[2]["title"], live=False))
    out.append(Param("stage3_corners", "int", 16, "Corners",
                     "How many corners each of stage 3's circuits has (0 = let each seed choose, 9 to 14).",
                     min=0, max=24, section=STAGES[2]["title"], live=False))
    out.append(Param("stage3_hairpins", "float", 0.5, "Hairpins",
                     "The share of stage 3's corners pulled in deep, so the track doubles back. More means more "
                     "near-U-turns, sharper than any on the normal circuits (0.35).",
                     min=0.0, max=0.7, step=0.05, section=STAGES[2]["title"], live=False))
    return out


@dataclass
class Track:
    center: np.ndarray  # [M, 2], the loop the cars drive along (index grows forward)
    left: np.ndarray  # [M, 2] walls
    right: np.ndarray
    cum: np.ndarray  # [M] arc length at each centre point
    seglen: np.ndarray  # [M] length of segment i -> i+1
    length: float
    heading0: float
    corner_speed: np.ndarray  # [M] fastest the car can take the bend at each centre point, m/s
    width: float  # between the walls


def _resample_closed(pts: np.ndarray, spacing: float) -> np.ndarray:
    closed = np.vstack([pts, pts[:1]])
    d = np.hypot(*np.diff(closed, axis=0).T)
    cum = np.concatenate([[0], np.cumsum(d)])
    m = max(16, int(cum[-1] / spacing))
    s = np.linspace(0, cum[-1], m, endpoint=False)
    return np.stack([np.interp(s, cum, closed[:, 0]), np.interp(s, cum, closed[:, 1])], axis=1)


def _make(c: np.ndarray, width: float, min_radius: float, clearance: float) -> Track | None:
    """Walls either side of a centre line, or None if they would fold or touch."""
    seg = np.roll(c, -1, axis=0) - c
    seglen = np.hypot(*seg.T)
    heading = np.arctan2(seg[:, 1], seg[:, 0])
    turn = (np.roll(heading, -1) - heading + np.pi) % (2 * np.pi) - np.pi
    curvature = np.convolve(np.abs(turn / seglen), np.ones(3) / 3, mode="same")
    if 1 / curvature.max() < min_radius * width:
        return None  # a corner too tight: the inner wall would fold over itself
    m = len(c)
    gap = np.abs(np.arange(m)[:, None] - np.arange(m)[None, :])
    far = np.minimum(gap, m - gap) * SPACING > 3 * width
    dist = np.hypot(*(c[:, None, :] - c[None, :, :]).transpose(2, 0, 1))
    if (dist[far] < clearance * width).any():
        return None  # two parts of the track too close: walls would touch
    tangent = seg / seglen[:, None] + np.roll(seg / seglen[:, None], 1, axis=0)
    tangent /= np.hypot(*tangent.T)[:, None]
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    # How sharp the bend is at each point (1 / radius), averaged over ~10 m of road, then
    # the speed at which the tyres (grip plus downforce) can just hold that bend:
    # v^2 * curvature = GRIP + DOWNFORCE * v^2.
    bend = np.abs(turn / seglen)
    bend = sum(np.roll(bend, k) for k in range(-3, 4)) / 7
    corner_speed = np.sqrt(GRIP / np.maximum(bend - DOWNFORCE, 1e-6))
    return Track(center=c, left=c + normal * width / 2, right=c - normal * width / 2,
                 cum=np.concatenate([[0], np.cumsum(seglen)[:-1]]), seglen=seglen,
                 length=float(seglen.sum()), heading0=float(heading[0]),
                 corner_speed=np.minimum(corner_speed, 99.0), width=width)


def _tightest_radius(c: np.ndarray) -> float:
    """Radius of the sharpest bend of a centre line, smoothed over a few points."""
    seg = np.roll(c, -1, axis=0) - c
    seglen = np.hypot(*seg.T)
    heading = np.arctan2(seg[:, 1], seg[:, 0])
    turn = (np.roll(heading, -1) - heading + np.pi) % (2 * np.pi) - np.pi
    return float(1 / np.convolve(np.abs(turn / seglen), np.ones(9) / 9, mode="same").max())


def make_loop(index: int, width: float, size: float = 1.0, turns: int = 8, curviness: float = 1.0) -> Track:
    """A random flowing ring: no straights or chicanes, but bends down to about one
    track width in radius, so a car has to slow for some of them. Tries seeds until
    the walls can't fold or touch and at least one bend is that tight.

    Shape settings (the defaults build the training loops): size scales it, turns
    is how many waves shape the ring (more waves, more bends), curviness how deep
    they are. A changed shape drops the tight-bend rule, so any setting can work."""
    rng = np.random.default_rng(20_000 + index)
    custom = (size, turns, curviness) != (1.0, 8, 1.0)
    for _ in range(4000):
        th = np.linspace(0, 2 * np.pi, 720, endpoint=False)
        r = np.ones_like(th)
        wiggle = rng.uniform(1.3, 2.3) * curviness
        for k in range(2, turns + 1):
            r += rng.uniform(0, 0.5 / k ** 1.1) * wiggle * np.cos(k * th + rng.uniform(0, 2 * np.pi))
        if r.min() < 0.3:
            continue
        radius, stretch, rot = rng.uniform(55, 80) * size, rng.uniform(0.75, 1.3), rng.uniform(0, 2 * np.pi)
        x, y = radius * r * np.cos(th) * stretch, radius * r * np.sin(th) / stretch
        pts = np.stack([x * np.cos(rot) - y * np.sin(rot), x * np.sin(rot) + y * np.cos(rot)], axis=1)
        track = _make(_resample_closed(pts, SPACING), width, min_radius=0.65, clearance=1.4)
        # On a narrow track the bend needn't be tighter than on a 10 m one: a ring that wobbly is too rare
        if track and (custom or _tightest_radius(track.center) < 0.95 * max(width, 10.0)):
            return track
    raise RuntimeError(f"couldn't generate loop {index}")


def make_circuit(index: int, width: float, size: float = 1.0, corners: int = 0,
                 hairpins: float = 0.35, chicanes: float = 0.55) -> Track:
    """A racing circuit, built the way real ones are drawn:

    1. a rough polygon of corners around a centre, some pulled far in so the
       track doubles back on itself (that's where hairpins come from)
    2. each corner rounded off with its own radius: sharp ones become
       hairpins, gentle ones fast sweepers
    3. some long straights get a chicane: a quick left-right flick
    4. the start/finish line goes in the middle of the longest straight

    Shape settings (the defaults build the training and test circuits): size scales
    the outline, corners fixes how many (0 = a random 9-14), hairpins is the share of
    corners pulled in deep, chicanes the chance a long straight gets one. A changed
    shape drops the 500-800 m length rule.
    """
    rng = np.random.default_rng(30_000 + index)
    w = width
    custom = (size, corners, hairpins, chicanes) != (1.0, 0, 0.35, 0.55)
    for _ in range(2000):
        k = int(rng.integers(9, 15))
        k = corners or k  # drawn either way, so the default circuits stay the same
        gaps = rng.dirichlet(np.full(k, 2.0)) * 2 * np.pi
        th = np.cumsum(gaps) + rng.uniform(0, 2 * np.pi)
        radius = rng.uniform(80, 110) * size
        r = radius * rng.uniform(0.6, 1.0, k)
        inward = rng.random(k) < hairpins  # deep dents in the outline
        r[inward] *= rng.uniform(0.3, 0.55, inward.sum())
        stretch = rng.uniform(0.7, 1.4)
        poly = np.stack([r * np.cos(th) * stretch, r * np.sin(th) / stretch], axis=1)

        # Corner geometry: direction in and out, how much it turns.
        d_in = poly - np.roll(poly, 1, axis=0)
        d_out = np.roll(poly, -1, axis=0) - poly
        edge = np.hypot(*d_out.T)  # edge i runs from corner i to i+1
        u_in = d_in / np.hypot(*d_in.T)[:, None]
        u_out = d_out / edge[:, None]
        phi = np.arctan2(_cross(u_in, u_out), (u_in * u_out).sum(1))  # signed turn, + = left
        if np.abs(phi).min() < 0.15:
            continue  # a "corner" that barely turns: just a kink
        sharp = np.abs(phi) > 2.0
        rad = np.where(sharp, rng.uniform(0.65, 0.9, k) * w, rng.uniform(1.0, 4.0, k) * w)
        # The rounding eats this much of each neighbouring edge. If two corners
        # want more of an edge than it has, shrink both.
        cut = rad * np.tan(np.abs(phi) / 2)
        need = cut + np.roll(cut, -1)
        squeeze = np.minimum(1.0, 0.85 * edge / need)
        cut *= np.minimum(squeeze, np.roll(squeeze, 1))
        rad = cut / np.tan(np.abs(phi) / 2)
        if rad.min() < 0.62 * w:
            continue

        pts, straights = [], []
        for i in range(k):
            a = poly[i] + u_out[i] * cut[i]  # leave corner i
            b = poly[(i + 1) % k] - u_out[i] * cut[(i + 1) % k]  # arrive at corner i+1
            length = float(np.hypot(*(b - a)))
            n = max(2, int(length / 0.5))
            t = np.linspace(0, 1, n, endpoint=False)
            line = a + (b - a) * t[:, None]
            if length > 70 and rng.random() < chicanes:  # chicane: out and back across the track
                span = min(rng.uniform(38, 52), 0.6 * length)
                mid = rng.uniform(0.35, 0.65) * length
                u = (t * length - (mid - span / 2)) / span
                inside = (u > 0) & (u < 1)
                bump = np.where(inside, (1 - np.cos(2 * np.pi * u)) / 2, 0.0)
                normal = np.array([-u_out[i][1], u_out[i][0]])
                line = line + np.outer(bump * rng.choice([-1, 1]) * rng.uniform(0.7, 1.0) * w, normal)
            straights.append((len(pts), len(pts) + n, length))
            pts.extend(line)
            # Arc around corner i+1
            j = (i + 1) % k
            c_dir = np.array([-u_out[i][1], u_out[i][0]]) * np.sign(phi[j])
            centre = b + c_dir * rad[j]
            start = np.arctan2(*(b - centre)[::-1])
            steps = max(2, int(abs(phi[j]) * rad[j] / 0.5))
            ang = start + phi[j] * np.linspace(0, 1, steps, endpoint=False)
            pts.extend(centre + rad[j] * np.stack([np.cos(ang), np.sin(ang)], axis=1))

        pts = np.asarray(pts)
        lo, hi, _ = max(straights, key=lambda x: x[2])
        pts = np.roll(pts, -((lo + hi) // 2), axis=0)  # start/finish mid main straight
        rot = rng.uniform(0, 2 * np.pi)
        pts = pts @ np.array([[np.cos(rot), np.sin(rot)], [-np.sin(rot), np.cos(rot)]])
        c = _resample_closed(pts, SPACING)
        track = _make(c, w, min_radius=0.6, clearance=1.25)
        if track and (custom or (500 < track.length < 800 and _hairpins(track) >= 1)):
            return track
    raise RuntimeError(f"couldn't generate circuit {index}")


def mirror(tr: Track) -> Track:
    """The same track mirrored left to right, so it runs the other way round: clockwise."""
    return _make(tr.center * np.array([-1.0, 1.0]), tr.width, min_radius=0.0, clearance=0.0)


def _hairpins(tr: Track) -> int:
    """How many corners turn more than 120 degrees within 40 units of track."""
    seg = np.roll(tr.center, -1, axis=0) - tr.center
    heading = np.unwrap(np.arctan2(seg[:, 1], seg[:, 0]))
    w = int(40 / SPACING)
    ext = np.concatenate([heading, heading[:w] + (heading[-1] - heading[0] + (heading[1] - heading[0]))])
    sharp = np.abs(ext[w:w + len(heading)] - ext[:len(heading)]) > np.radians(120)
    return int(((sharp & ~np.roll(sharp, 1))).sum())


TRACK_STYLES = {"loop": make_loop, "circuit": make_circuit}

# The shape settings each style takes. The defaults build the tracks models train
# and test on; the sandbox lets you change them.
# Every generated track runs anticlockwise, so it turns left more than right (one full turn
# more). A clockwise copy is the same track mirrored: every left-hander becomes a right-hander.
_CLOCKWISE = Param("clockwise", "bool", False, "Clockwise",
                   "The same track mirrored, so it runs clockwise: every left-hand corner becomes a right-hander. "
                   "Tracks are built anticlockwise, so they turn left more than right; clockwise ones balance that.")
_SIZE = Param("size", "float", 1.0, "Size", "Scales the whole track. 1 is the size the models train on; 2 is twice as big: longer straights between corners. The corners themselves stay as tight.",
              min=0.6, max=2.0, step=0.1)
# The same as a run's "Track width" setting, for one track. A name without it has the world's.
_WIDTH = Param("width", "float", 10.0, "Width", "Metres between the walls. Corners are sized in track widths, so narrower also means tighter corners, "
               "and the same seed gives a somewhat different track. 10 is what the models train on by default.",
               min=6, max=16, step=0.5)
TRACK_PARAMS = {
    "loop": [
        _SIZE,
        Param("turns", "int", 8, "Turns", "A loop is a circle with waves added round its edge. This is how many waves: more waves, more bends.",
              min=3, max=16),
        Param("curviness", "float", 1.0, "Curviness", "How deep the waves are: deeper waves, tighter bends. 1 is normal.",
              min=0.4, max=1.8, step=0.1),
        _WIDTH,
        _CLOCKWISE,
    ],
    "circuit": [
        _SIZE,
        Param("corners", "int", 0, "Corners", "How many corners the track joins up. 0 = let the seed choose, from 9 to 14.", min=0, max=24),
        Param("hairpins", "float", 0.35, "Hairpins", "The share of corners pulled in towards the middle, so the track doubles back: a hairpin, a U-turn you must brake hard for.",
              min=0.0, max=0.7, step=0.05),
        Param("chicanes", "float", 0.55, "Chicanes", "A chicane is a quick left-right wiggle added in the middle of a long straight, on top of the corners. This is the chance each long straight gets one.",
              min=0.0, max=1.0, step=0.05),
        _WIDTH,
        _CLOCKWISE,
    ],
}


def parse_track(name: str) -> tuple[str, int, dict]:
    """ "circuit 42 · size 1.5, corners 18" -> ("circuit", 42, {"size": 1.5, "corners": 18}).
    A yes/no setting is written as its bare name: "circuit 42 · clockwise"."""
    head, _, tail = name.partition(" · ")
    words = head.split()
    if len(words) != 2 or words[0] not in TRACK_STYLES or not words[1].isdigit() or len(words[1]) > 9:
        raise ValueError(f"a track is a style and a whole-number seed, like 'circuit 42', not {name!r}")
    style, params = words[0], {p.name: p for p in TRACK_PARAMS[words[0]]}
    shape = {}
    for item in filter(None, (s.strip() for s in tail.split(","))):
        key, _, value = item.partition(" ")
        if key not in params:
            raise ValueError(f"a {style} has no setting {key!r}")
        if params[key].kind == "bool" and not value:
            shape[key] = True
            continue
        try:
            shape[key] = params[key].coerce(value)
        except ValueError:
            raise ValueError(f"{key} must be a number, not {value!r}") from None
    return style, int(words[1]), shape


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


# ---------------------------------------------------------------- things on the road
# Obstacles and cars are shapes: one row each, [x, y, angle, half length, half width, round].
# round = 1 is a barrel (a circle; half length = its radius), 0 a box turned by angle.
def place_obstacles(tr: Track, per_km: float, key: tuple) -> np.ndarray:
    """Random obstacles for one track; the same key always gives the same ones. There's always
    a way past: each stands towards one side, leaving room on the other. None stand near the
    start line (where the grid is), in the tightest bends, or close behind one another."""
    count = max(1, round(per_km * tr.length / 1000)) if per_km > 0 else 0
    rng = np.random.default_rng([zlib.crc32(repr(k).encode()) for k in key])
    ok = np.flatnonzero((tr.cum > 40) & (tr.cum < tr.length - 45) & (tr.corner_speed > 14))
    width = tr.width
    small = min(1.0, width / 10)
    spots: list[int] = []
    for i in rng.permutation(ok):
        if len(spots) >= count:
            break
        if all(abs(tr.cum[i] - tr.cum[j]) > 25 for j in spots):
            spots.append(i)
    out = np.zeros((len(spots), 6))
    for row, i in zip(out, spots):
        across = (tr.left[i] - tr.right[i]) / width
        barrel = rng.random() < 0.5
        hl = rng.uniform(0.7, 1.2 if barrel else 1.4) * small
        hw = hl if barrel else rng.uniform(0.5, 0.9) * small
        reach = hl if barrel else np.hypot(hl, hw)
        far = width / 2 - 0.6 * reach  # the furthest from the middle
        near = min(max(0.5, 2.6 - (width / 2 - 2 * CAR_HALF - reach)), far)  # leaves 2.6 m of room to steer past
        side = rng.choice([-1, 1]) * rng.uniform(near, far)
        along = np.arctan2(-across[0], across[1])  # the road's direction there
        row[:] = [*(tr.center[i] + across * side), along + rng.uniform(-0.6, 0.6), hl, hw, barrel]
    return out


def _to_frame(v: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Vectors as seen from a frame turned by angle."""
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([v[..., 0] * c + v[..., 1] * s, -v[..., 0] * s + v[..., 1] * c], axis=-1)


def _ray_shapes(p: np.ndarray, ang: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Distance from each point p[i] along its rays ang[i] to its shape S[i] (inf = a miss). [n, R]"""
    d = np.stack([np.cos(ang), np.sin(ang)], axis=-1)
    rel = p - S[:, :2]
    # Barrels: solve |rel + t d| = r
    b = (rel[:, None] * d).sum(-1)
    c = ((rel ** 2).sum(-1) - S[:, 3] ** 2)[:, None]
    disc = b ** 2 - c
    root = -b - np.sqrt(np.maximum(disc, 0))
    barrel = np.where(c <= 0, 0.0, np.where((disc >= 0) & (root >= 0), root, np.inf))
    # Boxes: in the box's own frame, the stretch of the ray between both pairs of sides
    o = _to_frame(rel, S[:, 2])[:, None]
    e = _to_frame(d, S[:, 2:3])
    e = np.where(np.abs(e) < 1e-9, 1e-9, e)
    half = S[:, None, 3:5]
    t1, t2 = (-half - o) / e, (half - o) / e
    enter, leave = np.minimum(t1, t2).max(-1), np.maximum(t1, t2).min(-1)
    box = np.where((leave >= enter) & (leave >= 0), np.maximum(enter, 0.0), np.inf)
    return np.where(S[:, 5:6] > 0, barrel, box)


def _gap_shapes(p: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Distance from each point p[i] to the surface of its shape S[i] (0 or less = inside)."""
    rel = p - S[:, :2]
    q = np.abs(_to_frame(rel, S[:, 2])) - S[:, 3:5]
    box = np.hypot(*np.maximum(q, 0).T) + np.minimum(q.max(-1), 0)
    return np.where(S[:, 5] > 0, np.hypot(*rel.T) - S[:, 3], box)


# ---------------------------------------------------------------- sensors, compiled
# The same ray-wall test as the numpy version of RaceTrack._sense, as a plain loop that
# Numba compiles to machine code: no big temporary arrays, and nothing past a failed test.
if njit is not None:
    @njit(cache=True)
    def _ray_wall(px, py, dx, dy, W, i, j, best):
        """Distance along the ray (px, py) + t (dx, dy) to wall piece W[i] -> W[j], if nearer than best."""
        ax, ay = W[i, 0], W[i, 1]
        ex, ey = W[j, 0] - ax, W[j, 1] - ay
        denom = dx * ey - dy * ex
        if abs(denom) <= 1e-9:
            return best
        apx, apy = ax - px, ay - py
        t = (apx * ey - apy * ex) / denom
        u = (apx * dy - apy * dx) / denom
        if t >= 0.0 and u >= 0.0 and u <= 1.0 and t < best:
            return t
        return best

    @njit(cache=True)
    def _cast_rays(p, heading, seg, m, off, angles, WL, WR, k, stride, rng):
        n, R = p.shape[0], angles.shape[0]
        out = np.empty((n, R))
        for c in range(n):
            px, py, base, mc, oc = p[c, 0], p[c, 1], seg[c] // stride, m[c], off[c]
            for r in range(R):
                a = heading[c] + angles[r]
                dx, dy = np.cos(a), np.sin(a)
                best = rng
                for s in range(-k, k + 1):
                    li = (base + s) % mc
                    i, j = li + oc, (li + 1) % mc + oc
                    best = _ray_wall(px, py, dx, dy, WL, i, j, best)
                    best = _ray_wall(px, py, dx, dy, WR, i, j, best)
                out[c, r] = best
        return out
else:
    _cast_rays = None

@register_world
class RaceTrack(World):
    key = "track"
    title = "Race track"
    description = ("Cars steer, accelerate and brake using only distance sensors, their speed, "
                   "and what their own controls are doing. Score = laps driven. Test tracks are never trained on.")
    agent_noun = "car"
    score_label = "laps driven × driving quality, + a bonus for finishing fast"
    realtime_hz = 1 / DT
    time_unit = "s"
    track_params = TRACK_PARAMS  # shape settings per track style, for the sandbox
    time_per_tick = DT
    batch_maps = True  # a round drives all its tracks at once
    obs_kind = "box"
    action_kind = "box"
    # Targets: where it wants the wheel (+1 full left, -1 full right) and each pedal
    # (above 0 = pressed that much; 0 or below = off). Where they are now is an input.
    action_labels = ["steer", "throttle", "brake"]
    params = [
        *_stage_params(),
        Param("train_obstacles", "bool", False, "Obstacles in training",
              "Put barrels and boxes on the training tracks. They stand in new random spots every round, the "
              "same for every car, so they can't be memorised. Each stage says how many.", section="Obstacles"),
        Param("test_obstacles", "bool", False, "Obstacles in tests",
              "Put them on the unseen test tracks too. Their spots are random but always the same on each "
              "track, so every policy is tested on the same ones.", section="Obstacles"),
        Param("test_obstacles_per_km", "int", 4, "In tests (per km)",
              "How many stand on the unseen tracks, per kilometre, when obstacles in tests are on.",
              min=1, max=20, section="Obstacles"),
        Param("width", "float", 10.0, "Track width", "Narrower is harder.", min=6, max=16, step=0.5, live=False, section="Track and sensors"),
        Param("sensors", "choice", "5", "Distance sensors", "How many rays the car sees with.",
              choices=["3", "5", "7", "11", "15", "16", "17"], live=False, section="Track and sensors"),
        Param("sensor_range", "float", 60.0, "Sensor range",
              "How far the sensors see. Far enough, and a car can see a corner coming in time to brake.",
              min=10, max=100, step=5, live=False, section="Track and sensors"),
        Param("quality_corner", "float", 1.0, "Quality: corner speed",
              "Driving quality multiplies the distance a car earns. This much quality is lost for "
              "every 100% over the safe speed for the bend it's in (20% over loses 0.2). 0 = ignore.",
              min=0.0, max=5.0, step=0.1, section="Scoring: driving quality"),
        Param("corner_margin", "float", 0.85, "Safe corner speed",
              "The safe speed, as a share of the fastest the tyres could hold the bend on the centre line.",
              min=0.5, max=1.2, step=0.05, section="Scoring: driving quality"),
        Param("quality_steer", "float", 0.3, "Quality: steering",
              "This much quality is lost while the steering moves at its top speed, less for slower "
              "moves. Smooth hands lose little; weaving from side to side loses a lot. 0 = ignore.",
              min=0.0, max=1.0, step=0.05, section="Scoring: driving quality"),
        Param("quality_min", "float", 0.5, "Lowest quality",
              "Quality never drops below this, so driving forward always earns something and "
              "stopping is never the better choice.", min=0.0, max=1.0, step=0.05, section="Scoring: driving quality"),
        Param("laps", "int", 2, "Laps on unseen tracks",
              "Laps to finish on the test tracks and in the sandbox. Training laps are set per stage.",
              min=1, max=5, section="Races"),
        Param("time_limit", "float", 120.0, "Time limit (s per km)",
              "Every car is out after this long, per kilometre it has to drive (laps × track length), "
              "so longer tracks get more time. 120 s per km is about 30 km/h on average.",
              min=10, max=300, step=5, section="Races"),
    ]

    def __init__(self, config: dict, seed: int | None = None):
        super().__init__(config, seed)
        # "sensor_angles" (not a setting) is how the sandbox asks for the union of several layouts
        self.sensor_degs = list(config.get("sensor_angles") or SENSOR_ANGLES[config["sensors"]])
        self.angles = np.radians(self.sensor_degs)
        self.range = config["sensor_range"]
        n_obs = len(self.angles) + 5
        self.observation_space = Box((n_obs,), -1.0, 1.0)
        self.action_space = Box((3,), -1.0, 1.0)
        # A ray's angle from the nose; + is to the left (counter-clockwise, y up).
        self.obs_labels = [sensor_name(a) for a in self.sensor_degs] + \
            ["speed", "slide", "steer", "throttle", "brake"]
        self.obs_groups = [("sensors", len(self.angles)), ("car", 2), ("controls", 3)]
        self._stages = stage_maps(config)
        self._maps = {"train": self._stages[0], "test": test_maps(config)}
        self._laps: dict[str, int] = {}  # laps on each of this stage's training tracks
        self._tracks: dict[str, Track] = {}
        self.set_round(0)
        self.reset(1, self._maps["train"][0])

    def maps(self) -> dict[str, list[str]]:
        return self._maps

    def all_maps(self) -> dict[str, list[str]]:
        """Every training track of every stage, and the test tracks: what a person can pick."""
        seen = dict.fromkeys(m for stage in self._stages for m in stage)
        return {"train": list(seen), "test": self._maps["test"]}

    def track_info(self, name: str) -> dict:
        """Everything needed to rebuild a track: its style, seed and every shape setting
        (defaults filled in), plus its width and length. Same settings, same track."""
        style, seed, shape = parse_track(name)
        full = {p.name: shape.get(p.name, p.default) for p in TRACK_PARAMS[style]}
        tr = self.track(name)
        return {"name": name, "style": style, "seed": seed, **full, "width": tr.width,
                "length": round(float(tr.length), 1)}

    def plan(self) -> dict:
        """The training plan as it stands, for project.json: one entry per stage, in order,
        with the rounds it covers, its laps and its tracks in full; then the test tracks."""
        stages, start = [], 0
        for k, st in enumerate(STAGES):
            n = self.config[f"stage{k + 1}_rounds"]
            stages.append({"stage": k + 1, "title": st["title"].split(" · ")[1], "rounds": n,
                           "from_round": start if n else None, "to_round": start + n - 1 if n else None,
                           "laps": self.config[f"stage{k + 1}_laps"],
                           "obstacles_per_km": self.config[f"stage{k + 1}_obstacles"] if self.config["train_obstacles"] else 0,
                           "tracks": [self.track_info(m) for m in self._stages[k]]})
            start += n
        return {"stages": stages, "test": {"laps": self.config["laps"], 
                                           "obstacles_per_km": self.config["test_obstacles_per_km"] if self.config["test_obstacles"] else 0,
                                           "tracks": [self.track_info(m) for m in self._maps["test"]]}}

    def stage_at(self, round: int) -> int:
        """The stage (0-2) a round belongs to. Past the end of the plan, the last stage carries on."""
        end, last = 0, 0
        for k in range(len(STAGES)):
            n = self.config[f"stage{k + 1}_rounds"]
            if n <= 0:
                continue
            last = k
            end += n
            if round < end:
                return k
        return last

    def set_round(self, round: int) -> None:
        k = self.stage_at(round)
        self.stage, self.round = k, round
        self._maps["train"] = list(self._stages[k])
        self._laps = {m: self.config[f"stage{k + 1}_laps"] for m in self._stages[k]}
        later = [j for j in range(k + 1, len(STAGES)) if self.config[f"stage{j + 1}_rounds"] > 0]
        self.more_maps_coming = bool(later)

    def track(self, name: str) -> Track:
        if name not in self._tracks:
            style, seed, shape = parse_track(name)
            clockwise, width = shape.pop("clockwise", False), shape.pop("width", self.config["width"])
            try:
                tr = TRACK_STYLES[style](seed, width, **shape)
            except RuntimeError:
                raise ValueError(f"no {style} fits those settings with seed {seed}: try another seed, "
                                 "a bigger size, a narrower track or fewer corners") from None
            self._tracks[name] = mirror(tr) if clockwise else tr
        return self._tracks[name]

    def obstacles(self, name: str) -> np.ndarray:
        """The obstacles on a track right now. On training tracks they move every round (which
        spots depends only on the track and the round, so a resumed run gets the same ones); on
        any other track they stay put. The sandbox picks its own number and shuffles on demand."""
        cfg = self.config
        stage = next((k for k, maps in enumerate(self._stages) if name in maps), None)
        if cfg.get("race_obstacles") is not None:
            on, per_km, key = cfg["race_obstacles"], cfg["race_obstacles_per_km"], ("race", cfg["race_spots"])
        elif stage is not None:
            on, per_km, key = cfg["train_obstacles"], cfg[f"stage{stage + 1}_obstacles"], self.round
        else:
            on, per_km, key = cfg["test_obstacles"], cfg["test_obstacles_per_km"], "test"
        return place_obstacles(self.track(name), per_km if on else 0, (name, key))

    # ------------------------------------------------------------ simulation
    def reset(self, n: int, map_name: str) -> np.ndarray:
        return self.reset_many(n, [map_name])

    def reset_many(self, n: int, maps: list[str]) -> np.ndarray:
        """n cars on each of the maps at once: car i drives maps[i // n]. Every track's
        points go into one long array, and each car indexes its own part of it, so one
        tick moves every car on every track with the same few numpy calls."""
        tracks = [self.track(m) for m in maps]
        self.maps_now, self.group, self.view = list(maps), n, 0
        sizes = np.array([len(t.center) for t in tracks])
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        self.C = np.vstack([t.center for t in tracks])
        self.L = np.vstack([t.left for t in tracks])
        self.R = np.vstack([t.right for t in tracks])
        self.CUM = np.concatenate([t.cum for t in tracks])
        self.SEGLEN = np.concatenate([t.seglen for t in tracks])
        self.CS = np.concatenate([t.corner_speed for t in tracks])
        g = np.repeat(np.arange(len(maps)), n)  # which track each car is on
        self.off, self.m = starts[g], sizes[g]
        # The walls the sensors test (a coarser copy if WALL_STRIDE > 1)
        self.WL = np.vstack([t.left[::WALL_STRIDE] for t in tracks])
        self.WR = np.vstack([t.right[::WALL_STRIDE] for t in tracks])
        wsizes = np.array([len(t.left[::WALL_STRIDE]) for t in tracks])
        self.woff, self.wm = np.concatenate([[0], np.cumsum(wsizes)[:-1]])[g], wsizes[g]
        self.length = np.array([t.length for t in tracks])[g]
        self.width_a = np.array([t.width for t in tracks])[g]
        # "race_laps" (not a setting) is how the sandbox picks laps for every track
        laps = np.array([self.config.get("race_laps") or self._laps.get(m, self.config["laps"]) for m in maps])
        self.laps_a = laps[g]  # this stage's laps on a training track, else the test laps
        self.limit_a = self.config["time_limit"] * self.laps_a * self.length / 1000 / DT  # ticks
        self.n = N = n * len(maps)
        self.pos = np.vstack([np.tile(t.center[0], (n, 1)) for t in tracks]).astype(float)
        self.heading = np.repeat([t.heading0 for t in tracks], n).astype(float)
        self.speed = np.zeros(N)  # forward speed
        self.slide = np.zeros(N)  # sideways speed, + = sliding left
        self.braking = np.zeros(N, dtype=bool)
        self.controls = np.zeros((N, 3))  # steer, throttle, brake as applied last tick
        self.seg = np.zeros(N, dtype=int)  # nearest centre segment, within the car's own track
        self.s = np.zeros(N)  # arc position on the loop
        self.progress = np.zeros(N)  # total distance along the track, can go past one lap
        # The sandbox can make cars solid to each other, and visible to each other's sensors. Like
        # every "race_..." entry these aren't settings: in training, cars are ghosts to one another.
        self.bump, self.see_cars = bool(self.config.get("race_collisions")), bool(self.config.get("race_see_cars"))
        if self.bump or self.see_cars:
            self._line_up(tracks, n)  # cars are solid: they can't all start on one spot
        self.start = self.progress.copy()
        self.mark = self.progress.copy()  # progress at the last checkpoint, for the stall rule
        self.last_gain = np.zeros(N, dtype=int)
        self.lap_ticks = np.full((N, int(laps.max())), -1)  # tick each lap was completed
        # Obstacles: every track's in one array, and for each car the rows on its own track (-1 = none)
        things = [self.obstacles(m) for m in maps]
        self.OB = np.vstack(things)
        first = np.cumsum([0] + [len(o) for o in things])
        self.ob_view = [slice(first[k], first[k + 1]) for k in range(len(maps))]
        rows = np.full((len(maps), max(len(o) for o in things)), -1)
        for k, o in enumerate(things):
            rows[k, :len(o)] = np.arange(first[k], first[k + 1])
        self.ob_rows = rows[g]
        self.done = np.zeros(N, dtype=bool)
        self.terminated = np.zeros(N, dtype=bool)
        self.finished = np.zeros(N, dtype=bool)
        self.t = 0
        self.timings: dict[str, float] = {}  # seconds spent in each part of step(), for profiling
        self.rays = np.zeros((N, len(self.angles)))
        self.rays[:] = self._sense(self.pos, self.heading, self.seg, np.arange(N))
        self.history = [self.pos.copy()]
        return self._obs()

    def _line_up(self, tracks: list[Track], n: int) -> None:
        """A staggered grid: car 0 on the start line, each next one a bit further back on the
        other side of the road. Everyone still finishes at the same line."""
        for k, tr in enumerate(tracks):
            side = min(2.2, tr.width / 2 - 2 * CAR_HALF) if n > 1 else 0.0
            for i in range(n):
                c, back = k * n + i, i * GRID_GAP
                j = int(np.searchsorted(tr.cum, tr.length - back, side="right") - 1) if back else 0
                across = (tr.left[j] - tr.right[j]) / tr.width
                ahead = tr.center[(j + 1) % len(tr.center)] - tr.center[j]
                self.pos[c] = tr.center[j] + across * side * (1 if i % 2 == 0 else -1)
                self.heading[c], self.seg[c], self.s[c] = np.arctan2(ahead[1], ahead[0]), j, tr.cum[j]
                self.progress[c] = tr.cum[j] - tr.length if back else 0.0

    # ------------------------------------------------------------ obstacles and other cars
    def _near(self, p: np.ndarray, who: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray]:
        """(row of p, obstacle) for every obstacle on a car's own track within reach of it."""
        if not len(self.OB):
            return np.empty(0, int), np.empty(0, int)
        k = self.ob_rows[who]
        S = self.OB[k]
        d = np.hypot(S[..., 0] - p[:, None, 0], S[..., 1] - p[:, None, 1])
        rows, cols = np.nonzero((k >= 0) & (d < reach + S[..., 3] + S[..., 4]))
        return rows, k[rows, cols]

    def _hits_obstacle(self, p: np.ndarray, heading: np.ndarray, who: np.ndarray) -> np.ndarray:
        hit = np.zeros(len(p), dtype=bool)
        rows, obs = self._near(p, who, BODY + CAR_HALF)
        if rows.size:
            nose = BODY * np.stack([np.cos(heading[rows]), np.sin(heading[rows])], axis=1)
            for end in (nose, -nose):
                hit[rows[_gap_shapes(p[rows] + end, self.OB[obs]) < CAR_HALF]] = True
        return hit

    def _bump(self, p: np.ndarray, heading: np.ndarray, vel: np.ndarray) -> None:
        """Cars that touch push each other apart and trade the speed they closed at (equal
        weights, a soft bounce). Changes p and vel in place. Only cars still racing."""
        nose = BODY * np.stack([np.cos(heading), np.sin(heading)], axis=1)
        for i in range(len(p)):
            for j in range(i + 1, len(p)):
                if np.hypot(*(p[i] - p[j])) > 2 * (BODY + CAR_HALF):
                    continue
                a = p[i] + np.array([nose[i], -nose[i]])
                b = p[j] + np.array([nose[j], -nose[j]])
                d = b[None] - a[:, None]  # each end of one car to each end of the other
                dist = np.hypot(d[..., 0], d[..., 1])
                k = np.unravel_index(dist.argmin(), dist.shape)
                if dist[k] >= 2 * CAR_HALF:
                    continue
                way = d[k] / dist[k] if dist[k] > 1e-6 else np.array([1.0, 0.0])  # from i to j
                push = way * (2 * CAR_HALF - dist[k]) / 2
                p[i] -= push
                p[j] += push
                closing = float((vel[i] - vel[j]) @ way)
                if closing > 0:
                    swap = way * closing * (1 + BOUNCE) / 2
                    vel[i] -= swap
                    vel[j] += swap

    @property
    def map(self) -> str:
        return self.maps_now[self.view] if getattr(self, "maps_now", None) else ""  # the track being watched

    @map.setter
    def map(self, _: str) -> None:
        pass  # set by reset_many() and watch()

    @property
    def tr(self) -> Track:
        return self.track(self.map)

    @property
    def laps(self) -> int:
        return int(self.config.get("race_laps") or self._laps.get(self.map, self.config["laps"]))

    def watch(self, k: int) -> None:
        """Which of the tracks being driven render_spec() and render_state() show."""
        self.view = max(0, min(int(k), len(self.maps_now) - 1))

    def _view(self) -> slice:
        return slice(self.view * self.group, (self.view + 1) * self.group)

    def _obs(self) -> np.ndarray:
        slide = np.clip(self.slide / SLIDE_SCALE, -1, 1)
        return np.concatenate([self.rays / self.range, (self.speed / MAX_SPEED)[:, None], slide[:, None],
                               self.controls], axis=1)

    def _locate(self, p: np.ndarray, seg0: np.ndarray, who: np.ndarray):
        """Nearest point on each car's own centre line, searched near its last segment."""
        m, off = self.m[who][:, None], self.off[who][:, None]
        local = (seg0[:, None] + np.arange(-3, 9)) % m
        a, b = self.C[local + off], self.C[(local + 1) % m + off]
        ab = b - a
        u = np.clip(((p[:, None] - a) * ab).sum(-1) / (ab * ab).sum(-1), 0, 1)
        d2 = ((p[:, None] - (a + u[..., None] * ab)) ** 2).sum(-1)
        j = d2.argmin(axis=1)
        rows = np.arange(len(p))
        seg = local[rows, j]
        g = seg + off[:, 0]
        return self.CUM[g] + u[rows, j] * self.SEGLEN[g], np.sqrt(d2[rows, j]), seg

    def _sense(self, p: np.ndarray, heading: np.ndarray, seg: np.ndarray, who: np.ndarray) -> np.ndarray:
        """Distance along each sensor ray to the first thing in its way, up to the sensor range:
        a wall, an obstacle, or (sandbox) another car. The reading doesn't say which."""
        out = self._sense_walls(p, heading, seg, who)
        t0 = time.perf_counter()
        rows, obs = self._near(p, who, self.range)
        shapes = self.OB[obs]
        if self.see_cars:
            cars = np.flatnonzero(~self.done)  # cars that are out or home are ghosts
            r, c = np.nonzero((who[:, None] != cars[None]) & (who[:, None] // self.group == cars[None] // self.group))
            c = cars[c]
            bodies = np.column_stack([self.pos[c], self.heading[c], np.full(len(c), BODY + CAR_HALF),
                                      np.full(len(c), CAR_HALF), np.zeros(len(c))])
            rows, shapes = np.concatenate([rows, r]), np.vstack([shapes, bodies])
        if rows.size:
            np.minimum.at(out, rows, _ray_shapes(p[rows], heading[rows, None] + self.angles, shapes))
        self.timings["sensors"] = self.timings.get("sensors", 0.0) + time.perf_counter() - t0
        return out

    def _sense_walls(self, p: np.ndarray, heading: np.ndarray, seg: np.ndarray, who: np.ndarray) -> np.ndarray:
        """Distance along each sensor ray to the first wall, up to the sensor range.

        Only walls a ray can reach are tested. A ray leaves the car's own road before
        anything else, at most one sensor range away; along a bend that wall can be up to
        about pi/2 times further along the track, so the window is 1.6 x the range each way."""
        t0 = time.perf_counter()
        k = int(1.6 * self.range / (SPACING * WALL_STRIDE)) + 2
        if _cast_rays is not None:
            out = _cast_rays(np.ascontiguousarray(p, dtype=np.float64), np.ascontiguousarray(heading, dtype=np.float64),
                             np.ascontiguousarray(seg, dtype=np.int64), self.wm[who].astype(np.int64),
                             self.woff[who].astype(np.int64), self.angles.astype(np.float64),
                             self.WL, self.WR, k, WALL_STRIDE, float(self.range))
            self.timings["sensors"] = self.timings.get("sensors", 0.0) + time.perf_counter() - t0
            return out
        m, off = self.wm[who][:, None], self.woff[who][:, None]
        local = (seg[:, None] // WALL_STRIDE + np.arange(-k, k + 1)) % m
        cand, nxt = local + off, (local + 1) % m + off
        a = np.concatenate([self.WL[cand], self.WR[cand]], axis=1)  # [n, S, 2]
        e = np.concatenate([self.WL[nxt], self.WR[nxt]], axis=1) - a
        ang = heading[:, None] + self.angles[None, :]
        d = np.stack([np.cos(ang), np.sin(ang)], axis=-1)  # [n, R, 2]
        ap = (a - p[:, None, :])[:, None]  # [n, 1, S, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = _cross(d[:, :, None], e[:, None])  # [n, R, S]
            t = _cross(ap, e[:, None]) / denom
            u = _cross(ap, d[:, :, None]) / denom
        hit = (np.abs(denom) > 1e-9) & (t >= 0) & (u >= 0) & (u <= 1)
        out = np.minimum(np.where(hit, t, np.inf).min(axis=-1), self.range)
        self.timings["sensors"] = self.timings.get("sensors", 0.0) + time.perf_counter() - t0
        return out

    def step(self, actions: np.ndarray) -> Step:
        a = np.clip(np.asarray(actions, dtype=float).reshape(self.n, 3), -1, 1)
        reward = np.zeros(self.n)
        parts = {k: np.zeros(self.n) for k in ("distance", "finish bonus", "lost: corner speed", "lost: steering")}  # pieces of the reward, reported on their own
        events: list[str | None] = [None] * self.n
        self.t += 1
        idx = np.flatnonzero(~self.done)
        if idx.size:
            # The outputs are targets; each control moves towards its target by at most
            # its top speed this tick, so nothing jumps from one extreme to the other.
            target = np.clip(a[idx], LOW, HIGH)
            now = self.controls[idx]
            applied = now + np.clip(target - now, -RATE_PER_TICK, RATE_PER_TICK)
            steer, throttle, brake = applied[:, 0], applied[:, 1], applied[:, 2]
            u, w, h = self.speed[idx], self.slide[idx], self.heading[idx]
            grip = GRIP + DOWNFORCE * u ** 2
            # Along the car: engine minus brakes, but never more than the tyres hold.
            # (Speed is floored at 0 below: brakes stop a car, they don't reverse it.)
            drive = throttle * np.minimum(ENGINE, POWER / np.maximum(u, 1.0)) - brake * BRAKE
            push = np.clip(drive, -grip, grip)
            u = np.maximum(u + (push - AERO_DRAG * u ** 2 - ROLLING) * DT, 0.0)
            side_grip = np.sqrt(np.maximum(grip ** 2 - push ** 2, 0.0))  # what's left for turning
            # Steering asks for a yaw rate; the nose can only swing so far past what grip allows
            # Speed-sensitive steering, like a real car: less lock the faster it goes
            lock = MAX_STEER / (1 + (u / STEER_FADE) ** 2)
            want = u * np.tan(steer * lock) / WHEELBASE
            most = YAW_SLACK * side_grip / np.maximum(u, 0.5)
            new_h = h + np.clip(want, -most, most) * DT
            # The velocity didn't turn with the nose: split it along the new heading
            vx = u * np.cos(h) - w * np.sin(h)
            vy = u * np.sin(h) + w * np.cos(h)
            u = vx * np.cos(new_h) + vy * np.sin(new_h)
            w = -vx * np.sin(new_h) + vy * np.cos(new_h)
            # Tyres cancel sideways velocity, up to their grip; what's left is a slide
            w = np.sign(w) * np.maximum(np.abs(w) - side_grip * DT, 0.0)
            u = np.maximum(u - SCRUB * np.abs(w) * DT, 0.0)
            vel = np.stack([u * np.cos(new_h) - w * np.sin(new_h), u * np.sin(new_h) + w * np.cos(new_h)], axis=1)
            p = self.pos[idx] + vel * DT
            if self.bump and len(idx) > 1:
                self._bump(p, new_h, vel)
                u = np.maximum(vel[:, 0] * np.cos(new_h) + vel[:, 1] * np.sin(new_h), 0.0)
                w = -vel[:, 0] * np.sin(new_h) + vel[:, 1] * np.cos(new_h)
            length = self.length[idx]
            s, lateral, seg = self._locate(p, self.seg[idx], idx)
            ds = (s - self.s[idx] + length / 2) % length - length / 2
            self.speed[idx], self.slide[idx], self.heading[idx] = u, w, new_h
            self.pos[idx], self.seg[idx], self.s[idx] = p, seg, s
            self.braking[idx] = brake > 0.05
            self.controls[idx] = applied
            self.progress[idx] += ds
            laps = self.laps_a[idx]
            lap = np.floor(self.progress[idx] / length).astype(int)  # laps completed
            for k in np.flatnonzero((lap >= 1) & (lap <= laps)):
                if self.lap_ticks[idx[k], lap[k] - 1] < 0:
                    self.lap_ticks[idx[k], lap[k] - 1] = self.t
            # Driving quality multiplies the ground covered: a clean driver earns it all, a
            # sloppy one part of it, and nobody earns less by driving forward than by stopping.
            cfg = self.config
            safe = cfg["corner_margin"] * self.CS[seg + self.off[idx]]
            lose_corner = cfg["quality_corner"] * np.maximum(u / safe - 1.0, 0.0)  # too fast for the bend
            lose_steer = cfg["quality_steer"] * np.abs(applied[:, 0] - now[:, 0]) / RATE_PER_TICK[0]  # wheel moving
            raw = lose_corner + lose_steer
            lost = np.minimum(raw, 1.0 - cfg["quality_min"])
            share = np.where(raw > 0, lost / np.maximum(raw, 1e-9), 0.0)
            gain = np.maximum(ds, 0.0) / length  # in laps; backing up isn't scaled
            reward[idx] = ds / length - gain * lost
            parts["distance"][idx] = ds / length
            parts["lost: corner speed"][idx] = -gain * lose_corner * share
            parts["lost: steering"][idx] = -gain * lose_steer * share
            gained = self.progress[idx] > self.mark[idx] + 1.0  # one more unit of new ground
            self.mark[idx[gained]] = self.progress[idx[gained]]
            self.last_gain[idx[gained]] = self.t

            limit = self.limit_a[idx]
            crash = lateral > self.width_a[idx] / 2 - CAR_HALF
            hit = self._hits_obstacle(p, new_h, idx)
            wrong_way = self.progress[idx] < self.start[idx] - 5
            stalled = (self.t - self.last_gain[idx]) > STALL_SECONDS / DT
            finished = self.progress[idx] >= laps * length
            timeout = self.t >= limit
            bonus = 1 - self.t / limit[finished]  # faster = bigger bonus
            reward[idx[finished]] += bonus
            parts["finish bonus"][idx[finished]] = bonus
            out = crash | hit | wrong_way | stalled | finished | timeout
            for k in np.flatnonzero(out):
                events[idx[k]] = ("finished" if finished[k] else "crash" if crash[k] else "hit an obstacle" if hit[k] else
                                  "wrong way" if wrong_way[k] else "stalled" if stalled[k] else "timeout")
            self.done[idx[out]] = True
            self.terminated[idx[out & ~timeout]] = True  # only the clock is a cut-off
            self.finished[idx[finished]] = True
            going = idx[~out]
            if going.size:
                self.rays[going] = self._sense(self.pos[going], self.heading[going], self.seg[going], going)
        if self.t % 2 == 0:
            self.history.append(self.pos.copy())
        return Step(self._obs(), reward, self.done.copy(), self.terminated.copy(), {"events": events, "parts": parts})

    def success(self) -> np.ndarray:
        return self.finished.copy()

    # ------------------------------------------------------------ drawing
    def render_spec(self) -> dict:
        tr = self.tr
        allpts = np.vstack([tr.left, tr.right])
        return {"type": "track", "map": self.map, "center": tr.center, "left": tr.left, "right": tr.right,
                "bounds": [*allpts.min(axis=0), *allpts.max(axis=0)], "width": tr.width,
                "start": [*tr.center[0], tr.heading0], "length": tr.length,
                "sensor_angles": self.angles, "sensor_range": self.range}

    # ------------------------------------------------------------ sharing a track
    @classmethod
    def shared_config(cls, base: dict, configs: list[dict]) -> dict:
        """Cars with different sensor layouts in one race: cast every angle any of them uses,
        as far as the longest-sighted one sees. Each car then reads only its own rays."""
        degs = sorted({d for c in configs for d in (c.get("sensor_angles") or SENSOR_ANGLES[c["sensors"]])})
        rng = max([c["sensor_range"] for c in configs], default=base["sensor_range"])
        if degs == list(SENSOR_ANGLES[base["sensors"]]) and rng == base["sensor_range"] or not configs:
            return base
        return {**base, "sensor_angles": degs, "sensor_range": rng}

    def _ray_subset(self, own: "RaceTrack") -> list[int] | None:
        if own.sensor_degs == self.sensor_degs and own.range == self.range:
            return None
        return [self.sensor_degs.index(d) for d in own.sensor_degs]

    def obs_view(self, own: "RaceTrack"):
        idx = self._ray_subset(own)
        if idx is None:
            return None
        k, rng = len(self.sensor_degs), own.range

        def view(obs: np.ndarray) -> np.ndarray:
            dist = obs[:, :k][:, idx] * self.range  # this world's rays, back in metres
            return np.concatenate([np.minimum(dist, rng) / rng, obs[:, k:]], axis=1)
        return view

    def render_state_as(self, focus: int, own: "RaceTrack") -> dict:
        state = self.render_state(focus)
        idx = self._ray_subset(own)
        if idx is not None:  # draw only the rays this car has, as far as it sees
            state["rays"] = np.minimum(np.asarray(state["rays"])[idx], own.range)
            state["sensor_angles"], state["sensor_range"] = own.angles, own.range
        return state

    def render_state(self, focus: int) -> dict:
        """The watched track's cars; focus is an index among them."""
        v = self._view()
        lt = self.lap_ticks[v][:, :self.laps]
        mine = lt[focus][lt[focus] >= 0]

        def lap_trail(i: int, cap: int) -> np.ndarray:
            """Car i's path on its current lap only (its last lap, once it has finished)."""
            done = np.sort(lt[i][lt[i] >= 0])  # ticks of the laps it has completed
            lap = min(len(done), self.laps - 1)  # the lap it's on (0-based); a finisher's last
            start = done[lap - 1] if lap > 0 else 0
            k = -(-int(start) // 2)  # history holds every 2nd tick
            path = np.array([h[v][i] for h in self.history[k:]] + [self.pos[v][i]])
            if len(path) > cap:
                path = path[np.linspace(0, len(path) - 1, cap).astype(int)]
            return np.round(path, 2)  # centimetres are plenty, and keep the frame small

        trail = lap_trail(focus, 600)
        extra = {}
        if v.stop - v.start <= 8:  # a small field (a sandbox race): every car's trail
            extra["trails"] = [lap_trail(i, 400).tolist() for i in range(v.stop - v.start)]
        return {**extra, "obstacles": np.round(self.OB[self.ob_view[self.view]], 2), "x": self.pos[v, 0], "y": self.pos[v, 1], "heading": self.heading[v],
                "speed": self.speed[v] / MAX_SPEED, "done": self.done[v], "finished": self.finished[v],
                "laps": self.progress[v] / self.length[v], "rays": self.rays[v][focus], "trail": trail,
                "slide": np.clip(np.abs(self.slide[v]) / SLIDE_SCALE, 0, 1), "braking": self.braking[v],
                "lap_times": np.diff(np.concatenate([[0], mine])) * DT,
                "total_laps": self.laps, "t": self.t * DT,
                "finish_t": np.where(self.finished[v], lt[:, -1] * DT, -1.0)}
