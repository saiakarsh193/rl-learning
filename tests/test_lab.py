"""Tests: the worlds behave, the learners learn, projects survive a restart, the API works."""
from __future__ import annotations

import time
from collections import deque

import numpy as np
import pytest

from rllab.core import LEARNERS, WORLDS, load_plugins, resolve_params
from rllab.core.project import ProjectStore, run_policy

load_plugins()


def make(world: str, learner: str, world_cfg=None, learner_cfg=None, seed=0):
    w = WORLDS[world](resolve_params(WORLDS[world].params, world_cfg), seed)
    return w, LEARNERS[learner](w, resolve_params(LEARNERS[learner].params, learner_cfg), seed)


def train_rounds(w, lr, rounds: int):
    """Like a project: each round runs every training map, then the learner learns."""
    for _ in range(rounds):
        scores = np.zeros(lr.population)
        success = np.ones(lr.population, dtype=bool)
        for m in w.maps()["train"]:
            obs = w.reset(lr.population, m)
            done = np.zeros(lr.population, dtype=bool)
            while not done.all():
                a, _ = lr.act(obs, True, 0)
                st = w.step(a)
                lr.observe(obs, a, st, ~done, 0)
                scores += st.reward * ~done
                done, obs = st.done, st.obs
            success &= w.success()
        lr.end_round(scores, success)


def shortest_path(wall: np.ndarray, start, goal) -> int:
    q, seen = deque([(tuple(start), 0)]), {tuple(start)}
    while q:
        (r, c), d = q.popleft()
        if (r, c) == tuple(goal):
            return d
        for dr, dc in ((-1, 0), (0, 1), (1, 0), (0, -1)):
            nxt = (r + dr, c + dc)
            if not wall[nxt] and nxt not in seen:
                seen.add(nxt)
                q.append((nxt, d + 1))
    return -1


# ------------------------------------------------------------------ maze
def test_mazes_are_fixed_and_solvable():
    w, _ = make("maze", "random", {"size": 5, "train_mazes": 2, "test_mazes": 3})
    assert w.maps() == {"train": ["maze 1", "maze 2"], "test": ["maze 3", "maze 4", "maze 5"]}
    w2, _ = make("maze", "random", {"size": 5, "train_mazes": 2, "test_mazes": 3}, seed=99)
    for m in w.maps()["train"] + w.maps()["test"]:
        assert (w.walls(m) == w2.walls(m)).all()  # same name, same maze, whatever the seed
        assert shortest_path(w.walls(m), w.start, w.goal) > 0
    assert not (w.walls("maze 1") == w.walls("maze 2")).all()


def test_maze_rules():
    w, _ = make("maze", "random", {"size": 3, "max_steps": 20})
    w.reset(2, "maze 1")
    st = w.step(np.array([0, 3]))  # up and left from (1,1): both walls
    assert (w.pos == [1, 1]).all() and list(st.reward) == [-1, -1] and st.info["events"] == ["bump", "bump"]
    for _ in range(19):
        st = w.step(np.array([0, 0]))
    assert st.done.all() and not st.terminated.any() and st.info["events"] == ["timeout", "timeout"]
    st = w.step(np.array([1, 1]))
    assert (st.reward == 0).all()  # done agents get nothing


def test_q_learning_memorizes_its_maze():
    w, lr = make("maze", "q_learning", {"size": 6, "train_mazes": 1, "test_mazes": 3}, {"explorers": 4}, seed=1)
    train_rounds(w, lr, 120)
    ev, _ = make("maze", "random", dict(w.config))
    ok, score, steps = run_policy(lr, ev, "maze 1")
    assert ok and steps == shortest_path(ev.walls("maze 1"), ev.start, ev.goal)
    # Its table is indexed by cell number: useless in a maze it has never seen.
    assert sum(run_policy(lr, ev, m)[0] for m in w.maps()["test"]) <= 1


# ------------------------------------------------------------------ track
def wall_follower(obs: np.ndarray, sensor_range: float = 60.0) -> np.ndarray:
    """Steer toward the side with more room; brake when a wall is near ahead and it's fast.
    Outputs where it wants the controls; the car moves them there within its rate limits."""
    r = obs[:, :5]  # rays R90 R45 0 L45 L90, as a fraction of the sensor range
    steer = np.clip((r[:, 3] + r[:, 4] - r[:, 0] - r[:, 1]) * 2.0 * sensor_range / 30, -1, 1)
    ahead = r[:, 2] * sensor_range
    fast = obs[:, 5] > 0.45
    throttle = np.where(ahead > 18, 1.0, np.where(fast, 0.0, 0.4))
    brake = np.where((ahead <= 18) & fast, 0.6, 0.0)
    return np.stack([steer, throttle, brake], 1)


def test_every_track_is_drivable_from_sensors_alone():
    # Stage 1 trains on 3 loops; the unseen tests are circuits 1-5
    w, _ = make("track", "random", {})
    assert w.maps() == {"train": ["loop 1", "loop 2", "loop 3"],
                        "test": ["circuit 1", "circuit 2", "circuit 3 · size 1.6, corners 16, hairpins 0.5",
                                 "circuit 4 · size 1.6, corners 16, hairpins 0.5",
                                 "circuit 5 · size 1.6, corners 16, hairpins 0.5"]}
    for m in w.all_maps()["train"] + w.maps()["test"]:  # every stage's tracks
        obs = w.reset(1, m)
        while True:
            st = w.step(wall_follower(obs))
            obs = st.obs
            if st.done[0]:
                break
        assert st.info["events"][0] == "finished", m
        assert w.success()[0] and st.terminated[0]
        assert (w.lap_ticks[0] > 0).all() and w.lap_ticks[0, -1] == w.t  # last lap = the finish


def test_too_fast_into_a_corner_slides():
    w, _ = make("track", "random")
    worst = []
    for speed in (8.0, 30.0):
        w.reset(1, "loop 1")
        w.speed[:] = speed
        slide = 0.0
        for _ in range(15):  # full lock, coasting
            w.step(np.array([[1.0, 0.0, 0.0]]))
            slide = max(slide, abs(w.slide[0]))
        worst.append(slide)
    assert worst[0] < 0.05 < 1.0 < worst[1]  # slow: tyres hold; fast: it slides


def test_track_crash_and_stall():
    w, _ = make("track", "random")
    w.reset(2, "loop 1")
    for _ in range(400):
        st = w.step(np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))  # full lock into a wall / brake and sit
        if st.done.all():
            break
    assert w.done.all() and not w.success().any()
    assert w.progress[1] < 1  # never moved


def test_neuroevolution_learns_to_drive_and_generalizes():
    # Stage 1's loops to train, three other loops to test: quick. (Loops -> circuits is the
    # chapter's experiment.) Right after the first solve it can still be shaky on new bends, so give it 20.
    w, lr = make("track", "neuroevolution", {}, {"population": 50}, seed=1)
    unseen = ["loop 4", "loop 5", "loop 6"]
    ev, _ = make("track", "random", dict(w.config))
    for g in range(80):
        train_rounds(w, lr, 1)  # one generation: every car on every training track
        if g >= 19 and all(run_policy(lr, ev, m)[0] for m in w.maps()["train"]):
            break
    assert all(run_policy(lr, ev, m)[0] for m in w.maps()["train"])
    assert sum(run_policy(lr, ev, m)[0] for m in unseen) >= 2  # mostly carries over


def test_neuroevolution_elites_survive():
    w, lr = make("track", "neuroevolution", {}, {"population": 10, "elites": 2}, seed=3)
    before = lr.genomes.copy()
    scores = np.arange(10.0)
    lr.end_round(scores, np.zeros(10, dtype=bool))
    assert (lr.genomes[0] == before[9]).all() and (lr.genomes[1] == before[8]).all()
    assert lr.champion_id == 10 and lr.tags()["elite"].sum() == 2


# ------------------------------------------------------------------ projects
def test_project_lifecycle(tmp_path):
    store = ProjectStore(tmp_path)
    p = store.create("Maze test", "maze", "q_learning", {"size": 4, "test_mazes": 2},
                     {"explorers": 2}, {"max_rounds": 0, "when_solved": True}, seed=3, speed=0)
    p.play()
    deadline = time.time() + 30
    while not p.finished and time.time() < deadline:
        time.sleep(0.05)
    assert p.finished and "training map" in p.stop_reason
    assert p.check["solved"] == p.check["of"] == 1 and p.check["total_time"] > 0
    assert (p.folder / "checkpoint.npz").exists() and p.folder.parent.parent == tmp_path
    done = [r for r in p.records if r["success"] > 0]
    assert done and all(r["times"]["maze 1"] > 0 for r in done)
    assert p.best_times["maze 1"]["time"] == min(r["times"]["maze 1"] for r in done)

    result = p.evaluate()
    by_split = {r["map"]: r["split"] for r in result["results"]}
    assert by_split == {"maze 1": "train", "maze 2": "test", "maze 3": "test"}
    assert result["train_success"] == 1.0 and result["train_time"] == result["results"][0]["time"] > 0

    p.set_mode("run", "maze 2")
    assert not p.running  # a test waits for Play
    p.step(3)
    time.sleep(0.3)
    assert p.snapshot()["map"] == "maze 2" and p.snapshot()["n"] == 1
    p.play()  # replaying the best policy is not training: the stop stays
    time.sleep(0.2)
    assert p.status() == "running" and p.finished and p.stop["when_solved"] is True
    p.set_mode("train")  # back to the stopped run
    assert p.status() == "finished"

    rounds, q = p.round, p.learner.Q.copy()
    store.close(p.id)
    assert store.list()[0]["status"] == "finished"
    p2 = store.resume(p.id)
    assert p2.round == rounds and (p2.learner.Q == q).all() and p2.finished and len(p2.evals) == 1
    assert len(p2.records) == rounds and p2.best_times == p.best_times

    p2.play()  # continuing past "solved" turns that condition off
    time.sleep(0.3)
    assert not p2.finished and p2.stop["when_solved"] is False
    p2.pause()
    p2.reset()
    assert p2.round == 0 and not p2.records and not p2.evals
    store.delete(p.id)
    assert not p.folder.exists() and store.list() == []


def test_checkpoint_that_no_longer_fits_is_refused(tmp_path):
    """No silent start-over: a checkpoint from a different network shape won't load."""
    store = ProjectStore(tmp_path)
    p = store.create("Cars", "track", "neuroevolution", {"time_limit": 10}, {"population": 6}, seed=1, speed=0)
    p.step(3)
    store.close(p.id)
    ckpt = p.folder / "checkpoint.npz"
    data = dict(np.load(ckpt))
    data["genomes"] = data["genomes"][:, :-3]  # as if the code had changed its network size
    np.savez(ckpt, **data)
    with pytest.raises(ValueError):
        store.resume(p.id)
    store.shutdown()


def test_snapshots_bring_back_earlier_rounds(tmp_path):
    store = ProjectStore(tmp_path)
    p = store.create("Maze", "maze", "q_learning", {"size": 4}, {"explorers": 2},
                     {"max_rounds": 6, "when_solved": False}, seed=2, speed=0, snapshot_every=2)
    p.play()
    deadline = time.time() + 30
    while not p.finished and time.time() < deadline:
        time.sleep(0.02)
    assert [s["round"] for s in p.snapshots] == [1, 2, 4, 6]
    assert all((p.folder / s["file"]).exists() for s in p.snapshots)
    q1 = p._policy(1).Q.copy()
    assert not np.array_equal(q1, p.learner.Q)  # an earlier, less trained table

    p.set_mode("run", "maze 1", ["latest", 2, 1])  # two snapshots race the latest
    assert p.run_policies == [1, 2, "latest"] and p.n == 3
    p.step(3)
    time.sleep(0.2)
    snap = p.snapshot()
    assert snap["run_labels"] == ["episode 1", "episode 2", "latest (episode 6)"] and len(snap["done"]) == 3
    with pytest.raises(ValueError):
        p.set_mode("run", "maze 1", [3])  # not saved

    ev = p.evaluate(2)
    assert ev["policy"] == 2 and ev["at_round"] == 2

    store.close(p.id)
    p2 = store.resume(p.id)
    assert [s["round"] for s in p2.snapshots] == [1, 2, 4, 6] and np.array_equal(p2._policy(1).Q, q1)
    p2.reset()
    assert p2.snapshots == [] and not (p2.folder / "snapshots").exists()
    store.shutdown()


def test_runs_of_a_model(tmp_path):
    """A model can have many runs: each its own folder, name and settings; rename and delete work."""
    store = ProjectStore(tmp_path)
    assert store.list() == []  # nothing is created until asked
    a = store.new_run("self-driving-cars", "ppo")
    assert a.id == "self-driving-cars.ppo.run-1" and a.name == "Run 1" and a.model_name == "PPO"
    assert (tmp_path / "self-driving-cars" / "ppo" / "run-1" / "project.json").exists()
    a.update_config(world={"laps": 3})
    b = store.new_run("self-driving-cars", "ppo", "Three laps", copy_from=a.id)
    assert b.id.endswith("run-2") and b.name == "Three laps" and b.world_config["laps"] == 3
    c = store.new_run("self-driving-cars", "ppo")
    assert c.world_config["laps"] == 2  # the model's own defaults
    with pytest.raises(ValueError):
        store.new_run("self-driving-cars", "neuroevolution", copy_from=a.id)  # another model's settings
    with pytest.raises(KeyError):
        store.new_run("self-driving-cars", "nope")
    store.rename(a.id, "Baseline")
    store.close(a.id)
    assert next(m for m in store.list() if m["id"] == a.id)["name"] == "Baseline"
    store.delete(c.id)
    assert {m["id"] for m in store.list()} == {a.id, b.id}
    assert a.outdated() == []
    store.shutdown()


def test_settings_are_saved_and_defaults_come_from_code(tmp_path):
    store = ProjectStore(tmp_path)
    p = store.new_run("self-driving-cars", "neuroevolution")
    d = p.defaults()
    assert d["world"]["sensors"] == "16" and d["world"]["train_obstacles"] is False and d["world"]["stage1_rounds"] == 10
    assert d["learner"]["population"] == 50 and d["stop"]["patience"] == 0
    assert d["run"]["snapshot_every"] == 10
    p.update_config(world={"laps": 3}, learner={"hidden": 4}, stop={"patience": 7}, run={"snapshot_every": 5})
    store.close(p.id)
    p = store.resume(p.id)  # every change survives a reopen
    assert p.world_config["laps"] == 3 and p.learner_config["hidden"] == 4
    assert p.stop["patience"] == 7 and p.run_params["snapshot_every"] == 5
    assert p.info()["defaults"]["world"]["laps"] == 2  # defaults stay what the code says
    store.shutdown()


def test_round_limit(tmp_path):
    store = ProjectStore(tmp_path)
    p = store.create("Random", "maze", "random", {"size": 3, "max_steps": 20}, {"agents": 2},
                     {"max_rounds": 5, "when_solved": False}, seed=1, speed=0)
    p.play()
    for _ in range(200):
        if p.finished:
            break
        time.sleep(0.02)
    assert p.finished and p.round == 5 and "limit" in p.stop_reason
    store.shutdown()


def test_learner_world_mismatch(tmp_path):
    with pytest.raises(ValueError):
        ProjectStore(tmp_path).create("x", "maze", "neuroevolution")


# ------------------------------------------------------------------ server
def test_api_and_stream(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend import server

    monkeypatch.setattr(server, "store", ProjectStore(tmp_path))
    c = TestClient(server.app)
    cat = c.get("/api/catalog").json()
    assert {w["key"] for w in cat["worlds"]} == {"maze", "track", "walker", "tag"}
    assert set(next(l for l in cat["learners"] if l["key"] == "neuroevolution")["worlds"]) == {"track", "walker"}
    assert [sc["key"] for sc in cat["scenarios"]] == ["maze", "self-driving-cars", "muscle-walkers", "tag"] and cat["run_params"]
    assert c.post("/api/runs", json={"scenario": "self-driving-cars", "model": "nope"}).status_code == 404

    pid = c.post("/api/runs", json={"scenario": "self-driving-cars", "model": "neuroevolution"}).json()["id"]
    assert pid == "self-driving-cars.neuroevolution.run-1"
    info = c.post(f"/api/projects/{pid}/open").json()
    assert info["scenario"] == "self-driving-cars" and info["run"]["snapshot_every"] == 10
    assert [m.split(" · ")[0] for m in info["maps"]["test"]] == [f"circuit {i}" for i in range(1, 6)]
    assert len(info["obs_labels"]) == 21 and info["obs_labels"][-5:] == ["speed", "slide", "steer", "throttle", "brake"]
    assert info["action_labels"] == ["steer", "throttle", "brake"]
    assert c.post(f"/api/projects/{pid}/control", json={"action": "step", "n": 5}).status_code == 200
    assert c.post(f"/api/projects/{pid}/control", json={"action": "mode", "mode": "run", "map": "nope"}).status_code == 400
    r = c.post(f"/api/projects/{pid}/config", json={"learner": {"hidden": 4, "mutation_size": 0.2},
                                                    "stop": {"patience": 50}}).json()
    assert r["pending_reset"] == ["hidden"]

    with c.websocket_connect("/ws") as ws:
        ws.send_json({"type": "watch", "id": pid})
        for _ in range(5):
            msg = ws.receive_json()
            if msg["watched"]:
                break
        w = msg["watched"]
        assert w["info"]["id"] == pid and w["spec"]["type"] == "track"
        assert w["snap"]["brain"]["kind"] == "network" and len(w["snap"]["world"]["x"]) == 50
        assert w["info"]["world_desc"]["time_unit"] == "s" and "best_times" in w["snap"]
        assert msg["open"][0]["id"] == pid

    ev = c.post(f"/api/projects/{pid}/evaluate").json()
    assert len(ev["results"]) == 8 and ev["results"][0]["spec"]["type"] == "track"
    assert c.post(f"/api/projects/{pid}/close").status_code == 200
    assert c.post(f"/api/projects/{pid}/open").json()["id"] == pid
    assert c.post(f"/api/projects/{pid}/control", json={"action": "mode", "mode": "run", "map": "loop 1",
                                                        "policies": [5]}).status_code == 400  # no such snapshot
    assert c.post(f"/api/projects/{pid}/evaluate?policy=5").status_code == 400

    chapters = c.get("/api/chapters").json()
    kinds = {k: [ch["slug"] for ch in chapters if ch["kind"] == k] for k in ("overview", "scenario", "model")}
    assert kinds == {"overview": ["lab"], "scenario": ["maze", "self-driving-cars", "muscle-walkers", "tag"],
                     "model": ["q-learning", "neuroevolution", "ppo", "self-play"]}
    ppo = c.get("/api/chapters/ppo").json()  # a model chapter links the models that use it
    assert {p["id"] for p in ppo["projects"]} == {"self-driving-cars.ppo", "muscle-walkers.ppo", "muscle-walkers.ppo-dog"} and "clip" in ppo["body"]
    racing = c.get("/api/chapters/self-driving-cars").json()
    assert racing["projects"][0]["id"] == "self-driving-cars.neuroevolution" and "neural network" in racing["body"]
    assert c.get("/api/chapters/nope").status_code == 404
    assert c.get("/api/chapters/tag/images/senses.svg").status_code == 200
    assert c.get("/api/chapters/self-play/images/self-play-games.svg").status_code == 200

    # A game: you can watch it, take a side, and send it your arrow keys
    pid = c.post("/api/runs", json={"scenario": "tag", "model": "self-play"}).json()["id"]
    assert c.post(f"/api/projects/{pid}/control", json={"action": "mode", "mode": "run", "map": "arena 21",
                                                        "policies": ["latest", "latest"], "human": 0}).status_code == 200
    with c.websocket_connect("/ws") as ws:
        ws.send_json({"type": "watch", "id": pid})
        ws.send_json({"type": "drive", "steer": -1, "throttle": 0, "brake": 0})
        for _ in range(8):
            w = ws.receive_json()["watched"] or {}
        assert w["snap"]["human"] == 0 and w["snap"]["brain"]["kind"] == "self-play" and w["snap"]["best_score"] is None
        assert server.store.open[pid]._keys == (1.0, 0.0)


# ================================================================ PPO
def test_ppo_gradients_match_finite_differences():
    w, lr = make("track", "ppo", {}, {"agents": 4, "entropy": 0.01}, seed=3)
    rng = np.random.default_rng(0)
    for k in lr.p:  # off the init, so every path is live
        lr.p[k] = lr.p[k] + rng.normal(0, 0.3, lr.p[k].shape)
    B = 30
    obs = rng.random((B, lr.n_in))
    _, mu = lr.actor(obs)
    act = mu + rng.normal(0, 0.5, mu.shape)
    logp_old = lr._logp(act, mu) + rng.normal(0, 0.15, B)  # ratios around 1, some past the clip
    adv, ret = rng.normal(size=B), rng.normal(size=B)
    _, g, _ = lr.grads(obs, act, logp_old, adv, ret)
    for k, P in lr.p.items():
        num = np.zeros_like(P)
        for i in np.ndindex(P.shape):
            old = P[i]
            P[i] = old + 1e-6
            hi = lr.grads(obs, act, logp_old, adv, ret)[0]
            P[i] = old - 1e-6
            lo = lr.grads(obs, act, logp_old, adv, ret)[0]
            P[i] = old
            num[i] = (hi - lo) / 2e-6
        assert np.abs(num - g[k]).max() <= 1e-5 * (np.abs(num).max() + 1e-9), k


def test_ppo_learns_and_saves():
    """A few rounds: it updates, holds decisions, and its checkpoint round-trips."""
    w, lr = make("track", "ppo", {"time_limit": 15},
                 {"agents": 8, "rollout": 16}, seed=2)
    std0 = np.exp(lr.p["log_std"]).copy()
    a1, _ = lr.act(w.reset(8, w.maps()["train"][0]), True, 0)
    train_rounds(w, lr, 3)
    assert lr.updates >= 2 and lr.history[-1]["samples"] > 0
    assert not np.allclose(np.exp(lr.p["log_std"]), std0)  # the spread is learned
    w2, lr2 = make("track", "ppo", {}, {"agents": 8, "rollout": 16}, seed=9)
    lr2.load_state_dict({k: np.array(v) for k, v in lr.state_dict().items()})
    obs = w.reset(8, w.maps()["train"][0])
    assert np.allclose(lr.act(obs, False, 0)[0], lr2.act(obs, False, 0)[0])  # same policy
    held = lr.act(obs, True, 0)[0]  # a decision is held for decide_every ticks
    st = w.step(held)
    lr.observe(obs, held, st, np.ones(8, bool), 0)
    assert np.array_equal(lr.act(st.obs, True, 0)[0], held)


# ================================================================ sandbox
def test_obstacles_move_every_round_and_are_seen_and_hit():
    w, _ = make("track", "random", {"sensors": "16", "train_obstacles": True, "test_obstacles": True, "stage1_obstacles": 6})
    m = w.maps()["train"][0]
    w.set_round(0)
    first = w.obstacles(m)
    assert len(first) > 0 and np.array_equal(first, w.obstacles(m))  # same round, same spots
    test = w.obstacles("circuit 1")
    w.set_round(1)
    assert not np.array_equal(first, w.obstacles(m))  # a new round moves them...
    assert np.array_equal(test, w.obstacles("circuit 1"))  # ...but not on the unseen tracks
    w.config["train_obstacles"] = False
    assert len(w.obstacles(m)) == 0
    for barrel in (1, 0):  # one placed 20 m ahead: read by the sensor, then driven into
        w.reset(1, m)
        h = w.heading[0]
        at = w.pos[0] + 20 * np.array([np.cos(h), np.sin(h)])
        w.OB, w.ob_rows, w.ob_view = np.array([[*at, h, 1, 1, barrel]]), np.array([[0]]), [slice(0, 1)]
        seen = w._sense(w.pos, w.heading, w.seg, np.arange(1))[0]
        assert abs(seen[w.sensor_degs.index(0)] - 19) < 1e-6
        for _ in range(200):
            st = w.step(np.array([[0.0, 0.5, 0.0]]))
            if st.done[0]:
                break
        assert st.info["events"][0] == "hit an obstacle" and not w.success()[0]


def test_a_tracks_width_works_like_the_runs_width_setting():
    w, _ = make("track", "random")
    narrow, _ = make("track", "random", {"width": 7})
    a, b = w.track("circuit 1 · width 7"), narrow.track("circuit 1")
    assert a.width == b.width == 7 and np.array_equal(a.center, b.center)
    assert w.track("circuit 1").width == 10
    w.reset(1, "circuit 1 · width 7")
    assert w.width_a[0] == 7 and w.render_spec()["width"] == 7
    assert w.track("circuit 1 · width 7, clockwise").width == 7


def test_cars_can_collide_and_see_each_other():
    w, _ = make("track", "random", {"sensors": "16"})
    go = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    for solid in (True, False):
        w.config.update(race_collisions=solid, race_see_cars=solid)
        w.reset(2, "circuit 1")
        assert (w.progress[1] < w.progress[0]) == solid  # a grid only if cars are solid
        w.pos[1] = w.pos[0] - 8 * np.array([np.cos(w.heading[0]), np.sin(w.heading[0])])
        w.heading[1] = w.heading[0]
        ahead = w._sense(w.pos, w.heading, w.seg, np.arange(2))[1, w.sensor_degs.index(0)]
        assert (ahead < 8) == solid
        for _ in range(45):
            w.step(go)
        assert (w.speed[0] > 1) == solid  # the parked car got shunted, or driven through


def test_sandbox_races_saved_models_and_a_person(tmp_path):
    from rllab.core.sandbox import Sandbox
    store = ProjectStore(tmp_path)
    p = store.new_run("self-driving-cars", "neuroevolution")
    evo = p.id
    ppo = store.new_run("self-driving-cars", "ppo").id
    p.update_config(learner={"population": 6})
    p.reset()
    p.step(5)
    store.shutdown()
    sb = Sandbox("self-driving-cars", store)
    try:
        opts = {o["run"]: o for o in sb.options()}
        assert set(opts) == {evo, ppo} and opts[evo]["policies"][0]["policy"] == "latest"
        sb.setup(race={"laps": 1, "obstacles": 1, "collisions": 1, "see_cars": 1})
        assert sb.snapshot()["race"]["laps"] == 1
        with pytest.raises(ValueError):
            sb.setup(race={"laps": 99})
        sb.setup("circuit 777", [{"run": evo, "policy": "latest"}, {"run": ppo, "policy": "latest"}], human=True)
        assert [e["run"] for e in sb.entrants] == [evo, ppo, "you"] and sb.n == 3
        sb.drive(1, 1, 0)  # full left, full throttle
        with sb.lock:
            for _ in range(10):
                sb._tick()
        assert sb.world.speed[2] > 0 and 0 < sb.human_now[0] <= 1  # it moved; the wheel eased round
        snap = sb.snapshot()
        assert snap["labels"][2] == "You" and snap["map"] == "circuit 777"
        with pytest.raises(ValueError):
            sb.setup(entrants=[{"run": evo, "policy": 12345}])
        with pytest.raises(ValueError):
            sb.setup(entrants=[{"run": ppo, "policy": "latest"}] * 9)
    finally:
        sb.close()


def test_sandbox_api_and_keyboard_over_the_stream(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend import server

    monkeypatch.setattr(server, "store", ProjectStore(tmp_path))
    monkeypatch.setattr(server, "sandboxes", {})
    with TestClient(server.app) as c:
        assert c.get("/api/sandbox/maze").status_code == 404  # the maze has no sandbox
        run = c.post("/api/runs", json={"scenario": "self-driving-cars", "model": "ppo"}).json()["id"]
        info = c.get("/api/sandbox/self-driving-cars").json()
        assert [o["run"] for o in info["options"]] == [run]
        r = c.post("/api/sandbox/self-driving-cars/setup",
                   json={"map": "loop 1", "entrants": [{"run": run, "policy": "latest"}], "human": True})
        assert r.status_code == 200
        assert c.post("/api/sandbox/self-driving-cars/setup", json={"entrants": [{"run": "nope", "policy": "latest"}]}).status_code == 400
        with c.websocket_connect("/ws") as ws:
            ws.send_json({"type": "watch", "id": "sandbox:self-driving-cars"})
            ws.send_json({"type": "drive", "steer": -1, "throttle": 1, "brake": 0})
            for _ in range(20):
                msg = ws.receive_json()
                if msg["watched"] and "info" in msg["watched"]:
                    break
            snap = msg["watched"]["snap"]
            assert snap["labels"] == ["PPO · Run 1 · latest", "You"] and msg["watched"]["spec"]["map"] == "loop 1"
            sb = server.sandboxes["self-driving-cars"]
            for _ in range(50):
                if sb.human_target[1] == 1:
                    break
                ws.receive_json()
            assert list(sb.human_target) == [-1, 1, 0]


def test_training_plan_stages():
    """Three stages in a fixed order; rounds, tracks and laps per stage are settings; 0 rounds skips one."""
    w, _ = make("track", "random", {"stage2_rounds": 0, "stage2_tracks": 4, "stage3_tracks": 2, "stage3_laps": 3, "stage3_clockwise": 1})
    w.set_round(0)  # every second track runs clockwise
    assert w.stage == 0 and w.maps()["train"] == ["loop 1", "loop 2 · clockwise", "loop 3"] and w.more_maps_coming
    w.set_round(10)  # stage 2 skipped: straight to the big circuits, numbered after stage 2's
    assert w.stage == 2 and not w.more_maps_coming
    assert w.maps()["train"] == ["circuit 10 · size 1.6, corners 16, hairpins 0.5",
                                 "circuit 11 · size 1.6, corners 16, hairpins 0.5, clockwise"]
    w.reset(1, w.maps()["train"][0])
    assert w.laps == 3  # the stage's laps on its own tracks
    w.reset(1, "circuit 1")
    assert w.laps == w.config["laps"]  # unseen tracks keep the test laps
    plan = w.plan()  # what project.json records: every stage's tracks in full
    assert [s["stage"] for s in plan["stages"]] == [1, 2, 3] and plan["stages"][1]["rounds"] == 0
    assert len(plan["stages"][1]["tracks"]) == 4
    t = plan["stages"][2]["tracks"][0]
    assert (t["style"], t["seed"], t["size"], t["corners"]) == ("circuit", 10, 1.6, 16) and t["length"] > 0
    assert plan["stages"][2]["tracks"][1]["clockwise"] is True  # the direction is saved with the run
    # A clockwise track is the same track mirrored: same length, the other way round
    a, b = w.track("circuit 6"), w.track("circuit 6 · clockwise")
    assert abs(a.length - b.length) < 1e-6 and np.allclose(b.center[:, 0], -a.center[:, 0])


# ---------------------------------------------------------------- muscle walkers
@pytest.mark.parametrize("body", ["human", "dog"])
def test_walker_body_holds_together(body):
    """Whatever the muscles do, bones keep their length and nothing sinks into the ground or flies off."""
    w = WORLDS["walker"](resolve_params(WORLDS["walker"].params, {"body": body}), 0)
    obs = w.reset_many(8, w.maps()["train"])
    assert obs.shape[1] == len(w.obs_labels) == sum(n for _, n in w.obs_groups)
    rng, total, parts = np.random.default_rng(0), np.zeros(len(obs)), np.zeros(len(obs))
    for _ in range(90):
        st = w.step(rng.uniform(-1, 1, (len(obs), w.action_space.shape[0])))
        total += st.reward
        parts += sum(st.info["parts"].values())
        d = w.X[:, w.body.bones[:, 1]] - w.X[:, w.body.bones[:, 0]]
        assert np.abs(np.hypot(d[..., 0], d[..., 1]) - w.body.length).max() < 0.005
        assert np.isfinite(st.obs).all() and np.abs(w.V).max() < 30
    assert (w.X[..., 1] - w._heights(w.X[..., 0]) > -0.02).all()
    assert np.allclose(total, parts)  # the score breakdown adds up


def test_walker_grounds_run_independently():
    """All grounds at once gives the same result as one after another; and a limp body falls."""
    w = WORLDS["walker"](resolve_params(WORLDS["walker"].params, None), 0)
    maps, m = w.maps()["train"], w.action_space.shape[0]
    acts = np.random.default_rng(1).uniform(-1, 1, (40, 4, m))
    w.reset_many(4, maps)
    for a in acts:
        w.step(np.tile(a, (len(maps), 1)))
    together = w.X.copy()
    for k, name in enumerate(maps):
        w.reset(4, name)
        for a in acts:
            w.step(a)
        assert np.allclose(together[4 * k:4 * k + 4], w.X)
    w.reset(1, "flat")
    while not w.done[0]:
        w.step(np.full((1, m), -1.0))
    assert w.out[0] == "fell" and not w.success()[0]


# ---------------------------------------------------------------- tag and self-play
def _tag(**config):
    return WORLDS["tag"](resolve_params(WORLDS["tag"].params, config), 0)


def test_tag_is_played_by_its_rules():
    """Nobody ends up inside anything, touching is catching, and the points add up."""
    w = _tag()
    obs = w.reset_many(w.P, w.maps()["train"])
    assert obs.shape[1] == len(w.obs_labels) == sum(n for _, n in w.obs_groups)
    rng, total, done = np.random.default_rng(0), np.zeros(len(obs)), np.zeros(len(obs), bool)
    side = np.tile(w.player_sides(), w.G)
    while not done.all():
        st = w.step(rng.uniform(-0.3, 1, (len(obs), 2)))
        assert np.isfinite(st.obs).all() and np.abs(st.obs).max() <= 1.5 and not st.reward[done].any()
        total, done = total + st.reward, st.done
        for x, y, r in [(*p[:2], p[2]) for p in w.pillars[0]]:
            assert np.hypot(w.pos[0, :, 0] - x, w.pos[0, :, 1] - y).min() > r
    assert np.isclose(total[side == 0].sum(), w.caught.sum())  # one point per catch, however it's shared
    assert (total[side == 1] <= 1 + 1e-9).all() and np.allclose(w.outcome(), w.caught[:, w.C:].mean(1))

    w.reset(w.P, "arena 1")
    w.pos[0, w.C] = w.pos[0, 0]  # a runner right on top of a chaser
    st = w.step(np.zeros((w.P, 2)))
    assert st.info["events"][w.C] == "caught" and st.terminated[w.C] and w.tags[0, 0] == 1


def test_self_play_copies_dont_learn():
    """In a game against the past, only the side facing the old copy collects experience."""
    w = _tag(chasers=1, runners=2, train_arenas=4)
    L = LEARNERS["self_play"]
    lr = L(w, resolve_params(L.params, {"past_share": 1.0, "rollout": 1000}), 0)

    def play(ticks):
        obs, done = w.reset_many(w.P, w.maps()["train"]), np.zeros(4 * w.P, bool)
        for _ in range(ticks):
            a, _ = lr.act(obs, True, 0)
            st = w.step(a)
            lr.observe(obs, a, st, ~done, 0)
            obs, done = st.obs, st.done

    play(4)
    assert lr.matches == [None] * 4  # no copies yet: today against today
    lr.end_round(None, None)
    assert [c["round"] for c in lr.pool] == [1]
    play(8)
    assert sorted(m[0] for m in lr.matches) == [0, 0, 1, 1]  # the sides take turns
    for k, ppo in enumerate(lr.ppo):
        learned = ppo.buf[-1]["active"].reshape(4, -1)
        assert [bool(g.any()) for g in learned] == [m[0] != k for m in lr.matches]
    again = L(w, dict(lr.config), 1)
    again.load_state_dict({k: np.asarray(v) for k, v in lr.state_dict().items()})
    obs = w.reset(w.P, "arena 2")
    for k in (0, 1):
        assert np.allclose(again.act_side(k, obs), lr.act_side(k, obs))


def test_tag_run_versions_and_a_person(tmp_path):
    store = ProjectStore(tmp_path)
    p = store.new_run("tag", "self-play")
    p.update_config(world={"time_limit": 5, "train_arenas": 2}, run={"snapshot_every": 1})
    p.reset()
    p.set_speed(0)
    p.play()
    end = time.time() + 30
    while p.round < 2 and time.time() < end:
        time.sleep(0.05)
    p.pause()
    assert p.round >= 2 and p.best_score == -np.inf and p.records[0]["mean"] == p.records[0]["best"]
    p.set_mode("run", "arena 21", [1, "latest"], human=1)
    assert p.run_policies == [1, "latest"] and p.n == p.world.P
    p.set_keys(1, 0)
    p.step(30)
    end = time.time() + 10
    while p.t < 30 and time.time() < end:
        time.sleep(0.05)
    me = p.snapshot()["focus"]
    assert me == p.world.C and abs(p.world.ang[0, me]) < 0.2  # the person's runner turned right, and is followed
    ev = p.evaluate()
    n = len(ev["versions"])
    assert np.shape(ev["table"]) == (n, n) and 0 <= np.min(ev["table"]) <= np.max(ev["table"]) <= 1
    store.shutdown()
