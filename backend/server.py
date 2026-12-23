"""The web wrapper around rllab: HTTP + WebSocket, so the browser can drive it.

All the learning lives in the rllab package; this file only exposes it.

REST  /api/...   projects (control, open/close, evaluate, settings), the
                 catalog of scenarios/worlds/learners, chapters
WS    /ws        live frames of the project the browser is watching, plus a
                 one-line status of every other open project

Projects aren't created here: each scenario defines its projects in code, and
the store creates missing ones in data/ when the server starts.

The browser opens /ws once, says which project it is watching
({"type": "watch", "id": ...}) and draws whatever arrives; it never polls.
"""
from __future__ import annotations

import asyncio
import json
import re
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rllab.core import SCENARIOS, catalog, load_plugins
from rllab.core.base import device_info
from rllab.core.project import ROOT, RUN_PARAMS, STOP_PARAMS, ProjectStore
from rllab.core.sandbox import Sandbox

store = ProjectStore()
sandboxes: dict[str, Sandbox] = {}  # one per scenario that has one, made on first visit


def _sandbox(scenario: str) -> Sandbox:
    if scenario not in sandboxes:
        try:
            sandboxes[scenario] = Sandbox(scenario, store)
        except KeyError:
            raise HTTPException(404, f"{scenario} has no sandbox") from None
    return sandboxes[scenario]


# ================================================================ chapters
# rllab/core/chapter.md is the overview ("lab"); each scenario has its own
# rllab/scenarios/<key>/chapter.md (slug = the scenario key), and each learner its
# model chapter, rllab/core/learners/<learner key>.md (slug: _ becomes -). Front matter:
#   ---
#   title: Racing
#   summary: One line for the chapter list.
#   ---
# A chapter links to a model with [text](project:<scenario>.<model>).
def _chapter_files() -> dict[str, tuple[Path, dict]]:
    load_plugins()
    files = {"lab": (ROOT / "rllab" / "core" / "chapter.md",
                     {"kind": "overview", "order": 0, "scenario": None, "projects": []})}
    for key, sc in SCENARIOS.items():
        files[key] = (sc["dir"] / "chapter.md", {
            "kind": "scenario", "order": sc.get("order", 999), "scenario": key,
            "projects": [{"id": f"{key}.{m['key']}", "name": m["name"], "subtitle": m.get("subtitle", "")}
                         for m in sc.get("models", [])],
        })
    # Model chapters sit next to their learner: rllab/core/learners/<learner key>.md
    for path in sorted((ROOT / "rllab" / "core" / "learners").glob("*.md")):
        learner = path.stem
        files[learner.replace("_", "-")] = (path, {
            "kind": "model", "order": 999, "scenario": None,
            "projects": [{"id": f"{key}.{m['key']}", "name": f"{sc['title']} · {m['name']}", "subtitle": m.get("subtitle", "")}
                         for key, sc in SCENARIOS.items() for m in sc.get("models", []) if m["learner"] == learner],
        })
    return {k: v for k, v in files.items() if v[0].is_file()}


def _read_chapter(slug: str, path: Path, extra: dict) -> dict:
    text = path.read_text(encoding="utf-8")
    # path: where the file sits in the repo, so the app can follow the docs' relative links
    meta: dict[str, Any] = {"slug": slug, "title": slug, "summary": "", **extra,
                            "path": path.resolve().relative_to(ROOT.resolve()).as_posix()}
    body = text
    if text.startswith("---"):
        _, front, body = text.split("---", 2)
        for line in front.strip().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
    meta["order"] = float(meta["order"])
    meta["body"] = body.lstrip()
    return meta


# ================================================================ app
@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    for sb in sandboxes.values():
        sb.close()
    store.shutdown()  # saves every open project


app = FastAPI(title="RL Lab", lifespan=lifespan)


class Control(BaseModel):
    action: Literal["play", "pause", "step", "speed", "mode", "focus", "watch", "reset"]
    n: int = 1
    watch: int = 0  # training with all maps at once: which map to show
    speed: float | None = None
    mode: Literal["train", "run"] | None = None
    map: str | None = None
    policies: list[int | str] | None = None  # run mode: "latest" and/or snapshot rounds
    play: bool = False  # run mode: start at once instead of waiting for Play
    focus: int | None = None  # None / -1 = follow the leader
    human: int | None = None  # testing a game: the side a person plays for


class NewRun(BaseModel):
    scenario: str
    model: str
    name: str = ""
    copy_from: str | None = None  # a run of the same model whose settings to start from


class Rename(BaseModel):
    name: str


class ConfigUpdate(BaseModel):
    world: dict[str, Any] | None = None
    learner: dict[str, Any] | None = None
    stop: dict[str, Any] | None = None
    run: dict[str, Any] | None = None


def _open(pid: str):
    try:
        return store.get(pid)
    except KeyError:
        raise HTTPException(404, f"project {pid} is not open") from None


@app.get("/api/catalog")
def get_catalog():
    return {**catalog(), "stop_params": [p.to_dict() for p in STOP_PARAMS],
            "run_params": [p.to_dict() for p in RUN_PARAMS], "device": device_info()}


@app.get("/api/projects")
def list_projects():
    return store.list()


@app.post("/api/projects/{pid}/control")
def control(pid: str, c: Control):
    p = _open(pid)
    try:
        if c.action == "play":
            p.play()
        elif c.action == "pause":
            p.pause()
        elif c.action == "step":
            p.step(c.n)
        elif c.action == "speed" and c.speed is not None:
            p.set_speed(c.speed)
        elif c.action == "mode" and c.mode:
            p.set_mode(c.mode, c.map, c.policies, c.play, c.human)
        elif c.action == "focus":
            p.set_focus(c.focus)
        elif c.action == "watch":
            p.set_watch(c.watch)
        elif c.action == "reset":
            p.reset()
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    store.bump()  # status changes show in the project list
    return {"status": p.status()}


@app.post("/api/projects/{pid}/config")
def update_config(pid: str, body: ConfigUpdate):
    try:
        pending = _open(pid).update_config(body.world, body.learner, body.stop, body.run)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    return {"pending_reset": pending}


@app.post("/api/projects/{pid}/open")
def open_project(pid: str):
    try:
        return store.resume(pid).info()
    except KeyError:
        raise HTTPException(404, f"no project {pid}") from None
    except (ValueError, OSError) as e:
        raise HTTPException(400, f"can't open {pid}: {e}") from None


@app.post("/api/runs")
def new_run(body: NewRun):
    """A new run of a declared model, opened and paused."""
    try:
        return store.new_run(body.scenario, body.model, body.name, body.copy_from).info()
    except KeyError as e:
        raise HTTPException(404, f"no model or run {e}") from None
    except ValueError as e:
        raise HTTPException(400, str(e)) from None


@app.get("/api/runs/{pid}/history")
def run_history(pid: str):
    """A run's finished rounds, open or not: what Compare runs draws."""
    try:
        return store.history(pid)
    except KeyError:
        raise HTTPException(404, f"no run {pid}") from None


@app.post("/api/projects/{pid}/rename")
def rename_run(pid: str, body: Rename):
    try:
        store.rename(pid, body.name)
    except KeyError:
        raise HTTPException(404, f"no run {pid}") from None
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    return {"ok": True}


@app.post("/api/projects/{pid}/save")
def save_project(pid: str):
    _open(pid).save()
    return {"ok": True}


@app.post("/api/projects/{pid}/close")
def close_project(pid: str):
    try:
        store.close(pid)
    except KeyError:
        raise HTTPException(404, f"project {pid} is not open") from None
    return {"ok": True}


@app.delete("/api/projects/{pid}")
def delete_project(pid: str):
    try:
        store.delete(pid)
    except KeyError:
        raise HTTPException(404, f"no project {pid}") from None
    return {"ok": True}


@app.post("/api/projects/{pid}/evaluate")
async def evaluate(pid: str, policy: str = "latest"):
    """policy: "latest", or the round of a saved snapshot."""
    try:
        result = await asyncio.to_thread(_open(pid).evaluate, policy)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    store.bump()  # the project list shows the latest evaluation
    return result


@app.get("/api/projects/{pid}/evals")
def evals(pid: str):
    return _open(pid).evals


@app.get("/api/chapters")
def chapters():
    cs = sorted((_read_chapter(k, p, x) for k, (p, x) in _chapter_files().items()), key=lambda c: c["order"])
    return [{k: v for k, v in c.items() if k != "body"} for c in cs]


@app.get("/api/chapters/{slug}")
def chapter(slug: str):
    files = _chapter_files()
    if slug not in files:
        raise HTTPException(404, f"no chapter {slug}")
    return _read_chapter(slug, *files[slug])


@app.get("/api/chapters/{slug}/images/{name}")
def chapter_image(slug: str, name: str):
    """Pictures a chapter shows: images/<name> next to its chapter file."""
    files = _chapter_files()
    if slug not in files or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*\.(svg|png|jpg|gif)", name):
        raise HTTPException(404, "no such image")
    path = files[slug][0].parent / "images" / name
    if not path.is_file():
        raise HTTPException(404, "no such image")
    return FileResponse(path)


# ================================================================ sandbox
class SandboxSetup(BaseModel):
    map: str | None = None
    entrants: list[dict[str, Any]] | None = None  # [{run, policy: "latest" | round}]
    human: bool | None = None
    race: dict[str, int] | None = None  # options to change (see RACE_OPTIONS)


class SandboxControl(BaseModel):
    action: Literal["play", "pause", "restart", "speed", "focus"]
    speed: float | None = None
    focus: int | None = None


@app.get("/api/sandbox/{scenario}")
def sandbox_info(scenario: str):
    return _sandbox(scenario).info()


@app.post("/api/sandbox/{scenario}/setup")
async def sandbox_setup(scenario: str, body: SandboxSetup):
    sb = _sandbox(scenario)
    try:
        await asyncio.to_thread(sb.setup, body.map, body.entrants, body.human, body.race)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    return sb.info()


@app.post("/api/sandbox/{scenario}/control")
def sandbox_control(scenario: str, c: SandboxControl):
    sb = _sandbox(scenario)
    try:
        if c.action == "play":
            sb.play()
        elif c.action == "pause":
            sb.pause()
        elif c.action == "restart":
            sb.restart()
        elif c.action == "speed" and c.speed is not None:
            sb.set_speed(c.speed)
        elif c.action == "focus":
            sb.set_focus(c.focus)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    return {"running": sb.running}


# ================================================================ live stream
class Viewer:
    """One browser tab: which project it watches and what it has been sent."""

    def __init__(self):
        self.watch: str | None = None
        self.generation: int | None = None
        self.spec_version: int | None = None
        self.cursor = 0
        self.info_version = None

    def tick(self) -> str:
        out: dict[str, Any] = {"type": "tick", "library": store.version,
                               "open": [p.brief() for p in list(store.open.values())], "watched": None}
        if self.watch and self.watch.startswith("sandbox:"):
            sb = sandboxes.get(self.watch.split(":", 1)[1])
            p = sb
        else:
            p = store.open.get(self.watch) if self.watch else None
        if p is not None:
            try:
                snap = p.snapshot()
            except Exception:  # one bad frame shouldn't cut the whole page off: log it, send the rest
                traceback.print_exc()
                return json.dumps(out, separators=(",", ":"))
            entry: dict[str, Any] = {"snap": snap}
            if snap["generation"] != self.generation:
                entry["info"] = p.info()  # first sight, or the project was reset
                entry["reset"] = True
                self.generation, self.spec_version, self.cursor = snap["generation"], None, 0
                self.info_version = snap.get("info_version")
            elif snap.get("info_version") != self.info_version:
                entry["info"] = p.info()  # e.g. a curriculum added training maps
                self.info_version = snap.get("info_version")
            if snap["spec_version"] != self.spec_version:
                entry["spec"] = p.spec()  # the map changed
                self.spec_version = snap["spec_version"]
            records = p.records_since(self.cursor) if hasattr(p, "records_since") else []
            self.cursor += len(records)
            entry["records"] = records
            out["watched"] = entry
        return json.dumps(out, separators=(",", ":"))


@app.websocket("/ws")
async def stream(ws: WebSocket):
    await ws.accept()
    viewer = Viewer()
    fps = 25.0

    async def receive():
        nonlocal fps
        while True:
            msg = await ws.receive_json()
            if msg.get("type") == "watch":
                viewer.__init__()
                viewer.watch = msg.get("id")
            elif msg.get("type") == "drive" and viewer.watch and viewer.watch.startswith("sandbox:"):
                sb = sandboxes.get(viewer.watch.split(":", 1)[1])
                if sb is not None:  # a person driving: steer, throttle, brake
                    sb.drive(float(msg.get("steer", 0)), float(msg.get("throttle", 0)), float(msg.get("brake", 0)))
            elif msg.get("type") == "drive" and (p := store.open.get(viewer.watch or "")) is not None:
                # a person playing a game: the arrow keys held, as x and y
                p.set_keys(-float(msg.get("steer", 0)), float(msg.get("throttle", 0)) - float(msg.get("brake", 0)))
            elif msg.get("type") == "fps":
                fps = min(60.0, max(1.0, float(msg.get("value", 25))))

    receiver = asyncio.create_task(receive())
    try:
        while not receiver.done():
            await ws.send_text(await asyncio.to_thread(viewer.tick))
            await asyncio.sleep(1.0 / fps)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        receiver.cancel()


# ================================================================ frontend
# After `npm run build` the built app is served from here, so one process
# serves everything. During development Vite serves it instead (port 5173).
DIST = ROOT / "frontend" / "dist"


class Frontend(StaticFiles):
    """The built files. Assets have a content hash in their name and can be
    cached for good; the page itself must be rechecked, or a browser keeps
    loading the previous build's assets after a rebuild."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        if not path.startswith("assets"):
            response.headers["Cache-Control"] = "no-cache"
        return response


if DIST.is_dir():
    app.mount("/", Frontend(directory=DIST, html=True), name="frontend")
