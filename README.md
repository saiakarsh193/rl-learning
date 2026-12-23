# RL Learning Lab

A visualization-first lab for learning machines. Train agents from scratch and watch
them in one simulation: a team of explorers in a maze, a whole population of cars on a
track, a crowd of bodies learning to walk, two teams learning to outplay each other. Click any agent to open its brain: its neural
network firing live, or its Q-table and the update it just made, with real numbers.

**Maze.** Q-learning fills in a table: how good every cell is, and the best way out of it.

![A maze coloured by how close each cell is to the exit, an arrow for the best move in each, and the explorer's path; on the right, the four Q-values it chose between](images/maze.jpg)

**Self-driving cars.** A tiny network turns distance sensors into steering, throttle and brake.
Here it drives a circuit it never trained on.

![A car in a hairpin with its sensor rays fanned out, and its policy network live on the right](images/car.jpg)

**Muscle walkers: human.** Fifty bodies learn to walk at once. The network only decides how hard
each muscle pulls; the chart shows every footfall and every muscle over the last few seconds.

![A crowd of walking figures in training, the leader drawn with bones and glowing muscles, with its gait chart below and its network on the right](images/walker-human.jpg)

**Muscle walkers: dog.** The same learner with four legs, on hills it has never walked on.

![A dog trotting downhill with its muscles lit up as they pull, its gait chart below and its network on the right](images/walker-dog.jpg)

**Tag.** Chasers and runners each learn from the other. Here today's chasers play runners from an
earlier round; dashed lines show who the selected chaser can see, and crosses mark the caught.

![An arena seen from above with crates and pillars: two orange chasers after three blue runners, two crosses where runners were caught, and the chasers' network on the right](images/tag.jpg)

The lab is organised into **projects** (scenarios: a maze, self-driving cars, muscle walkers, tag, ...). Each
is a self-contained folder with its world, the **models** that learn it, and a chapter that
explains it; shared code (the interfaces, the training loop, learners any scenario can
use, each with a chapter of its own) lives in `core`.

Each model can have any number of **runs**: start one, pause it, close it, open it again
tomorrow, or start another next to it with one setting changed. A run stops by itself when it is solved, hits a round limit, or stops improving. Then test it on
maps it has never seen, to tell a learned skill from a memorized map, and race saved
earlier generations against it to see the progress. Every run is timed (faster is
better): each map keeps its record finish. A project's **Sandbox** races saved models
from any of its runs on a fresh track, with a car you drive yourself (cars only, so far).

![The sandbox: two PPO and two Neuroevolution policies racing on a custom circuit](images/sandbox-race.jpg)

The **Chapters** tab opens on an overview, then has a chapter per project (what it does)
and per model (how the technique works, with examples), linked both ways.

The RL is a plain Python package (`rllab`, numpy, plus Numba to compile the cars' sensor
ray cast and the walkers' physics); `backend/` is a thin FastAPI wrapper so the React frontend can drive it, streamed
over a WebSocket. Numba is optional for the maze, tag and the cars (without it the cars' sensors
run in numpy, slower, on a slightly coarser copy of the walls), but the muscle walkers are
far too slow to train without it.

## Setup

Needs Python 3.10+ and Node 18+. Python runs from a virtual environment in `.venv`
inside the project; you set it up once per machine.

```powershell
# --- How this project's .venv was made ---
# Python isn't on the PATH on this machine, so Miniconda's Python created it.
# A venv stays linked to the Python that made it: if Miniconda is removed or
# upgraded, delete .venv and run these two lines again.
& "$env:USERPROFILE\miniconda3\python.exe" -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# --- Generic way: any machine with Python on the PATH ---
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
# macOS / Linux: python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt

# --- Frontend (once, and after pulling changes to it) ---
npm --prefix frontend install
npm --prefix frontend run build
```

### GPU (for bigger networks later, not needed yet)

The current models use a Q-table and tiny networks (203 weights for a car's policy),
all run as batched numpy multiplies; a GPU would only slow them down. When projects
with large networks arrive, install the CUDA build of PyTorch into the venv (this machine has
an NVIDIA RTX 4070 Ti SUPER). Get the exact command from https://pytorch.org/get-started/locally/
(Windows, Pip, a CUDA version); it looks like this, with the `cuXXX` part changing over time:

```powershell
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
```

The badge at the top right of the app shows what the server found: `CPU · numpy`,
`CPU · torch without CUDA`, or `GPU · <name>`.

## Run it

```powershell
.venv\Scripts\python.exe run.py
```

Then open http://127.0.0.1:8000. Stop the server with Ctrl+C: open projects are saved first.

### Working on the frontend

Run the server as above, and in a second terminal start Vite, which reloads the page as
you edit and forwards `/api` and `/ws` to the server:

```powershell
npm --prefix frontend run dev
```

Then open http://127.0.0.1:5173.

### Settings

Environment variables, set before starting (PowerShell: `$env:PORT="8080"`):

| Variable | Default | What |
|---|---|---|
| `HOST` | `127.0.0.1` | `0.0.0.0` makes it reachable from other devices on your network |
| `PORT` | `8000` | port to listen on |
| `RL_LAB_RELOAD` | off | `1` restarts the server when Python files change (open projects are saved first) |
| `RL_LAB_DATA` | `data/` | folder where projects keep their run data |

## Tests

```powershell
.venv\Scripts\python.exe -m pytest tests -q
npm --prefix frontend run typecheck
```

The tests check that every generated maze and track is completable, that Q-learning
memorizes its maze (and fails unseen ones), that neuroevolution learns to drive and
handles unseen tracks, that PPO's hand-written gradients match finite differences, the
run lifecycle (stop conditions, save, close, resume, evaluate, reset), saved generations,
code-defined models, the sandbox (including a keyboard car), that the walkers' bodies hold
together whatever their muscles do, that tag is played by its rules and self-play keeps
its old copies out of the learning, and the API and live stream.

## Where things live

```
run.py                        starts the server
rllab/                        the RL package (no web code)
  core/                       shared by every scenario
    base.py                   the contracts: World (many agents at once), Learner, Param,
                              scenario discovery
    project.py                a model's run: rounds, stop conditions, speed, saving,
                              resume, evaluation, saved generations
    sandbox.py                race saved models of a scenario, plus a keyboard car
    learners/                 learners any scenario can use, each with its chapter:
                              classic.py (Q-learning), evolution.py, ppo.py,
                              self_play.py, <learner>.md
    chapter.md                the overview chapter
  scenarios/<name>/           one folder per scenario (discovered automatically):
    __init__.py               SCENARIO: title, summary, its models, sandbox or not
    world.py                  its world
    chapter.md                its chapter
backend/server.py             the web wrapper: REST API + WebSocket stream, chapters
tests/test_lab.py
frontend/src/
  App.tsx                     the shell: tabs, layout
  core/                       api, model page, compare and sandbox pages, sidebar, charts, controls,
                              chapters, learners/ (brain panels)
  scenarios/<name>/view.tsx   how each scenario's world is drawn (registered in scenarios/index.ts)
data/<scenario>/<model>/<run>/  each run's data (not in git): project.json,
                              rounds.jsonl, checkpoint.npz, evals.json, snapshots/
                              e.g. data/self-driving-cars/ppo/run-2/
```

Models are defined in code: each scenario's `SCENARIO["models"]` lists them. Runs are
made in the UI: each model can have any number of runs (*New run* in the sidebar), each
with its own settings, history and saved generations, and each run records the code
version it was trained on. A run's folder is self-contained, so it can be copied to
another machine and resumed there.

To add a scenario, see the recipe at the end of
[rllab/core/chapter.md](rllab/core/chapter.md).

## What's in it so far

| Project | World | Models | What it shows |
|---|---|---|---|
| Maze | generated mazes (1 to train, 4 unseen) | Q-learning: explorers sharing one table | Q-values, values, visits, policy arrows, the TD update step by step; why a table can't generalize |
| Self-driving cars | generated tracks: a three-stage training plan from flowing loops to big F1-style circuits, some driven clockwise, 5 unseen circuits to test (2 normal, 3 big; hairpins, chicanes); optional obstacles in new random spots every round; cars with 16 distance sensors, tyre grip, downforce and sliding, separate throttle and brake | Neuroevolution: 50 networks per generation, bred. PPO: one shared actor-critic network, reinforcement learning. Plus a sandbox. | every car at once, sensor rays, the selected car's network live; lineage and breeding, or the action spread, critic and updates; races between models and against you |
| Muscle walkers | a 2D body of bones and muscles, a human (12 muscles) or a dog (16), on flat, hilly and bumpy ground, 4 unseen grounds to test; muscles that only pull, with a realistic length and speed response | PPO on the human and on the dog; Neuroevolution on the human | muscles lighting up as they pull, a gait chart (footfalls and every muscle over the last seconds), the selected walker's network live |
| Tag | chasers against runners in generated arenas of crates and pillars that block the way and the view (3 unseen arenas to test) | Self-play: one PPO network per side, learning from the same games, some of them against older copies | each side's network live, who sees whom, today against older versions; every version against every other in a table, and you as a chaser or a runner |

A random policy works in every world except tag as a baseline.
