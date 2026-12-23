---
title: The lab
summary: Start here. Projects, their models and sandbox, how training and testing work, how the chapters fit together, and how the code is laid out.
---

# The lab

This is a workbench for watching machines learn. Every project puts learners in a
world, shows **all of their agents at once** in one simulation, and opens up the brain of
whichever agent you click.

## Projects and models

The lab is organised into **projects** (scenarios): a maze, self-driving cars,
muscle walkers and tag. A project is one task in one world. Under it, in the
left column, are its **models**: different learners attacking the same task, each with its
own training run, settings, history and saved snapshots. Self-driving cars has two,
Neuroevolution and PPO; the maze has one, Q-learning; muscle walkers has three; tag has
one, which is two networks playing each other.

A project can also have a **Sandbox**, listed after its models: pick saved policies from
any of its models, put them on one track, and race them against each other, and against
yourself at the keyboard. Nothing learns there.

## The chapters

There are two kinds, linked both ways:

- **Project chapters** explain one scenario: what the agents see and do, how they're
  scored, what each model does with that, and what the results show.
  [Maze](../scenarios/maze/chapter.md), [Self-driving cars](../scenarios/self_driving_cars/chapter.md),
  [Muscle walkers](../scenarios/muscle_walkers/chapter.md), [Tag](../scenarios/tag/chapter.md).
- **Model chapters** explain one technique on its own, with worked examples, wherever
  it's used. [Q-learning](learners/q_learning.md) first (the basics of RL), then
  [Neuroevolution](learners/neuroevolution.md), [PPO](learners/ppo.md), and
  [Self-play](learners/self_play.md), which is PPO on both sides of a game.

Read a project chapter for the story, and follow its links into a model chapter for how
the technique really works. This chapter is the common ground they all stand on.

## Runs

A scenario declares its **models** in code (Neuroevolution, PPO...). A **run** is one
training of one model: its own settings, learning curve, saved generations and tests.
A model can have any number of runs, so you can keep a good run and try a variation
next to it. The sidebar lists each scenario's runs, newest first, each labelled with
its model. *New run* starts one, from the model's settings in code or copied from
another run of the same model, untrained and paused. The pencil next to a run's name
renames it, and the bin deletes it and everything it saved.

A run remembers the **version** of the world and the learner it was trained on. When
the code changes how the same settings behave (the physics, the scoring, what an
input means, the network's shape), that version goes up, and older runs are marked
*trained on older code*. They still open, test and race, but their numbers came from
older behaviour: reset the run, or start a new one, to train on today's code. Changes
that only add a setting, or a new option for one, don't need a new version: each run
keeps its own settings.

**Compare runs**, below a scenario's runs once there are two, puts up to eight of them on
one chart: average score, best score or the share of runs finished, against rounds,
training time or steps. Under it are where each run ended up and **the settings that
differ** between them. That list is the point of the page: if two runs differ in one
setting, a gap between their curves can be put down to it (or to chance: two runs with
the same settings differ too). If they differ in three, it can't be put down to any one.
Time is worth a look as well as rounds, since a round of one model can cost much more
than a round of another.

## A run's two modes

Each run has two modes, switched at the top of its page.

**Train** is the whole population learning on the training maps.

| | |
|---|---|
| **Start / Pause / Step** | Training runs in the background, even while you look at another model. *Step* advances one tick. |
| **Speed** | A multiple of real time: 1× is how fast it would really happen, *max* is as fast as the CPU goes. |
| **Selected agent** | Click any agent in the world to open its brain. By default it follows the current leader. |

**Test** pauses training and lets the best policy drive on any map you pick, with
exploration and learning off. This shows what it has *actually* learned.

| | |
|---|---|
| **Maps** | *Training maps* it has practised on, and *unseen maps* it has never seen. |
| **Race lineup** | *latest* is the policy as it is today. Add saved earlier generations from the dropdown (★ marks the best so far), then *Start race*: one agent each, so you can watch generation 1, 50 and the latest race side by side. |
| **Evaluate** | Runs one policy (the selected agent's) once on every map and shows where it succeeds, how fast, and the path it took. |

**Games are tested differently.** In [tag](../scenarios/tag/chapter.md) there's no finish to reach, only an opponent. So
Test picks a saved version for each side, lets you play one of them with the arrow keys, and can play every version
against every other.

**Settings** (the drawer on the right) hold the knobs, the stop conditions, how often to
save a generation, and *Reset*. Knobs marked *applies on reset* change the shape of
things (population size, network size) and wait for a reset.

**Save** writes it to disk now. Open models also save every 15 seconds and whenever
they pause, so stopping the server never loses more than a few seconds.

### Rounds

Training happens in **rounds**. In a round every agent drives every training map once,
and its score is its total. Most worlds do this one map after another: all agents start
together on the first map, and when every one of them is out (finished, crashed, or out
of time) they all move on to the next. A world that can, like the cars', drives **all the
maps at once** instead, with one copy of every agent on each (see *Optimisations* below);
you watch one map at a time and can switch. Either way, only then does the learner learn
from the round. So what it keeps has to be good on
*every* training map, not just the last one it happened to see.

The learner decides what a round means:

- **Q-learning** (an *episode*): its explorers share one table and update it after
  every single step.
- **Neuroevolution** (a *generation*): every agent is a different network, and the whole
  population is replaced by its children at the end of the round.
- **PPO** (a *round*): every agent drives with the same network, which learns every
  so many decisions while they drive; the round is just everyone driving every map once.

### Saved generations

Every *N* rounds (*Settings → Saved generations*, plus always after the first round) the
model keeps a full copy of its learner in `snapshots/`. They never change afterwards,
so Test mode can bring any of them back. Racing an early generation against today's is
the quickest way to *see* what training bought: the early one wobbles into the first wall,
today's one brakes for the hairpin.

### Faster is better

Succeeding isn't everything: every round also records **how long** each successful agent
took (seconds for cars, steps for maze explorers), and the fastest finish ever on each
map is its **record**. The progress card charts the fastest finish on each map, and Test
mode shows the time of every run. Worlds can reward speed directly: a car's score has a
bonus for finishing fast, so among finishers the quicker ones rank higher.

### When does training stop?

Whichever of these comes first (all are set in *Settings*):

- **Solved:** its best policy, without exploring, completes every training map. This is
  checked every few rounds (*Check the best policy every*, under Run in Settings), when
  some agent finished something.
- **Limit:** a maximum number of rounds.
- **Patience:** no new best score in this many rounds, so it has stopped improving. When
  the score rewards speed, that includes "stopped getting faster".

None set means it trains until you pause it. After a stop, *Keep training* switches off
the condition that fired and carries on.

### Learned it, or memorized it?

Every world has **training maps** and **unseen maps**. The agent never sees the unseen
maps while it trains. A high score on training maps alone could be memorization.
Completing unseen maps means it learned a skill that carries over. This one question
runs through every scenario:

- The [maze](../scenarios/maze/chapter.md) learns a table of *cell numbers*. It solves its maze and fails
  every other one, because a cell number means nothing in a different maze.
- The [cars](../scenarios/self_driving_cars/chapter.md) learn from *wall distances*, which look the same on every
  track. They can carry what they learned to tracks they've never seen, but only as far as
  their training tracks prepared them.
- The [walkers](../scenarios/muscle_walkers/chapter.md) learn from *how their own body feels*: joint angles, balance, feet on
  the ground. None of that depends on where they are, so it works on ground they've never walked on.
- The [tag players](../scenarios/tag/chapter.md) learn from *where the others are, seen from where they stand*. That carries over
  to new arenas, but there's a second kind of unseen: an opponent that plays differently from any they've met.

## Optimisations

The simulation is plain Python and numpy on the CPU. That suits it: the networks are tiny,
and the work is thousands of small steps, not a few huge ones. A GPU only pays off for big
batches of big matrix maths, so it wouldn't help here. What matters is how many numpy calls
a round makes, and how much each call has to chew through.

**See where the time goes first.** Every round records how many seconds of calculating went
into each part of it, and the progress card draws it in the chart *Where the time goes*:

| Part | What it is |
|---|---|
| deciding | the learner picking every agent's actions (its networks' forward pass) |
| world: sensors | the cars' rays, measuring the distance to the nearest wall |
| world: the rest | the rest of the world's step: physics, finding each car on the track, scoring |
| learning | learning from each tick (PPO's updates happen here) |
| end of round | learning from the whole round (Neuroevolution's breeding) |
| best-policy check | driving every training map once more with no randomness |
| other | bookkeeping between those |

The sum is about what a round takes at **Max** speed. At slower speeds a round also waits
on purpose, so it looks like the cars drive at real speed.

**What's been done, and why it helps:**

- **Every map at once.** A round used to drive its maps one after another: all the cars on
  the first map, then all on the second, and so on. Each tick is dozens of numpy calls, and
  each call costs about the same whether it moves 50 cars or 250. So instead, every map's
  points go into one long array, each car looks up its own part of it, and one tick moves
  every car on every map. The same driving takes a fraction of the calls. For the learner
  it's the same round: each agent still drives each map once and is scored on its total.
- **Only the walls a ray can reach.** A sensor ray is tested against wall pieces to find
  the nearest hit. Rather than every wall, a car tests only the pieces near it along the
  track: a ray leaves the car's own road before it can meet anything else, so nothing
  further along can be hit first.
- **Compile the sensors with Numba.** numpy tests every ray against every wall piece in
  its window at once, which means building big temporary arrays (cars × rays × walls) every
  tick. The same test written as a plain loop, one car, one ray, one wall piece at a time,
  is slow in Python but fast once [Numba](https://numba.pydata.org/) compiles it to machine
  code: no temporary arrays, and each test stops as soon as it fails. The maths is
  identical, so the readings are exactly the same. See `_cast_rays` in
  [world.py](../scenarios/self_driving_cars/world.py).
- **A fallback without Numba.** Numba is optional. Without it the sensors run in numpy on a
  coarser copy of the walls (`WALL_STRIDE = 2`, every second point left out): half the
  tests, at a small price. A reading is then off by about 3 cm on average, and up to about
  half a metre when a ray grazes a wall at a shallow angle.
- **Check the best policy less often.** That check drives every training map again, so it
  costs about as much as another map. The cars run it every 5 rounds (and on the last),
  driving all its maps at once too; other models still check every round. It only feeds
  the "best policy" figure and the *solved* stop, which the cars don't use.

**What's left, if it's ever needed:** the sensors are still the biggest part. Ideas, from
easy to involved: testing each ray only against the walls on its side of the car; walking
each ray outwards along the walls and stopping at the first hit, instead of testing the
whole window; running cars on several CPU cores at once (Numba's `prange`); or a grid that
says which wall pieces lie in which square of the map. Use the chart to check that a change
actually pays before keeping it.

## The code

The RL code is a Python package with no web code in it. The backend is a thin wrapper
that lets the browser talk to it, and the frontend mirrors the package's layout.

```
rllab/                        the RL package
  core/                       shared by every scenario
    base.py                   World and Learner interfaces, parameters, scenario discovery
    project.py                a model's run: training loop, rounds, stop conditions,
                              evaluation, snapshots, saving
    sandbox.py                racing saved models of one scenario, and a person
    learners/                 learners any scenario can use, each with its chapter:
                              classic.py (random, Q-learning), evolution.py, ppo.py, self_play.py,
                              q_learning.md, neuroevolution.md, ppo.md, self_play.md
    chapter.md                this chapter
  scenarios/
    maze/                     __init__.py (SCENARIO: its models), world.py, chapter.md
    self_driving_cars/        __init__.py, world.py, chapter.md
    muscle_walkers/           __init__.py, world.py, chapter.md
    tag/                      __init__.py, world.py, chapter.md
backend/server.py             FastAPI: REST for actions, a WebSocket for live frames
frontend/src/
  core/                       app shell, model page, compare and sandbox pages, charts, controls,
                              chapters, learners/ (brain panels: qtable, network + PPO, selfplay)
  scenarios/<name>/view.tsx   how each scenario's world is drawn
data/<scenario>/<model>/<run>/  each run's data (see below)
```

### Run data

Code and data live apart. Everything a run produces is in one folder,
`data/<scenario>/<model>/<run>/`, for example `data/self-driving-cars/ppo/run-2/`:

```
project.json      name, model, code versions, configs, stop conditions, counters, snapshots
rounds.jsonl      one line per round: the learning curve
checkpoint.npz    the learner as it is now (Q-table, population of networks...)
evals.json        evaluations and their results
snapshots/        the learner every N rounds: round-000010.npz, ...
```

Copy the folder to another machine and the run resumes there, as long as the code there
knows its model. The sandbox only reads these folders.

### A world

A world holds **many agents at once**: row *i* of every array belongs to agent *i*.

```python
@register_world
class MyWorld(World):
    key = "my_world"
    def maps(self):            return {"train": [...], "test": [...]}
    def reset(self, n, map):   ...  # n agents at the start of that map -> observations [n, ...]
    def step(self, actions):   ...  # -> Step(obs, reward, done, terminated, info)
    def success(self):         ...  # which agents completed the map
    def render_spec(self):     ...  # the map's geometry, sent once per map
    def render_state(self, focus): ...  # this frame: every agent's position, etc.
```

An agent that is done stays done (reward 0) until the next `reset`.

A world that can run **several maps at once** sets `batch_maps = True` and adds
`reset_many(n, maps)` (n agents on each map: agent *i* drives `maps[i // n]`) and
`watch(k)` (which map `render_spec` and `render_state` show). A training round then drives
all its maps in one go, and the learner gets one row per agent per map: row *i* is agent
`i % population`.

A **curriculum** (training maps that change as training goes on) is one optional method,
`set_round(round)`, called before every training round: it updates `maps()["train"]`, and
sets `more_maps_coming` while maps are still to be added, so "solved" waits for them.
The cars use it for their three-stage plan, from loops to big circuits. A world with a curriculum can
also describe it with `plan()`, written to `project.json` for the record, and `all_maps()` lists every
stage's maps so a person can pick any of them in Test mode and the sandbox.

### A learner

```python
@register_learner
class MyLearner(Learner):
    key = "my_learner"
    viz = "my_brain"                 # which brain panel draws it
    def act(self, obs, explore, focus):   ...  # actions for every agent (explore=False: best policy)
    def observe(self, obs, actions, step, active, focus): ...  # learn from one tick
    def end_round(self, scores, success): ...  # learn from a whole round
    def inspect(self, focus, obs, explore): ...  # its internals, for the brain panel
    def state_dict(self): ...        # everything learned, for checkpoints and snapshots
```

It sets `self.population`, which is how many agents it wants in the world.

### A new scenario

1. A folder `rllab/scenarios/<name>/` with `world.py` (the world) and `__init__.py`,
   which imports it and declares `SCENARIO = {"title", "summary", "order", "models": [...]}`,
   plus `"sandbox": True` if its models should race each other. Each model names a world,
   a learner, their configs and stop conditions. Each one gets runs from
   *New run* in the sidebar. A learner the scenario needs goes in `core/learners/`, with
   a `<name>.md` chapter next to it (front matter `kind: model`, `learner: <key>`).
2. `frontend/src/scenarios/<name>/view.tsx` to draw the world, registered in
   `scenarios/index.ts`. Until then, a raw JSON view stands in.
3. `chapter.md` next to its code, explaining the scenario and linking to its models'
   chapters. Docs are plain Markdown that read the same on GitHub as in the app, so links
   are ordinary relative paths: `[PPO](../../core/learners/ppo.md)` opens another doc, and
   adding `?project=<scenario>.<model>` to a link (`[PPO](../../core/learners/ppo.md?project=self-driving-cars.ppo)`)
   makes it open that model's run in the app; elsewhere it simply opens the model's doc.
   Pictures go in `images/` next to the doc.
