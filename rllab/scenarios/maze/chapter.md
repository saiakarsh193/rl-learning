---
title: Maze
summary: Four explorers share one Q-table and learn the way out of a maze, then fail every maze they've never seen. Why they fail is the lesson.
---

# Maze

**The project:** four explorers drop into a maze and wander until one stumbles on the
exit. They share one table of guesses and correct it after every step. Within a few
dozen episodes the table "knows" the shortest path. Then it faces four mazes it has never
seen, and fails every one. Why it fails is the most useful lesson here.

The model is [Q-learning](../../core/learners/q_learning.md); its chapter explains the technique. This
one is about the maze and what to watch.

## The world

- **State:** which cell the explorer is in: just a number. It sees nothing else, not even
  the walls around it.
- **Actions:** up, right, down, left. Walking into a wall wastes the step.
- **Reward:** $-1$ for every step. The only way to stop losing points is the exit, so
  *maximize reward* means *get out fast*.
- An **episode** ends at the exit, or at the step limit (200 by default). Reaching the
  exit is a real end (`terminated`); the step limit is only a cut-off, and the
  [Q-learning chapter](../../core/learners/q_learning.md) explains why the difference matters.

Mazes are generated from a number, so "maze 2" is always the same maze: a recursive
backtracker carves a perfect maze, then some walls are knocked out so there are loops and
more than one route.

## The model: [Q-learning](../../core/learners/q_learning.md?project=maze.q-learning)

Four explorers, one shared **Q-table**: a guess for every (cell, move) pair of how much
return that move leads to. After every step, the explorer that moved nudges its entry
towards *the reward it got, plus the best guess from where it landed*. With probability
$\epsilon$ it moves at random instead of taking the best-known move, so it keeps finding
new paths. → [How Q-learning works](../../core/learners/q_learning.md)

## What to watch

The map has layers you can switch:

- **Q-values:** each cell split into four triangles, one per move, brighter for better.
- **Value:** the best of the four. It starts at 0 everywhere and becomes a gradient that
  gets brighter towards the exit.
- **Visits:** how often each cell was entered. Four explorers fill it fast.
- **Policy:** arrows pointing at each cell's best move.

Information spreads **backwards**: the first time an explorer reaches the exit, only the
cell next to it learns that the exit is close. Each episode, the bright region grows back
one step further towards the start.

The brain panel shows the update with the real numbers on every step, and labels each
move **Exploited** or **Explored**. Slow it to 1× or press *Step* and follow one explorer.

## The catch: it memorized the maze

Train until it's *solved*, then **Evaluate**. The training maze passes. The four test
mazes fail, usually by wandering until the step limit.

Its state is a **cell number**. "Cell 14: go right" is a fact about *this* maze. In a new
maze, cell 14 has different walls, and the table has nothing useful to say: it can't tell
that two situations look alike. The [cars](../self_driving_cars/chapter.md) fix both halves of
this: they *sense* their surroundings (distances to walls) instead of knowing where they
are, and a neural network turns those inputs into actions, so similar situations get
similar answers.

## Things to try

| Change | What happens |
|---|---|
| `explorers` 1 vs 10 | More explorers fill the table faster per episode. |
| `alpha` 0.1 vs 0.9 | Small: slow and steady. Large: fast but jumpy. |
| `epsilon` 0 | It can lock onto a bad path and never find better. |
| `init_q` +10 | **Optimism:** unvisited moves look great, so it tries everything once. |
| `train_mazes` 4 | One table across four mazes: the same cell number means different things in each, so the mazes pull its guesses in different directions. |
| `openness` 0.4 | More loops, so more than one route. Watch the arrows pick the shortest. |

## In the code

- `rllab/scenarios/maze/__init__.py`: the scenario and its model, with run data in
  `data/maze/q-learning/`.
- `rllab/scenarios/maze/world.py`: maze generation and the step rules.
- `rllab/core/learners/classic.py`, class `QLearning`: the model.
- `frontend/src/scenarios/maze/view.tsx`: the map layers;
  `frontend/src/core/learners/qtable.tsx`: the brain panel.
