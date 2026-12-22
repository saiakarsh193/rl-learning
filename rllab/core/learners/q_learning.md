---
title: Q-learning
summary: The classic. A table with one guess per situation and move, corrected after every step until the good path lights up.
kind: model
learner: q_learning
order: 1
---

# Q-learning

Q-learning is where most people meet reinforcement learning, and it holds nearly every
idea the later models build on: states, actions, rewards, the return, values,
bootstrapping, and exploring versus exploiting. It keeps all of it in one table.

## The loop

Every reinforcement learning problem is the same loop:

1. The agent sees a **state** $s$: in a maze, *which cell am I in*.
2. It picks an **action** $a$: up, right, down or left.
3. The world answers with a **reward** $r$ and the next state $s'$.

Nobody tells the agent what the right action was. It only ever gets rewards, often late:
a maze pays $-1$ per step, so the only way to stop losing points is to reach the exit.

The agent's goal is the **return**: the sum of rewards from now on, with later rewards
**discounted** by $\gamma$ (gamma, just below 1):

$$G = r_1 + \gamma r_2 + \gamma^2 r_3 + \dots$$

With $\gamma = 0.9$, a reward 10 steps away counts $0.9^{10} \approx 0.35$ as much as one
now. That makes sooner better, and keeps the sum finite.

## The table

Q-learning keeps one number for every (state, action) pair:

$$Q(s, a) \approx \text{the return if I take action } a \text{ in state } s \text{, then play well}$$

The best action in a state is then simply the one with the biggest $Q$, and the **value**
of a state is $V(s) = \max_a Q(s,a)$: how good it is to be here.

## The update

After every step it nudges one entry towards a better guess:

$$Q(s,a) \leftarrow Q(s,a) + \alpha \big[\, \underbrace{r + \gamma \max_{a'} Q(s',a')}_{\text{target}} - Q(s,a) \,\big]$$

- The **target** is what actually happened (reward $r$) plus the best guess from where
  it landed. It uses its own table to improve its own table: that's called
  **bootstrapping**.
- The bracket is the **TD error** $\delta$ (temporal difference): positive means things
  went better than expected, negative worse.
- $\alpha$ (the learning rate) sets how far to move: 0.5 means halfway to the target.

**An example.** An explorer in cell 14 steps right into cell 15. The table said
$Q(14, \text{right}) = -5$. The step cost $r = -1$, and the best move from cell 15 is
worth $-3$. With $\gamma = 0.9$ and $\alpha = 0.5$:

$$\text{target} = -1 + 0.9 \times (-3) = -3.7 \qquad \delta = -3.7 - (-5) = +1.3 \qquad Q \leftarrow -5 + 0.5 \times 1.3 = -4.35$$

Moving right from 14 turned out better than it thought, so its guess went up.

Information spreads **backwards**. The first time an agent reaches the goal, only the
state just before it learns that the goal is close. Next time, the state before *that*
learns from its neighbour's improved value, and so on back to the start.

### Done, or just out of time?

When an episode really ends (the exit is reached), nothing comes after, so the target is
just $r$. When it's cut off by a step limit, the world hasn't ended: we stopped watching.
The target must still include $\gamma \max Q(s',a')$, or the agent learns that running
out of time is a wall. In the code these are `terminated` (a real end) and `done` (an end
of any kind). Every learner in this lab makes the same distinction.

## Explore or exploit

If it always took its best-known action, it would repeat the first path it ever found.
So with probability $\epsilon$ (epsilon) it takes a random action instead: **ε-greedy**.
High $\epsilon$ explores more and learns about more of the maze; low $\epsilon$ exploits
what it knows. Testing sets $\epsilon = 0$.

Every learner faces this trade-off in its own way: [neuroevolution](neuroevolution.md)
explores by mutating, [PPO](ppo.md) by sampling actions from a spread it learns.

## Several agents, one table

Several explorers can share **one** table: each writes its own updates into it. That's
several times the experience per episode, with nothing else changed.

## What a table can't do

A table only knows the exact states it has seen. Its state is a *label*: "cell 14" in
one maze has nothing to do with cell 14 in another, and the table has no way to notice
that two situations look alike. So a Q-table **memorizes**; it can't **generalize**.

Two fixes, both used by later models:

- **Inputs that describe the situation** (distances to walls) instead of naming it, so
  similar situations get similar inputs.
- **A function instead of a table**: a neural network maps inputs to outputs, so it has
  an answer even for inputs it has never seen. DQN is Q-learning with a network in place
  of the table; [PPO](ppo.md) learns a network policy directly.

## Used in

- [Maze](../../scenarios/maze/chapter.md): explorers learn the way out of a maze, then fail ones they've never seen.

## In the code

`rllab/core/learners/classic.py`, class `QLearning`:

- `act`: ε-greedy, breaking ties between equally good moves at random.
- `observe`: the update above, one agent at a time, with `terminated` deciding whether
  the target bootstraps.
- `inspect`: the table and the last update's numbers, for the brain panel
  (`frontend/src/core/learners/qtable.tsx`).
