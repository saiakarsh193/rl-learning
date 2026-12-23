---
title: Neuroevolution
summary: No gradients, just survival. A population of neural networks; the best have children, mixed and mutated, generation after generation.
kind: model
learner: neuroevolution
order: 2
---

# Neuroevolution

Neuroevolution trains neural networks the way nature "designs" animals: make many
variants, keep the ones that do best, breed them, repeat. It never computes which weight
to change or by how much. It is the simplest way to train a network, and the oldest
trick behind many "AI learns to drive / walk / play" videos.

Strictly it isn't reinforcement learning: it doesn't learn from individual steps or
rewards, only from each agent's **total score** at the end. That makes it blind to
*when* something went wrong, but also completely indifferent to how the score is made.

## The network is the genome

Each agent has its own small network. In this lab:

$$h = \tanh(W_1 x + b_1) \qquad \text{action} = \tanh(W_2 h + b_2)$$

All its weights and biases, laid end to end, form one long vector: its **genome**. With
21 inputs, 8 hidden neurons and 3 outputs that's $21 \cdot 8 + 8 + 8 \cdot 3 + 3 = 203$
numbers. Change them and the agent behaves differently; the network *is* the agent.

Generation 0 is 50 random genomes. Most do nothing useful, but not all equally badly.

## One generation

1. **Evaluate:** every agent runs the task. Its **fitness** is its total score.
2. **Elites:** the best few (3) are copied into the next generation unchanged, so the
   best never gets lost by bad luck.
3. **Parents:** only the top share (20%) may have children.
4. **Crossover:** a child picks two parents and takes each weight from one or the other at
   random.
5. **Mutation:** a share of the child's weights (15%) get random noise added (size 0.4).

That's all. Good changes spread because their owners score higher and have more
children; bad ones die out with their owners.

**An example.** Two parents, five of their weights:

| | $w_1$ | $w_2$ | $w_3$ | $w_4$ | $w_5$ |
|---|---|---|---|---|---|
| parent A | 0.8 | −0.3 | 1.2 | 0.0 | −0.7 |
| parent B | 0.1 | 0.5 | 0.9 | −1.1 | 0.4 |
| coin flips | A | B | B | A | B |
| after crossover | 0.8 | 0.5 | 0.9 | 0.0 | 0.4 |
| mutation (15%: hits $w_3$) | | | +0.33 | | |
| **child** | 0.8 | 0.5 | **1.23** | 0.0 | 0.4 |

## The champion

The best agent of the latest finished generation is the **champion**: the network that
tests and races use. It drives alone, unchanged, with no randomness.

## Why the average never reaches the best

Expect a gap between the best score and the average, even after the best stops
improving. It doesn't close, and that's not a bug.

Every generation, all but the elites are **new children**, and every child is mutated.
So the average measures *what mutation does to a good network*. Picture taking the best
car and making 50 mutated copies of it. With tiny mutations, nearly all of them still
drive like the original. The bigger the mutations, the fewer still finish, and the lower
their average. The progress chart's gap between best and average is this effect, live.
Try it: lower *Mutation size* in Settings and watch the gap shrink.

Most mutations hurt a well-tuned network, the more so when it works at the edge of what's
possible: a fast car with a small change to its braking hits the wall. The average sits
where **selection** (pulling towards the best) and **mutation** (pushing away from it)
balance. Smaller mutations raise the average, but the search for something better slows.
This is the **exploration versus exploitation** trade-off again, the same one as
[Q-learning's ε](q_learning.md).

Crossover adds its own damage: two unrelated networks can solve the same problem with
their hidden neurons in a different order, so mixing their weights mixes two different
"wirings". Turning crossover off often raises the average a little.

## When the tracks change

Neuroevolution needs nothing special when a curriculum brings new tracks. Its
exploration is the mutation size, which stays fixed, so every generation keeps trying
changes just as bold as on the first. Selection does the rest: the cars whose random
changes happen to brake earlier get further on the new tracks and become the parents.

## Compared with gradient learning

| | Neuroevolution | Gradient RL ([PPO](ppo.md)) |
|---|---|---|
| learns from | each agent's total score | every step's reward |
| networks | one per agent | one, shared by all |
| needs | nothing but a score | a differentiable network, backprop |
| explores by | mutating weights | random spread in its actions |
| average vs best | gap stays (mutation) | closes as the spread shrinks |

## Used in

- [Self-driving cars](../../scenarios/self_driving_cars/chapter.md): 50 cars learn to drive by natural selection.
- [Muscle walkers](../../scenarios/muscle_walkers/chapter.md): the same on a body that falls over, where evolution has a harder time.

## In the code

`rllab/core/learners/evolution.py`, class `Neuroevolution`:

- The whole population is one matrix, one genome per row, so `forward` runs every network
  at once in a single batched multiply (`einsum`).
- `end_round`: elites, parent pool, crossover and mutation, all as array operations.
- It tracks every agent's id, parents, origin (random, elite, child), which of its weights
  mutation changed, and its better parent's score. Per generation it records the best,
  average, how many children beat a parent, and the genome **diversity** (how much each
  weight varies across the population).

## What the brain panel shows

`frontend/src/core/learners/network.tsx`, `NetworkBrain`:

- **The network**, with the weights mutation changed at birth drawn as purple dashes
  (a ring on a neuron for its bias). An elite has none: it's an exact copy.
- **Controls:** where the wheel and pedals are now (bars) and where the network wants
  them (white marks), for scenarios whose controls move at a limited speed.
- **Where it came from:** its parents, and the score of the better one. Watch whether
  the child beats it.
- **The last generation, ranked:** one bar per agent, best first. Gold were kept as
  elites, blue were the parents, grey left no children. A white marker shows the selected
  agent's parents. This is selection, in one picture.
- **Trends:** average ÷ best (the mutation load above), the share of children beating a
  parent (high early, when almost any change helps; low once it's good), and diversity
  (falls as the population converges on one design).
